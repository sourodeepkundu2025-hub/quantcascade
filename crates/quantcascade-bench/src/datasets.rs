//! Track R (real public BEIR `corpus.jsonl` / `queries.jsonl` / `qrels/*.tsv`)
//! and Track S (`quantcascade-synth-hardneg`: 500 eval queries x 100 hard-negative
//! candidates) dataset loaders, deterministic BM25+ candidate pool builder, and
//! high-capacity FP32 Reference Teacher (`model_backend: "deterministic_local"`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use quantcascade_core::checkpoint::sha256_hex;
use quantcascade_core::quant::dot_f32;
use quantcascade_core::tokenizer::{splitmix64, tokenize, CorpusIdf, LocalTokenEncoder};
use quantcascade_core::types::{CandidateDoc, ModelConfig, QueryTokens, TokenMatrix};
use quantcascade_core::{QuantCascadeError, Result};
use quantcascade_distill::trainer::DistillPool;

/// Explicit Track R / Track R-Neural vs Track S provenance tag (never conflated!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetTrack {
    RealPublicBeir,
    RealPublicBeirNeural,
    SyntheticStress,
}

impl DatasetTrack {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::RealPublicBeir => "real_public_beir",
            Self::RealPublicBeirNeural => "real_public_beir_neural",
            Self::SyntheticStress => "synthetic_stress",
        }
    }
}

/// Complete reranking benchmark bundle (strictly disjoint train & eval splits).
#[derive(Debug, Clone)]
pub struct RerankDataset {
    pub name: String,
    pub track: DatasetTrack,
    pub source_hashes: BTreeMap<String, String>,
    pub corpus_size: usize,
    /// Shared corpus FP32 token matrices indexed by `CandidateDoc::bank_index`.
    pub bank_tokens: Vec<TokenMatrix>,
    pub train_pools: Vec<DistillPool>,
    /// Optional strictly disjoint held-out validation split (full candidate pools) for
    /// leakage-free hardware-aware cascade auto-selection (`H3-v2`).
    pub val_queries: Vec<QueryTokens>,
    pub val_candidates: Vec<Vec<CandidateDoc>>,
    pub val_qrels: Vec<HashMap<String, f32>>,
    pub eval_queries: Vec<QueryTokens>,
    pub eval_candidates: Vec<Vec<CandidateDoc>>,
    pub eval_qrels: Vec<HashMap<String, f32>>,
    pub eval_teacher_scores: Vec<Vec<f32>>,
    /// Optional explicit Stage 0 pure BM25 nDCG@10 (when candidate pool order is RRF instead of BM25).
    pub stage0_bm25_override_ndcg10: Option<f64>,
    /// Optional Stage 0 standalone dense neural nDCG@10 (e.g. BGE-small-en-v1.5 in Track R-Neural).
    pub stage0_dense_ndcg10: Option<f64>,
    /// Optional Stage 0 hybrid RRF nDCG@10 (e.g. BM25 + BGE-small RRF in Track R-Neural).
    pub stage0_rrf_ndcg10: Option<f64>,
    /// Optional external neural teacher identifier (e.g. `Xenova/ms-marco-MiniLM-L-6-v2`).
    pub teacher_model_name: Option<String>,
    /// Optional measured CPU latency (ms/query over top-100 pool, amortized batch) of the external ONNX teacher.
    pub teacher_latency_ms_per_query: Option<f64>,
    /// Optional matched single-thread ONNX teacher per-query p50/p95/p99 latency (ms/query).
    pub teacher_p50_ms_1t: Option<f64>,
    pub teacher_p95_ms_1t: Option<f64>,
    pub teacher_p99_ms_1t: Option<f64>,
    pub teacher_1t_num_queries: Option<usize>,
    /// Optional quantized ONNX model footprint (MiB) of the external neural teacher.
    pub teacher_model_size_mib: Option<f64>,
    /// Number of upstream train queries dropped for exact normalized-text overlap with blind test.
    pub deduped_train_queries: usize,
}

#[derive(Deserialize)]
struct BeirDocRow {
    #[serde(rename = "_id")]
    id: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    text: String,
}

#[derive(Deserialize)]
struct BeirQueryRow {
    #[serde(rename = "_id")]
    id: String,
    #[serde(default)]
    text: String,
}

/// Deterministic BM25+ (`k1=1.2, b=0.75, delta=0.5`) first-stage retriever for building top-100 pools.
struct Bm25PlusIndex {
    doc_ids: Vec<String>,
    doc_lens: Vec<f32>,
    avgdl: f32,
    postings: HashMap<String, Vec<(usize, u32)>>,
    idf: CorpusIdf,
}

impl Bm25PlusIndex {
    fn build(docs: &[(String, String)]) -> Self {
        let mut doc_ids = Vec::with_capacity(docs.len());
        let mut doc_lens = Vec::with_capacity(docs.len());
        let mut postings: HashMap<String, Vec<(usize, u32)>> = HashMap::new();
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut total_len = 0usize;

        for (doc_idx, (doc_id, text)) in docs.iter().enumerate() {
            doc_ids.push(doc_id.clone());
            let toks = tokenize(text);
            let len = toks.len().max(1);
            total_len += len;
            doc_lens.push(len as f32);

            let mut tf_map: HashMap<String, u32> = HashMap::new();
            for t in toks {
                *tf_map.entry(t).or_insert(0) += 1;
            }
            for (term, tf) in tf_map {
                *df.entry(term.clone()).or_insert(0) += 1;
                postings.entry(term).or_default().push((doc_idx, tf));
            }
        }

        let avgdl = (total_len as f32) / (docs.len().max(1) as f32);
        let idf = CorpusIdf {
            num_docs: docs.len(),
            df,
        };
        Self {
            doc_ids,
            doc_lens,
            avgdl,
            postings,
            idf,
        }
    }

    fn retrieve_top_k(&self, query_text: &str, k: usize) -> Vec<(usize, f32)> {
        let q_toks = tokenize(query_text);
        let mut q_tf: HashMap<String, u32> = HashMap::new();
        for t in q_toks {
            *q_tf.entry(t).or_insert(0) += 1;
        }
        let k1 = 1.2f32;
        let b = 0.75f32;
        let delta = 0.5f32;
        let mut scores: HashMap<usize, f32> = HashMap::new();

        for (term, q_cnt) in q_tf {
            if let Some(list) = self.postings.get(&term) {
                let idf = self.idf.idf(&term);
                let q_w = 1.0 + (q_cnt as f32 - 1.0) * 0.25;
                for &(doc_idx, tf) in list {
                    let tf_f = tf as f32;
                    let norm = 1.0 - b + b * (self.doc_lens[doc_idx] / self.avgdl.max(1.0));
                    let s = idf * q_w * ((tf_f * (k1 + 1.0)) / (tf_f + k1 * norm) + delta);
                    *scores.entry(doc_idx).or_insert(0.0) += s;
                }
            }
        }

        let mut ranked: Vec<(usize, f32)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| self.doc_ids[a.0].cmp(&self.doc_ids[b.0]))
        });
        ranked.truncate(k);
        ranked
    }
}

/// High-capacity FP32 Reference Teacher (`model_backend: "deterministic_local"`).
///
/// Combines 18 multi-resolution lexical, subword, phrase-proximity, title-salience,
/// coverage-bottleneck, and ColBERT token-interaction features fed into a 2-layer
/// nonlinear GELU Teacher MLP (`18 -> 32 -> 1`) trained with Adam + pairwise RankNet
/// strictly on disjoint training queries (zero test leakage!).
struct ReferenceTeacher {
    mean: [f32; Self::NUM_FEATS],
    inv_std: [f32; Self::NUM_FEATS],
    w1: Vec<f32>, // [HIDDEN x NUM_FEATS]
    b1: [f32; Self::HIDDEN],
    w2: [f32; Self::HIDDEN],
    w_lin: [f32; Self::NUM_FEATS],
    bias: f32,
}

impl ReferenceTeacher {
    const NUM_FEATS: usize = 18;
    const HIDDEN: usize = 32;

    #[allow(clippy::too_many_arguments)]
    fn extract_features(
        q_toks: &[String],
        d_toks: &[String],
        q_mat: &QueryTokens,
        d_mat: &TokenMatrix,
        idf: &CorpusIdf,
        stage0_score: f32,
        stage0_rank: usize,
    ) -> [f32; Self::NUM_FEATS] {
        let mut f = [0.0f32; Self::NUM_FEATS];
        let q_len = q_toks.len().max(1);
        let d_len = d_toks.len().max(1);

        let mut d_tf: HashMap<&str, usize> = HashMap::new();
        let mut d_pos: HashMap<&str, Vec<usize>> = HashMap::new();
        for (pos, tok) in d_toks.iter().enumerate() {
            *d_tf.entry(tok.as_str()).or_insert(0) += 1;
            d_pos.entry(tok.as_str()).or_default().push(pos);
        }

        // Exact IDF-weighted coverage, title-prefix coverage, rare-term hit, TF saturation
        let mut idf_total = 0.0f32;
        let mut idf_hit = 0.0f32;
        let mut title_hit = 0.0f32;
        let mut tf_sat = 0.0f32;
        let mut max_idf = 0.0f32;
        let mut max_idf_hit = 0.0f32;
        for qt in q_toks {
            let w = idf.idf(qt);
            idf_total += w;
            if let Some(&cnt) = d_tf.get(qt.as_str()) {
                idf_hit += w;
                tf_sat += w * ((cnt as f32) / (cnt as f32 + 1.0));
                if d_pos
                    .get(qt.as_str())
                    .is_some_and(|p| p.iter().any(|&idx| idx < 14))
                {
                    title_hit += w;
                }
                if w > max_idf {
                    max_idf = w;
                    max_idf_hit = 1.0;
                }
            } else if w > max_idf {
                max_idf = w;
                max_idf_hit = 0.0;
            }
        }
        let exact_cov = idf_hit / idf_total.max(1e-6);
        let title_cov = title_hit / idf_total.max(1e-6);
        let tf_sat_norm = tf_sat / idf_total.max(1e-6);

        // Exact ordered bigram match & proximity window-4 co-occurrence
        let mut bigram_hits = 0usize;
        let mut prox4_hits = 0usize;
        let pair_cnt = q_toks.len().saturating_sub(1);
        if pair_cnt > 0 {
            let d_bigrams: HashSet<(&str, &str)> = d_toks
                .windows(2)
                .map(|w| (w[0].as_str(), w[1].as_str()))
                .collect();
            for win in q_toks.windows(2) {
                if d_bigrams.contains(&(win[0].as_str(), win[1].as_str())) {
                    bigram_hits += 1;
                    prox4_hits += 1;
                } else if let (Some(p0), Some(p1)) =
                    (d_pos.get(win[0].as_str()), d_pos.get(win[1].as_str()))
                {
                    let near = p0.iter().any(|&a| {
                        p1.iter()
                            .any(|&b| b > a && b - a <= 4 || a > b && a - b <= 3)
                    });
                    if near {
                        prox4_hits += 1;
                    }
                }
            }
        }
        let bigram_frac = if pair_cnt > 0 {
            bigram_hits as f32 / pair_cnt as f32
        } else {
            exact_cov
        };
        let prox4_frac = if pair_cnt > 0 {
            prox4_hits as f32 / pair_cnt as f32
        } else {
            exact_cov
        };

        // Token-level FP32 MaxSim, top-2 MaxSim, min-token coverage, bigram token coherence
        let l_q = q_mat.tokens.num_tokens.max(1);
        let l_d = d_mat.num_tokens.max(1);
        let mut raw = vec![0.0f32; l_q * l_d];
        let mut maxsim1 = 0.0f32;
        let mut maxsim2 = 0.0f32;
        let mut min_tok = f32::INFINITY;
        for i in 0..l_q {
            let q = q_mat.tokens.row(i);
            let mut m1 = f32::NEG_INFINITY;
            let mut m2 = f32::NEG_INFINITY;
            for j in 0..l_d {
                let s = dot_f32(q, d_mat.row(j));
                raw[i * l_d + j] = s;
                if s > m1 {
                    m2 = m1;
                    m1 = s;
                } else if s > m2 {
                    m2 = s;
                }
            }
            if l_d == 1 {
                m2 = m1;
            }
            let wi = q_mat.idf_weights[i];
            maxsim1 += wi * m1;
            maxsim2 += wi * m2;
            if m1 < min_tok {
                min_tok = m1;
            }
        }
        let tok_bigram = if l_q >= 2 && l_d >= 2 {
            let mut s = 0.0f32;
            for i in 0..(l_q - 1) {
                let mut best = f32::NEG_INFINITY;
                for j in 0..(l_d - 1) {
                    let v = 0.5 * (raw[i * l_d + j] + raw[(i + 1) * l_d + j + 1]);
                    if v > best {
                        best = v;
                    }
                }
                s += best;
            }
            s / ((l_q - 1) as f32)
        } else {
            maxsim1
        };

        // Negation / directional modifier polarity consistency
        let neg_words = [
            "not", "no", "never", "without", "decreas", "inhibit", "reduc",
        ];
        let pos_words = ["increas", "promot", "activ", "enhanc", "elevat", "caus"];
        let q_neg = q_toks
            .iter()
            .any(|t| neg_words.iter().any(|w| t.starts_with(w)));
        let q_pos = q_toks
            .iter()
            .any(|t| pos_words.iter().any(|w| t.starts_with(w)));
        let d_neg = d_toks
            .iter()
            .any(|t| neg_words.iter().any(|w| t.starts_with(w)));
        let d_pos = d_toks
            .iter()
            .any(|t| pos_words.iter().any(|w| t.starts_with(w)));
        let polarity_match = if (q_neg && d_neg) || (q_pos && d_pos) {
            1.0
        } else if (q_neg && d_pos && !d_neg) || (q_pos && d_neg && !d_pos) {
            -1.0
        } else {
            0.0
        };

        let bm25_norm = (stage0_score * 0.08).tanh();
        let rr = 1.0 / (1.0 + 0.08 * stage0_rank as f32);
        let uniq_q: HashSet<&str> = q_toks.iter().map(String::as_str).collect();
        let overlap_cnt = uniq_q.iter().filter(|t| d_tf.contains_key(**t)).count();
        let dice = (2.0 * overlap_cnt as f32) / ((uniq_q.len() + d_tf.len()).max(1) as f32);

        f[0] = bm25_norm;
        f[1] = rr;
        f[2] = exact_cov;
        f[3] = title_cov;
        f[4] = tf_sat_norm;
        f[5] = max_idf_hit;
        f[6] = bigram_frac;
        f[7] = prox4_frac;
        f[8] = maxsim1;
        f[9] = maxsim2;
        f[10] = min_tok;
        f[11] = tok_bigram;
        f[12] = polarity_match;
        f[13] = dice;
        f[14] = exact_cov * bigram_frac;
        f[15] = maxsim1 * prox4_frac;
        f[16] = bm25_norm * exact_cov;
        f[17] = ((q_len as f32) / (d_len as f32)).min(1.5);
        f
    }

    /// Fit standardized 2-layer GELU + residual-linear Teacher via Adam Pairwise RankNet
    /// strictly on disjoint `train` pools (zero eval access!).
    fn fit(train_feats: &[Vec<[f32; Self::NUM_FEATS]>], train_labels: &[Vec<f32>]) -> Self {
        let mut mean = [0.0f32; Self::NUM_FEATS];
        let mut var = [0.0f32; Self::NUM_FEATS];
        let mut count = 0usize;
        for pool in train_feats {
            for f in pool {
                count += 1;
                for k in 0..Self::NUM_FEATS {
                    mean[k] += f[k];
                }
            }
        }
        let inv_c = 1.0 / (count.max(1) as f32);
        for m in &mut mean {
            *m *= inv_c;
        }
        for pool in train_feats {
            for f in pool {
                for k in 0..Self::NUM_FEATS {
                    let d = f[k] - mean[k];
                    var[k] += d * d;
                }
            }
        }
        let mut inv_std = [1.0f32; Self::NUM_FEATS];
        for k in 0..Self::NUM_FEATS {
            let sd = (var[k] * inv_c).sqrt();
            inv_std[k] = if sd > 1e-4 { 1.0 / sd } else { 1.0 };
        }

        // Pre-standardize train features once
        let norm_pools: Vec<Vec<[f32; Self::NUM_FEATS]>> = train_feats
            .iter()
            .map(|pool| {
                pool.iter()
                    .map(|f| {
                        let mut x = [0.0f32; Self::NUM_FEATS];
                        for k in 0..Self::NUM_FEATS {
                            x[k] = ((f[k] - mean[k]) * inv_std[k]).clamp(-6.0, 6.0);
                        }
                        x
                    })
                    .collect()
            })
            .collect();

        // Deterministic Xavier init for 18 -> 32 -> 1 residual MLP
        let mut rng = splitmix64(0x5445_4143_4845_5231);
        let mut rand_u = || -> f32 {
            rng = splitmix64(rng);
            (((rng >> 11) as f64 / ((1u64 << 53) as f64)) as f32) * 2.0 - 1.0
        };
        let s1 = (2.0 / (Self::NUM_FEATS + Self::HIDDEN) as f32).sqrt();
        let mut w1: Vec<f32> = (0..Self::HIDDEN * Self::NUM_FEATS)
            .map(|_| rand_u() * s1)
            .collect();
        let mut b1 = [0.0f32; Self::HIDDEN];
        let s2 = (2.0 / Self::HIDDEN as f32).sqrt();
        let mut w2 = [0.0f32; Self::HIDDEN];
        for v in &mut w2 {
            *v = rand_u() * s2 * 0.5;
        }
        let mut w_lin = [0.0f32; Self::NUM_FEATS];

        // Adam moment states
        let mut mw1 = vec![0.0f32; w1.len()];
        let mut vw1 = vec![0.0f32; w1.len()];
        let mut mb1 = [0.0f32; Self::HIDDEN];
        let mut vb1 = [0.0f32; Self::HIDDEN];
        let mut mw2 = [0.0f32; Self::HIDDEN];
        let mut vw2 = [0.0f32; Self::HIDDEN];
        let mut mwl = [0.0f32; Self::NUM_FEATS];
        let mut vwl = [0.0f32; Self::NUM_FEATS];

        let lr = 0.03f32;
        let wd = 2e-3f32;
        let b1_adam = 0.9f32;
        let b2_adam = 0.999f32;
        let eps = 1e-8f32;

        for step in 1..=140 {
            let mut gw1 = vec![0.0f32; w1.len()];
            let mut gb1 = [0.0f32; Self::HIDDEN];
            let mut gw2 = [0.0f32; Self::HIDDEN];
            let mut gwl = [0.0f32; Self::NUM_FEATS];
            let mut total_pairs = 0usize;

            for (pool_x, labels) in norm_pools.iter().zip(train_labels.iter()) {
                let n = pool_x.len();
                let mut scores = vec![0.0f32; n];
                let mut h_cache = vec![[0.0f32; Self::HIDDEN]; n];
                let mut z_cache = vec![[0.0f32; Self::HIDDEN]; n];

                for i in 0..n {
                    let x = &pool_x[i];
                    let mut s = dot_f32(&w_lin, x);
                    for r in 0..Self::HIDDEN {
                        let z =
                            dot_f32(&w1[r * Self::NUM_FEATS..(r + 1) * Self::NUM_FEATS], x) + b1[r];
                        let h = quantcascade_core::cross_reranker::gelu(z);
                        z_cache[i][r] = z;
                        h_cache[i][r] = h;
                        s += w2[r] * h;
                    }
                    scores[i] = s;
                }

                let mut d_scores = vec![0.0f32; n];
                for pi in 0..n {
                    if labels[pi] <= 0.0 {
                        continue;
                    }
                    for ni in 0..n {
                        if labels[ni] >= labels[pi] {
                            continue;
                        }
                        let diff = scores[pi] - scores[ni];
                        let prob = if diff >= 0.0 {
                            1.0 / (1.0 + (-diff).exp())
                        } else {
                            let e = diff.exp();
                            e / (1.0 + e)
                        };
                        let w_pair = (labels[pi] - labels[ni]).clamp(1.0, 2.0);
                        let grad = -(1.0 - prob) * w_pair;
                        d_scores[pi] += grad;
                        d_scores[ni] -= grad;
                        total_pairs += 1;
                    }
                }

                for i in 0..n {
                    let ds = d_scores[i];
                    if ds == 0.0 {
                        continue;
                    }
                    let x = &pool_x[i];
                    for k in 0..Self::NUM_FEATS {
                        gwl[k] += ds * x[k];
                    }
                    for r in 0..Self::HIDDEN {
                        gw2[r] += ds * h_cache[i][r];
                        let dz = ds
                            * w2[r]
                            * quantcascade_core::cross_reranker::gelu_grad(z_cache[i][r]);
                        gb1[r] += dz;
                        let gw_row = &mut gw1[r * Self::NUM_FEATS..(r + 1) * Self::NUM_FEATS];
                        for k in 0..Self::NUM_FEATS {
                            gw_row[k] += dz * x[k];
                        }
                    }
                }
            }

            if total_pairs == 0 {
                break;
            }
            let inv_p = 1.0 / (total_pairs as f32);
            let bc1 = 1.0 - b1_adam.powi(step);
            let bc2 = 1.0 - b2_adam.powi(step);

            let adam_upd = |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], dec: f32| {
                for i in 0..p.len() {
                    let gi = g[i] * inv_p + dec * p[i];
                    m[i] = b1_adam * m[i] + (1.0 - b1_adam) * gi;
                    v[i] = b2_adam * v[i] + (1.0 - b2_adam) * gi * gi;
                    p[i] -= lr * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
                }
            };
            adam_upd(&mut w1, &gw1, &mut mw1, &mut vw1, wd);
            adam_upd(&mut b1, &gb1, &mut mb1, &mut vb1, 0.0);
            adam_upd(&mut w2, &gw2, &mut mw2, &mut vw2, wd);
            adam_upd(&mut w_lin, &gwl, &mut mwl, &mut vwl, wd);
        }

        Self {
            mean,
            inv_std,
            w1,
            b1,
            w2,
            w_lin,
            bias: 0.0,
        }
    }

    #[inline]
    fn score(&self, feat: &[f32; Self::NUM_FEATS]) -> f32 {
        let mut x = [0.0f32; Self::NUM_FEATS];
        for k in 0..Self::NUM_FEATS {
            x[k] = ((feat[k] - self.mean[k]) * self.inv_std[k]).clamp(-6.0, 6.0);
        }
        let mut s = dot_f32(&self.w_lin, &x) + self.bias;
        for r in 0..Self::HIDDEN {
            let z =
                dot_f32(&self.w1[r * Self::NUM_FEATS..(r + 1) * Self::NUM_FEATS], &x) + self.b1[r];
            s += self.w2[r] * quantcascade_core::cross_reranker::gelu(z);
        }
        s
    }
}

/// Load a real public Track R BEIR dataset directory (`corpus.jsonl`, `queries.jsonl`, `qrels/`),
/// build deterministic BM25+ top-`pool_size` candidate pools, fit the FP32 Reference Teacher
/// strictly on `qrels/train.tsv` (zero test leakage!), and return a ready [`RerankDataset`].
pub fn load_beir_rerank_dataset(
    name: &str,
    beir_dir: &Path,
    model_cfg: &ModelConfig,
    pool_size: usize,
    max_train_queries: usize,
    seed: u64,
) -> Result<RerankDataset> {
    let corpus_path = beir_dir.join("corpus.jsonl");
    let queries_path = beir_dir.join("queries.jsonl");
    let test_qrels_path = beir_dir.join("qrels").join("test.tsv");
    let train_qrels_path = beir_dir.join("qrels").join("train.tsv");

    for p in [&corpus_path, &queries_path, &test_qrels_path] {
        if !p.exists() {
            return Err(QuantCascadeError::Io(format!(
                "missing required BEIR file: {}",
                p.display()
            )));
        }
    }

    let mut source_hashes = BTreeMap::new();
    let corpus_raw = fs::read(&corpus_path)?;
    source_hashes.insert("corpus.jsonl".to_string(), sha256_hex(&corpus_raw));
    let queries_raw = fs::read(&queries_path)?;
    source_hashes.insert("queries.jsonl".to_string(), sha256_hex(&queries_raw));
    let test_qrels_raw = fs::read(&test_qrels_path)?;
    source_hashes.insert("qrels/test.tsv".to_string(), sha256_hex(&test_qrels_raw));

    // Parse corpus
    let corpus_str = String::from_utf8(corpus_raw)
        .map_err(|e| QuantCascadeError::Io(format!("corpus UTF-8 error: {e}")))?;
    let mut docs: Vec<(String, String)> = Vec::new();
    let mut doc_id_to_idx: HashMap<String, usize> = HashMap::new();
    for line in corpus_str.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: BeirDocRow = serde_json::from_str(trimmed)
            .map_err(|e| QuantCascadeError::Io(format!("corpus JSONL parse error: {e}")))?;
        let full = if row.title.is_empty() {
            row.text
        } else {
            format!("{} {}", row.title, row.text)
        };
        let idx = docs.len();
        doc_id_to_idx.insert(row.id.clone(), idx);
        docs.push((row.id, full));
    }

    // Parse queries
    let queries_str = String::from_utf8(queries_raw)
        .map_err(|e| QuantCascadeError::Io(format!("queries UTF-8 error: {e}")))?;
    let mut queries: HashMap<String, String> = HashMap::new();
    for line in queries_str.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: BeirQueryRow = serde_json::from_str(trimmed)
            .map_err(|e| QuantCascadeError::Io(format!("queries JSONL parse error: {e}")))?;
        queries.insert(row.id, row.text);
    }

    // Parse qrels (test + train)
    let test_qrels_str = String::from_utf8(test_qrels_raw)
        .map_err(|e| QuantCascadeError::Io(format!("test qrels UTF-8 error: {e}")))?;
    let test_qrels_map = parse_qrels_tsv(&test_qrels_str);

    let (train_qrels_map, eval_qrels_map) = if train_qrels_path.exists() {
        let train_raw = fs::read(&train_qrels_path)?;
        source_hashes.insert("qrels/train.tsv".to_string(), sha256_hex(&train_raw));
        let train_str = String::from_utf8(train_raw)
            .map_err(|e| QuantCascadeError::Io(format!("train qrels UTF-8 error: {e}")))?;
        (parse_qrels_tsv(&train_str), test_qrels_map)
    } else {
        // Fallback: strictly disjoint 50/50 split of test qrels
        let mut qids: Vec<String> = test_qrels_map.keys().cloned().collect();
        qids.sort();
        let split = qids.len() / 2;
        let mut tr = BTreeMap::new();
        let mut ev = BTreeMap::new();
        for (i, qid) in qids.into_iter().enumerate() {
            if let Some(rel) = test_qrels_map.get(&qid) {
                if i < split {
                    tr.insert(qid, rel.clone());
                } else {
                    ev.insert(qid, rel.clone());
                }
            }
        }
        (tr, ev)
    };

    // Build deterministic BM25+ index over the full corpus
    let bm25 = Bm25PlusIndex::build(&docs);
    let encoder = LocalTokenEncoder::new(model_cfg.token_dim, seed ^ 0xBE1E_1001);

    // Select deterministic bounded set of train queries + ALL eval queries
    let mut eval_qids: Vec<String> = eval_qrels_map
        .keys()
        .filter(|qid| queries.contains_key(*qid))
        .cloned()
        .collect();
    eval_qids.sort();

    // Filter out upstream exact normalized-text duplicates between train and blind test (P2-4)
    let eval_norm_texts: HashSet<String> = eval_qids
        .iter()
        .map(|qid| normalize_query_text(&queries[qid]))
        .collect();

    let raw_train_qids: Vec<String> = train_qrels_map
        .keys()
        .filter(|qid| queries.contains_key(*qid) && !eval_qrels_map.contains_key(*qid))
        .cloned()
        .collect();
    let mut deduped_train_queries = 0usize;
    let mut train_qids: Vec<String> = Vec::with_capacity(raw_train_qids.len());
    for qid in raw_train_qids {
        if eval_norm_texts.contains(&normalize_query_text(&queries[&qid])) {
            deduped_train_queries += 1;
        } else {
            train_qids.push(qid);
        }
    }
    train_qids.sort();
    if train_qids.len() > max_train_queries {
        let stride = (train_qids.len() / max_train_queries).max(1);
        train_qids = train_qids
            .into_iter()
            .step_by(stride)
            .take(max_train_queries)
            .collect();
    }

    // Retrieve top-`pool_size` BM25+ pools for train and eval queries
    let mut train_raw_pools: Vec<(String, Vec<(usize, f32)>)> =
        Vec::with_capacity(train_qids.len());
    let mut needed_doc_indices: HashSet<usize> = HashSet::new();

    for qid in &train_qids {
        let qtext = &queries[qid];
        let mut pool = bm25.retrieve_top_k(qtext, pool_size);
        // Ensure training positives exist in the training pool (never done on test!)
        if let Some(qrel) = train_qrels_map.get(qid) {
            let present: HashSet<usize> = pool.iter().map(|&(idx, _)| idx).collect();
            for (did, &rel) in qrel {
                if rel > 0.0 {
                    if let Some(&didx) = doc_id_to_idx.get(did) {
                        if !present.contains(&didx) {
                            pool.push((didx, 0.5));
                        }
                    }
                }
            }
        }
        for &(didx, _) in &pool {
            needed_doc_indices.insert(didx);
        }
        train_raw_pools.push((qid.clone(), pool));
    }

    let mut eval_raw_pools: Vec<(String, Vec<(usize, f32)>)> = Vec::with_capacity(eval_qids.len());
    for qid in &eval_qids {
        let qtext = &queries[qid];
        // Strictly blind BM25+ top-`pool_size` (zero test qrel leakage!)
        let pool = bm25.retrieve_top_k(qtext, pool_size);
        for &(didx, _) in &pool {
            needed_doc_indices.insert(didx);
        }
        eval_raw_pools.push((qid.clone(), pool));
    }

    // Encode each unique needed corpus document ONCE into shared Arc<TokenMatrix> + bank
    let mut sorted_needed: Vec<usize> = needed_doc_indices.into_iter().collect();
    sorted_needed.sort_unstable();
    let mut corpus_to_bank: HashMap<usize, usize> = HashMap::with_capacity(sorted_needed.len());
    let mut bank_tokens: Vec<TokenMatrix> = Vec::with_capacity(sorted_needed.len());
    let mut bank_arcs: Vec<Arc<TokenMatrix>> = Vec::with_capacity(sorted_needed.len());
    let mut bank_tok_strs: Vec<Vec<String>> = Vec::with_capacity(sorted_needed.len());

    for (bidx, &cidx) in sorted_needed.iter().enumerate() {
        corpus_to_bank.insert(cidx, bidx);
        let mat = encoder.encode_text(&docs[cidx].1, model_cfg.max_doc_tokens, Some(&bm25.idf));
        bank_tok_strs.push(tokenize(&docs[cidx].1));
        bank_tokens.push(mat.clone());
        bank_arcs.push(Arc::new(mat));
    }

    // Deterministically split train_raw_pools into 80% distillation train + 20% strictly disjoint
    // full-`pool_size` validation split (for leakage-free H3-v2 hardware-aware cascade selection).
    let use_val_split = train_raw_pools.len() >= 25;
    let mut train_fit_raw: Vec<&(String, Vec<(usize, f32)>)> = Vec::new();
    let mut val_raw: Vec<&(String, Vec<(usize, f32)>)> = Vec::new();
    for (idx, item) in train_raw_pools.iter().enumerate() {
        if use_val_split && idx % 5 == 4 {
            val_raw.push(item);
        } else {
            train_fit_raw.push(item);
        }
    }

    // Prepare train features & train pools (compact informative subset of up to 24 docs/query for fast training)
    let mut train_feats_all: Vec<Vec<[f32; ReferenceTeacher::NUM_FEATS]>> =
        Vec::with_capacity(train_fit_raw.len());
    let mut train_labels_all: Vec<Vec<f32>> = Vec::with_capacity(train_fit_raw.len());
    let mut train_q_objs: Vec<QueryTokens> = Vec::with_capacity(train_fit_raw.len());
    let mut train_cands_all: Vec<Vec<CandidateDoc>> = Vec::with_capacity(train_fit_raw.len());

    for (qid, raw_pool) in train_fit_raw {
        let qtext = &queries[qid];
        let q_toks = tokenize(qtext);
        let q_obj = encoder.encode_query(qid, qtext, model_cfg.max_query_tokens, Some(&bm25.idf));
        let qrel = &train_qrels_map[qid];

        // Keep all positives + top hard negatives + sampled tail negatives (<= 24 docs/query)
        let mut chosen: Vec<(usize, usize, f32, f32)> = Vec::new();
        for (rank, &(cidx, s0)) in raw_pool.iter().enumerate() {
            let rel = qrel.get(&docs[cidx].0).copied().unwrap_or(0.0);
            if rel > 0.0 {
                chosen.push((rank, cidx, s0, rel));
            }
        }
        let mut negs: Vec<(usize, usize, f32, f32)> = raw_pool
            .iter()
            .enumerate()
            .filter_map(|(rank, &(cidx, s0))| {
                let rel = qrel.get(&docs[cidx].0).copied().unwrap_or(0.0);
                if rel <= 0.0 {
                    Some((rank, cidx, s0, 0.0))
                } else {
                    None
                }
            })
            .collect();
        // Keep top 12 BM25 hard negatives + 8 strided deeper negatives
        let top_n = negs.len().min(12);
        chosen.extend(negs.drain(..top_n));
        if !negs.is_empty() {
            let stride = (negs.len() / 8).max(1);
            chosen.extend(negs.into_iter().step_by(stride).take(8));
        }
        if chosen.is_empty() {
            continue;
        }

        let mut cands = Vec::with_capacity(chosen.len());
        let mut feats = Vec::with_capacity(chosen.len());
        let mut labels = Vec::with_capacity(chosen.len());
        for (rank, cidx, s0, rel) in chosen {
            let bidx = corpus_to_bank[&cidx];
            let feat = ReferenceTeacher::extract_features(
                &q_toks,
                &bank_tok_strs[bidx],
                &q_obj,
                &bank_tokens[bidx],
                &bm25.idf,
                s0,
                rank,
            );
            cands.push(CandidateDoc {
                doc_id: docs[cidx].0.clone(),
                stage0_rank: rank,
                stage0_score: s0,
                stage0_dense_score: None,
                tokens: Arc::clone(&bank_arcs[bidx]),
                bank_index: Some(bidx),
            });
            feats.push(feat);
            labels.push(rel);
        }
        train_q_objs.push(q_obj);
        train_cands_all.push(cands);
        train_feats_all.push(feats);
        train_labels_all.push(labels);
    }

    // Fit Reference Teacher strictly on train pools (zero eval access!)
    let teacher = ReferenceTeacher::fit(&train_feats_all, &train_labels_all);

    let mut train_pools = Vec::with_capacity(train_q_objs.len());
    for i in 0..train_q_objs.len() {
        let t_scores: Vec<f32> = train_feats_all[i]
            .iter()
            .map(|f| teacher.score(f))
            .collect();
        train_pools.push(DistillPool {
            query: train_q_objs[i].clone(),
            candidates: train_cands_all[i].clone(),
            teacher_scores: t_scores,
            labels: train_labels_all[i].clone(),
        });
    }

    // Build blind eval pools (full top-`pool_size` BM25+ candidates per query)
    let mut eval_queries = Vec::with_capacity(eval_raw_pools.len());
    let mut eval_candidates = Vec::with_capacity(eval_raw_pools.len());
    let mut eval_qrels = Vec::with_capacity(eval_raw_pools.len());
    let mut eval_teacher_scores = Vec::with_capacity(eval_raw_pools.len());

    for (qid, raw_pool) in &eval_raw_pools {
        let qtext = &queries[qid];
        let q_toks = tokenize(qtext);
        let q_obj = encoder.encode_query(qid, qtext, model_cfg.max_query_tokens, Some(&bm25.idf));
        let mut cands = Vec::with_capacity(raw_pool.len());
        let mut t_scores = Vec::with_capacity(raw_pool.len());
        for (rank, &(cidx, s0)) in raw_pool.iter().enumerate() {
            let bidx = corpus_to_bank[&cidx];
            let feat = ReferenceTeacher::extract_features(
                &q_toks,
                &bank_tok_strs[bidx],
                &q_obj,
                &bank_tokens[bidx],
                &bm25.idf,
                s0,
                rank,
            );
            t_scores.push(teacher.score(&feat));
            cands.push(CandidateDoc {
                doc_id: docs[cidx].0.clone(),
                stage0_rank: rank,
                stage0_score: s0,
                stage0_dense_score: None,
                tokens: Arc::clone(&bank_arcs[bidx]),
                bank_index: Some(bidx),
            });
        }
        eval_queries.push(q_obj);
        eval_candidates.push(cands);
        eval_qrels.push(eval_qrels_map[qid].clone());
        eval_teacher_scores.push(t_scores);
    }

    // Build strictly disjoint full-`pool_size` validation pools for leakage-free H3-v2 selection
    let mut val_queries = Vec::with_capacity(val_raw.len());
    let mut val_candidates = Vec::with_capacity(val_raw.len());
    let mut val_qrels = Vec::with_capacity(val_raw.len());
    for (qid, raw_pool) in val_raw {
        let qtext = &queries[qid];
        let q_obj = encoder.encode_query(qid, qtext, model_cfg.max_query_tokens, Some(&bm25.idf));
        let mut cands = Vec::with_capacity(raw_pool.len().min(pool_size));
        for (rank, &(cidx, s0)) in raw_pool.iter().take(pool_size).enumerate() {
            let bidx = corpus_to_bank[&cidx];
            cands.push(CandidateDoc {
                doc_id: docs[cidx].0.clone(),
                stage0_rank: rank,
                stage0_score: s0,
                stage0_dense_score: None,
                tokens: Arc::clone(&bank_arcs[bidx]),
                bank_index: Some(bidx),
            });
        }
        val_queries.push(q_obj);
        val_candidates.push(cands);
        val_qrels.push(train_qrels_map[qid].clone());
    }

    Ok(RerankDataset {
        name: name.to_string(),
        track: DatasetTrack::RealPublicBeir,
        source_hashes,
        corpus_size: docs.len(),
        bank_tokens,
        train_pools,
        val_queries,
        val_candidates,
        val_qrels,
        eval_queries,
        eval_candidates,
        eval_qrels,
        eval_teacher_scores,
        stage0_bm25_override_ndcg10: None,
        stage0_dense_ndcg10: None,
        stage0_rrf_ndcg10: None,
        teacher_model_name: None,
        teacher_latency_ms_per_query: None,
        teacher_p50_ms_1t: None,
        teacher_p95_ms_1t: None,
        teacher_p99_ms_1t: None,
        teacher_1t_num_queries: None,
        teacher_model_size_mib: None,
        deduped_train_queries,
    })
}

#[derive(Deserialize)]
struct NeuralTeacherCandRow {
    doc_id: String,
    teacher_logit: f32,
    #[serde(default)]
    rel: f32,
    #[serde(default)]
    bm25_score: f32,
    #[serde(default)]
    bge_score: f32,
    #[serde(default)]
    rrf_score: f32,
}

#[derive(Deserialize)]
struct NeuralTeacherPoolRow {
    query_id: String,
    split: String,
    candidates: Vec<NeuralTeacherCandRow>,
}

/// Normalize a per-query slice of raw scores to zero-mean, unit-variance z-scores.
fn z_normalize(xs: &[f32]) -> Vec<f32> {
    if xs.is_empty() {
        return Vec::new();
    }
    let n = xs.len() as f32;
    let mean = xs.iter().copied().sum::<f32>() / n;
    let var = xs
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / n;
    let std = var.sqrt().max(1e-5);
    xs.iter()
        .map(|&v| ((v - mean) / std).clamp(-4.0, 4.0))
        .collect()
}

/// Load a **Track R-Neural** BEIR dataset paired with real ONNX cross-encoder teacher logits
/// (`minilm_ce_{name}_top100.jsonl`, e.g., `Xenova/ms-marco-MiniLM-L-6-v2` over BGE-small + BM25 RRF
/// top-100 candidate pools).
///
/// Strictly separates `split == "train"` (for distillation) from `split == "test"` (blind eval).
pub fn load_beir_neural_teacher_dataset(
    name: &str,
    beir_dir: &Path,
    teacher_jsonl_path: &Path,
    teacher_model_name: &str,
    model_cfg: &ModelConfig,
    max_train_queries: usize,
    seed: u64,
) -> Result<RerankDataset> {
    let corpus_path = beir_dir.join("corpus.jsonl");
    let queries_path = beir_dir.join("queries.jsonl");
    let test_qrels_path = beir_dir.join("qrels").join("test.tsv");

    for p in [
        &corpus_path,
        &queries_path,
        &test_qrels_path,
        teacher_jsonl_path,
    ] {
        if !p.exists() {
            return Err(QuantCascadeError::Io(format!(
                "missing required Track R-Neural file: {}",
                p.display()
            )));
        }
    }

    let mut source_hashes = BTreeMap::new();
    let corpus_raw = fs::read(&corpus_path)?;
    source_hashes.insert("corpus.jsonl".to_string(), sha256_hex(&corpus_raw));
    let queries_raw = fs::read(&queries_path)?;
    source_hashes.insert("queries.jsonl".to_string(), sha256_hex(&queries_raw));
    let test_qrels_raw = fs::read(&test_qrels_path)?;
    source_hashes.insert("qrels/test.tsv".to_string(), sha256_hex(&test_qrels_raw));
    let teacher_raw = fs::read(teacher_jsonl_path)?;
    let teacher_fname = teacher_jsonl_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("teacher_top100.jsonl")
        .to_string();
    source_hashes.insert(teacher_fname, sha256_hex(&teacher_raw));

    // Parse BEIR corpus & queries
    let corpus_str = String::from_utf8(corpus_raw)
        .map_err(|e| QuantCascadeError::Io(format!("corpus UTF-8 error: {e}")))?;
    let mut doc_texts: HashMap<String, String> = HashMap::new();
    let mut all_doc_texts_for_idf: Vec<String> = Vec::new();
    for line in corpus_str.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: BeirDocRow = serde_json::from_str(trimmed)
            .map_err(|e| QuantCascadeError::Io(format!("corpus JSONL parse error: {e}")))?;
        let full = if row.title.is_empty() {
            row.text
        } else {
            format!("{} {}", row.title, row.text)
        };
        all_doc_texts_for_idf.push(full.clone());
        doc_texts.insert(row.id, full);
    }
    let corpus_size = all_doc_texts_for_idf.len();
    let idf = CorpusIdf::build(all_doc_texts_for_idf.iter().map(String::as_str));

    let queries_str = String::from_utf8(queries_raw)
        .map_err(|e| QuantCascadeError::Io(format!("queries UTF-8 error: {e}")))?;
    let mut queries: HashMap<String, String> = HashMap::new();
    for line in queries_str.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: BeirQueryRow = serde_json::from_str(trimmed)
            .map_err(|e| QuantCascadeError::Io(format!("queries JSONL parse error: {e}")))?;
        queries.insert(row.id, row.text);
    }

    let test_qrels_str = String::from_utf8(test_qrels_raw)
        .map_err(|e| QuantCascadeError::Io(format!("test qrels UTF-8 error: {e}")))?;
    let test_qrels_map = parse_qrels_tsv(&test_qrels_str);

    // Parse real ONNX MiniLM teacher JSONL pools
    let teacher_str = String::from_utf8(teacher_raw)
        .map_err(|e| QuantCascadeError::Io(format!("teacher JSONL UTF-8 error: {e}")))?;
    let mut train_rows: Vec<NeuralTeacherPoolRow> = Vec::new();
    let mut test_rows: Vec<NeuralTeacherPoolRow> = Vec::new();
    let mut needed_doc_ids: HashSet<String> = HashSet::new();

    for (idx, line) in teacher_str.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: NeuralTeacherPoolRow = serde_json::from_str(trimmed).map_err(|e| {
            QuantCascadeError::Io(format!(
                "teacher JSONL parse error at line {}: {e}",
                idx + 1
            ))
        })?;
        if !queries.contains_key(&row.query_id) {
            continue;
        }
        for c in &row.candidates {
            if doc_texts.contains_key(&c.doc_id) {
                needed_doc_ids.insert(c.doc_id.clone());
            }
        }
        if row.split == "train" {
            if train_rows.len() < max_train_queries {
                train_rows.push(row);
            }
        } else if row.split == "test" {
            test_rows.push(row);
        }
    }

    if train_rows.is_empty() || test_rows.is_empty() {
        return Err(QuantCascadeError::Io(format!(
            "teacher JSONL must contain non-empty train ({}) and test ({}) splits",
            train_rows.len(),
            test_rows.len()
        )));
    }

    // Filter out upstream BEIR exact normalized-text duplicates between train and blind test (P2-4)
    let test_norm_texts: HashSet<String> = test_rows
        .iter()
        .map(|r| normalize_query_text(&queries[&r.query_id]))
        .collect();
    let orig_train_len = train_rows.len();
    train_rows.retain(|r| !test_norm_texts.contains(&normalize_query_text(&queries[&r.query_id])));
    let deduped_train_queries = orig_train_len.saturating_sub(train_rows.len());

    // Encode each unique pool document ONCE into shared Arc<TokenMatrix> + bank
    let mut sorted_dids: Vec<String> = needed_doc_ids.into_iter().collect();
    sorted_dids.sort();
    let encoder = LocalTokenEncoder::new(model_cfg.token_dim, seed ^ 0x4E45_5552_414C);
    let mut did_to_bank: HashMap<String, usize> = HashMap::with_capacity(sorted_dids.len());
    let mut bank_tokens: Vec<TokenMatrix> = Vec::with_capacity(sorted_dids.len());
    let mut bank_arcs: Vec<Arc<TokenMatrix>> = Vec::with_capacity(sorted_dids.len());

    for (bidx, did) in sorted_dids.iter().enumerate() {
        did_to_bank.insert(did.clone(), bidx);
        let text = doc_texts.get(did).map(String::as_str).unwrap_or("");
        let mat = encoder.encode_text(text, model_cfg.max_doc_tokens, Some(&idf));
        bank_tokens.push(mat.clone());
        bank_arcs.push(Arc::new(mat));
    }

    // Deterministically split train_rows into 80% distillation train + 20% strictly disjoint
    // full-100-candidate validation split (for leakage-free H3-v2 hardware-aware cascade selection)
    // whenever >=25 train queries are present.
    let use_val_split = train_rows.len() >= 25;
    let mut train_fit_rows: Vec<&NeuralTeacherPoolRow> = Vec::new();
    let mut val_rows: Vec<&NeuralTeacherPoolRow> = Vec::new();
    for (idx, row) in train_rows.iter().enumerate() {
        if use_val_split && idx % 5 == 4 {
            val_rows.push(row);
        } else {
            train_fit_rows.push(row);
        }
    }

    // Build training distillation pools (all positives + top-14 teacher-logit hard negatives + 10 strided tail docs)
    let mut train_pools = Vec::with_capacity(train_fit_rows.len());
    for row in train_fit_rows {
        let qtext = &queries[&row.query_id];
        let q_obj =
            encoder.encode_query(&row.query_id, qtext, model_cfg.max_query_tokens, Some(&idf));

        let raw_rrf: Vec<f32> = row.candidates.iter().map(|c| c.rrf_score).collect();
        let raw_bm25: Vec<f32> = row.candidates.iter().map(|c| c.bm25_score).collect();
        let raw_bge: Vec<f32> = row.candidates.iter().map(|c| c.bge_score).collect();
        let z_rrf = z_normalize(&raw_rrf);
        let z_bm25 = z_normalize(&raw_bm25);
        let z_bge = z_normalize(&raw_bge);

        // Select up to 28 informative training candidates preserving full teacher logit dynamic range
        let mut chosen_idx: Vec<usize> = Vec::new();
        let mut seen_idx: HashSet<usize> = HashSet::new();
        for (i, c) in row.candidates.iter().enumerate() {
            if c.rel > 0.0 && did_to_bank.contains_key(&c.doc_id) && seen_idx.insert(i) {
                chosen_idx.push(i);
            }
        }
        // Top-14 highest real MiniLM teacher-logit docs (strongest hard negatives & top positives)
        let mut by_teacher: Vec<usize> = (0..row.candidates.len())
            .filter(|&i| did_to_bank.contains_key(&row.candidates[i].doc_id))
            .collect();
        by_teacher.sort_by(|&a, &b| {
            row.candidates[b]
                .teacher_logit
                .total_cmp(&row.candidates[a].teacher_logit)
                .then_with(|| a.cmp(&b))
        });
        for &i in by_teacher.iter().take(14) {
            if seen_idx.insert(i) {
                chosen_idx.push(i);
            }
        }
        // Strided 10 deeper candidates across the remaining teacher logit range
        let rem: Vec<usize> = by_teacher
            .into_iter()
            .filter(|i| !seen_idx.contains(i))
            .collect();
        if !rem.is_empty() {
            let stride = (rem.len() / 10).max(1);
            for i in rem.into_iter().step_by(stride).take(10) {
                if seen_idx.insert(i) {
                    chosen_idx.push(i);
                }
            }
        }
        chosen_idx.sort_unstable();
        if chosen_idx.is_empty() {
            continue;
        }

        let mut cands = Vec::with_capacity(chosen_idx.len());
        let mut t_scores = Vec::with_capacity(chosen_idx.len());
        let mut labels = Vec::with_capacity(chosen_idx.len());
        for i in chosen_idx {
            let c = &row.candidates[i];
            let bidx = did_to_bank[&c.doc_id];
            let s0_hybrid = 2.5 * z_rrf[i] + 1.0 * z_bm25[i];
            cands.push(CandidateDoc {
                doc_id: c.doc_id.clone(),
                stage0_rank: i,
                stage0_score: s0_hybrid,
                stage0_dense_score: Some(z_bge[i]),
                tokens: Arc::clone(&bank_arcs[bidx]),
                bank_index: Some(bidx),
            });
            t_scores.push(c.teacher_logit);
            labels.push(c.rel);
        }
        train_pools.push(DistillPool {
            query: q_obj,
            candidates: cands,
            teacher_scores: t_scores,
            labels,
        });
    }

    // Build held-out validation pools (full 100 candidates per query so cascade timing & routing
    // match serving regime with zero blind-test peeking!)
    let mut val_queries = Vec::with_capacity(val_rows.len());
    let mut val_candidates = Vec::with_capacity(val_rows.len());
    let mut val_qrels = Vec::with_capacity(val_rows.len());
    for row in val_rows {
        let qtext = &queries[&row.query_id];
        let q_obj =
            encoder.encode_query(&row.query_id, qtext, model_cfg.max_query_tokens, Some(&idf));
        let qrel: HashMap<String, f32> = row
            .candidates
            .iter()
            .filter(|c| c.rel > 0.0)
            .map(|c| (c.doc_id.clone(), c.rel))
            .collect();

        let raw_rrf: Vec<f32> = row.candidates.iter().map(|c| c.rrf_score).collect();
        let raw_bm25: Vec<f32> = row.candidates.iter().map(|c| c.bm25_score).collect();
        let raw_bge: Vec<f32> = row.candidates.iter().map(|c| c.bge_score).collect();
        let z_rrf = z_normalize(&raw_rrf);
        let z_bm25 = z_normalize(&raw_bm25);
        let z_bge = z_normalize(&raw_bge);

        let mut cands = Vec::with_capacity(row.candidates.len());
        for (rank, c) in row.candidates.iter().enumerate() {
            let Some(&bidx) = did_to_bank.get(&c.doc_id) else {
                continue;
            };
            let s0_hybrid = 2.5 * z_rrf[rank] + 1.0 * z_bm25[rank];
            cands.push(CandidateDoc {
                doc_id: c.doc_id.clone(),
                stage0_rank: rank,
                stage0_score: s0_hybrid,
                stage0_dense_score: Some(z_bge[rank]),
                tokens: Arc::clone(&bank_arcs[bidx]),
                bank_index: Some(bidx),
            });
        }
        val_queries.push(q_obj);
        val_candidates.push(cands);
        val_qrels.push(qrel);
    }

    // Build strictly blind test pools & measure Stage 0 BM25, BGE-small, and RRF ceilings
    let mut eval_queries = Vec::with_capacity(test_rows.len());
    let mut eval_candidates = Vec::with_capacity(test_rows.len());
    let mut eval_qrels = Vec::with_capacity(test_rows.len());
    let mut eval_teacher_scores = Vec::with_capacity(test_rows.len());
    let mut bm25_ndcgs = Vec::with_capacity(test_rows.len());
    let mut bge_ndcgs = Vec::with_capacity(test_rows.len());
    let mut rrf_ndcgs = Vec::with_capacity(test_rows.len());

    for row in &test_rows {
        let qtext = &queries[&row.query_id];
        let q_obj =
            encoder.encode_query(&row.query_id, qtext, model_cfg.max_query_tokens, Some(&idf));
        let qrel = test_qrels_map
            .get(&row.query_id)
            .cloned()
            .unwrap_or_else(|| {
                row.candidates
                    .iter()
                    .filter(|c| c.rel > 0.0)
                    .map(|c| (c.doc_id.clone(), c.rel))
                    .collect()
            });

        let raw_rrf: Vec<f32> = row.candidates.iter().map(|c| c.rrf_score).collect();
        let raw_bm25: Vec<f32> = row.candidates.iter().map(|c| c.bm25_score).collect();
        let raw_bge: Vec<f32> = row.candidates.iter().map(|c| c.bge_score).collect();
        let z_rrf = z_normalize(&raw_rrf);
        let z_bm25 = z_normalize(&raw_bm25);
        let z_bge = z_normalize(&raw_bge);

        // Compute Stage 0 BM25, BGE-small, and RRF in-pool nDCG@10 cleanly
        let mut bm25_ord: Vec<usize> = (0..row.candidates.len()).collect();
        bm25_ord.sort_by(|&a, &b| {
            row.candidates[b]
                .bm25_score
                .total_cmp(&row.candidates[a].bm25_score)
                .then_with(|| row.candidates[a].doc_id.cmp(&row.candidates[b].doc_id))
        });
        let bm25_ids: Vec<String> = bm25_ord
            .iter()
            .map(|&i| row.candidates[i].doc_id.clone())
            .collect();
        bm25_ndcgs.push(crate::metrics::ndcg_at_k(&bm25_ids, &qrel, 10));

        let mut rrf_ord: Vec<usize> = (0..row.candidates.len()).collect();
        rrf_ord.sort_by(|&a, &b| {
            row.candidates[b]
                .rrf_score
                .total_cmp(&row.candidates[a].rrf_score)
                .then_with(|| row.candidates[a].doc_id.cmp(&row.candidates[b].doc_id))
        });
        let rrf_ids: Vec<String> = rrf_ord
            .iter()
            .map(|&i| row.candidates[i].doc_id.clone())
            .collect();
        rrf_ndcgs.push(crate::metrics::ndcg_at_k(&rrf_ids, &qrel, 10));

        let mut bge_ord: Vec<usize> = (0..row.candidates.len()).collect();
        bge_ord.sort_by(|&a, &b| {
            row.candidates[b]
                .bge_score
                .total_cmp(&row.candidates[a].bge_score)
                .then_with(|| row.candidates[a].doc_id.cmp(&row.candidates[b].doc_id))
        });
        let bge_ids: Vec<String> = bge_ord
            .iter()
            .map(|&i| row.candidates[i].doc_id.clone())
            .collect();
        bge_ndcgs.push(crate::metrics::ndcg_at_k(&bge_ids, &qrel, 10));

        let mut cands = Vec::with_capacity(row.candidates.len());
        let mut t_scores = Vec::with_capacity(row.candidates.len());
        for (rank, c) in row.candidates.iter().enumerate() {
            let Some(&bidx) = did_to_bank.get(&c.doc_id) else {
                continue;
            };
            let s0_hybrid = 2.5 * z_rrf[rank] + 1.0 * z_bm25[rank];
            cands.push(CandidateDoc {
                doc_id: c.doc_id.clone(),
                stage0_rank: rank,
                stage0_score: s0_hybrid,
                stage0_dense_score: Some(z_bge[rank]),
                tokens: Arc::clone(&bank_arcs[bidx]),
                bank_index: Some(bidx),
            });
            t_scores.push(c.teacher_logit);
        }
        eval_queries.push(q_obj);
        eval_candidates.push(cands);
        eval_qrels.push(qrel);
        eval_teacher_scores.push(t_scores);
    }

    // Optionally read measured real ONNX teacher per-query latency & model size from sibling summary
    let tele = probe_onnx_teacher_telemetry(teacher_jsonl_path, name);

    let mean_v = |xs: &[f64]| {
        if xs.is_empty() {
            0.0
        } else {
            xs.iter().sum::<f64>() / (xs.len() as f64)
        }
    };

    Ok(RerankDataset {
        name: name.to_string(),
        track: DatasetTrack::RealPublicBeirNeural,
        source_hashes,
        corpus_size,
        bank_tokens,
        train_pools,
        val_queries,
        val_candidates,
        val_qrels,
        eval_queries,
        eval_candidates,
        eval_qrels,
        eval_teacher_scores,
        stage0_bm25_override_ndcg10: Some(mean_v(&bm25_ndcgs)),
        stage0_dense_ndcg10: Some(mean_v(&bge_ndcgs)),
        stage0_rrf_ndcg10: Some(mean_v(&rrf_ndcgs)),
        teacher_model_name: Some(teacher_model_name.to_string()),
        teacher_latency_ms_per_query: tele.amortized_ms,
        teacher_p50_ms_1t: tele.p50_ms_1t,
        teacher_p95_ms_1t: tele.p95_ms_1t,
        teacher_p99_ms_1t: tele.p99_ms_1t,
        teacher_1t_num_queries: tele.num_queries_1t,
        teacher_model_size_mib: tele.model_mib,
        deduped_train_queries,
    })
}

fn normalize_query_text(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

#[derive(Default)]
struct OnnxTeacherTelemetry {
    amortized_ms: Option<f64>,
    p50_ms_1t: Option<f64>,
    p95_ms_1t: Option<f64>,
    p99_ms_1t: Option<f64>,
    num_queries_1t: Option<usize>,
    model_mib: Option<f64>,
}

fn probe_onnx_teacher_telemetry(
    teacher_jsonl_path: &Path,
    dataset_name: &str,
) -> OnnxTeacherTelemetry {
    let mut out = OnnxTeacherTelemetry::default();
    let Some(parent) = teacher_jsonl_path.parent() else {
        return out;
    };
    let key = if dataset_name.contains("scifact") {
        "scifact"
    } else if dataset_name.contains("nfcorpus") {
        "nfcorpus"
    } else {
        dataset_name
    };
    let summary_path = parent.join("minilm_ce_summary.json");
    if let Ok(raw) = fs::read_to_string(&summary_path) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(ds) = val.get("datasets").and_then(|d| d.get(key)) {
                let elapsed = ds.get("elapsed_sec").and_then(serde_json::Value::as_f64);
                let n_tr = ds.get("train_queries").and_then(serde_json::Value::as_f64);
                let n_te = ds.get("test_queries").and_then(serde_json::Value::as_f64);
                if let (Some(sec), Some(tr), Some(te)) = (elapsed, n_tr, n_te) {
                    let total_q = tr + te;
                    if total_q > 0.0 && sec > 0.0 {
                        out.amortized_ms = Some(1000.0 * sec / total_q);
                    }
                }
            }
        }
    }
    let bench_1t_path = parent.join("onnx_teacher_1t_latency.json");
    if let Ok(raw) = fs::read_to_string(&bench_1t_path) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(ds) = val.get("datasets").and_then(|d| d.get(key)) {
                out.p50_ms_1t = ds.get("p50_ms").and_then(serde_json::Value::as_f64);
                out.p95_ms_1t = ds.get("p95_ms").and_then(serde_json::Value::as_f64);
                out.p99_ms_1t = ds.get("p99_ms").and_then(serde_json::Value::as_f64);
                out.num_queries_1t = ds
                    .get("num_queries")
                    .and_then(serde_json::Value::as_u64)
                    .map(|n| n as usize);
            }
        }
    }
    let onnx_path = parent
        .join("models")
        .join("ms-marco-MiniLM-L-6-v2")
        .join("onnx")
        .join("model_quantized.onnx");
    out.model_mib = fs::metadata(&onnx_path)
        .ok()
        .map(|m| m.len() as f64 / (1024.0 * 1024.0));
    out
}

fn parse_qrels_tsv(content: &str) -> BTreeMap<String, HashMap<String, f32>> {
    let mut map: BTreeMap<String, HashMap<String, f32>> = BTreeMap::new();
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split('\t').collect();
        if parts.len() < 3 {
            continue;
        }
        if idx == 0 && parts[0].eq_ignore_ascii_case("query-id") {
            continue;
        }
        if let Ok(score) = parts[2].parse::<f32>() {
            if score > 0.0 {
                map.entry(parts[0].to_string())
                    .or_default()
                    .insert(parts[1].to_string(), score);
            }
        }
    }
    map
}

/// Generate Track S (`dataset_track: "synthetic_stress"`): `quantcascade-synth-hardneg`
/// with `num_train_queries` disjoint training queries and `num_eval_queries` (default `500`)
/// held-out evaluation queries x `100` candidates each (controlled lexical-overlap hard negatives
/// that fool Stage 0 BM25+ while requiring token-level interaction & phrase/modifier coherence).
pub fn generate_synth_hardneg_dataset(
    model_cfg: &ModelConfig,
    num_train_queries: usize,
    num_eval_queries: usize,
    pool_size: usize,
    seed: u64,
) -> RerankDataset {
    let topics: &[(&str, &[&str], &[&str])] = &[
        (
            "quantization",
            &[
                "smoothquant",
                "int4",
                "nibble",
                "calibration",
                "outlier",
                "activation",
            ],
            &["compression", "latency", "throughput", "memory", "scale"],
        ),
        (
            "retrieval",
            &["wand", "bm25", "posting", "hnsw", "recall", "shard"],
            &["pruning", "latency", "fusion", "index", "candidate"],
        ),
        (
            "distillation",
            &[
                "marginmse",
                "teacher",
                "student",
                "kl",
                "ranking",
                "reranker",
            ],
            &["loss", "gradient", "convergence", "logit", "pair"],
        ),
        (
            "oncology",
            &[
                "carcinoma",
                "biomarker",
                "apoptosis",
                "kinase",
                "receptor",
                "pathway",
            ],
            &["inhibitor", "mutation", "therapy", "survival", "clinical"],
        ),
        (
            "immunology",
            &[
                "cytokine",
                "interleukin",
                "macrophage",
                "antibody",
                "tcell",
                "antigen",
            ],
            &["response", "inflammation", "blocking", "signaling", "serum"],
        ),
        (
            "genomics",
            &[
                "crispr",
                "methylation",
                "promoter",
                "exon",
                "transcript",
                "chromatin",
            ],
            &["expression", "editing", "binding", "sequencing", "variant"],
        ),
        (
            "cardiology",
            &[
                "arrhythmia",
                "ventricle",
                "statin",
                "endothelium",
                "myocardium",
                "artery",
            ],
            &["pressure", "perfusion", "plaque", "mortality", "dosage"],
        ),
        (
            "neuroscience",
            &[
                "synapse",
                "dopamine",
                "hippocampus",
                "myelin",
                "cortex",
                "astrocyte",
            ],
            &["plasticity", "memory", "degeneration", "circuit", "signal"],
        ),
        (
            "compilers",
            &[
                "llvm",
                "vectorize",
                "register",
                "inlining",
                "ssa",
                "codegen",
            ],
            &["simd", "pipeline", "branch", "cache", "loop"],
        ),
        (
            "databases",
            &["lsm", "compaction", "btree", "wal", "snapshot", "isolation"],
            &["write", "scan", "lock", "durability", "page"],
        ),
        (
            "networking",
            &[
                "quic",
                "congestion",
                "tls",
                "packet",
                "multiplex",
                "handshake",
            ],
            &["jitter", "window", "bandwidth", "timeout", "stream"],
        ),
        (
            "cryptography",
            &[
                "lattice",
                "sha256",
                "merkle",
                "signature",
                "nonce",
                "cipher",
            ],
            &["proof", "digest", "collision", "verify", "entropy"],
        ),
        (
            "robotics",
            &[
                "kinematics",
                "trajectory",
                "actuator",
                "lidar",
                "torque",
                "slam",
            ],
            &["control", "planning", "sensor", "pose", "feedback"],
        ),
        (
            "climate",
            &[
                "aerosol",
                "albedo",
                "permafrost",
                "methane",
                "stratosphere",
                "glacier",
            ],
            &["forcing", "flux", "warming", "carbon", "anomaly"],
        ),
        (
            "materials",
            &[
                "perovskite",
                "graphene",
                "electrolyte",
                "cathode",
                "alloy",
                "phonon",
            ],
            &["conductivity", "bandgap", "crystal", "thermal", "fatigue"],
        ),
        (
            "finance",
            &[
                "volatility",
                "hedging",
                "liquidity",
                "yield",
                "collateral",
                "swap",
            ],
            &["spread", "default", "duration", "margin", "portfolio"],
        ),
    ];

    let modifiers: &[(&str, &str, &str)] = &[
        ("reduces", "increases", "lowers"),
        ("accelerates", "degrades", "speeds"),
        ("prevents", "triggers", "blocks"),
        ("stabilizes", "destabilizes", "preserves"),
    ];
    let contexts: &[&str] = &[
        "production_serving",
        "clinical_cohort",
        "low_bit_inference",
        "tail_latency_sla",
        "high_throughput_batch",
        "edge_deployment",
    ];

    let mut rng = splitmix64(seed ^ 0x5359_4E54_4832);
    let mut next_usize = |bound: usize| -> usize {
        rng = splitmix64(rng);
        (rng as usize) % bound.max(1)
    };

    // Build shared synthetic corpus of 3,200 documents (200 per topic) covering
    // coherent positives, modifier-inverted hard negatives, scattered keyword decoys, and background docs.
    let docs_per_topic = 200usize;
    let total_docs = topics.len() * docs_per_topic;
    let mut doc_texts: Vec<String> = Vec::with_capacity(total_docs);
    let mut doc_meta: Vec<(usize, usize, usize, usize, usize, bool)> =
        Vec::with_capacity(total_docs);
    // meta = (topic_id, ent_a, ent_b, mod_id, ctx_id, is_inverted_hardneg)

    for (t_idx, &(t_name, ents, attrs)) in topics.iter().enumerate() {
        for d_local in 0..docs_per_topic {
            let ent_a = d_local % ents.len();
            let ent_b = (d_local / ents.len()) % attrs.len();
            let mod_id = (d_local / 7) % modifiers.len();
            let ctx_id = (d_local / 11) % contexts.len();
            let is_inv = d_local % 3 == 1;
            let is_scattered = d_local % 5 == 4;
            let (m_pos, m_neg, m_syn) = modifiers[mod_id];
            let extra_ent = ents[next_usize(ents.len())];
            let extra_attr = attrs[next_usize(attrs.len())];
            let filler_topic = topics[(t_idx + 1 + next_usize(topics.len() - 1)) % topics.len()];
            let filler_word = filler_topic.1[next_usize(filler_topic.1.len())];

            let text = if is_inv {
                // Adversarial lexical-overlap hard negative: repeats the exact query keywords
                // for high BM25 TF, while inverting the causal modifier!
                format!(
                    "{t_name} {ea} {eb} study finds {ea} {m_neg} {eb} under {ctx}; repeated {ea} {eb} {m_neg} benchmark {extra_ent} {extra_attr} {filler_word}",
                    ea = ents[ent_a],
                    eb = attrs[ent_b],
                    ctx = contexts[ctx_id],
                )
            } else if is_scattered {
                // Scattered decoy: shares entity words separately without coherent phrase binding
                format!(
                    "{t_name} survey mentions {ea} alongside {filler_word} while separate section notes {extra_ent} {m_neg} {extra_attr} and {eb} unrelated to {ctx}",
                    ea = ents[ent_a],
                    eb = attrs[ent_b],
                    ctx = contexts[ctx_id],
                )
            } else {
                // Coherent positive pattern with exact phrase & modifier consistency
                format!(
                    "{t_name} report: {ea} {m_pos} {eb} during {ctx}; specifically {ea} {m_syn} {eb} with {extra_ent} {extra_attr} verified evidence",
                    ea = ents[ent_a],
                    eb = attrs[ent_b],
                    ctx = contexts[ctx_id],
                )
            };
            doc_texts.push(text);
            doc_meta.push((t_idx, ent_a, ent_b, mod_id, ctx_id, is_inv || is_scattered));
        }
    }

    let idf = CorpusIdf::build(doc_texts.iter().map(String::as_str));
    let encoder = LocalTokenEncoder::new(model_cfg.token_dim, seed ^ 0x5359_4E54_454E);
    let mut bank_tokens = Vec::with_capacity(total_docs);
    let mut bank_arcs = Vec::with_capacity(total_docs);
    let mut bank_tok_strs = Vec::with_capacity(total_docs);
    for text in &doc_texts {
        let mat = encoder.encode_text(text, model_cfg.max_doc_tokens, Some(&idf));
        bank_tok_strs.push(tokenize(text));
        bank_tokens.push(mat.clone());
        bank_arcs.push(Arc::new(mat));
    }

    struct SynthQueryBuild {
        query: QueryTokens,
        candidates: Vec<CandidateDoc>,
        qrels: HashMap<String, f32>,
        feats: Vec<[f32; ReferenceTeacher::NUM_FEATS]>,
        labels: Vec<f32>,
    }

    let build_query_pool = |q_idx: usize, is_train: bool, rng_seed: u64| -> SynthQueryBuild {
        let mut r = splitmix64(rng_seed);
        let mut pick = |m: usize| -> usize {
            r = splitmix64(r);
            (r as usize) % m.max(1)
        };
        let t_idx = (q_idx + if is_train { 0 } else { 3 }) % topics.len();
        let (t_name, ents, attrs) = topics[t_idx];
        let ent_a = pick(ents.len());
        let ent_b = pick(attrs.len());
        let mod_id = pick(modifiers.len());
        let ctx_id = pick(contexts.len());
        let (m_pos, _, _) = modifiers[mod_id];

        let qid = if is_train {
            format!("synth_tr_{q_idx:04}")
        } else {
            format!("synth_ev_{q_idx:04}")
        };
        let qtext = format!(
            "{t_name} how {ea} {m_pos} {eb} in {ctx}",
            ea = ents[ent_a],
            eb = attrs[ent_b],
            ctx = contexts[ctx_id]
        );
        let q_toks = tokenize(&qtext);
        let q_obj = encoder.encode_query(&qid, &qtext, model_cfg.max_query_tokens, Some(&idf));

        // Gather candidates from the topic + background with controlled hard negatives
        let base_doc = t_idx * docs_per_topic;
        let mut exact_pos = Vec::new();
        let mut partial_pos = Vec::new();
        let mut hard_negs = Vec::new();
        let mut topic_negs = Vec::new();

        for (d, &(_, dea, deb, dmod, dctx, is_bad)) in doc_meta
            .iter()
            .enumerate()
            .skip(base_doc)
            .take(docs_per_topic)
        {
            if !is_bad && dea == ent_a && deb == ent_b && dmod == mod_id {
                exact_pos.push((d, if dctx == ctx_id { 2.0f32 } else { 1.5f32 }));
            } else if !is_bad && dea == ent_a && deb == ent_b {
                partial_pos.push((d, 1.0f32));
            } else if is_bad && dea == ent_a && deb == ent_b {
                hard_negs.push(d);
            } else {
                topic_negs.push(d);
            }
        }

        let target_n = if is_train { 24 } else { pool_size };
        let mut selected: Vec<(usize, f32, f32)> = Vec::with_capacity(target_n);
        let mut seen: HashSet<usize> = HashSet::new();

        // Add 2-4 true positives
        for &(d, rel) in exact_pos.iter().take(2) {
            if seen.insert(d) {
                selected.push((d, rel, 10.0 + (pick(30) as f32) * 0.1));
            }
        }
        for &(d, rel) in partial_pos.iter().take(2) {
            if seen.insert(d) {
                selected.push((d, rel, 8.8 + (pick(25) as f32) * 0.1));
            }
        }
        // Add lexical-overlap hard negatives that intentionally get HIGH Stage 0 BM25 scores!
        let hn_cap = if is_train { 8 } else { 25 };
        for &d in hard_negs.iter().take(hn_cap) {
            if seen.insert(d) {
                selected.push((d, 0.0, 11.5 + (pick(35) as f32) * 0.1));
            }
        }
        // Add topic-neighbor medium negatives
        let tn_cap = if is_train { 8 } else { 32 };
        let tn_off = pick(topic_negs.len().max(1));
        for k in 0..topic_negs.len().min(tn_cap) {
            let d = topic_negs[(tn_off + k) % topic_negs.len()];
            if seen.insert(d) && selected.len() < target_n {
                selected.push((d, 0.0, 6.0 + (pick(30) as f32) * 0.1));
            }
        }
        // Fill remaining slots with background negatives from other topics
        while selected.len() < target_n {
            let d = pick(total_docs);
            if doc_meta[d].0 != t_idx && seen.insert(d) {
                selected.push((d, 0.0, 1.5 + (pick(30) as f32) * 0.1));
            }
        }

        // Order by Stage 0 BM25-like score descending (so hard negatives rank near the top at Stage 0!)
        selected.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

        let mut cands = Vec::with_capacity(selected.len());
        let mut qrels = HashMap::new();
        let mut feats = Vec::with_capacity(selected.len());
        let mut labels = Vec::with_capacity(selected.len());

        for (rank, (didx, rel, s0)) in selected.into_iter().enumerate() {
            let doc_id = format!("synth_d_{didx:05}");
            if rel > 0.0 {
                qrels.insert(doc_id.clone(), rel);
            }
            let feat = ReferenceTeacher::extract_features(
                &q_toks,
                &bank_tok_strs[didx],
                &q_obj,
                &bank_tokens[didx],
                &idf,
                s0,
                rank,
            );
            cands.push(CandidateDoc {
                doc_id,
                stage0_rank: rank,
                stage0_score: s0,
                stage0_dense_score: None,
                tokens: Arc::clone(&bank_arcs[didx]),
                bank_index: Some(didx),
            });
            feats.push(feat);
            labels.push(rel);
        }

        SynthQueryBuild {
            query: q_obj,
            candidates: cands,
            qrels,
            feats,
            labels,
        }
    };

    // Build disjoint train (80%) & held-out full-`pool_size` validation (20%) splits
    let use_val_split = num_train_queries >= 25;
    let mut tr_q = Vec::with_capacity(num_train_queries);
    let mut tr_c = Vec::with_capacity(num_train_queries);
    let mut tr_f = Vec::with_capacity(num_train_queries);
    let mut tr_l = Vec::with_capacity(num_train_queries);
    let mut val_queries = Vec::new();
    let mut val_candidates = Vec::new();
    let mut val_qrels = Vec::new();
    for qi in 0..num_train_queries {
        if use_val_split && qi % 5 == 4 {
            let mut built = build_query_pool(qi, false, seed ^ ((qi as u64 + 1) * 0x3C3C_7777));
            built.query.query_id = format!("synth_val_{qi:04}");
            val_queries.push(built.query);
            val_candidates.push(built.candidates);
            val_qrels.push(built.qrels);
        } else {
            let built = build_query_pool(qi, true, seed ^ ((qi as u64 + 1) * 0xA5A5_1111));
            tr_q.push(built.query);
            tr_c.push(built.candidates);
            tr_f.push(built.feats);
            tr_l.push(built.labels);
        }
    }

    // Fit high-capacity FP32 Reference Teacher strictly on train split (zero val/eval access!)
    let teacher = ReferenceTeacher::fit(&tr_f, &tr_l);

    let mut train_pools = Vec::with_capacity(tr_q.len());
    for i in 0..tr_q.len() {
        let t_scores: Vec<f32> = tr_f[i].iter().map(|f| teacher.score(f)).collect();
        train_pools.push(DistillPool {
            query: tr_q[i].clone(),
            candidates: tr_c[i].clone(),
            teacher_scores: t_scores,
            labels: tr_l[i].clone(),
        });
    }

    // Build held-out eval split (`num_eval_queries` x `pool_size`)
    let mut eval_queries = Vec::with_capacity(num_eval_queries);
    let mut eval_candidates = Vec::with_capacity(num_eval_queries);
    let mut eval_qrels = Vec::with_capacity(num_eval_queries);
    let mut eval_teacher_scores = Vec::with_capacity(num_eval_queries);
    for qi in 0..num_eval_queries {
        let built = build_query_pool(qi, false, seed ^ ((qi as u64 + 1) * 0x5A5A_9999));
        let t_scores: Vec<f32> = built.feats.iter().map(|feat| teacher.score(feat)).collect();
        eval_queries.push(built.query);
        eval_candidates.push(built.candidates);
        eval_qrels.push(built.qrels);
        eval_teacher_scores.push(t_scores);
    }

    let mut source_hashes = BTreeMap::new();
    let gen_spec = format!(
        "quantcascade-synth-hardneg:v2:docs={total_docs}:train={}:val={}:eval={num_eval_queries}:pool={pool_size}:seed={seed}",
        train_pools.len(),
        val_queries.len()
    );
    source_hashes.insert(
        "generator_spec".to_string(),
        sha256_hex(gen_spec.as_bytes()),
    );

    RerankDataset {
        name: "quantcascade-synth-hardneg".to_string(),
        track: DatasetTrack::SyntheticStress,
        source_hashes,
        corpus_size: total_docs,
        bank_tokens,
        train_pools,
        val_queries,
        val_candidates,
        val_qrels,
        eval_queries,
        eval_candidates,
        eval_qrels,
        eval_teacher_scores,
        stage0_bm25_override_ndcg10: None,
        stage0_dense_ndcg10: None,
        stage0_rrf_ndcg10: None,
        teacher_model_name: None,
        teacher_latency_ms_per_query: None,
        teacher_p50_ms_1t: None,
        teacher_p95_ms_1t: None,
        teacher_p99_ms_1t: None,
        teacher_1t_num_queries: None,
        teacher_model_size_mib: None,
        deduped_train_queries: 0,
    }
}
