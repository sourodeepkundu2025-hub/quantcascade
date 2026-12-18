//! Stage 1: ColBERT-style Late-Interaction MaxSim with PLAID-inspired centroid
//! pruning and multi-precision quantized document token matrices (`FP32`, `FP16-sim`,
//! `INT8`, `INT4-g32/64/128`).

use serde::{Deserialize, Serialize};

use crate::quant::fp16_sim::round_trip_fp16;
use crate::quant::int8::quantize_vector_i8;
use crate::quant::{dot_f32, Precision, QuantConfig, QuantizedMatrix};
use crate::tokenizer::{l2_normalize, splitmix64};
use crate::types::{QueryTokens, TokenMatrix};
use crate::{QuantCascadeError, Result};

/// Multi-precision quantized document token store for fast Stage 1 MaxSim.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizedTokenBank {
    pub precision: Precision,
    pub dim: usize,
    pub docs: Vec<QuantizedMatrix>,
}

impl QuantizedTokenBank {
    /// Quantize a collection of FP32 document token matrices into `cfg` precision.
    pub fn build(docs: &[TokenMatrix], cfg: QuantConfig) -> Result<Self> {
        let dim = docs.first().map_or(0, |m| m.dim);
        let mut quantized = Vec::with_capacity(docs.len());
        for doc in docs {
            if doc.dim != dim {
                return Err(QuantCascadeError::ShapeMismatch(format!(
                    "token bank dim mismatch: expected {dim}, got {}",
                    doc.dim
                )));
            }
            let qm = QuantizedMatrix::quantize(doc.num_tokens, doc.dim, &doc.data, cfg, None)?;
            quantized.push(qm);
        }
        Ok(Self {
            precision: cfg.precision,
            dim,
            docs: quantized,
        })
    }

    /// Total resident byte footprint across all stored document token matrices.
    pub fn memory_bytes(&self) -> usize {
        self.docs.iter().map(QuantizedMatrix::memory_bytes).sum()
    }

    pub fn len(&self) -> usize {
        self.docs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }
}

/// PLAID-inspired coarse centroid index for Stage 1 pre-filtering.
///
/// Maps each document token to its nearest k-means centroid and records the
/// per-centroid maximum L2 residual norm so query-time coarse scores act as
/// fast table-lookup approximations/upper bounds over the candidate pool.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaidCentroidIndex {
    pub num_centroids: usize,
    pub dim: usize,
    /// Row-major L2-normalized centroids (`num_centroids x dim`).
    pub centroids: Vec<f32>,
    /// Maximum token-to-centroid residual L2 norm per centroid (for bound tightness).
    pub max_residuals: Vec<f32>,
    /// Deduplicated sorted centroid IDs present in each document.
    pub doc_centroids: Vec<Vec<u16>>,
}

impl PlaidCentroidIndex {
    /// Train deterministic k-means++ centroids over document tokens and assign every document.
    pub fn build(docs: &[TokenMatrix], requested_centroids: usize, seed: u64) -> Self {
        let dim = docs.first().map_or(0, |d| d.dim);
        let mut all_tokens: Vec<&[f32]> = Vec::new();
        for d in docs {
            for r in 0..d.num_tokens {
                all_tokens.push(d.row(r));
            }
        }
        let k = requested_centroids.min(all_tokens.len()).max(1);
        if all_tokens.is_empty() || dim == 0 {
            return Self {
                num_centroids: 0,
                dim,
                centroids: Vec::new(),
                max_residuals: Vec::new(),
                doc_centroids: vec![Vec::new(); docs.len()],
            };
        }

        // Subsample up to 4096 tokens deterministically for fast, repeatable k-means training
        let sample_cap = 4096usize;
        let step = (all_tokens.len() / sample_cap).max(1);
        let sample: Vec<&[f32]> = all_tokens.iter().step_by(step).copied().collect();

        // Deterministic k-means++ seeding
        let mut centroids = vec![0.0f32; k * dim];
        let mut rng = splitmix64(seed ^ 0x504C_4149_4431);
        let first_idx = (rng as usize) % sample.len();
        centroids[..dim].copy_from_slice(sample[first_idx]);

        let mut min_dist_sq = vec![f32::MAX; sample.len()];
        for c in 1..k {
            let prev = &centroids[(c - 1) * dim..c * dim];
            let mut sum_d = 0.0f64;
            for (i, tok) in sample.iter().enumerate() {
                let d = (1.0 - dot_f32(tok, prev)).max(0.0);
                if d < min_dist_sq[i] {
                    min_dist_sq[i] = d;
                }
                sum_d += f64::from(min_dist_sq[i]);
            }
            let chosen = if sum_d <= 1e-12 {
                c % sample.len()
            } else {
                rng = splitmix64(rng);
                let target = ((rng >> 11) as f64 / ((1u64 << 53) as f64)) * sum_d;
                let mut acc = 0.0f64;
                let mut idx = sample.len() - 1;
                for (i, &d) in min_dist_sq.iter().enumerate() {
                    acc += f64::from(d);
                    if acc >= target {
                        idx = i;
                        break;
                    }
                }
                idx
            };
            centroids[c * dim..(c + 1) * dim].copy_from_slice(sample[chosen]);
        }

        // 6 deterministic Lloyd iterations on sampled tokens
        let mut sums = vec![0.0f32; k * dim];
        let mut counts = vec![0usize; k];
        for _iter in 0..6 {
            sums.fill(0.0);
            counts.fill(0);
            for tok in &sample {
                let cid = nearest_centroid(tok, &centroids, k, dim).0;
                counts[cid] += 1;
                let dst = &mut sums[cid * dim..(cid + 1) * dim];
                for d in 0..dim {
                    dst[d] += tok[d];
                }
            }
            for c in 0..k {
                if counts[c] > 0 {
                    let dst = &mut centroids[c * dim..(c + 1) * dim];
                    dst.copy_from_slice(&sums[c * dim..(c + 1) * dim]);
                    l2_normalize(dst);
                }
            }
        }

        // Assign all documents' tokens to nearest centroids and compute max residual bounds
        let mut max_residuals = vec![0.0f32; k];
        let mut doc_centroids = Vec::with_capacity(docs.len());
        for doc in docs {
            let mut cids: Vec<u16> = Vec::with_capacity(doc.num_tokens);
            for r in 0..doc.num_tokens {
                let tok = doc.row(r);
                let (cid, sim) = nearest_centroid(tok, &centroids, k, dim);
                // Residual L2 norm for unit vectors: sqrt(max(0, 2 - 2*cos))
                let res_norm = (2.0 - 2.0 * sim).max(0.0).sqrt();
                if res_norm > max_residuals[cid] {
                    max_residuals[cid] = res_norm;
                }
                cids.push(cid as u16);
            }
            cids.sort_unstable();
            cids.dedup();
            doc_centroids.push(cids);
        }

        Self {
            num_centroids: k,
            dim,
            centroids,
            max_residuals,
            doc_centroids,
        }
    }

    /// Precompute query-to-centroid similarity table (`L_q x num_centroids`).
    pub fn query_centroid_table(&self, query: &TokenMatrix) -> Vec<f32> {
        let mut table = vec![0.0f32; query.num_tokens * self.num_centroids];
        for i in 0..query.num_tokens {
            let q = query.row(i);
            let row = &mut table[i * self.num_centroids..(i + 1) * self.num_centroids];
            for c in 0..self.num_centroids {
                let cent = &self.centroids[c * self.dim..(c + 1) * self.dim];
                row[c] = dot_f32(q, cent);
            }
        }
        table
    }

    /// Coarse PLAID centroid-bag MaxSim approximation (with optional residual upper-bound boost).
    #[inline]
    pub fn coarse_score(
        &self,
        q_table: &[f32],
        idf_weights: &[f32],
        doc_bank_idx: usize,
        residual_alpha: f32,
    ) -> f32 {
        let cids = &self.doc_centroids[doc_bank_idx];
        if cids.is_empty() || self.num_centroids == 0 {
            return 0.0;
        }
        let mut total = 0.0f32;
        for (i, &w) in idf_weights.iter().enumerate() {
            let q_row = &q_table[i * self.num_centroids..(i + 1) * self.num_centroids];
            let mut best = f32::NEG_INFINITY;
            for &cid in cids {
                let idx = usize::from(cid);
                let s = q_row[idx] + residual_alpha * self.max_residuals[idx];
                if s > best {
                    best = s;
                }
            }
            total += w * best;
        }
        total
    }

    pub fn memory_bytes(&self) -> usize {
        self.centroids.len() * std::mem::size_of::<f32>()
            + self.max_residuals.len() * std::mem::size_of::<f32>()
            + self
                .doc_centroids
                .iter()
                .map(|v| v.len() * std::mem::size_of::<u16>())
                .sum::<usize>()
    }
}

#[inline]
fn nearest_centroid(tok: &[f32], centroids: &[f32], k: usize, dim: usize) -> (usize, f32) {
    let mut best_id = 0usize;
    let mut best_sim = f32::NEG_INFINITY;
    for c in 0..k {
        let sim = dot_f32(tok, &centroids[c * dim..(c + 1) * dim]);
        if sim > best_sim {
            best_sim = sim;
            best_id = c;
        }
    }
    (best_id, best_sim)
}

/// Pre-prepared query representation for fast quantized Stage 1 MaxSim evaluation.
#[derive(Debug, Clone)]
pub struct PreparedMaxSimQuery {
    pub num_tokens: usize,
    pub dim: usize,
    pub idf_weights: Vec<f32>,
    /// FP32 query tokens (after optional learned projection).
    pub f32_tokens: Vec<f32>,
    /// Binary16-rounded query tokens for symmetric FP16-sim MaxSim evaluation.
    pub fp16_tokens: Vec<f32>,
    /// Pre-quantized symmetric INT8 query tokens (used directly by INT8 & INT4 doc banks).
    pub i8_tokens: Vec<i8>,
    pub i8_scales: Vec<f32>,
}

/// Stage 1 ColBERT-style Late-Interaction MaxSim scorer with optional learned projection
/// and PLAID centroid pre-filtering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaxSimScorer {
    /// Optional quantized linear projection applied to query tokens (`dim x dim`).
    pub projection: Option<QuantizedMatrix>,
    /// Blend weight on Stage 0 lexical score (normalized via `tanh(s0 / 10.0)`).
    pub stage0_prior_weight: f32,
    /// When `Some(k)`, PLAID centroid pruning keeps only the top `k` candidates for full MaxSim.
    pub plaid_prune_top_m: Option<usize>,
}

impl Default for MaxSimScorer {
    fn default() -> Self {
        Self {
            projection: None,
            stage0_prior_weight: 0.30,
            plaid_prune_top_m: None,
        }
    }
}

impl MaxSimScorer {
    /// Prepare a query ONCE before scoring a pool of candidate documents.
    pub fn prepare_query(&self, query: &QueryTokens) -> PreparedMaxSimQuery {
        let n = query.tokens.num_tokens;
        let dim = query.tokens.dim;
        let mut f32_tokens = vec![0.0f32; n * dim];

        if let Some(ref proj) = self.projection {
            for i in 0..n {
                let dst = &mut f32_tokens[i * dim..(i + 1) * dim];
                proj.matvec(query.tokens.row(i), dst);
                l2_normalize(dst);
            }
        } else {
            f32_tokens.copy_from_slice(&query.tokens.data);
        }

        let fp16_tokens: Vec<f32> = f32_tokens.iter().map(|&v| round_trip_fp16(v)).collect();

        let mut i8_tokens = vec![0i8; n * dim];
        let mut i8_scales = vec![0.0f32; n];
        for i in 0..n {
            let src = &f32_tokens[i * dim..(i + 1) * dim];
            let dst = &mut i8_tokens[i * dim..(i + 1) * dim];
            i8_scales[i] = quantize_vector_i8(src, dst);
        }

        PreparedMaxSimQuery {
            num_tokens: n,
            dim,
            idf_weights: query.idf_weights.clone(),
            f32_tokens,
            fp16_tokens,
            i8_tokens,
            i8_scales,
        }
    }

    /// Compute exact quantized ColBERT MaxSim: `sum_i w_i * max_j <q_i, d_j>`.
    #[inline]
    pub fn score_quantized_doc(
        &self,
        prepared: &PreparedMaxSimQuery,
        doc_matrix: &QuantizedMatrix,
        stage0_score: f32,
    ) -> f32 {
        let n_doc = doc_matrix.rows();
        if n_doc == 0 || prepared.num_tokens == 0 {
            return self.stage0_prior_weight * (stage0_score * 0.1).tanh();
        }
        let dim = prepared.dim;
        let mut total = 0.0f32;

        match doc_matrix {
            QuantizedMatrix::Fp32(m) => {
                for i in 0..prepared.num_tokens {
                    let q = &prepared.f32_tokens[i * dim..(i + 1) * dim];
                    let mut best = f32::NEG_INFINITY;
                    for j in 0..n_doc {
                        let s = m.dot_row(j, q);
                        if s > best {
                            best = s;
                        }
                    }
                    total += prepared.idf_weights[i] * best;
                }
            }
            QuantizedMatrix::Fp16Sim(m) => {
                for i in 0..prepared.num_tokens {
                    let q = &prepared.fp16_tokens[i * dim..(i + 1) * dim];
                    let mut best = f32::NEG_INFINITY;
                    for j in 0..n_doc {
                        let s = m.dot_row_f32(j, q);
                        if s > best {
                            best = s;
                        }
                    }
                    total += prepared.idf_weights[i] * best;
                }
            }
            QuantizedMatrix::Int8(m) => {
                for i in 0..prepared.num_tokens {
                    let q_i8 = &prepared.i8_tokens[i * dim..(i + 1) * dim];
                    let q_scale = prepared.i8_scales[i];
                    let mut best = f32::NEG_INFINITY;
                    for j in 0..n_doc {
                        let s = m.dot_row_prequantized(j, q_i8, q_scale);
                        if s > best {
                            best = s;
                        }
                    }
                    total += prepared.idf_weights[i] * best;
                }
            }
            QuantizedMatrix::Int4(m) => {
                for i in 0..prepared.num_tokens {
                    let q_i8 = &prepared.i8_tokens[i * dim..(i + 1) * dim];
                    let q_scale = prepared.i8_scales[i];
                    let mut best = f32::NEG_INFINITY;
                    for j in 0..n_doc {
                        let s = m.fused_dot_row_prequantized(j, q_i8, q_scale);
                        if s > best {
                            best = s;
                        }
                    }
                    total += prepared.idf_weights[i] * best;
                }
            }
        }

        total + self.stage0_prior_weight * (stage0_score * 0.1).tanh()
    }

    /// Compute FP32 MaxSim directly on an unquantized `TokenMatrix`.
    #[inline]
    pub fn score_fp32_doc(
        &self,
        prepared: &PreparedMaxSimQuery,
        doc: &TokenMatrix,
        stage0_score: f32,
    ) -> f32 {
        if doc.num_tokens == 0 || prepared.num_tokens == 0 {
            return self.stage0_prior_weight * (stage0_score * 0.1).tanh();
        }
        let dim = prepared.dim;
        let mut total = 0.0f32;
        for i in 0..prepared.num_tokens {
            let q = &prepared.f32_tokens[i * dim..(i + 1) * dim];
            let mut best = f32::NEG_INFINITY;
            for j in 0..doc.num_tokens {
                let s = dot_f32(q, doc.row(j));
                if s > best {
                    best = s;
                }
            }
            total += prepared.idf_weights[i] * best;
        }
        total + self.stage0_prior_weight * (stage0_score * 0.1).tanh()
    }

    /// Score a candidate pool using optional quantized token bank + optional PLAID pruning.
    /// Returns `(scores, evaluated_full_count)` aligned with `candidates`.
    pub fn score_candidates(
        &self,
        query: &QueryTokens,
        candidates: &[crate::types::CandidateDoc],
        bank: Option<&QuantizedTokenBank>,
        plaid: Option<&PlaidCentroidIndex>,
    ) -> (Vec<f32>, usize) {
        let prepared = self.prepare_query(query);
        let n = candidates.len();
        if n == 0 {
            return (Vec::new(), 0);
        }

        // Optional PLAID coarse pre-filtering
        if let (Some(prune_m), Some(plaid_idx)) = (self.plaid_prune_top_m, plaid) {
            if prune_m < n && candidates.iter().all(|c| c.bank_index.is_some()) {
                let q_table = plaid_idx.query_centroid_table(&query.tokens);
                let mut coarse: Vec<(usize, f32)> = candidates
                    .iter()
                    .enumerate()
                    .map(|(idx, c)| {
                        let bidx = c.bank_index.unwrap_or(0);
                        let dense_bonus = c
                            .stage0_dense_score
                            .map_or(0.0, |z| 0.25 * (z * 0.4).tanh());
                        let cs = plaid_idx.coarse_score(&q_table, &query.idf_weights, bidx, 0.15)
                            + self.stage0_prior_weight * (c.stage0_score * 0.1).tanh()
                            + dense_bonus;
                        (idx, cs)
                    })
                    .collect();
                coarse.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

                let mut scores = vec![0.0f32; n];
                let mut min_full = f32::INFINITY;
                for &(idx, _) in coarse.iter().take(prune_m) {
                    let c = &candidates[idx];
                    let dense_bonus = c
                        .stage0_dense_score
                        .map_or(0.0, |z| 0.25 * (z * 0.4).tanh());
                    let s = match (bank, c.bank_index) {
                        (Some(b), Some(bi)) => {
                            self.score_quantized_doc(&prepared, &b.docs[bi], c.stage0_score)
                        }
                        _ => self.score_fp32_doc(&prepared, &c.tokens, c.stage0_score),
                    } + dense_bonus;
                    scores[idx] = s;
                    if s < min_full {
                        min_full = s;
                    }
                }
                // Pruned tail candidates retain relative coarse ordering strictly below surviving pool
                let base_offset = min_full - 1.0;
                for &(idx, cs) in coarse.iter().skip(prune_m) {
                    scores[idx] = base_offset + 0.01 * cs;
                }
                return (scores, prune_m);
            }
        }

        let mut scores = Vec::with_capacity(n);
        for c in candidates {
            let dense_bonus = c
                .stage0_dense_score
                .map_or(0.0, |z| 0.25 * (z * 0.4).tanh());
            let s = match (bank, c.bank_index) {
                (Some(b), Some(bi)) => {
                    self.score_quantized_doc(&prepared, &b.docs[bi], c.stage0_score)
                }
                _ => self.score_fp32_doc(&prepared, &c.tokens, c.stage0_score),
            } + dense_bonus;
            scores.push(s);
        }
        (scores, n)
    }

    pub fn memory_bytes(&self) -> usize {
        self.projection
            .as_ref()
            .map_or(0, QuantizedMatrix::memory_bytes)
    }
}
