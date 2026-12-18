//! Stage 2: Distilled Cross-Interaction Reranker.
//!
//! Computes the multi-head query-document token affinity matrix:
//! `A^(h)_{i,j} = (q_i^T W_Q^T W_K d_j) / sqrt(d_h)`,
//! applies multi-head cross-attention pooling + top-2 match kernel features
//! (exact match, soft-max match, term-coverage gating, phrase diagonal coherence)
//! through a 2-layer GELU MLP scoring head.
//!
//! Provides BOTH:
//! - [`CrossRerankerFp32`]: exact analytical forward + backward pass for pure-Rust distillation.
//! - [`CrossReranker`]: multi-precision quantized inference (`FP32`, `FP16-sim`, `INT8`+SmoothQuant,
//!   `INT4-g32/64/128`).

use serde::{Deserialize, Serialize};

use crate::quant::fp16_sim::round_trip_fp16;
use crate::quant::int8::quantize_vector_i8;
use crate::quant::{dot_f32, Precision, QuantConfig, QuantizedMatrix};
use crate::tokenizer::splitmix64;
use crate::types::{CandidateDoc, ModelConfig, QueryTokens};
use crate::{QuantCascadeError, Result};

const SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_COEFF: f32 = 0.044_715;

#[inline]
pub fn gelu(x: f32) -> f32 {
    let x3 = x * x * x;
    let inner = SQRT_2_OVER_PI * (x + GELU_COEFF * x3);
    0.5 * x * (1.0 + inner.tanh())
}

#[inline]
pub fn gelu_grad(x: f32) -> f32 {
    let x2 = x * x;
    let inner = SQRT_2_OVER_PI * (x + GELU_COEFF * x2 * x);
    let t = inner.tanh();
    let dt = (1.0 - t * t) * SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_COEFF * x2);
    0.5 * (1.0 + t) + 0.5 * x * dt
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Fast safe range-reduced `exp(x)` for `x <= 0.0` (max relative error `< 1.5e-5` on `[-20, 0]`).
/// Auto-vectorizes cleanly in 100% safe Rust and avoids `libm::expf` bottleneck in softmax/RBF.
#[inline]
pub fn fast_exp_neg(x: f32) -> f32 {
    if x <= -20.0 {
        return 0.0;
    }
    if x >= 0.0 {
        return 1.0;
    }
    const INV_LN2: f32 = std::f32::consts::LOG2_E;
    const LN2: f32 = std::f32::consts::LN_2;
    let k_f = (x * INV_LN2).round();
    let k = k_f as i32; // in [-29, 0]
    let r = x - k_f * LN2; // |r| <= 0.3466
    let poly =
        1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * 0.008_333_334))));
    let pow2 = f32::from_bits(((127 + k) as u32) << 23);
    poly * pow2
}

/// Channel-wise maximum activation statistics collected for SmoothQuant calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SmoothQuantStats {
    pub w_q_act_max: Vec<f32>,
    pub w_k_act_max: Vec<f32>,
    pub w1_act_max: Vec<f32>,
    pub w2_act_max: Vec<f32>,
}

impl SmoothQuantStats {
    pub fn zeros(cfg: &ModelConfig) -> Self {
        Self {
            w_q_act_max: vec![1e-4; cfg.token_dim],
            w_k_act_max: vec![1e-4; cfg.token_dim],
            w1_act_max: vec![1e-4; cfg.mlp_input_dim()],
            w2_act_max: vec![1e-4; cfg.mlp_hidden1],
        }
    }

    #[inline]
    fn observe(dst: &mut [f32], x: &[f32]) {
        for (m, &v) in dst.iter_mut().zip(x.iter()) {
            let a = v.abs();
            if a > *m {
                *m = a;
            }
        }
    }
}

/// Trainable FP32 parameters for the Stage 2 Cross-Interaction Reranker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossRerankerFp32 {
    pub config: ModelConfig,
    /// Query projection `W_Q`: `[proj_dim x token_dim]`.
    pub w_q: Vec<f32>,
    /// Document key projection `W_K`: `[proj_dim x token_dim]`.
    pub w_k: Vec<f32>,
    /// MLP layer 1 weights `W1`: `[mlp_hidden1 x mlp_input_dim]`.
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    /// MLP layer 2 weights `W2`: `[mlp_hidden2 x mlp_hidden1]`.
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    /// Final scoring head `w_out`: `[mlp_hidden2]`.
    pub w_out: Vec<f32>,
    pub b_out: f32,
}

/// Exact parameter gradients matching [`CrossRerankerFp32`].
#[derive(Debug, Clone)]
pub struct CrossRerankerGrads {
    pub w_q: Vec<f32>,
    pub w_k: Vec<f32>,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub w_out: Vec<f32>,
    pub b_out: f32,
}

impl CrossRerankerGrads {
    pub fn zeros(cfg: &ModelConfig) -> Self {
        Self {
            w_q: vec![0.0; cfg.proj_dim * cfg.token_dim],
            w_k: vec![0.0; cfg.proj_dim * cfg.token_dim],
            w1: vec![0.0; cfg.mlp_hidden1 * cfg.mlp_input_dim()],
            b1: vec![0.0; cfg.mlp_hidden1],
            w2: vec![0.0; cfg.mlp_hidden2 * cfg.mlp_hidden1],
            b2: vec![0.0; cfg.mlp_hidden2],
            w_out: vec![0.0; cfg.mlp_hidden2],
            b_out: 0.0,
        }
    }

    pub fn add_assign(&mut self, other: &Self) {
        add_slice(&mut self.w_q, &other.w_q);
        add_slice(&mut self.w_k, &other.w_k);
        add_slice(&mut self.w1, &other.w1);
        add_slice(&mut self.b1, &other.b1);
        add_slice(&mut self.w2, &other.w2);
        add_slice(&mut self.b2, &other.b2);
        add_slice(&mut self.w_out, &other.w_out);
        self.b_out += other.b_out;
    }

    pub fn scale(&mut self, factor: f32) {
        scale_slice(&mut self.w_q, factor);
        scale_slice(&mut self.w_k, factor);
        scale_slice(&mut self.w1, factor);
        scale_slice(&mut self.b1, factor);
        scale_slice(&mut self.w2, factor);
        scale_slice(&mut self.b2, factor);
        scale_slice(&mut self.w_out, factor);
        self.b_out *= factor;
    }

    pub fn l2_norm(&self) -> f32 {
        let mut sq = 0.0f64;
        for s in [
            &self.w_q,
            &self.w_k,
            &self.w1,
            &self.b1,
            &self.w2,
            &self.b2,
            &self.w_out,
        ] {
            for &v in s {
                sq += f64::from(v) * f64::from(v);
            }
        }
        sq += f64::from(self.b_out) * f64::from(self.b_out);
        sq.sqrt() as f32
    }
}

#[inline]
fn add_slice(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

#[inline]
fn scale_slice(dst: &mut [f32], factor: f32) {
    for d in dst.iter_mut() {
        *d *= factor;
    }
}

/// Saved intermediate activations required for exact analytical backpropagation.
#[derive(Debug, Clone)]
pub struct ForwardCache {
    pub l_q: usize,
    pub l_d: usize,
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    /// Flattened `[H * l_q * l_d]`.
    pub affinity: Vec<f32>,
    /// Flattened `[H * l_q * l_d]`.
    pub alpha: Vec<f32>,
    /// Flattened `[H * l_q * l_d]`: `A - lse` for exact entropy gradient.
    pub log_alpha: Vec<f32>,
    /// Per-(head, q) cross-attention expected affinity `c_i`.
    pub attn_c: Vec<f32>,
    /// Per-(head, q) attention entropy `E_i`.
    pub attn_ent: Vec<f32>,
    /// Per-(head, q) argmax1 doc index.
    pub argmax1: Vec<usize>,
    /// Per-(head, q) argmax2 doc index.
    pub argmax2: Vec<usize>,
    /// Per-head index of query token achieving minimum top-1 match.
    pub min_q_idx: Vec<usize>,
    /// Per-(head, q_pair) best diagonal doc index `j*` for bigram coherence.
    pub bigram_j: Vec<usize>,
    pub q_bar: Vec<f32>,
    pub v_att: Vec<f32>,
    pub attn_doc_w: Vec<f32>,
    pub diff_feat: Vec<f32>,
    pub features: Vec<f32>,
    pub z1: Vec<f32>,
    pub h1: Vec<f32>,
    pub z2: Vec<f32>,
    pub h2: Vec<f32>,
    pub logit: f32,
}

impl CrossRerankerFp32 {
    /// Deterministically initialize weights using Xavier/Kaiming scaling from `seed`.
    pub fn init_deterministic(config: ModelConfig, seed: u64) -> Result<Self> {
        if config.proj_dim == 0 || config.num_heads == 0 || config.proj_dim % config.num_heads != 0
        {
            return Err(QuantCascadeError::InvalidQuantConfig(format!(
                "proj_dim ({}) must be a positive multiple of num_heads ({})",
                config.proj_dim, config.num_heads
            )));
        }

        let mut rng = splitmix64(seed ^ 0x4352_4F53_5332);
        let mut next_uniform = || -> f32 {
            rng = splitmix64(rng);
            // Map to [-1, 1]
            let u = ((rng >> 11) as f64 / ((1u64 << 53) as f64)) as f32;
            2.0 * u - 1.0
        };

        // Initialize W_Q and W_K with mild shared orthogonal-like structure + noise so
        // initial token affinity preserves cosine geometry cleanly before distillation.
        let mut w_q = vec![0.0f32; config.proj_dim * config.token_dim];
        let mut w_k = vec![0.0f32; config.proj_dim * config.token_dim];
        let proj_scale = (2.0 / (config.token_dim + config.proj_dim) as f32).sqrt();
        for r in 0..config.proj_dim {
            for c in 0..config.token_dim {
                let shared = next_uniform() * proj_scale * 0.85;
                let dq = next_uniform() * proj_scale * 0.25;
                let dk = next_uniform() * proj_scale * 0.25;
                let idx = r * config.token_dim + c;
                w_q[idx] = shared + dq;
                w_k[idx] = shared + dk;
            }
        }

        let f_in = config.mlp_input_dim();
        let s1 = (6.0 / (f_in + config.mlp_hidden1) as f32).sqrt() * 0.7;
        let w1: Vec<f32> = (0..config.mlp_hidden1 * f_in)
            .map(|_| next_uniform() * s1)
            .collect();
        let b1 = vec![0.0f32; config.mlp_hidden1];

        let s2 = (6.0 / (config.mlp_hidden1 + config.mlp_hidden2) as f32).sqrt() * 0.7;
        let w2: Vec<f32> = (0..config.mlp_hidden2 * config.mlp_hidden1)
            .map(|_| next_uniform() * s2)
            .collect();
        let b2 = vec![0.0f32; config.mlp_hidden2];

        let s3 = (3.0 / config.mlp_hidden2 as f32).sqrt() * 0.6;
        let w_out: Vec<f32> = (0..config.mlp_hidden2)
            .map(|_| next_uniform() * s3)
            .collect();

        Ok(Self {
            config,
            w_q,
            w_k,
            w1,
            b1,
            w2,
            b2,
            w_out,
            b_out: 0.0,
        })
    }

    pub fn parameter_count(&self) -> usize {
        self.w_q.len()
            + self.w_k.len()
            + self.w1.len()
            + self.b1.len()
            + self.w2.len()
            + self.b2.len()
            + self.w_out.len()
            + 1
    }

    /// Exact forward pass caching every intermediate for analytical backpropagation.
    pub fn forward_with_cache(&self, query: &QueryTokens, doc: &CandidateDoc) -> ForwardCache {
        let cfg = &self.config;
        let l_q = query.tokens.num_tokens.max(1);
        let l_d = doc.tokens.num_tokens.max(1);
        let d_in = cfg.token_dim;
        let d_p = cfg.proj_dim;
        let n_heads = cfg.num_heads;
        let d_h = cfg.head_dim();
        let inv_sqrt_dh = (d_h as f32).sqrt().recip();

        // 1. Project Q and K
        let mut q_proj = vec![0.0f32; l_q * d_p];
        for i in 0..l_q {
            let q_row = query.tokens.row(i);
            let dst = &mut q_proj[i * d_p..(i + 1) * d_p];
            for (r, slot) in dst.iter_mut().enumerate() {
                *slot = dot_f32(&self.w_q[r * d_in..(r + 1) * d_in], q_row);
            }
        }
        let mut k_proj = vec![0.0f32; l_d * d_p];
        for j in 0..l_d {
            let d_row = doc.tokens.row(j);
            let dst = &mut k_proj[j * d_p..(j + 1) * d_p];
            for (r, slot) in dst.iter_mut().enumerate() {
                *slot = dot_f32(&self.w_k[r * d_in..(r + 1) * d_in], d_row);
            }
        }

        // 2. Multi-head affinity, softmax, top-1/top-2, entropy, bigram coherence
        let mut affinity = vec![0.0f32; n_heads * l_q * l_d];
        let mut alpha = vec![0.0f32; n_heads * l_q * l_d];
        let mut log_alpha = vec![0.0f32; n_heads * l_q * l_d];
        let mut attn_c = vec![0.0f32; n_heads * l_q];
        let mut attn_ent = vec![0.0f32; n_heads * l_q];
        let mut argmax1 = vec![0usize; n_heads * l_q];
        let mut argmax2 = vec![0usize; n_heads * l_q];
        let mut min_q_idx = vec![0usize; n_heads];
        let bigram_len = l_q.saturating_sub(1);
        let mut bigram_j = vec![0usize; n_heads * bigram_len];

        let f_in = cfg.mlp_input_dim();
        let mut features = vec![0.0f32; f_in];
        let ln_ld = (l_d.max(2) as f32).ln();

        for h in 0..n_heads {
            let c0 = h * d_h;
            let mut mean_c = 0.0f32;
            let mut mean_m1 = 0.0f32;
            let mut mean_m2 = 0.0f32;
            let mut min_m1 = f32::INFINITY;
            let mut min_qi = 0usize;
            let mut mean_ent = 0.0f32;

            for i in 0..l_q {
                let q_slice = &q_proj[i * d_p + c0..i * d_p + c0 + d_h];
                let base = (h * l_q + i) * l_d;

                let mut max1 = f32::NEG_INFINITY;
                let mut idx1 = 0usize;
                let mut max2 = f32::NEG_INFINITY;
                let mut idx2 = 0usize;

                for j in 0..l_d {
                    let k_slice = &k_proj[j * d_p + c0..j * d_p + c0 + d_h];
                    let a = dot_f32(q_slice, k_slice) * inv_sqrt_dh;
                    affinity[base + j] = a;
                    if a > max1 {
                        max2 = max1;
                        idx2 = idx1;
                        max1 = a;
                        idx1 = j;
                    } else if a > max2 {
                        max2 = a;
                        idx2 = j;
                    }
                }
                if l_d == 1 {
                    max2 = max1;
                    idx2 = 0;
                }

                // Numerically stable softmax
                let mut sum_exp = 0.0f32;
                for j in 0..l_d {
                    let e = (affinity[base + j] - max1).exp();
                    alpha[base + j] = e;
                    sum_exp += e;
                }
                let lse = max1 + sum_exp.ln();
                let inv_sum = sum_exp.recip();
                let mut ci = 0.0f32;
                let mut ent_i = 0.0f32;
                for j in 0..l_d {
                    let p = alpha[base + j] * inv_sum;
                    let la = affinity[base + j] - lse;
                    alpha[base + j] = p;
                    log_alpha[base + j] = la;
                    ci += p * affinity[base + j];
                    ent_i -= p * la;
                }

                let hq = h * l_q + i;
                attn_c[hq] = ci;
                attn_ent[hq] = ent_i;
                argmax1[hq] = idx1;
                argmax2[hq] = idx2;

                let w_i = query.idf_weights[i];
                mean_c += w_i * ci;
                mean_m1 += w_i * max1;
                mean_m2 += w_i * max2;
                mean_ent += w_i * ent_i;
                if max1 < min_m1 {
                    min_m1 = max1;
                    min_qi = i;
                }
            }
            min_q_idx[h] = min_qi;

            let bigram_feat = if l_q >= 2 && l_d >= 2 {
                let mut sum_bg = 0.0f32;
                for i in 0..bigram_len {
                    let b0 = (h * l_q + i) * l_d;
                    let b1 = (h * l_q + i + 1) * l_d;
                    let mut best = f32::NEG_INFINITY;
                    let mut best_j = 0usize;
                    for j in 0..(l_d - 1) {
                        let s = 0.5 * (affinity[b0 + j] + affinity[b1 + j + 1]);
                        if s > best {
                            best = s;
                            best_j = j;
                        }
                    }
                    bigram_j[h * bigram_len + i] = best_j;
                    sum_bg += best;
                }
                sum_bg / (bigram_len as f32)
            } else {
                mean_m1
            };

            let off = h * 6;
            features[off] = mean_c;
            features[off + 1] = mean_m1;
            features[off + 2] = mean_m2;
            features[off + 3] = min_m1;
            features[off + 4] = 1.0 - (mean_ent / ln_ld);
            features[off + 5] = bigram_feat;
        }

        // 3. Raw token match kernel & term-coverage gating features (16 dims)
        let raw_off = n_heads * 6;
        compute_raw_match_features(query, doc, &mut features[raw_off..raw_off + 16]);

        // 4. Cross-attention pooled dense interaction vector (d_p + 24 dims)
        let inv_h = (n_heads as f32).recip();
        let mut attn_doc_w = vec![0.0f32; l_d];
        for h in 0..n_heads {
            for (i, &w_i) in query.idf_weights.iter().enumerate().take(l_q) {
                let coeff = w_i * inv_h;
                let base = (h * l_q + i) * l_d;
                for j in 0..l_d {
                    attn_doc_w[j] += coeff * alpha[base + j];
                }
            }
        }
        let mut v_att = vec![0.0f32; d_p];
        for j in 0..l_d {
            let wj = attn_doc_w[j];
            let k_row = &k_proj[j * d_p..(j + 1) * d_p];
            for c in 0..d_p {
                v_att[c] += wj * k_row[c];
            }
        }
        let mut q_bar = vec![0.0f32; d_p];
        for i in 0..l_q {
            let wi = query.idf_weights[i];
            let q_row = &q_proj[i * d_p..(i + 1) * d_p];
            for c in 0..d_p {
                q_bar[c] += wi * q_row[c];
            }
        }

        let had_off = raw_off + 16;
        for c in 0..d_p {
            features[had_off + c] = q_bar[c] * v_att[c];
        }
        let diff_off = had_off + d_p;
        let mut diff_feat = vec![0.0f32; 24];
        for m in 0..24 {
            let c = m % d_p;
            let d = q_bar[c] - v_att[c];
            let s = (d * d + 1e-4).sqrt();
            diff_feat[m] = s;
            features[diff_off + m] = s;
        }

        // 5. Two-layer GELU MLP scoring head
        let mut z1 = vec![0.0f32; cfg.mlp_hidden1];
        let mut h1 = vec![0.0f32; cfg.mlp_hidden1];
        for r in 0..cfg.mlp_hidden1 {
            let z = dot_f32(&self.w1[r * f_in..(r + 1) * f_in], &features) + self.b1[r];
            z1[r] = z;
            h1[r] = gelu(z);
        }

        let mut z2 = vec![0.0f32; cfg.mlp_hidden2];
        let mut h2 = vec![0.0f32; cfg.mlp_hidden2];
        for r in 0..cfg.mlp_hidden2 {
            let z = dot_f32(
                &self.w2[r * cfg.mlp_hidden1..(r + 1) * cfg.mlp_hidden1],
                &h1,
            ) + self.b2[r];
            z2[r] = z;
            h2[r] = gelu(z);
        }

        let logit = dot_f32(&self.w_out, &h2) + self.b_out;

        ForwardCache {
            l_q,
            l_d,
            q_proj,
            k_proj,
            affinity,
            alpha,
            log_alpha,
            attn_c,
            attn_ent,
            argmax1,
            argmax2,
            min_q_idx,
            bigram_j,
            q_bar,
            v_att,
            attn_doc_w,
            diff_feat,
            features,
            z1,
            h1,
            z2,
            h2,
            logit,
        }
    }

    /// Exact analytical backpropagation given upstream scalar gradient `d_loss_d_logit`.
    pub fn backward(
        &self,
        query: &QueryTokens,
        doc: &CandidateDoc,
        cache: &ForwardCache,
        d_logit: f32,
        grads: &mut CrossRerankerGrads,
    ) {
        if d_logit == 0.0 {
            return;
        }
        let cfg = &self.config;
        let d_in = cfg.token_dim;
        let d_p = cfg.proj_dim;
        let n_heads = cfg.num_heads;
        let d_h = cfg.head_dim();
        let f_in = cfg.mlp_input_dim();
        let l_q = cache.l_q;
        let l_d = cache.l_d;

        // 1. Output head -> h2 -> z2 -> W2, b2
        grads.b_out += d_logit;
        let mut dz2 = vec![0.0f32; cfg.mlp_hidden2];
        for r in 0..cfg.mlp_hidden2 {
            grads.w_out[r] += d_logit * cache.h2[r];
            dz2[r] = d_logit * self.w_out[r] * gelu_grad(cache.z2[r]);
        }

        // 2. z2 -> h1 -> z1 -> W1, b1
        let mut dh1 = vec![0.0f32; cfg.mlp_hidden1];
        for r in 0..cfg.mlp_hidden2 {
            let g = dz2[r];
            grads.b2[r] += g;
            let w_row = &self.w2[r * cfg.mlp_hidden1..(r + 1) * cfg.mlp_hidden1];
            let gw_row = &mut grads.w2[r * cfg.mlp_hidden1..(r + 1) * cfg.mlp_hidden1];
            for c in 0..cfg.mlp_hidden1 {
                gw_row[c] += g * cache.h1[c];
                dh1[c] += g * w_row[c];
            }
        }

        let mut d_feat = vec![0.0f32; f_in];
        for r in 0..cfg.mlp_hidden1 {
            let g = dh1[r] * gelu_grad(cache.z1[r]);
            grads.b1[r] += g;
            let w_row = &self.w1[r * f_in..(r + 1) * f_in];
            let gw_row = &mut grads.w1[r * f_in..(r + 1) * f_in];
            for c in 0..f_in {
                gw_row[c] += g * cache.features[c];
                d_feat[c] += g * w_row[c];
            }
        }

        // 3. Backprop through Block 3 (Hadamard + smooth abs diff -> q_bar, v_att -> alpha, k_proj, q_proj)
        let raw_off = n_heads * 6;
        let had_off = raw_off + 16;
        let diff_off = had_off + d_p;

        let mut dq_bar = vec![0.0f32; d_p];
        let mut dv_att = vec![0.0f32; d_p];
        for c in 0..d_p {
            let g = d_feat[had_off + c];
            dq_bar[c] += g * cache.v_att[c];
            dv_att[c] += g * cache.q_bar[c];
        }
        for m in 0..24 {
            let c = m % d_p;
            let g = d_feat[diff_off + m] * (cache.q_bar[c] - cache.v_att[c]) / cache.diff_feat[m];
            dq_bar[c] += g;
            dv_att[c] -= g;
        }

        let mut dq_proj = vec![0.0f32; l_q * d_p];
        for i in 0..l_q {
            let wi = query.idf_weights[i];
            let dst = &mut dq_proj[i * d_p..(i + 1) * d_p];
            for c in 0..d_p {
                dst[c] += wi * dq_bar[c];
            }
        }

        let mut dk_proj = vec![0.0f32; l_d * d_p];
        let mut d_attn_doc_w = vec![0.0f32; l_d];
        for j in 0..l_d {
            let wj = cache.attn_doc_w[j];
            let k_row = &cache.k_proj[j * d_p..(j + 1) * d_p];
            let dk_row = &mut dk_proj[j * d_p..(j + 1) * d_p];
            let mut d_w = 0.0f32;
            for c in 0..d_p {
                dk_row[c] += wj * dv_att[c];
                d_w += dv_att[c] * k_row[c];
            }
            d_attn_doc_w[j] = d_w;
        }

        // 4. Backprop through Block 1 & cross-attention weights -> d_affinity
        let mut d_aff = vec![0.0f32; n_heads * l_q * l_d];
        let inv_h = (n_heads as f32).recip();
        let ln_ld = (l_d.max(2) as f32).ln();
        let bigram_len = l_q.saturating_sub(1);

        for h in 0..n_heads {
            let off = h * 6;
            let g_c = d_feat[off];
            let g_m1 = d_feat[off + 1];
            let g_m2 = d_feat[off + 2];
            let g_min = d_feat[off + 3];
            let g_sharp = d_feat[off + 4];
            let g_bg = d_feat[off + 5];

            let fallback_bg_to_m1 = !(l_q >= 2 && l_d >= 2);
            let eff_g_m1 = g_m1 + if fallback_bg_to_m1 { g_bg } else { 0.0 };

            for (i, &w_i) in query.idf_weights.iter().enumerate().take(l_q) {
                let hq = h * l_q + i;
                let base = hq * l_d;

                // Softmax gradient from v_att (`d_alpha_j = (w_i / H) * d_attn_doc_w[j]`)
                let mut dot_ga = 0.0f32;
                for j in 0..l_d {
                    dot_ga += cache.alpha[base + j] * d_attn_doc_w[j];
                }
                let v_scale = w_i * inv_h;
                let ci = cache.attn_c[hq];
                let ent_i = cache.attn_ent[hq];
                let sharp_scale = g_sharp * w_i / ln_ld;

                for j in 0..l_d {
                    let p = cache.alpha[base + j];
                    let a = cache.affinity[base + j];
                    let la = cache.log_alpha[base + j];

                    // d(c_i)/d(a_j) = p * (1 + a - c_i)
                    let mut da = g_c * w_i * p * (1.0 + a - ci);
                    // d(sharpness)/d(a_j) = (w_i / ln_ld) * p * (log_alpha + ent_i)
                    da += sharp_scale * p * (la + ent_i);
                    // d(v_att)/d(a_j)
                    da += v_scale * p * (d_attn_doc_w[j] - dot_ga);
                    d_aff[base + j] += da;
                }

                // Top-1 and Top-2 matches
                d_aff[base + cache.argmax1[hq]] += eff_g_m1 * w_i;
                d_aff[base + cache.argmax2[hq]] += g_m2 * w_i;
            }

            // Min query-term match
            let mq = cache.min_q_idx[h];
            let mq_hq = h * l_q + mq;
            d_aff[mq_hq * l_d + cache.argmax1[mq_hq]] += g_min;

            // Bigram diagonal coherence
            if !fallback_bg_to_m1 {
                let coeff = g_bg * 0.5 / (bigram_len as f32);
                for i in 0..bigram_len {
                    let j_star = cache.bigram_j[h * bigram_len + i];
                    let b0 = (h * l_q + i) * l_d;
                    let b1 = (h * l_q + i + 1) * l_d;
                    d_aff[b0 + j_star] += coeff;
                    d_aff[b1 + j_star + 1] += coeff;
                }
            }
        }

        // 5. Backprop d_aff -> dq_proj, dk_proj
        let inv_sqrt_dh = (d_h as f32).sqrt().recip();
        for h in 0..n_heads {
            let c0 = h * d_h;
            for i in 0..l_q {
                let q_row = &cache.q_proj[i * d_p + c0..i * d_p + c0 + d_h];
                let dq_row = &mut dq_proj[i * d_p + c0..i * d_p + c0 + d_h];
                let base = (h * l_q + i) * l_d;
                for j in 0..l_d {
                    let g = d_aff[base + j] * inv_sqrt_dh;
                    if g == 0.0 {
                        continue;
                    }
                    let k_row = &cache.k_proj[j * d_p + c0..j * d_p + c0 + d_h];
                    let dk_row = &mut dk_proj[j * d_p + c0..j * d_p + c0 + d_h];
                    for u in 0..d_h {
                        dq_row[u] += g * k_row[u];
                        dk_row[u] += g * q_row[u];
                    }
                }
            }
        }

        // 6. Backprop dq_proj -> dW_Q, dk_proj -> dW_K
        for i in 0..l_q {
            let q_in = query.tokens.row(i);
            let dq = &dq_proj[i * d_p..(i + 1) * d_p];
            for r in 0..d_p {
                let g = dq[r];
                let gw = &mut grads.w_q[r * d_in..(r + 1) * d_in];
                for c in 0..d_in {
                    gw[c] += g * q_in[c];
                }
            }
        }
        for j in 0..l_d {
            let d_in_row = doc.tokens.row(j);
            let dk = &dk_proj[j * d_p..(j + 1) * d_p];
            for r in 0..d_p {
                let g = dk[r];
                let gw = &mut grads.w_k[r * d_in..(r + 1) * d_in];
                for c in 0..d_in {
                    gw[c] += g * d_in_row[c];
                }
            }
        }
    }

    /// Collect per-channel activation maxima over calibration `(query, candidates)` pools
    /// for SmoothQuant INT8 channel migration (`xiao2023smoothquant`).
    pub fn collect_smoothquant_stats(
        &self,
        pools: &[(QueryTokens, Vec<CandidateDoc>)],
    ) -> SmoothQuantStats {
        let mut stats = SmoothQuantStats::zeros(&self.config);
        for (q, docs) in pools {
            for i in 0..q.tokens.num_tokens {
                SmoothQuantStats::observe(&mut stats.w_q_act_max, q.tokens.row(i));
            }
            for doc in docs.iter().take(24) {
                for j in 0..doc.tokens.num_tokens {
                    SmoothQuantStats::observe(&mut stats.w_k_act_max, doc.tokens.row(j));
                }
                let cache = self.forward_with_cache(q, doc);
                SmoothQuantStats::observe(&mut stats.w1_act_max, &cache.features);
                SmoothQuantStats::observe(&mut stats.w2_act_max, &cache.h1);
            }
        }
        stats
    }

    /// Quantize this trained FP32 model into a multi-precision [`CrossReranker`].
    pub fn quantize(
        &self,
        qcfg: QuantConfig,
        sq_stats: Option<&SmoothQuantStats>,
    ) -> Result<CrossReranker> {
        let cfg = &self.config;
        let f_in = cfg.mlp_input_dim();

        let w_q = QuantizedMatrix::quantize(
            cfg.proj_dim,
            cfg.token_dim,
            &self.w_q,
            qcfg,
            sq_stats.map(|s| s.w_q_act_max.as_slice()),
        )?;
        let w_k = QuantizedMatrix::quantize(
            cfg.proj_dim,
            cfg.token_dim,
            &self.w_k,
            qcfg,
            sq_stats.map(|s| s.w_k_act_max.as_slice()),
        )?;
        let w1 = QuantizedMatrix::quantize(
            cfg.mlp_hidden1,
            f_in,
            &self.w1,
            qcfg,
            sq_stats.map(|s| s.w1_act_max.as_slice()),
        )?;
        let w2 = QuantizedMatrix::quantize(
            cfg.mlp_hidden2,
            cfg.mlp_hidden1,
            &self.w2,
            qcfg,
            sq_stats.map(|s| s.w2_act_max.as_slice()),
        )?;

        Ok(CrossReranker {
            config: self.config.clone(),
            quant_config: qcfg,
            w_q,
            w_k,
            w1,
            b1: self.b1.clone(),
            w2,
            b2: self.b2.clone(),
            w_out: self.w_out.clone(),
            b_out: self.b_out,
        })
    }
}

/// Pre-projected query state computed ONCE per query across all Stage 2 candidates.
#[derive(Debug, Clone)]
pub struct PreparedCrossQuery {
    pub l_q: usize,
    pub q_proj: Vec<f32>,
    pub q_bar: Vec<f32>,
    /// Pre-rounded IEEE-754 binary16 query tokens (`l_q x token_dim`) for symmetric FP16-sim affinity.
    pub q_fp16: Vec<f32>,
    /// Pre-quantized symmetric INT8 query tokens (`l_q x token_dim`) for quantized raw affinity.
    pub q_i8: Vec<i8>,
    pub q_i8_scales: Vec<f32>,
}

/// Reusable per-query scratch workspace eliminating per-candidate heap allocations during inference.
#[derive(Debug, Default, Clone)]
pub struct CrossScratch {
    k_proj: Vec<f32>,
    doc_row_buf: Vec<f32>,
    x_i8_buf: Vec<i8>,
    features: Vec<f32>,
    attn_doc_w: Vec<f32>,
    head_aff: Vec<f32>,
    exp_buf: Vec<f32>,
    raw_buf: Vec<f32>,
    v_att: Vec<f32>,
    h1: Vec<f32>,
    h2: Vec<f32>,
}

/// Multi-precision inference engine for the Stage 2 Distilled Cross-Interaction Reranker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossReranker {
    pub config: ModelConfig,
    pub quant_config: QuantConfig,
    pub w_q: QuantizedMatrix,
    pub w_k: QuantizedMatrix,
    pub w1: QuantizedMatrix,
    pub b1: Vec<f32>,
    pub w2: QuantizedMatrix,
    pub b2: Vec<f32>,
    pub w_out: Vec<f32>,
    pub b_out: f32,
}

impl CrossReranker {
    pub fn precision(&self) -> Precision {
        self.quant_config.precision
    }

    /// Exact resident weight memory in bytes across all quantized matrices and biases.
    pub fn memory_bytes(&self) -> usize {
        self.w_q.memory_bytes()
            + self.w_k.memory_bytes()
            + self.w1.memory_bytes()
            + self.w2.memory_bytes()
            + (self.b1.len() + self.b2.len() + self.w_out.len() + 1) * std::mem::size_of::<f32>()
    }

    /// Project query tokens once per query before scoring escalated candidates.
    pub fn prepare_query(&self, query: &QueryTokens) -> PreparedCrossQuery {
        let l_q = query.tokens.num_tokens.max(1);
        let d_p = self.config.proj_dim;
        let mut q_proj = vec![0.0f32; l_q * d_p];
        for i in 0..l_q {
            self.w_q
                .matvec(query.tokens.row(i), &mut q_proj[i * d_p..(i + 1) * d_p]);
        }
        let mut q_bar = vec![0.0f32; d_p];
        for i in 0..l_q {
            let wi = query.idf_weights[i];
            let q_row = &q_proj[i * d_p..(i + 1) * d_p];
            for c in 0..d_p {
                q_bar[c] += wi * q_row[c];
            }
        }
        let mut q_fp16 = vec![0.0f32; l_q * self.config.token_dim];
        let mut q_i8 = vec![0i8; l_q * self.config.token_dim];
        let mut q_i8_scales = vec![0.0f32; l_q];
        let d_in = self.config.token_dim;
        for i in 0..l_q {
            let q_row = query.tokens.row(i);
            let fp16_dst = &mut q_fp16[i * d_in..(i + 1) * d_in];
            for (dst, &v) in fp16_dst.iter_mut().zip(q_row.iter()) {
                *dst = round_trip_fp16(v);
            }
            q_i8_scales[i] = quantize_vector_i8(q_row, &mut q_i8[i * d_in..(i + 1) * d_in]);
        }
        PreparedCrossQuery {
            l_q,
            q_proj,
            q_bar,
            q_fp16,
            q_i8,
            q_i8_scales,
        }
    }

    /// Score a single candidate document using the configured precision kernels.
    pub fn score_candidate(
        &self,
        query: &QueryTokens,
        prepared: &PreparedCrossQuery,
        doc: &CandidateDoc,
    ) -> f32 {
        let mut scratch = CrossScratch::default();
        self.score_candidate_with_scratch(query, prepared, doc, None, &mut scratch)
    }

    /// Zero-allocation hot path scoring a candidate document using a reusable [`CrossScratch`]
    /// and optional pre-quantized document token matrix from the Stage 1 token bank.
    pub fn score_candidate_with_scratch(
        &self,
        query: &QueryTokens,
        prepared: &PreparedCrossQuery,
        doc: &CandidateDoc,
        doc_bank_mat: Option<&QuantizedMatrix>,
        scratch: &mut CrossScratch,
    ) -> f32 {
        let cfg = &self.config;
        let l_q = prepared.l_q;
        let l_d = doc_bank_mat
            .map_or(doc.tokens.num_tokens, QuantizedMatrix::rows)
            .max(1);
        let d_in = cfg.token_dim;
        let d_p = cfg.proj_dim;
        let n_heads = cfg.num_heads;
        let d_h = cfg.head_dim();
        let inv_sqrt_dh = (d_h as f32).sqrt().recip();

        // Project document tokens through quantized W_K.
        // STRICT ZERO-FP32-FALLBACK CONTRACT: when `doc_bank_mat` is `Some(bm)`, every
        // document token is read/unpacked strictly from `bm` (FP32, FP16-sim LUT, INT8,
        // INT8+SmoothQuant, or packed INT4 nibbles) with ZERO reads of `doc.tokens`.
        scratch.k_proj.resize(l_d * d_p, 0.0);
        scratch.doc_row_buf.resize(d_in, 0.0);
        scratch.x_i8_buf.resize(d_in, 0);

        if let Some(bm) = doc_bank_mat.filter(|m| m.rows() == l_d && m.cols() == d_in) {
            match bm {
                QuantizedMatrix::Int8(dm) if self.quant_config.smoothquant_alpha.is_none() => {
                    for j in 0..l_d {
                        let x_q = &dm.weights[j * d_in..(j + 1) * d_in];
                        let x_s = dm.row_scales[j];
                        let out_row = &mut scratch.k_proj[j * d_p..(j + 1) * d_p];
                        if !self.w_k.matvec_prequantized_only(x_q, x_s, out_row) {
                            dm.dequantize_row_into(j, &mut scratch.doc_row_buf);
                            self.w_k.matvec(&scratch.doc_row_buf, out_row);
                        }
                    }
                }
                QuantizedMatrix::Fp32(dm) => {
                    for j in 0..l_d {
                        let d_row = &dm.data[j * d_in..(j + 1) * d_in];
                        let out_row = &mut scratch.k_proj[j * d_p..(j + 1) * d_p];
                        self.w_k.matvec(d_row, out_row);
                    }
                }
                // INT8+SmoothQuant, INT4-g32/g64/g128 packed nibbles, and FP16-sim LUT:
                // unpack strictly from `doc_bank_mat` into L1-resident scratch buffer (zero FP32 reads!).
                other_bank => {
                    for j in 0..l_d {
                        other_bank.dequantize_row_into(j, &mut scratch.doc_row_buf);
                        let out_row = &mut scratch.k_proj[j * d_p..(j + 1) * d_p];
                        self.w_k.matvec(&scratch.doc_row_buf, out_row);
                    }
                }
            }
        } else {
            // Standalone scoring without a pre-built token bank (e.g. direct unit calls)
            let use_cached_i8 = matches!(
                self.quant_config.precision,
                Precision::Int8PerChannel | Precision::Int4Groupwise(_)
            ) && self.quant_config.smoothquant_alpha.is_none();
            for j in 0..l_d {
                let d_row = doc.tokens.row(j);
                let out_row = &mut scratch.k_proj[j * d_p..(j + 1) * d_p];
                if use_cached_i8 {
                    let s = quantize_vector_i8(d_row, &mut scratch.x_i8_buf);
                    if !self
                        .w_k
                        .matvec_prequantized_only(&scratch.x_i8_buf, s, out_row)
                    {
                        self.w_k.matvec(d_row, out_row);
                    }
                } else {
                    self.w_k.matvec(d_row, out_row);
                }
            }
        }

        // Multi-head affinity + cross-attention pooling + top-2 match features
        let f_in = cfg.mlp_input_dim();
        scratch.features.resize(f_in, 0.0);
        scratch.features.fill(0.0);
        scratch.attn_doc_w.resize(l_d, 0.0);
        scratch.attn_doc_w.fill(0.0);
        scratch.head_aff.resize(l_q * l_d, 0.0);
        scratch.exp_buf.resize(l_d, 0.0);
        let inv_h = (n_heads as f32).recip();
        let ln_ld = (l_d.max(2) as f32).ln();

        for h in 0..n_heads {
            let c0 = h * d_h;
            let mut mean_c = 0.0f32;
            let mut mean_m1 = 0.0f32;
            let mut mean_m2 = 0.0f32;
            let mut min_m1 = f32::INFINITY;
            let mut mean_ent = 0.0f32;

            for i in 0..l_q {
                let q_slice = &prepared.q_proj[i * d_p + c0..i * d_p + c0 + d_h];
                let row_off = i * l_d;

                let mut max1 = f32::NEG_INFINITY;
                let mut max2 = f32::NEG_INFINITY;
                for j in 0..l_d {
                    let k_slice = &scratch.k_proj[j * d_p + c0..j * d_p + c0 + d_h];
                    let a = dot_f32(q_slice, k_slice) * inv_sqrt_dh;
                    scratch.head_aff[row_off + j] = a;
                    if a > max1 {
                        max2 = max1;
                        max1 = a;
                    } else if a > max2 {
                        max2 = a;
                    }
                }
                if l_d == 1 {
                    max2 = max1;
                }

                let mut sum_exp = 0.0f32;
                for j in 0..l_d {
                    let e = fast_exp_neg(scratch.head_aff[row_off + j] - max1);
                    scratch.exp_buf[j] = e;
                    sum_exp += e;
                }
                let lse = max1 + sum_exp.ln();
                let inv_sum = sum_exp.recip();
                let w_i = query.idf_weights[i];
                let v_coeff = w_i * inv_h;
                let mut ci = 0.0f32;
                let mut ent_i = 0.0f32;
                for j in 0..l_d {
                    let p = scratch.exp_buf[j] * inv_sum;
                    let a = scratch.head_aff[row_off + j];
                    ci += p * a;
                    ent_i -= p * (a - lse);
                    scratch.attn_doc_w[j] += v_coeff * p;
                }
                mean_c += w_i * ci;
                mean_m1 += w_i * max1;
                mean_m2 += w_i * max2;
                mean_ent += w_i * ent_i;
                if max1 < min_m1 {
                    min_m1 = max1;
                }
            }

            let bigram_feat = if l_q >= 2 && l_d >= 2 {
                let mut sum_bg = 0.0f32;
                for i in 0..(l_q - 1) {
                    let b0 = i * l_d;
                    let b1 = (i + 1) * l_d;
                    let mut best = f32::NEG_INFINITY;
                    for j in 0..(l_d - 1) {
                        let s = 0.5 * (scratch.head_aff[b0 + j] + scratch.head_aff[b1 + j + 1]);
                        if s > best {
                            best = s;
                        }
                    }
                    sum_bg += best;
                }
                sum_bg / ((l_q - 1) as f32)
            } else {
                mean_m1
            };

            let off = h * 6;
            scratch.features[off] = mean_c;
            scratch.features[off + 1] = mean_m1;
            scratch.features[off + 2] = mean_m2;
            scratch.features[off + 3] = min_m1;
            scratch.features[off + 4] = 1.0 - (mean_ent / ln_ld);
            scratch.features[off + 5] = bigram_feat;
        }

        // Raw match kernel & coverage gating features (quantized when doc_bank_mat is provided)
        let raw_off = n_heads * 6;
        compute_raw_match_features_quant(
            query,
            Some(prepared),
            doc,
            doc_bank_mat,
            &mut scratch.raw_buf,
            &mut scratch.features[raw_off..raw_off + 16],
        );

        // Cross-attention pooled Hadamard + smooth difference features
        scratch.v_att.resize(d_p, 0.0);
        scratch.v_att.fill(0.0);
        for j in 0..l_d {
            let wj = scratch.attn_doc_w[j];
            let k_row = &scratch.k_proj[j * d_p..(j + 1) * d_p];
            for c in 0..d_p {
                scratch.v_att[c] += wj * k_row[c];
            }
        }
        let had_off = raw_off + 16;
        for c in 0..d_p {
            scratch.features[had_off + c] = prepared.q_bar[c] * scratch.v_att[c];
        }
        let diff_off = had_off + d_p;
        for m in 0..24 {
            let c = m % d_p;
            let d = prepared.q_bar[c] - scratch.v_att[c];
            scratch.features[diff_off + m] = (d * d + 1e-4).sqrt();
        }

        // Two-layer quantized GELU MLP scoring head
        scratch.h1.resize(cfg.mlp_hidden1, 0.0);
        self.w1.matvec(&scratch.features, &mut scratch.h1);
        for (v, &b) in scratch.h1.iter_mut().zip(self.b1.iter()) {
            *v = gelu(*v + b);
        }

        scratch.h2.resize(cfg.mlp_hidden2, 0.0);
        self.w2.matvec(&scratch.h1, &mut scratch.h2);
        for (v, &b) in scratch.h2.iter_mut().zip(self.b2.iter()) {
            *v = gelu(*v + b);
        }

        dot_f32(&self.w_out, &scratch.h2) + self.b_out
    }

    /// Exhaustively score all candidates for a single query with zero per-candidate heap allocation.
    pub fn score_all(&self, query: &QueryTokens, candidates: &[CandidateDoc]) -> Vec<f32> {
        self.score_all_with_bank(query, candidates, None)
    }

    /// Exhaustively score all candidates using an optional quantized Stage 1 document token bank.
    pub fn score_all_with_bank(
        &self,
        query: &QueryTokens,
        candidates: &[CandidateDoc],
        token_bank: Option<&crate::maxsim::QuantizedTokenBank>,
    ) -> Vec<f32> {
        let prepared = self.prepare_query(query);
        let mut scratch = CrossScratch::default();
        candidates
            .iter()
            .map(|c| {
                let bmat = token_bank.and_then(|b| c.bank_index.map(|bi| &b.docs[bi]));
                self.score_candidate_with_scratch(query, &prepared, c, bmat, &mut scratch)
            })
            .collect()
    }
}

/// Compute the 16 raw token-interaction match kernel, term-coverage gating, phrase coherence,
/// and Stage 0 prior features cleanly into `out[0..16]`.
fn compute_raw_match_features(query: &QueryTokens, doc: &CandidateDoc, out: &mut [f32]) {
    let mut buf = Vec::new();
    compute_raw_match_features_quant(query, None, doc, None, &mut buf, out);
}

fn compute_raw_match_features_quant(
    query: &QueryTokens,
    prepared: Option<&PreparedCrossQuery>,
    doc: &CandidateDoc,
    doc_bank_mat: Option<&QuantizedMatrix>,
    raw: &mut Vec<f32>,
    out: &mut [f32],
) {
    let l_q = query.tokens.num_tokens.max(1);
    let l_d = doc_bank_mat
        .map_or(doc.tokens.num_tokens, QuantizedMatrix::rows)
        .max(1);
    let d_in = query.tokens.dim;

    raw.resize(l_q * l_d, 0.0);
    let mut k_exact = 0.0f32;
    let mut k_soft1 = 0.0f32;
    let mut k_soft2 = 0.0f32;
    let mut k_low = 0.0f32;
    let mut soft_lse = 0.0f32;
    let mut top1_sum = 0.0f32;
    let mut top2_sum = 0.0f32;
    let mut cov85 = 0.0f32;
    let mut cov50 = 0.0f32;
    let mut min_top1 = f32::INFINITY;

    let inv_2s_exact = 1.0 / (2.0 * 0.08 * 0.08);
    let inv_2s_soft1 = 1.0 / (2.0 * 0.18 * 0.18);
    let inv_2s_soft2 = 1.0 / (2.0 * 0.22 * 0.22);
    let inv_2s_low = 1.0 / (2.0 * 0.25 * 0.25);

    for i in 0..l_q {
        let q = query.tokens.row(i);
        let w = query.idf_weights[i];
        let mut max1 = f32::NEG_INFINITY;
        let mut max2 = f32::NEG_INFINITY;
        // Exact algebraic reduction: max_j exp(-(s - mu)^2 * c) == exp(-(min_j (s - mu)^2) * c)
        let mut min_de = f32::INFINITY;
        let mut min_d1 = f32::INFINITY;
        let mut min_d2 = f32::INFINITY;
        let mut min_dl = f32::INFINITY;

        match (prepared, doc_bank_mat) {
            (Some(pq), Some(QuantizedMatrix::Int8(dm))) if dm.rows == l_d && dm.cols == d_in => {
                let q_i8 = &pq.q_i8[i * d_in..(i + 1) * d_in];
                let q_s = pq.q_i8_scales[i];
                for j in 0..l_d {
                    let s = dm.dot_row_prequantized(j, q_i8, q_s);
                    raw[i * l_d + j] = s;
                    if s > max1 {
                        max2 = max1;
                        max1 = s;
                    } else if s > max2 {
                        max2 = s;
                    }
                    let de = (s - 0.95) * (s - 0.95);
                    let d1 = (s - 0.72) * (s - 0.72);
                    let d2 = (s - 0.45) * (s - 0.45);
                    let dl = (s - 0.20) * (s - 0.20);
                    if de < min_de {
                        min_de = de;
                    }
                    if d1 < min_d1 {
                        min_d1 = d1;
                    }
                    if d2 < min_d2 {
                        min_d2 = d2;
                    }
                    if dl < min_dl {
                        min_dl = dl;
                    }
                }
            }
            (Some(pq), Some(QuantizedMatrix::Int4(dm))) if dm.rows == l_d && dm.cols == d_in => {
                let q_i8 = &pq.q_i8[i * d_in..(i + 1) * d_in];
                let q_s = pq.q_i8_scales[i];
                for j in 0..l_d {
                    let s = dm.fused_dot_row_prequantized(j, q_i8, q_s);
                    raw[i * l_d + j] = s;
                    if s > max1 {
                        max2 = max1;
                        max1 = s;
                    } else if s > max2 {
                        max2 = s;
                    }
                    let de = (s - 0.95) * (s - 0.95);
                    let d1 = (s - 0.72) * (s - 0.72);
                    let d2 = (s - 0.45) * (s - 0.45);
                    let dl = (s - 0.20) * (s - 0.20);
                    if de < min_de {
                        min_de = de;
                    }
                    if d1 < min_d1 {
                        min_d1 = d1;
                    }
                    if d2 < min_d2 {
                        min_d2 = d2;
                    }
                    if dl < min_dl {
                        min_dl = dl;
                    }
                }
            }
            (pq_opt, Some(QuantizedMatrix::Fp16Sim(dm))) if dm.rows == l_d && dm.cols == d_in => {
                let q_f16 = pq_opt.map_or(q, |pq| &pq.q_fp16[i * d_in..(i + 1) * d_in]);
                for j in 0..l_d {
                    let s = dm.dot_row_f32(j, q_f16);
                    raw[i * l_d + j] = s;
                    if s > max1 {
                        max2 = max1;
                        max1 = s;
                    } else if s > max2 {
                        max2 = s;
                    }
                    let de = (s - 0.95) * (s - 0.95);
                    let d1 = (s - 0.72) * (s - 0.72);
                    let d2 = (s - 0.45) * (s - 0.45);
                    let dl = (s - 0.20) * (s - 0.20);
                    if de < min_de {
                        min_de = de;
                    }
                    if d1 < min_d1 {
                        min_d1 = d1;
                    }
                    if d2 < min_d2 {
                        min_d2 = d2;
                    }
                    if dl < min_dl {
                        min_dl = dl;
                    }
                }
            }
            (_, Some(QuantizedMatrix::Fp32(dm))) if dm.rows == l_d && dm.cols == d_in => {
                for j in 0..l_d {
                    let s = dm.dot_row(j, q);
                    raw[i * l_d + j] = s;
                    if s > max1 {
                        max2 = max1;
                        max1 = s;
                    } else if s > max2 {
                        max2 = s;
                    }
                    let de = (s - 0.95) * (s - 0.95);
                    let d1 = (s - 0.72) * (s - 0.72);
                    let d2 = (s - 0.45) * (s - 0.45);
                    let dl = (s - 0.20) * (s - 0.20);
                    if de < min_de {
                        min_de = de;
                    }
                    if d1 < min_d1 {
                        min_d1 = d1;
                    }
                    if d2 < min_d2 {
                        min_d2 = d2;
                    }
                    if dl < min_dl {
                        min_dl = dl;
                    }
                }
            }
            _ => {
                for j in 0..l_d {
                    let s = dot_f32(q, doc.tokens.row(j));
                    raw[i * l_d + j] = s;
                    if s > max1 {
                        max2 = max1;
                        max1 = s;
                    } else if s > max2 {
                        max2 = s;
                    }
                    let de = (s - 0.95) * (s - 0.95);
                    let d1 = (s - 0.72) * (s - 0.72);
                    let d2 = (s - 0.45) * (s - 0.45);
                    let dl = (s - 0.20) * (s - 0.20);
                    if de < min_de {
                        min_de = de;
                    }
                    if d1 < min_d1 {
                        min_d1 = d1;
                    }
                    if d2 < min_d2 {
                        min_d2 = d2;
                    }
                    if dl < min_dl {
                        min_dl = dl;
                    }
                }
            }
        }
        if l_d == 1 {
            max2 = max1;
        }
        let ke = fast_exp_neg(-min_de * inv_2s_exact);
        let ks1 = fast_exp_neg(-min_d1 * inv_2s_soft1);
        let ks2 = fast_exp_neg(-min_d2 * inv_2s_soft2);
        let kl = fast_exp_neg(-min_dl * inv_2s_low);

        // Temperature-scaled soft-max match (tau = 0.15)
        let tau = 0.15f32;
        let inv_tau = tau.recip();
        let mut se = 0.0f32;
        for j in 0..l_d {
            se += fast_exp_neg((raw[i * l_d + j] - max1) * inv_tau);
        }
        let lse = max1 + tau * se.ln();

        k_exact += w * ke;
        k_soft1 += w * ks1;
        k_soft2 += w * ks2;
        k_low += w * kl;
        soft_lse += w * lse;
        top1_sum += w * max1;
        top2_sum += w * max2;
        cov85 += w * sigmoid((max1 - 0.85) * 12.0);
        cov50 += w * sigmoid((max1 - 0.50) * 10.0);
        if max1 < min_top1 {
            min_top1 = max1;
        }
    }

    // Raw adjacent phrase bigram coherence & +/-2 window proximity coherence
    let (bigram_coh, win_coh) = if l_q >= 2 && l_d >= 2 {
        let mut bg = 0.0f32;
        let mut wc = 0.0f32;
        for i in 0..(l_q - 1) {
            let mut best_bg = f32::NEG_INFINITY;
            let mut best_wc = f32::NEG_INFINITY;
            for j in 0..l_d {
                let s0 = raw[i * l_d + j];
                if j + 1 < l_d {
                    let pair = 0.5 * (s0 + raw[(i + 1) * l_d + j + 1]);
                    if pair > best_bg {
                        best_bg = pair;
                    }
                }
                let j_lo = j.saturating_sub(2);
                let j_hi = (j + 2).min(l_d - 1);
                for j2 in j_lo..=j_hi {
                    if j2 != j {
                        let pair = 0.5 * (s0 + raw[(i + 1) * l_d + j2]);
                        if pair > best_wc {
                            best_wc = pair;
                        }
                    }
                }
            }
            bg += best_bg;
            wc += best_wc;
        }
        let denom = (l_q - 1) as f32;
        (bg / denom, wc / denom)
    } else {
        (top1_sum, top1_sum)
    };

    out[0] = k_exact;
    out[1] = k_soft1;
    out[2] = k_soft2;
    out[3] = k_low;
    out[4] = soft_lse;
    out[5] = top1_sum;
    out[6] = top2_sum;
    out[7] = cov85;
    out[8] = cov50;
    out[9] = min_top1;
    out[10] = bigram_coh;
    out[11] = win_coh;
    out[12] = (doc.stage0_score * 0.1).tanh();
    out[13] = 1.0 / (1.0 + 0.1 * (doc.stage0_rank as f32));
    out[14] = (l_d as f32).ln_1p() * 0.25;
    out[15] = match doc.stage0_dense_score {
        Some(z_dense) => (z_dense * 0.4).tanh(),
        None => ((l_q as f32) / (l_d as f32)).min(2.0),
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_exp_neg_matches_libm_within_1_5e5() {
        for step in 0..=200 {
            let x = -(step as f32) * 0.095;
            let exact = x.exp();
            let approx = fast_exp_neg(x);
            let rel = (approx - exact).abs() / exact.max(1e-7);
            assert!(
                rel < 5e-6,
                "fast_exp_neg({x})={approx} vs exact={exact} (rel={rel})"
            );
        }
        assert_eq!(fast_exp_neg(-25.0), 0.0);
        assert_eq!(fast_exp_neg(0.0), 1.0);
    }
}
