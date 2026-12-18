//! Novel Top-k Ambiguity-Margin Cascade Router (`Stage 0 -> Stage 1 MaxSim -> Stage 2 Cross`).
//!
//! Computes the normalized top-k decision-boundary margin:
//! `Delta_k(q) = (s_(k) - s_(k+1)) / (sigma + eps)`
//! and routes each query through two-level selective early exit:
//! 1. **Query-level early exit:** if `Delta_k(q) >= tau_query` AND top-k Kendall
//!    rank agreement with Stage 0 is `>= rho_min`, exit immediately at Stage 1
//!    (zero Stage 2 calls).
//! 2. **Candidate-band selective escalation:** otherwise escalate ONLY candidates
//!    whose Stage 1 score lies inside the uncertain boundary band
//!    `[s_(k) - w_low * sigma, s_(k) + w_high * sigma]` to Stage 2, preserving both
//!    dominant top hits and clearly irrelevant tail skips.

use serde::{Deserialize, Serialize};

use crate::cross_reranker::{CrossReranker, CrossScratch};
use crate::maxsim::{MaxSimScorer, PlaidCentroidIndex, QuantizedTokenBank};
use crate::types::{
    CandidateDoc, CascadeRoute, CascadeTrace, QueryTokens, RankedCandidate, RerankOutput,
};

/// Routing configuration for the top-k ambiguity-margin cascade.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CascadeConfig {
    /// Target ranking cutoff `k` (default `10`).
    pub top_k: usize,
    /// Query-level early-exit threshold on normalized margin `Delta_k(q)`.
    /// Set to `f32::INFINITY` to disable query-level early exit; `0.0` (with `rho_min = -1.0`)
    /// forces pure Stage 1 exit.
    pub tau_query: f32,
    /// Minimum top-k Kendall rank agreement with Stage 0 required for query-level early exit.
    pub rho_min: f32,
    /// Lower band width (in Stage 1 score standard deviations below `s_(k)`).
    pub w_low: f32,
    /// Upper band width (in Stage 1 score standard deviations above `s_(k)`).
    pub w_high: f32,
    /// Numerical stability epsilon in `Delta_k(q) = (s_(k) - s_(k+1)) / (sigma + eps)`.
    pub eps: f32,
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            top_k: 10,
            tau_query: 0.85,
            rho_min: 0.45,
            w_low: 0.55,
            w_high: 3.5,
            eps: 1e-6,
        }
    }
}

impl CascadeConfig {
    /// Exhaustive Stage 2 configuration (`tau = infinity`, infinite band -> exact Stage 2 parity).
    pub fn exhaustive_stage2(top_k: usize) -> Self {
        Self {
            top_k,
            tau_query: f32::INFINITY,
            rho_min: 1.0,
            w_low: f32::INFINITY,
            w_high: f32::INFINITY,
            eps: 1e-6,
        }
    }

    /// Pure Stage 1 configuration (`tau = 0`, `rho_min = -1.0` -> zero Stage 2 calls).
    pub fn pure_stage1(top_k: usize) -> Self {
        Self {
            top_k,
            tau_query: 0.0,
            rho_min: -1.0,
            w_low: 0.0,
            w_high: 0.0,
            eps: 1e-6,
        }
    }
}

/// End-to-end two-stage quantized cascade reranker.
#[derive(Debug, Clone)]
pub struct CascadeRouter {
    pub stage1: MaxSimScorer,
    pub stage2: CrossReranker,
    pub config: CascadeConfig,
}

impl CascadeRouter {
    pub fn new(stage1: MaxSimScorer, stage2: CrossReranker, config: CascadeConfig) -> Self {
        Self {
            stage1,
            stage2,
            config,
        }
    }

    /// Execute the ambiguity-margin cascade on `candidates` for a single query.
    pub fn rerank(
        &self,
        query: &QueryTokens,
        candidates: &[CandidateDoc],
        token_bank: Option<&QuantizedTokenBank>,
        plaid: Option<&PlaidCentroidIndex>,
    ) -> RerankOutput {
        let n = candidates.len();
        if n == 0 {
            return RerankOutput {
                query_id: query.query_id.clone(),
                ranked: Vec::new(),
                trace: CascadeTrace {
                    route: CascadeRoute::QueryEarlyExit,
                    delta_k: 0.0,
                    stage1_std: 0.0,
                    kendall_top_k: 1.0,
                    total_candidates: 0,
                    stage1_evaluated: 0,
                    stage2_evaluated: 0,
                    high_confidence_top: 0,
                    low_confidence_tail: 0,
                },
            };
        }

        // Fast-path: pure exhaustive Stage 2 skips redundant Stage 1 overhead completely
        // while preserving exact Stage 2 scores and ordering!
        let is_exhaustive = self.config.tau_query == f32::INFINITY
            && self.config.w_low == f32::INFINITY
            && self.config.w_high == f32::INFINITY;
        if is_exhaustive {
            let s2_scores = self
                .stage2
                .score_all_with_bank(query, candidates, token_bank);
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| {
                s2_scores[b]
                    .total_cmp(&s2_scores[a])
                    .then_with(|| candidates[a].doc_id.cmp(&candidates[b].doc_id))
            });
            let ranked: Vec<RankedCandidate> = order
                .into_iter()
                .map(|i| RankedCandidate {
                    doc_id: candidates[i].doc_id.clone(),
                    final_score: s2_scores[i],
                    stage0_score: candidates[i].stage0_score,
                    stage1_score: 0.0,
                    stage2_score: Some(s2_scores[i]),
                    escalated_to_stage2: true,
                })
                .collect();
            return RerankOutput {
                query_id: query.query_id.clone(),
                ranked,
                trace: CascadeTrace {
                    route: CascadeRoute::FullStage2,
                    delta_k: 0.0,
                    stage1_std: 0.0,
                    kendall_top_k: 0.0,
                    total_candidates: n,
                    stage1_evaluated: 0,
                    stage2_evaluated: n,
                    high_confidence_top: 0,
                    low_confidence_tail: 0,
                },
            };
        }

        // Stage 1: Quantized ColBERT MaxSim (with optional PLAID centroid pruning)
        let (s1_scores, s1_eval) = self
            .stage1
            .score_candidates(query, candidates, token_bank, plaid);

        let mut s1_order: Vec<usize> = (0..n).collect();
        s1_order.sort_by(|&a, &b| {
            s1_scores[b]
                .total_cmp(&s1_scores[a])
                .then_with(|| candidates[a].doc_id.cmp(&candidates[b].doc_id))
        });

        // Compute dispersion strictly over actually evaluated Stage 1 scores so PLAID tail-pruning
        // offset cliffs do not artificially inflate sigma and over-widen the escalation band.
        let stat_n = s1_eval.min(n).max(1);
        let mean = s1_order
            .iter()
            .take(stat_n)
            .map(|&i| s1_scores[i])
            .sum::<f32>()
            / (stat_n as f32);
        let var = s1_order
            .iter()
            .take(stat_n)
            .map(|&i| {
                let d = s1_scores[i] - mean;
                d * d
            })
            .sum::<f32>()
            / (stat_n as f32);
        let sigma = var.sqrt();

        let k = self.config.top_k.min(n).max(1);
        let s_k = s1_scores[s1_order[k - 1]];
        let s_k1 = if k < n { s1_scores[s1_order[k]] } else { s_k };
        let delta_k = (s_k - s_k1) / (sigma + self.config.eps);
        let kendall = top_k_kendall_agreement(candidates, &s1_order, k);

        // Level 1: Query-level early exit
        if delta_k >= self.config.tau_query && kendall >= self.config.rho_min {
            let ranked: Vec<RankedCandidate> = s1_order
                .into_iter()
                .map(|i| RankedCandidate {
                    doc_id: candidates[i].doc_id.clone(),
                    final_score: s1_scores[i],
                    stage0_score: candidates[i].stage0_score,
                    stage1_score: s1_scores[i],
                    stage2_score: None,
                    escalated_to_stage2: false,
                })
                .collect();
            return RerankOutput {
                query_id: query.query_id.clone(),
                ranked,
                trace: CascadeTrace {
                    route: CascadeRoute::QueryEarlyExit,
                    delta_k,
                    stage1_std: sigma,
                    kendall_top_k: kendall,
                    total_candidates: n,
                    stage1_evaluated: s1_eval,
                    stage2_evaluated: 0,
                    high_confidence_top: k,
                    low_confidence_tail: n.saturating_sub(k),
                },
            };
        }

        // Level 2: Candidate-band selective escalation around rank k
        let band_lo = if self.config.w_low == f32::INFINITY {
            f32::NEG_INFINITY
        } else {
            s_k - self.config.w_low * sigma
        };
        let band_hi = if self.config.w_high == f32::INFINITY {
            f32::INFINITY
        } else {
            s_k + self.config.w_high * sigma
        };

        let mut high_top: Vec<usize> = Vec::new();
        let mut band: Vec<usize> = Vec::new();
        let mut low_tail: Vec<usize> = Vec::new();
        for &idx in &s1_order {
            let s = s1_scores[idx];
            if s > band_hi {
                high_top.push(idx);
            } else if s < band_lo {
                low_tail.push(idx);
            } else {
                band.push(idx);
            }
        }

        let stage2_count = band.len();
        let route = if stage2_count == n {
            CascadeRoute::FullStage2
        } else {
            CascadeRoute::BandSelectiveEscalation
        };

        let mut s2_map: Vec<Option<f32>> = vec![None; n];
        if !band.is_empty() {
            let prepared = self.stage2.prepare_query(query);
            let mut scratch = CrossScratch::default();
            for &idx in &band {
                let bmat =
                    token_bank.and_then(|b| candidates[idx].bank_index.map(|bi| &b.docs[bi]));
                let s2 = self.stage2.score_candidate_with_scratch(
                    query,
                    &prepared,
                    &candidates[idx],
                    bmat,
                    &mut scratch,
                );
                s2_map[idx] = Some(s2);
            }
            band.sort_by(|&a, &b| {
                s2_map[b]
                    .unwrap_or(f32::NEG_INFINITY)
                    .total_cmp(&s2_map[a].unwrap_or(f32::NEG_INFINITY))
                    .then_with(|| candidates[a].doc_id.cmp(&candidates[b].doc_id))
            });
        }

        // Reconstruct globally ordered list: HighConfidenceTop > EscalatedBand(Stage 2) > LowConfidenceTail
        // Map band scores monotonically into a strictly ordered score range if high/low tiers exist.
        let mut ranked = Vec::with_capacity(n);
        if high_top.is_empty() && low_tail.is_empty() {
            // Exact Stage 2 scores when full pool was escalated
            for &idx in &band {
                let s2 = s2_map[idx].unwrap_or(0.0);
                ranked.push(RankedCandidate {
                    doc_id: candidates[idx].doc_id.clone(),
                    final_score: s2,
                    stage0_score: candidates[idx].stage0_score,
                    stage1_score: s1_scores[idx],
                    stage2_score: Some(s2),
                    escalated_to_stage2: true,
                });
            }
        } else {
            let s2_min = band
                .iter()
                .filter_map(|&i| s2_map[i])
                .fold(f32::INFINITY, f32::min);
            let s2_max = band
                .iter()
                .filter_map(|&i| s2_map[i])
                .fold(f32::NEG_INFINITY, f32::max);
            let s2_span = (s2_max - s2_min).max(1e-6);

            let top_floor = if !band.is_empty() {
                band.iter()
                    .map(|&i| s1_scores[i])
                    .fold(f32::NEG_INFINITY, f32::max)
            } else {
                s_k
            };
            let tail_ceil = if !band.is_empty() {
                band.iter()
                    .map(|&i| s1_scores[i])
                    .fold(f32::INFINITY, f32::min)
            } else {
                s_k
            };
            let slot_hi = high_top
                .last()
                .map_or(top_floor + 1.0, |&i| s1_scores[i] - 1e-4);
            let slot_lo = low_tail
                .first()
                .map_or(tail_ceil - 1.0, |&i| s1_scores[i] + 1e-4);
            let slot_span = (slot_hi - slot_lo).max(1e-4);

            for &idx in &high_top {
                ranked.push(RankedCandidate {
                    doc_id: candidates[idx].doc_id.clone(),
                    final_score: s1_scores[idx],
                    stage0_score: candidates[idx].stage0_score,
                    stage1_score: s1_scores[idx],
                    stage2_score: None,
                    escalated_to_stage2: false,
                });
            }
            for &idx in &band {
                let s2 = s2_map[idx].unwrap_or(0.0);
                let norm = (s2 - s2_min) / s2_span;
                let mapped = slot_lo + norm * slot_span;
                ranked.push(RankedCandidate {
                    doc_id: candidates[idx].doc_id.clone(),
                    final_score: mapped,
                    stage0_score: candidates[idx].stage0_score,
                    stage1_score: s1_scores[idx],
                    stage2_score: Some(s2),
                    escalated_to_stage2: true,
                });
            }
            for &idx in &low_tail {
                ranked.push(RankedCandidate {
                    doc_id: candidates[idx].doc_id.clone(),
                    final_score: s1_scores[idx],
                    stage0_score: candidates[idx].stage0_score,
                    stage1_score: s1_scores[idx],
                    stage2_score: None,
                    escalated_to_stage2: false,
                });
            }
        }

        RerankOutput {
            query_id: query.query_id.clone(),
            ranked,
            trace: CascadeTrace {
                route,
                delta_k,
                stage1_std: sigma,
                kendall_top_k: kendall,
                total_candidates: n,
                stage1_evaluated: s1_eval,
                stage2_evaluated: stage2_count,
                high_confidence_top: high_top.len(),
                low_confidence_tail: low_tail.len(),
            },
        }
    }
}

/// Compute top-k Kendall rank-order agreement in `[-1, +1]` between Stage 0 rank and Stage 1 order
/// over the top-`k` Stage 1 candidates.
pub fn top_k_kendall_agreement(candidates: &[CandidateDoc], s1_order: &[usize], k: usize) -> f32 {
    let m = k.min(s1_order.len());
    if m <= 1 {
        return 1.0;
    }
    let mut concordant = 0i32;
    let mut discordant = 0i32;
    for a in 0..m {
        let ra = candidates[s1_order[a]].stage0_rank;
        for b in (a + 1)..m {
            let rb = candidates[s1_order[b]].stage0_rank;
            if ra < rb {
                concordant += 1;
            } else if ra > rb {
                discordant += 1;
            }
        }
    }
    let total = (concordant + discordant).max(1) as f32;
    (concordant - discordant) as f32 / total
}
