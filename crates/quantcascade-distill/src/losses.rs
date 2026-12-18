//! Exact analytical distillation loss functions and gradients `dL / ds`.
//!
//! Implements:
//! - **MarginMSE** (Hofstätter et al., arXiv:2010.02666, 2020)
//! - **Listwise KL($\tau$)** (temperature-scaled softmax KL divergence)
//! - **Pairwise Hinge** (margin ranking loss)
//! - **Pointwise BCE** (binary cross-entropy baseline `B0`)

use serde::{Deserialize, Serialize};

/// Distillation training objective.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DistillationLoss {
    /// Hofstätter et al. (2020): MSE on pairwise score margins `(s_i - s_j) - (t_i - t_j)`.
    MarginMse {
        /// Minimum teacher margin `t_i - t_j` to form an informative pair (default `0.02`).
        min_teacher_gap: f32,
    },
    /// Temperature-scaled listwise KL divergence: `tau^2 * KL(softmax(t/tau) || softmax(s/tau))`.
    ListwiseKl { temperature: f32 },
    /// Pairwise hinge loss: `mean max(0, margin - (s_pos - s_neg))`.
    PairwiseHinge { margin: f32 },
    /// Pointwise binary cross-entropy against binary relevance labels `y in {0, 1}`.
    PointwiseBce,
}

impl DistillationLoss {
    pub fn name(&self) -> &'static str {
        match self {
            Self::MarginMse { .. } => "margin_mse",
            Self::ListwiseKl { .. } => "listwise_kl",
            Self::PairwiseHinge { .. } => "pairwise_hinge",
            Self::PointwiseBce => "bce",
        }
    }

    pub fn from_name(name: &str, kl_temperature: f32, hinge_margin: f32) -> Option<Self> {
        match name {
            "margin_mse" => Some(Self::MarginMse {
                min_teacher_gap: 0.02,
            }),
            "listwise_kl" => Some(Self::ListwiseKl {
                temperature: kl_temperature,
            }),
            "pairwise_hinge" => Some(Self::PairwiseHinge {
                margin: hinge_margin,
            }),
            "bce" | "pointwise_bce" => Some(Self::PointwiseBce),
            _ => None,
        }
    }

    /// Compute `(scalar_loss, grad_wrt_student_logits)` for one query's candidate list.
    pub fn loss_and_grad(
        &self,
        student_scores: &[f32],
        teacher_scores: &[f32],
        binary_labels: &[f32],
    ) -> (f32, Vec<f32>) {
        debug_assert_eq!(student_scores.len(), teacher_scores.len());
        debug_assert_eq!(student_scores.len(), binary_labels.len());
        let n = student_scores.len();
        if n == 0 {
            return (0.0, Vec::new());
        }

        match *self {
            Self::MarginMse { min_teacher_gap } => {
                margin_mse_loss_and_grad(student_scores, teacher_scores, min_teacher_gap)
            }
            Self::ListwiseKl { temperature } => {
                listwise_kl_loss_and_grad(student_scores, teacher_scores, temperature)
            }
            Self::PairwiseHinge { margin } => {
                pairwise_hinge_loss_and_grad(student_scores, teacher_scores, binary_labels, margin)
            }
            Self::PointwiseBce => pointwise_bce_loss_and_grad(student_scores, binary_labels),
        }
    }
}

/// Hofstätter et al. (2020) Margin-MSE loss with scale normalization and top-rank anchoring.
///
/// Raw neural cross-encoder logits (e.g. `ms-marco-MiniLM-L-6-v2` in `[-11.3, +8.9]`) have
/// standard deviation `~3.5` and `>85%` irrelevant-vs-irrelevant tail pairs. Normalizing by
/// `sigma_t = max(std(teacher), 1.0)` preserves all pairwise margin ratios while keeping
/// gradients `O(1)`, and anchoring each ordered pair `(i, j)` (`t_i > t_j`) by teacher
/// top-rank prominence `p_i = softmax((t / sigma_t) / 1.5)_i` focuses capacity on top-k
/// ranking margins while preserving an exact analytical gradient w.r.t. `student`.
pub fn margin_mse_loss_and_grad(
    student: &[f32],
    teacher: &[f32],
    min_teacher_gap: f32,
) -> (f32, Vec<f32>) {
    let n = student.len();
    let mut grads = vec![0.0f32; n];
    if n < 2 {
        return (0.0, grads);
    }

    // Per-query scale normalization (no-op when std(teacher) <= 1.0; stabilizes wide neural logits)
    let mean_t = teacher.iter().copied().sum::<f32>() / (n as f32);
    let var_t = teacher
        .iter()
        .map(|&t| {
            let d = t - mean_t;
            d * d
        })
        .sum::<f32>()
        / (n as f32);
    let scale_t = var_t.sqrt().max(1.0);
    let inv_scale = scale_t.recip();
    let t_norm: Vec<f32> = teacher.iter().map(|&t| t * inv_scale).collect();

    // Teacher-only top-rank prominence weights p_i = softmax(t_norm / 1.5)
    let (p_top, _) = softmax_and_log(&t_norm, 1.0 / 1.5);

    let mut sum_sq = 0.0f64;
    let mut weight_sum = 0.0f64;

    for i in 0..n {
        let wi = f64::from(p_top[i]);
        for j in 0..n {
            if i == j {
                continue;
            }
            if teacher[i] - teacher[j] > min_teacher_gap {
                let t_margin = t_norm[i] - t_norm[j];
                let s_margin = student[i] - student[j];
                let diff = s_margin - t_margin;
                sum_sq += wi * f64::from(diff) * f64::from(diff);
                let g = (2.0 * wi * f64::from(diff)) as f32;
                grads[i] += g;
                grads[j] -= g;
                weight_sum += wi;
            }
        }
    }

    if weight_sum <= 1e-12 {
        return (0.0, grads);
    }
    let inv = (1.0 / weight_sum) as f32;
    for g in &mut grads {
        *g *= inv;
    }
    ((sum_sq / weight_sum) as f32, grads)
}

/// Temperature-scaled Listwise KL-divergence `tau^2 * KL(softmax(t/tau) || softmax(s/tau))`.
pub fn listwise_kl_loss_and_grad(
    student: &[f32],
    teacher: &[f32],
    temperature: f32,
) -> (f32, Vec<f32>) {
    let tau = temperature.max(1e-3);
    let inv_tau = tau.recip();
    let (p_t, log_p_t) = softmax_and_log(teacher, inv_tau);
    let (p_s, log_p_s) = softmax_and_log(student, inv_tau);

    let mut kl = 0.0f64;
    let mut grads = vec![0.0f32; student.len()];
    for i in 0..student.len() {
        if p_t[i] > 1e-12 {
            kl += f64::from(p_t[i]) * f64::from(log_p_t[i] - log_p_s[i]);
        }
        grads[i] = tau * (p_s[i] - p_t[i]);
    }
    let loss = (kl * f64::from(tau) * f64::from(tau)) as f32;
    (loss.max(0.0), grads)
}

/// Pairwise Hinge ranking loss using graded/binary labels (falling back to teacher order if ties).
pub fn pairwise_hinge_loss_and_grad(
    student: &[f32],
    teacher: &[f32],
    labels: &[f32],
    margin: f32,
) -> (f32, Vec<f32>) {
    let n = student.len();
    let mut grads = vec![0.0f32; n];
    let mut loss_sum = 0.0f64;
    let mut pair_count = 0usize;

    let has_label_contrast = labels.iter().any(|&y| y > 0.0) && labels.iter().any(|&y| y <= 0.0);

    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let preferred = if has_label_contrast {
                labels[i] > labels[j]
            } else {
                teacher[i] - teacher[j] > 0.25
            };
            if preferred {
                pair_count += 1;
                let viol = margin - (student[i] - student[j]);
                if viol > 0.0 {
                    loss_sum += f64::from(viol);
                    grads[i] -= 1.0;
                    grads[j] += 1.0;
                }
            }
        }
    }

    if pair_count == 0 {
        return (0.0, grads);
    }
    let inv = 1.0 / (pair_count as f32);
    for g in &mut grads {
        *g *= inv;
    }
    ((loss_sum / (pair_count as f64)) as f32, grads)
}

/// Pointwise binary cross-entropy loss against binary relevance labels `y in {0, 1}`.
pub fn pointwise_bce_loss_and_grad(student: &[f32], labels: &[f32]) -> (f32, Vec<f32>) {
    let n = student.len();
    let inv_n = 1.0 / (n as f32);
    let mut loss_sum = 0.0f64;
    let mut grads = vec![0.0f32; n];

    for i in 0..n {
        let s = student[i];
        let y = if labels[i] > 0.0 { 1.0f32 } else { 0.0f32 };
        // Stable BCE: max(s, 0) - s * y + ln(1 + exp(-|s|))
        let l = s.max(0.0) - s * y + (-s.abs()).exp().ln_1p();
        loss_sum += f64::from(l);
        let p = if s >= 0.0 {
            1.0 / (1.0 + (-s).exp())
        } else {
            let e = s.exp();
            e / (1.0 + e)
        };
        grads[i] = (p - y) * inv_n;
    }

    ((loss_sum / (n as f64)) as f32, grads)
}

fn softmax_and_log(scores: &[f32], inv_tau: f32) -> (Vec<f32>, Vec<f32>) {
    let mut max_v = f32::NEG_INFINITY;
    for &s in scores {
        let v = s * inv_tau;
        if v > max_v {
            max_v = v;
        }
    }
    let mut exps = Vec::with_capacity(scores.len());
    let mut sum = 0.0f32;
    for &s in scores {
        let e = (s * inv_tau - max_v).exp();
        exps.push(e);
        sum += e;
    }
    let lse = max_v + sum.ln();
    let inv_sum = sum.recip();
    let probs: Vec<f32> = exps.into_iter().map(|e| e * inv_sum).collect();
    let log_probs: Vec<f32> = scores.iter().map(|&s| s * inv_tau - lse).collect();
    (probs, log_probs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_distillation_losses_match_finite_difference_gradients() {
        let student = [1.2f32, -0.4, 0.7, -1.1, 0.15];
        let teacher = [2.4f32, 0.5, 1.3, -0.8, -0.2];
        let labels = [1.0f32, 0.0, 1.0, 0.0, 0.0];
        let eps = 1e-3f32;

        let losses = [
            DistillationLoss::MarginMse {
                min_teacher_gap: 0.02,
            },
            DistillationLoss::ListwiseKl { temperature: 2.0 },
            DistillationLoss::PairwiseHinge { margin: 1.5 },
            DistillationLoss::PointwiseBce,
        ];

        for loss in losses {
            let (base_l, grads) = loss.loss_and_grad(&student, &teacher, &labels);
            assert!(base_l >= 0.0 && base_l.is_finite());
            for i in 0..student.len() {
                let mut sp = student;
                sp[i] += eps;
                let (lp, _) = loss.loss_and_grad(&sp, &teacher, &labels);
                let mut sm = student;
                sm[i] -= eps;
                let (lm, _) = loss.loss_and_grad(&sm, &teacher, &labels);
                let num = (lp - lm) / (2.0 * eps);
                assert!(
                    (num - grads[i]).abs() < 2e-3,
                    "loss={} idx={i}: analytical={} vs numerical={num}",
                    loss.name(),
                    grads[i]
                );
            }
        }
    }
}
