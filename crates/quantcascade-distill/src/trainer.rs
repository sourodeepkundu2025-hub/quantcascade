//! Pure-Rust deterministic teacher-to-student distillation trainer and `.qcr` exporter.
//!
//! Uses parallel minibatch gradient computation via `rayon` followed by deterministic
//! index-ordered gradient reduction so resulting weights and `.qcr` `logical_hash`
//! are bit-for-bit invariant to thread scheduling.

use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use quantcascade_core::checkpoint::{QcrCheckpoint, QcrHeader};
use quantcascade_core::cross_reranker::{CrossRerankerFp32, CrossRerankerGrads, SmoothQuantStats};
use quantcascade_core::quant::QuantConfig;
use quantcascade_core::tokenizer::splitmix64;
use quantcascade_core::types::{CandidateDoc, ModelBackend, ModelConfig, QueryTokens};
use quantcascade_core::Result;

use crate::losses::DistillationLoss;
use crate::optim::{AdamW, AdamWConfig};

/// One training query pool with teacher relevance scores and ground-truth binary/graded labels.
#[derive(Debug, Clone)]
pub struct DistillPool {
    pub query: QueryTokens,
    pub candidates: Vec<CandidateDoc>,
    pub teacher_scores: Vec<f32>,
    pub labels: Vec<f32>,
}

/// Training hyperparameters for [`DistillationTrainer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainConfig {
    pub loss: DistillationLoss,
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f32,
    pub min_learning_rate: f32,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
    pub seed: u64,
    pub model_backend: ModelBackend,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            loss: DistillationLoss::MarginMse {
                min_teacher_gap: 0.02,
            },
            epochs: 12,
            batch_size: 8,
            learning_rate: 4e-3,
            min_learning_rate: 2e-4,
            weight_decay: 1e-4,
            grad_clip_norm: 2.0,
            seed: 42,
            model_backend: ModelBackend::DeterministicLocal,
        }
    }
}

/// Epoch-level training history record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpochMetric {
    pub epoch: usize,
    pub mean_loss: f32,
    pub lr: f32,
}

/// Full output of a distillation training run.
#[derive(Debug, Clone)]
pub struct TrainOutput {
    pub model: CrossRerankerFp32,
    pub smoothquant_stats: SmoothQuantStats,
    pub history: Vec<EpochMetric>,
}

/// Pure-Rust cross-architecture distillation trainer.
pub struct DistillationTrainer;

impl DistillationTrainer {
    /// Train a fresh student [`CrossRerankerFp32`] deterministically from `train_pools`.
    pub fn train(
        model_cfg: ModelConfig,
        train_cfg: &TrainConfig,
        train_pools: &[DistillPool],
    ) -> Result<TrainOutput> {
        let mut model = CrossRerankerFp32::init_deterministic(model_cfg.clone(), train_cfg.seed)?;
        let num_pools = train_pools.len();
        let batch_size = train_cfg.batch_size.max(1);
        let steps_per_epoch = num_pools.div_ceil(batch_size).max(1);
        let total_steps = steps_per_epoch * train_cfg.epochs.max(1);
        let warmup_steps = (total_steps / 12).min(12);

        let mut optim = AdamW::new(
            &model_cfg,
            AdamWConfig {
                lr: train_cfg.learning_rate,
                min_lr: train_cfg.min_learning_rate,
                weight_decay: train_cfg.weight_decay,
                grad_clip_norm: train_cfg.grad_clip_norm,
                total_steps,
                warmup_steps,
                ..AdamWConfig::default()
            },
        );

        let mut history = Vec::with_capacity(train_cfg.epochs);
        let mut indices: Vec<usize> = (0..num_pools).collect();

        for epoch in 0..train_cfg.epochs {
            deterministic_shuffle(&mut indices, train_cfg.seed ^ ((epoch as u64 + 1) * 0x9E37));
            let mut epoch_loss = 0.0f64;
            let mut seen = 0usize;
            let mut last_lr = train_cfg.learning_rate;

            for batch_ids in indices.chunks(batch_size) {
                // Parallel forward + analytical backward per query in the minibatch
                let per_query: Vec<(f32, CrossRerankerGrads)> = batch_ids
                    .par_iter()
                    .map(|&pid| {
                        let pool = &train_pools[pid];
                        let caches: Vec<_> = pool
                            .candidates
                            .iter()
                            .map(|doc| model.forward_with_cache(&pool.query, doc))
                            .collect();
                        let student_scores: Vec<f32> = caches.iter().map(|c| c.logit).collect();
                        let (loss, d_logits) = train_cfg.loss.loss_and_grad(
                            &student_scores,
                            &pool.teacher_scores,
                            &pool.labels,
                        );
                        let mut q_grads = CrossRerankerGrads::zeros(&model.config);
                        for ((doc, cache), &d_l) in pool
                            .candidates
                            .iter()
                            .zip(caches.iter())
                            .zip(d_logits.iter())
                        {
                            model.backward(&pool.query, doc, cache, d_l, &mut q_grads);
                        }
                        (loss, q_grads)
                    })
                    .collect();

                // Deterministic index-ordered reduction (thread-schedule invariant!)
                let mut batch_grads = CrossRerankerGrads::zeros(&model.config);
                for (loss, g) in &per_query {
                    epoch_loss += f64::from(*loss);
                    batch_grads.add_assign(g);
                    seen += 1;
                }
                batch_grads.scale(1.0 / (per_query.len().max(1) as f32));
                last_lr = optim.step(&mut model, &mut batch_grads);
            }

            history.push(EpochMetric {
                epoch: epoch + 1,
                mean_loss: (epoch_loss / (seen.max(1) as f64)) as f32,
                lr: last_lr,
            });
        }

        // Collect SmoothQuant channel-wise activation maxima deterministically
        let cal_slice: Vec<(QueryTokens, Vec<CandidateDoc>)> = train_pools
            .iter()
            .take(64)
            .map(|p| (p.query.clone(), p.candidates.clone()))
            .collect();
        let smoothquant_stats = model.collect_smoothquant_stats(&cal_slice);

        Ok(TrainOutput {
            model,
            smoothquant_stats,
            history,
        })
    }

    /// Quantize a trained student and export a deterministic `.qcr` checkpoint with SHA-256 `logical_hash`.
    pub fn export_checkpoint(
        trained: &TrainOutput,
        train_cfg: &TrainConfig,
        quant_cfg: QuantConfig,
        include_fp32_master: bool,
        output_path: Option<&Path>,
    ) -> Result<QcrCheckpoint> {
        let sq = quant_cfg
            .smoothquant_alpha
            .map(|_| &trained.smoothquant_stats);
        let quantized = trained.model.quantize(quant_cfg, sq)?;
        let header = QcrHeader {
            model_config: trained.model.config.clone(),
            quant_config: quant_cfg,
            model_backend: train_cfg.model_backend,
            loss_name: train_cfg.loss.name().to_string(),
            seed: train_cfg.seed,
            train_epochs: train_cfg.epochs,
            has_fp32_master: include_fp32_master,
        };
        let master = if include_fp32_master {
            Some(trained.model.clone())
        } else {
            None
        };
        let ckpt = QcrCheckpoint::build(header, quantized, master)?;
        if let Some(path) = output_path {
            ckpt.save_to_path(path)?;
        }
        Ok(ckpt)
    }
}

/// Deterministic Fisher-Yates shuffle driven by SplitMix64.
fn deterministic_shuffle(slice: &mut [usize], seed: u64) {
    let mut state = splitmix64(seed);
    for i in (1..slice.len()).rev() {
        state = splitmix64(state);
        let j = (state as usize) % (i + 1);
        slice.swap(i, j);
    }
}
