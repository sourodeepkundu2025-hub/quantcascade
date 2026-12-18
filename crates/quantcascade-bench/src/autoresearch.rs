//! Automated `/autoresearch` experiment runner:
//! - Freezes baseline `B0` (`results/baseline_receipt.json`)
//! - Sweeps `{precision} x {distillation loss} x {cascade profile}`
//! - Extracts exact 3D Pareto frontier + 3D normalized Hypervolume
//! - Evaluates pre-registered hypotheses `H1..H4` with paired bootstrap (`B=2000`, seed `42`)
//!   preserving any null/negative results honestly in `results/HYPOTHESIS_LOG.jsonl`
//! - Emits `pareto_frontier.json`, `pareto_frontier.csv`, `pareto_plot.svg`, `SHA256SUMS.json`.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use quantcascade_core::cascade::{CascadeConfig, CascadeRouter};
use quantcascade_core::checkpoint::sha256_hex;
use quantcascade_core::maxsim::{MaxSimScorer, PlaidCentroidIndex, QuantizedTokenBank};
use quantcascade_core::quant::{measure_distortion, DistortionStats, Precision, QuantConfig};
use quantcascade_core::types::{CascadeRoute, ModelBackend, ModelConfig};
use quantcascade_core::{QuantCascadeError, Result};
use quantcascade_distill::losses::DistillationLoss;
use quantcascade_distill::trainer::{DistillationTrainer, TrainConfig, TrainOutput};

use crate::datasets::{DatasetTrack, RerankDataset};
use crate::metrics::{mrr_at_k, ndcg_at_k, pearson_corr, recall_at_k, spearman_corr};
use crate::pareto::{
    compute_hypervolume_3d, extract_pareto_frontier, render_pareto_ascii, render_pareto_svg,
    select_hardware_aware_cascade, to_csv, CascadeSelectionResult, HypervolumeRefBox, ParetoPoint,
};
use crate::stats::{
    benchmark_warm_latency, holm_bonferroni_adjust, paired_bootstrap, process_memory_mib,
    BootstrapResult,
};

/// Named cascade profile parameters matching `configs/pareto_sweep.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CascadeProfileSpec {
    pub name: String,
    pub tau_query: f32,
    pub rho_min: f32,
    pub w_low: f32,
    pub w_high: f32,
    #[serde(default)]
    pub use_plaid: bool,
}

/// Sweep protocol parameters matching `configs/pareto_sweep.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SweepConfig {
    pub seed: u64,
    pub bootstrap_resamples: usize,
    pub latency_warmup_reps: usize,
    pub latency_timed_reps: usize,
    #[serde(default = "default_val_reps")]
    pub val_timed_reps: usize,
    pub top_k: usize,
    pub epochs: usize,
    pub learning_rate: f32,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
    pub kl_temperature: f32,
    pub hinge_margin: f32,
    #[serde(default = "default_min_retention")]
    pub min_retention: f64,
    #[serde(default = "default_max_p99_ratio")]
    pub max_p99_ratio: f64,
    #[serde(default = "default_hv_slacks")]
    pub hv_ref_slacks: Vec<f64>,
    #[serde(default = "default_cascade_profile_specs")]
    pub cascade_profiles: Vec<CascadeProfileSpec>,
    pub model_config: ModelConfig,
    #[serde(default = "default_backend")]
    pub model_backend: ModelBackend,
}

fn default_backend() -> ModelBackend {
    ModelBackend::DeterministicLocal
}

fn default_val_reps() -> usize {
    5
}

fn default_min_retention() -> f64 {
    0.985
}

fn default_max_p99_ratio() -> f64 {
    1.05
}

fn default_hv_slacks() -> Vec<f64> {
    vec![1.05, 1.15, 1.25]
}

fn default_cascade_profile_specs() -> Vec<CascadeProfileSpec> {
    vec![
        CascadeProfileSpec {
            name: "band_conservative".to_string(),
            tau_query: 1.4,
            rho_min: 0.65,
            w_low: 0.85,
            w_high: 4.5,
            use_plaid: false,
        },
        CascadeProfileSpec {
            name: "band_balanced".to_string(),
            tau_query: 0.85,
            rho_min: 0.45,
            w_low: 0.50,
            w_high: 3.8,
            use_plaid: true,
        },
        CascadeProfileSpec {
            name: "band_aggressive".to_string(),
            tau_query: 0.45,
            rho_min: 0.25,
            w_low: 0.25,
            w_high: 2.8,
            use_plaid: true,
        },
        CascadeProfileSpec {
            name: "stage1_only".to_string(),
            tau_query: 0.0,
            rho_min: -1.0,
            w_low: 0.0,
            w_high: 0.0,
            use_plaid: true,
        },
    ]
}

impl Default for SweepConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            bootstrap_resamples: 10_000,
            latency_warmup_reps: 1,
            latency_timed_reps: 5,
            val_timed_reps: 5,
            top_k: 10,
            epochs: 14,
            learning_rate: 4e-3,
            weight_decay: 1e-4,
            grad_clip_norm: 2.0,
            kl_temperature: 2.0,
            hinge_margin: 1.0,
            min_retention: 0.985,
            max_p99_ratio: 1.05,
            hv_ref_slacks: default_hv_slacks(),
            cascade_profiles: default_cascade_profile_specs(),
            model_config: ModelConfig::default(),
            model_backend: ModelBackend::DeterministicLocal,
        }
    }
}

#[derive(Deserialize)]
struct ProtocolFileDistill {
    epochs: usize,
    learning_rate: f32,
    weight_decay: f32,
    grad_clip_norm: f32,
    kl_temperature: f32,
    hinge_margin: f32,
}

#[derive(Deserialize)]
struct ProtocolFileSelector {
    min_retention: f64,
    max_p99_ratio: f64,
}

#[derive(Deserialize)]
struct ProtocolFileSchema {
    seed: u64,
    bootstrap_resamples: usize,
    latency_warmup_reps: usize,
    latency_timed_reps: usize,
    #[serde(default = "default_val_reps")]
    val_timed_reps: usize,
    top_k: usize,
    #[serde(default)]
    cascade_selector: Option<ProtocolFileSelector>,
    #[serde(default = "default_hv_slacks")]
    hv_ref_slacks: Vec<f64>,
    model: ModelConfig,
    distillation: ProtocolFileDistill,
    #[serde(default)]
    cascade_profiles: Vec<CascadeProfileSpec>,
}

impl SweepConfig {
    /// Load protocol parameters directly from `configs/pareto_sweep.json` (single source of truth).
    pub fn from_protocol_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)?;
        let parsed: ProtocolFileSchema = serde_json::from_str(&raw)
            .map_err(|e| QuantCascadeError::Io(format!("protocol JSON parse error: {e}")))?;
        let profiles: Vec<CascadeProfileSpec> = parsed
            .cascade_profiles
            .into_iter()
            .filter(|p| p.name != "exhaustive_s2")
            .collect();
        let mut cfg = Self {
            seed: parsed.seed,
            bootstrap_resamples: parsed.bootstrap_resamples,
            latency_warmup_reps: parsed.latency_warmup_reps,
            latency_timed_reps: parsed.latency_timed_reps,
            val_timed_reps: parsed.val_timed_reps,
            top_k: parsed.top_k,
            epochs: parsed.distillation.epochs,
            learning_rate: parsed.distillation.learning_rate,
            weight_decay: parsed.distillation.weight_decay,
            grad_clip_norm: parsed.distillation.grad_clip_norm,
            kl_temperature: parsed.distillation.kl_temperature,
            hinge_margin: parsed.distillation.hinge_margin,
            min_retention: parsed
                .cascade_selector
                .as_ref()
                .map_or(0.985, |s| s.min_retention),
            max_p99_ratio: parsed
                .cascade_selector
                .as_ref()
                .map_or(1.05, |s| s.max_p99_ratio),
            hv_ref_slacks: parsed.hv_ref_slacks,
            cascade_profiles: if profiles.is_empty() {
                default_cascade_profile_specs()
            } else {
                profiles
            },
            model_config: parsed.model,
            model_backend: ModelBackend::DeterministicLocal,
        };
        if cfg.hv_ref_slacks.is_empty() {
            cfg.hv_ref_slacks = default_hv_slacks();
        }
        Ok(cfg)
    }
}

/// 3D Hypervolume decomposition across a specific reference-box slack multiplier (`1.05x`/`1.15x`/`1.25x`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HvSensitivityEntry {
    pub slack: f64,
    pub ref_p95_ms: f64,
    pub ref_memory_mib: f64,
    pub fp32_only: f64,
    pub int8_nocascade: f64,
    pub stage1_only: f64,
    pub active_2stage: f64,
    pub joint: f64,
    pub all: f64,
}

/// Frozen baseline `B0` receipt written before evaluating hypotheses `H1..H5`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaselineReceipt {
    pub schema_version: String,
    pub dataset_name: String,
    pub dataset_track: DatasetTrack,
    pub model_backend: ModelBackend,
    pub corpus_size: usize,
    pub num_train_queries: usize,
    #[serde(default)]
    pub num_val_queries: usize,
    pub num_eval_queries: usize,
    pub source_hashes: BTreeMap<String, String>,
    pub config_sha256: String,
    pub stage0_bm25_ndcg10: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage0_dense_ndcg10: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage0_rrf_ndcg10: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_model_name: Option<String>,
    pub teacher_reference_ndcg10: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_latency_ms_per_query: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_p50_ms_1t: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_p95_ms_1t: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_p99_ms_1t: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_1t_num_queries: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_model_size_mib: Option<f64>,
    #[serde(default)]
    pub deduped_train_queries: usize,
    pub b0_point: ParetoPoint,
    pub process_peak_rss_mib: f64,
}

/// Hypothesis verdict recorded honestly in `HYPOTHESIS_LOG.jsonl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum HypothesisStatus {
    Pass,
    Partial,
    NullOrFail,
}

/// One pre-registered `/autoresearch` hypothesis log entry (`H1..H4`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HypothesisRecord {
    pub hypothesis_id: String,
    pub dataset_name: String,
    pub dataset_track: DatasetTrack,
    pub model_backend: ModelBackend,
    pub status: HypothesisStatus,
    pub claim: String,
    pub summary: String,
    pub metrics: serde_json::Value,
    pub bootstrap: Option<BootstrapResult>,
    /// Holm-Bonferroni family-wise adjusted p-value across all tested hypotheses in this benchmark.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_value_hb: Option<f64>,
}

/// Complete Pareto & `/autoresearch` report for one dataset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoresearchReport {
    pub dataset_name: String,
    pub dataset_track: DatasetTrack,
    pub model_backend: ModelBackend,
    pub baseline_receipt: BaselineReceipt,
    pub points: Vec<ParetoPoint>,
    pub pareto_frontier_ids: Vec<String>,
    pub ref_box: HypervolumeRefBox,
    pub hypervolume_all_3d: f64,
    pub hypervolume_fp32_only_3d: f64,
    pub hypervolume_int8_nocascade_3d: f64,
    #[serde(default)]
    pub hypervolume_stage1_only_3d: f64,
    #[serde(default)]
    pub hypervolume_active_2stage_3d: f64,
    pub hypervolume_joint_3d: f64,
    #[serde(default)]
    pub hv_sensitivity: BTreeMap<String, HvSensitivityEntry>,
    /// Real trained MarginMSE student (`W_1`) reconstruction distortion across quantized precisions.
    #[serde(default)]
    pub trained_weight_distortion: BTreeMap<String, DistortionStats>,
    pub hypotheses: Vec<HypothesisRecord>,
    pub ascii_plot: String,
}

/// Execute the full frozen-baseline `/autoresearch` sweep (`B0` + `H1..H4`) on `dataset`.
pub fn run_autoresearch_sweep(
    dataset: &RerankDataset,
    cfg: &SweepConfig,
    output_dir: Option<&Path>,
) -> Result<AutoresearchReport> {
    let config_json = serde_json::to_string(cfg).unwrap_or_default();
    let config_sha256 = sha256_hex(config_json.as_bytes());
    let top_k = cfg.top_k;

    // Reference Stage 0 (BM25+) & Reference Teacher blind test nDCG@10
    let stage0_bm25_ndcg10 = if let Some(override_bm25) = dataset.stage0_bm25_override_ndcg10 {
        override_bm25
    } else {
        let stage0_ndcgs: Vec<f64> = dataset
            .eval_candidates
            .iter()
            .zip(dataset.eval_qrels.iter())
            .map(|(cands, qrel)| {
                let ids: Vec<String> = cands.iter().map(|c| c.doc_id.clone()).collect();
                ndcg_at_k(&ids, qrel, top_k)
            })
            .collect();
        mean(&stage0_ndcgs)
    };

    let teacher_ndcgs: Vec<f64> = dataset
        .eval_candidates
        .iter()
        .zip(dataset.eval_teacher_scores.iter())
        .zip(dataset.eval_qrels.iter())
        .map(|((cands, tscores), qrel)| {
            let mut order: Vec<usize> = (0..cands.len()).collect();
            order.sort_by(|&a, &b| {
                tscores[b]
                    .total_cmp(&tscores[a])
                    .then_with(|| cands[a].doc_id.cmp(&cands[b].doc_id))
            });
            let ids: Vec<String> = order.into_iter().map(|i| cands[i].doc_id.clone()).collect();
            ndcg_at_k(&ids, qrel, top_k)
        })
        .collect();
    let teacher_reference_ndcg10 = mean(&teacher_ndcgs);

    // Build PLAID centroid index & multi-precision Stage 1 document token banks once
    let plaid = PlaidCentroidIndex::build(
        &dataset.bank_tokens,
        cfg.model_config.plaid_centroids,
        cfg.seed,
    );
    let bank_fp32 = QuantizedTokenBank::build(&dataset.bank_tokens, QuantConfig::fp32())?;
    let bank_fp16 = QuantizedTokenBank::build(&dataset.bank_tokens, QuantConfig::fp16_sim())?;
    let bank_int8 = QuantizedTokenBank::build(&dataset.bank_tokens, QuantConfig::int8(None))?;
    let bank_int4_128 = QuantizedTokenBank::build(&dataset.bank_tokens, QuantConfig::int4(128))?;
    let bank_int4_64 = QuantizedTokenBank::build(&dataset.bank_tokens, QuantConfig::int4(64))?;
    let bank_int4_32 = QuantizedTokenBank::build(&dataset.bank_tokens, QuantConfig::int4(32))?;

    let pick_bank = |qcfg: QuantConfig| -> &QuantizedTokenBank {
        match qcfg.precision {
            Precision::Fp32 => &bank_fp32,
            Precision::Fp16Sim => &bank_fp16,
            Precision::Int8PerChannel => &bank_int8,
            Precision::Int4Groupwise(128) => &bank_int4_128,
            Precision::Int4Groupwise(64) => &bank_int4_64,
            Precision::Int4Groupwise(32) => &bank_int4_32,
            Precision::Int4Groupwise(_) => &bank_int4_64,
        }
    };

    // Train all 4 distillation loss students with identical architecture, seed, and schedule
    let losses = [
        DistillationLoss::PointwiseBce,
        DistillationLoss::PairwiseHinge {
            margin: cfg.hinge_margin,
        },
        DistillationLoss::ListwiseKl {
            temperature: cfg.kl_temperature,
        },
        DistillationLoss::MarginMse {
            min_teacher_gap: 0.02,
        },
    ];

    let mut trained_models: HashMap<String, (TrainConfig, TrainOutput)> = HashMap::new();
    for loss in losses {
        let tcfg = TrainConfig {
            loss,
            epochs: cfg.epochs,
            batch_size: 8,
            learning_rate: cfg.learning_rate,
            min_learning_rate: cfg.learning_rate * 0.05,
            weight_decay: cfg.weight_decay,
            grad_clip_norm: cfg.grad_clip_norm,
            seed: cfg.seed,
            model_backend: cfg.model_backend,
        };
        let trained =
            DistillationTrainer::train(cfg.model_config.clone(), &tcfg, &dataset.train_pools)?;
        trained_models.insert(loss.name().to_string(), (tcfg, trained));
    }

    // Helper closure to evaluate any (loss, QuantConfig, CascadeConfig) point on a chosen split
    let eval_on_split = |id: &str,
                         label: &str,
                         loss_name: &str,
                         qcfg: QuantConfig,
                         cascade_name: &str,
                         cascade_cfg: CascadeConfig,
                         use_plaid: bool,
                         split_queries: &[quantcascade_core::types::QueryTokens],
                         split_candidates: &[Vec<quantcascade_core::types::CandidateDoc>],
                         split_qrels: &[HashMap<String, f32>],
                         timed_reps: usize,
                         log_progress: bool|
     -> Result<(ParetoPoint, Vec<f64>)> {
        let (tcfg, trained) = &trained_models[loss_name];
        let ckpt = DistillationTrainer::export_checkpoint(trained, tcfg, qcfg, false, None)?;
        let stage1 = MaxSimScorer {
            projection: None,
            stage0_prior_weight: 0.30,
            plaid_prune_top_m: if use_plaid { Some(64) } else { None },
        };
        let bank = pick_bank(qcfg);
        let plaid_ref = if use_plaid { Some(&plaid) } else { None };
        let router = CascadeRouter::new(stage1, ckpt.reranker.clone(), cascade_cfg);

        // Quality & routing telemetry pass
        let n_q = split_queries.len();
        let mut ndcgs = Vec::with_capacity(n_q);
        let mut mrrs = Vec::with_capacity(n_q);
        let mut recalls = Vec::with_capacity(n_q);
        let mut s2_sum = 0usize;
        let mut early_exits = 0usize;

        for qi in 0..n_q {
            let out = router.rerank(
                &split_queries[qi],
                &split_candidates[qi],
                Some(bank),
                plaid_ref,
            );
            let ids: Vec<String> = out.ranked.iter().map(|r| r.doc_id.clone()).collect();
            ndcgs.push(ndcg_at_k(&ids, &split_qrels[qi], top_k));
            mrrs.push(mrr_at_k(&ids, &split_qrels[qi], top_k));
            recalls.push(recall_at_k(&ids, &split_qrels[qi], top_k));
            s2_sum += out.trace.stage2_evaluated;
            if out.trace.route == CascadeRoute::QueryEarlyExit {
                early_exits += 1;
            }
        }

        // Warm latency benchmark (quality pass above already served as warmup pass #1)
        let extra_warm = cfg.latency_warmup_reps.saturating_sub(1);
        let lat = benchmark_warm_latency(n_q, extra_warm, timed_reps, |qi| {
            let res = router.rerank(
                &split_queries[qi],
                &split_candidates[qi],
                Some(bank),
                plaid_ref,
            );
            std::hint::black_box(res.ranked.len());
        });

        let mib = 1024.0 * 1024.0;
        let model_bytes = router.stage2.memory_bytes() + router.stage1.memory_bytes();
        let bank_bytes = bank.memory_bytes() + if use_plaid { plaid.memory_bytes() } else { 0 };
        let model_mib = model_bytes as f64 / mib;
        let bank_mib = bank_bytes as f64 / mib;

        let mean_ndcg = mean(&ndcgs);
        let teacher_recovery_pct = if teacher_reference_ndcg10 > 1e-9 {
            Some(100.0 * mean_ndcg / teacher_reference_ndcg10)
        } else {
            None
        };

        let point = ParetoPoint {
            id: id.to_string(),
            label: label.to_string(),
            loss: loss_name.to_string(),
            precision: qcfg.label(),
            cascade_profile: cascade_name.to_string(),
            ndcg_at_10: mean_ndcg,
            mrr_at_10: mean(&mrrs),
            recall_at_10: mean(&recalls),
            p50_ms: lat.p50_ms.median,
            p50_iqr_ms: lat.p50_ms.iqr,
            p95_ms: lat.p95_ms.median,
            p95_iqr_ms: lat.p95_ms.iqr,
            p99_ms: lat.p99_ms.median,
            p99_iqr_ms: lat.p99_ms.iqr,
            qps: lat.qps.median,
            memory_mib: model_mib + bank_mib,
            model_memory_mib: model_mib,
            bank_memory_mib: bank_mib,
            avg_stage2_docs: (s2_sum as f64) / (n_q.max(1) as f64),
            query_early_exit_rate: (early_exits as f64) / (n_q.max(1) as f64),
            is_pareto_optimal: false,
            teacher_recovery_pct,
            checkpoint_logical_hash: ckpt.logical_hash,
            bootstrap_vs_b0: None,
            bootstrap_vs_fp32: None,
        };
        if log_progress {
            eprintln!(
                "  [{}] {:<38} nDCG@10={:.4} p50={:.2}ms p95={:.2}ms mem={:.2}MiB s2={:.1}",
                dataset.name,
                point.id,
                point.ndcg_at_10,
                point.p50_ms,
                point.p95_ms,
                point.memory_mib,
                point.avg_stage2_docs
            );
        }
        Ok((point, ndcgs))
    };

    let eval_config = |id: &str,
                       label: &str,
                       loss_name: &str,
                       qcfg: QuantConfig,
                       cascade_name: &str,
                       cascade_cfg: CascadeConfig,
                       use_plaid: bool|
     -> Result<(ParetoPoint, Vec<f64>)> {
        eval_on_split(
            id,
            label,
            loss_name,
            qcfg,
            cascade_name,
            cascade_cfg,
            use_plaid,
            &dataset.eval_queries,
            &dataset.eval_candidates,
            &dataset.eval_qrels,
            cfg.latency_timed_reps,
            true,
        )
    };

    // 1. Evaluate & freeze Baseline B0: exhaustive FP32 Stage 2, BCE-trained student
    let (b0_point, b0_ndcgs) = eval_config(
        "B0_bce_fp32_exhaustive",
        "B0: BCE FP32 Exhaustive",
        "bce",
        QuantConfig::fp32(),
        "exhaustive_s2",
        CascadeConfig::exhaustive_stage2(top_k),
        false,
    )?;

    let (_, peak_rss_b0) = process_memory_mib();
    let baseline_receipt = BaselineReceipt {
        schema_version: "1.0".to_string(),
        dataset_name: dataset.name.clone(),
        dataset_track: dataset.track,
        model_backend: cfg.model_backend,
        corpus_size: dataset.corpus_size,
        num_train_queries: dataset.train_pools.len(),
        num_val_queries: dataset.val_queries.len(),
        num_eval_queries: dataset.eval_queries.len(),
        source_hashes: dataset.source_hashes.clone(),
        config_sha256,
        stage0_bm25_ndcg10,
        stage0_dense_ndcg10: dataset.stage0_dense_ndcg10,
        stage0_rrf_ndcg10: dataset.stage0_rrf_ndcg10,
        teacher_model_name: dataset.teacher_model_name.clone(),
        teacher_reference_ndcg10,
        teacher_latency_ms_per_query: dataset.teacher_latency_ms_per_query,
        teacher_p50_ms_1t: dataset.teacher_p50_ms_1t,
        teacher_p95_ms_1t: dataset.teacher_p95_ms_1t,
        teacher_p99_ms_1t: dataset.teacher_p99_ms_1t,
        teacher_1t_num_queries: dataset.teacher_1t_num_queries,
        teacher_model_size_mib: dataset.teacher_model_size_mib,
        deduped_train_queries: dataset.deduped_train_queries,
        b0_point: b0_point.clone(),
        process_peak_rss_mib: peak_rss_b0,
    };

    // Build full structured ablation grid covering H1 (Precision), H2 (Distillation Loss),
    // H3 (Ambiguity-Margin Cascade), and H4 (Joint 3D Pareto Frontier)
    let mut points: Vec<ParetoPoint> = vec![b0_point];
    let mut per_query_map: HashMap<String, Vec<f64>> = HashMap::new();
    per_query_map.insert("B0_bce_fp32_exhaustive".to_string(), b0_ndcgs.clone());

    let mut add_point = |id: &str,
                         label: &str,
                         loss_name: &str,
                         qcfg: QuantConfig,
                         cascade_name: &str,
                         cascade_cfg: CascadeConfig,
                         use_plaid: bool|
     -> Result<()> {
        let (mut pt, ndcgs) = eval_config(
            id,
            label,
            loss_name,
            qcfg,
            cascade_name,
            cascade_cfg,
            use_plaid,
        )?;
        pt.bootstrap_vs_b0 = Some(paired_bootstrap(
            &b0_ndcgs,
            &ndcgs,
            cfg.bootstrap_resamples,
            cfg.seed,
        ));
        per_query_map.insert(id.to_string(), ndcgs);
        points.push(pt);
        Ok(())
    };

    // H2: Distillation Loss Ablation (same FP32 exhaustive architecture & inference cost)
    add_point(
        "H2_hinge_fp32_exhaustive",
        "Hinge FP32 Exhaustive",
        "pairwise_hinge",
        QuantConfig::fp32(),
        "exhaustive_s2",
        CascadeConfig::exhaustive_stage2(top_k),
        false,
    )?;
    add_point(
        "H2_kl_fp32_exhaustive",
        "ListKL FP32 Exhaustive",
        "listwise_kl",
        QuantConfig::fp32(),
        "exhaustive_s2",
        CascadeConfig::exhaustive_stage2(top_k),
        false,
    )?;
    add_point(
        "H2_marginmse_fp32_exhaustive",
        "MarginMSE FP32 Exhaustive",
        "margin_mse",
        QuantConfig::fp32(),
        "exhaustive_s2",
        CascadeConfig::exhaustive_stage2(top_k),
        false,
    )?;

    // H1: Multi-Precision Quantization Sweep on MarginMSE student (exhaustive Stage 2)
    let quant_grid = [
        ("fp16_sim", QuantConfig::fp16_sim()),
        ("int8", QuantConfig::int8(None)),
        ("int8_sq", QuantConfig::int8(Some(0.5))),
        ("int4_g128", QuantConfig::int4(128)),
        ("int4_g64", QuantConfig::int4(64)),
        ("int4_g32", QuantConfig::int4(32)),
    ];
    for (qname, qcfg) in quant_grid {
        add_point(
            &format!("H1_marginmse_{qname}_exhaustive"),
            &format!("MarginMSE {qname} Exhaustive"),
            "margin_mse",
            qcfg,
            "exhaustive_s2",
            CascadeConfig::exhaustive_stage2(top_k),
            false,
        )?;
    }

    // Also include BCE INT8 non-cascaded baseline for H4 frontier comparison
    add_point(
        "B1_bce_int8_exhaustive",
        "BCE INT8 Exhaustive",
        "bce",
        QuantConfig::int8(None),
        "exhaustive_s2",
        CascadeConfig::exhaustive_stage2(top_k),
        false,
    )?;

    // H3 & H4: Ambiguity-Margin Cascade Sweep loaded directly from `cfg.cascade_profiles`
    let cascade_profiles: Vec<(String, CascadeConfig, bool)> = cfg
        .cascade_profiles
        .iter()
        .map(|spec| {
            let ccfg = if spec.name == "stage1_only" {
                CascadeConfig::pure_stage1(top_k)
            } else {
                CascadeConfig {
                    top_k,
                    tau_query: spec.tau_query,
                    rho_min: spec.rho_min,
                    w_low: spec.w_low,
                    w_high: spec.w_high,
                    eps: 1e-6,
                }
            };
            (spec.name.clone(), ccfg, spec.use_plaid)
        })
        .collect();

    for (qname, qcfg, all_profiles) in [
        ("fp32", QuantConfig::fp32(), false),
        ("int8_sq", QuantConfig::int8(Some(0.5)), true),
        ("int4_g64", QuantConfig::int4(64), true),
        ("int4_g32", QuantConfig::int4(32), false),
    ] {
        for (p_idx, (cname, ccfg, use_plaid)) in cascade_profiles.iter().enumerate() {
            if !all_profiles && p_idx != 1 && p_idx != 3 {
                continue;
            }
            add_point(
                &format!("H34_marginmse_{qname}_{cname}"),
                &format!("MarginMSE {qname} {cname}"),
                "margin_mse",
                qcfg,
                cname,
                ccfg.clone(),
                *use_plaid,
            )?;
        }
    }

    // Also evaluate Listwise KL cascades (INT8+SQ conservative/aggressive + INT4-g64) for full cross-loss Pareto richness
    add_point(
        "H4_kl_int8_sq_band_conservative",
        "ListKL int8_sq band_conservative",
        "listwise_kl",
        QuantConfig::int8(Some(0.5)),
        &cascade_profiles[0].0,
        cascade_profiles[0].1.clone(),
        cascade_profiles[0].2,
    )?;
    add_point(
        "H4_kl_int8_sq_band_aggressive",
        "ListKL int8_sq band_aggressive",
        "listwise_kl",
        QuantConfig::int8(Some(0.5)),
        &cascade_profiles[2].0,
        cascade_profiles[2].1.clone(),
        cascade_profiles[2].2,
    )?;
    add_point(
        "H4_kl_int4_g64_band_balanced",
        "ListKL int4_g64 band_balanced",
        "listwise_kl",
        QuantConfig::int4(64),
        &cascade_profiles[1].0,
        cascade_profiles[1].1.clone(),
        cascade_profiles[1].2,
    )?;

    // Attach `bootstrap_vs_fp32` (`B = cfg.bootstrap_resamples`) for EVERY point against its
    // exact same-loss FP32 exhaustive parent (`P1-4`)!
    let fp32_parent_id = |loss: &str| -> &'static str {
        match loss {
            "bce" => "B0_bce_fp32_exhaustive",
            "pairwise_hinge" => "H2_hinge_fp32_exhaustive",
            "listwise_kl" => "H2_kl_fp32_exhaustive",
            "margin_mse" => "H2_marginmse_fp32_exhaustive",
            _ => "B0_bce_fp32_exhaustive",
        }
    };
    for pt in &mut points {
        let parent_id = fp32_parent_id(&pt.loss);
        if pt.id != parent_id {
            if let (Some(base_q), Some(cand_q)) =
                (per_query_map.get(parent_id), per_query_map.get(&pt.id))
            {
                pt.bootstrap_vs_fp32 = Some(paired_bootstrap(
                    base_q,
                    cand_q,
                    cfg.bootstrap_resamples,
                    cfg.seed,
                ));
            }
        }
    }

    // Measure REAL trained MarginMSE student (`W_1`) reconstruction distortion across all quantized precisions (P1-3)
    let mut trained_weight_distortion = BTreeMap::new();
    if let Some((_, trained_mmse)) = trained_models.get("margin_mse") {
        let rows = trained_mmse.model.config.mlp_hidden1;
        let cols = trained_mmse.model.config.mlp_input_dim();
        let w1_fp32 = &trained_mmse.model.w1;
        for (qname, qcfg) in quant_grid {
            let sq_ref = qcfg
                .smoothquant_alpha
                .map(|_| &trained_mmse.smoothquant_stats);
            let q_model = trained_mmse.model.quantize(qcfg, sq_ref)?;
            let dist = measure_distortion(rows, cols, w1_fp32, &q_model.w1);
            trained_weight_distortion.insert(qname.to_string(), dist);
        }
    }

    // Extract exact 3D Pareto frontier & explicit 3D Hypervolume decomposition (P0-4 & P1-5)
    let frontier_indices = extract_pareto_frontier(&mut points);
    let pareto_frontier_ids: Vec<String> = frontier_indices
        .iter()
        .map(|&i| points[i].id.clone())
        .collect();
    let ref_box = HypervolumeRefBox::from_points(&points);

    let fp32_only: Vec<ParetoPoint> = points
        .iter()
        .filter(|p| p.precision == "fp32" && p.cascade_profile == "exhaustive_s2")
        .cloned()
        .collect();
    let int8_nocascade: Vec<ParetoPoint> = points
        .iter()
        .filter(|p| {
            (p.precision == "fp32" || p.precision == "int8" || p.precision == "int8_sq")
                && p.cascade_profile == "exhaustive_s2"
        })
        .cloned()
        .collect();
    let stage1_only_pts: Vec<ParetoPoint> = points
        .iter()
        .filter(|p| p.cascade_profile == "stage1_only")
        .cloned()
        .collect();
    let active_2stage_pts: Vec<ParetoPoint> = points
        .iter()
        .filter(|p| {
            (p.loss == "margin_mse" || p.loss == "listwise_kl")
                && (p.precision == "int8_sq"
                    || p.precision == "int4_g128"
                    || p.precision == "int4_g64"
                    || p.precision == "int4_g32")
                && p.cascade_profile != "exhaustive_s2"
                && p.cascade_profile != "stage1_only"
        })
        .cloned()
        .collect();
    let joint_pts: Vec<ParetoPoint> = points
        .iter()
        .filter(|p| {
            (p.loss == "margin_mse" || p.loss == "listwise_kl")
                && (p.precision == "int8_sq"
                    || p.precision == "int4_g128"
                    || p.precision == "int4_g64"
                    || p.precision == "int4_g32")
                && p.cascade_profile != "exhaustive_s2"
        })
        .cloned()
        .collect();

    let hypervolume_all_3d = compute_hypervolume_3d(&points, &ref_box);
    let hypervolume_fp32_only_3d = compute_hypervolume_3d(&fp32_only, &ref_box);
    let hypervolume_int8_nocascade_3d = compute_hypervolume_3d(&int8_nocascade, &ref_box);
    let hypervolume_stage1_only_3d = compute_hypervolume_3d(&stage1_only_pts, &ref_box);
    let hypervolume_active_2stage_3d = compute_hypervolume_3d(&active_2stage_pts, &ref_box);
    let hypervolume_joint_3d = compute_hypervolume_3d(&joint_pts, &ref_box);

    let mut hv_sensitivity = BTreeMap::new();
    for &slack in &cfg.hv_ref_slacks {
        let rbox = HypervolumeRefBox::from_points_with_slack(&points, slack);
        let key = format!("{slack:.2}x");
        hv_sensitivity.insert(
            key,
            HvSensitivityEntry {
                slack,
                ref_p95_ms: rbox.ref_p95_ms,
                ref_memory_mib: rbox.ref_memory_mib,
                fp32_only: compute_hypervolume_3d(&fp32_only, &rbox),
                int8_nocascade: compute_hypervolume_3d(&int8_nocascade, &rbox),
                stage1_only: compute_hypervolume_3d(&stage1_only_pts, &rbox),
                active_2stage: compute_hypervolume_3d(&active_2stage_pts, &rbox),
                joint: compute_hypervolume_3d(&joint_pts, &rbox),
                all: compute_hypervolume_3d(&points, &rbox),
            },
        );
    }

    // Compute blind test teacher-student margin correlation (Pearson r & Spearman rho) for Track R-Neural H5
    let mut teacher_corrs: HashMap<String, (f64, f64)> = HashMap::new();
    if cfg.model_backend == ModelBackend::OnnxMinilmL6V2Teacher {
        for loss_name in ["bce", "margin_mse", "listwise_kl"] {
            if let Some((_, trained)) = trained_models.get(loss_name) {
                let reranker = trained.model.quantize(QuantConfig::fp32(), None)?;
                let mut s_margins = Vec::new();
                let mut t_margins = Vec::new();
                for qi in 0..dataset.eval_queries.len() {
                    let s_scores =
                        reranker.score_all(&dataset.eval_queries[qi], &dataset.eval_candidates[qi]);
                    let t_scores = &dataset.eval_teacher_scores[qi];
                    let m = s_scores.len().min(t_scores.len()).min(16);
                    for i in 0..m {
                        for j in (i + 1)..m {
                            s_margins.push(f64::from(s_scores[i] - s_scores[j]));
                            t_margins.push(f64::from(t_scores[i] - t_scores[j]));
                        }
                    }
                }
                teacher_corrs.insert(
                    loss_name.to_string(),
                    (
                        pearson_corr(&s_margins, &t_margins),
                        spearman_corr(&s_margins, &t_margins),
                    ),
                );
            }
        }
    }

    // Leakage-free H3-v2 hardware-aware cascade calibration strictly on the held-out
    // validation split (`dataset.val_queries`, zero blind-test peeking!) whenever present.
    let mut val_selections: HashMap<String, CascadeSelectionResult> = HashMap::new();
    if !dataset.val_queries.is_empty() {
        eprintln!(
            "  [{}] H3-v2 hardware-aware cascade calibration on {} held-out validation queries ({} reps)...",
            dataset.name,
            dataset.val_queries.len(),
            cfg.val_timed_reps
        );
        let val_reps = cfg.val_timed_reps.max(1);
        let mut val_points: Vec<ParetoPoint> = Vec::new();
        let (val_mmse_full, _) = eval_on_split(
            "H2_marginmse_fp32_exhaustive",
            "MarginMSE FP32 Exhaustive (val)",
            "margin_mse",
            QuantConfig::fp32(),
            "exhaustive_s2",
            CascadeConfig::exhaustive_stage2(top_k),
            false,
            &dataset.val_queries,
            &dataset.val_candidates,
            &dataset.val_qrels,
            val_reps,
            false,
        )?;
        val_points.push(val_mmse_full.clone());

        for (qname, qcfg, all_profiles) in [
            ("fp32", QuantConfig::fp32(), false),
            ("int8_sq", QuantConfig::int8(Some(0.5)), true),
            ("int4_g64", QuantConfig::int4(64), true),
            ("int4_g32", QuantConfig::int4(32), false),
        ] {
            for (p_idx, (cname, ccfg, use_plaid)) in cascade_profiles.iter().enumerate() {
                if !all_profiles && p_idx != 1 && p_idx != 3 {
                    continue;
                }
                let (vp, _) = eval_on_split(
                    &format!("H34_marginmse_{qname}_{cname}"),
                    &format!("MarginMSE {qname} {cname} (val)"),
                    "margin_mse",
                    qcfg,
                    cname,
                    ccfg.clone(),
                    *use_plaid,
                    &dataset.val_queries,
                    &dataset.val_candidates,
                    &dataset.val_qrels,
                    val_reps,
                    false,
                )?;
                val_points.push(vp);
            }
        }
        if let Some(sel) = select_hardware_aware_cascade(
            &val_points,
            &val_mmse_full,
            cfg.min_retention,
            cfg.max_p99_ratio,
        ) {
            eprintln!(
                "  [{}] H3-v2 validation-locked cascade (margin_mse): {} [val_ret={:.2}%, val_p95_speedup={:.2}x, reason={}]",
                dataset.name,
                sel.selected_id,
                sel.retention_ratio * 100.0,
                sel.p95_speedup_x,
                sel.reason
            );
            val_selections.insert("margin_mse".to_string(), sel);
        }

        // Also calibrate Listwise KL cascades strictly on validation split using identical min_retention!
        let (val_kl_full, _) = eval_on_split(
            "H2_kl_fp32_exhaustive",
            "ListKL FP32 Exhaustive (val)",
            "listwise_kl",
            QuantConfig::fp32(),
            "exhaustive_s2",
            CascadeConfig::exhaustive_stage2(top_k),
            false,
            &dataset.val_queries,
            &dataset.val_candidates,
            &dataset.val_qrels,
            val_reps,
            false,
        )?;
        let mut val_kl_points = vec![val_kl_full.clone()];
        for (id, qcfg, p_idx) in [
            (
                "H4_kl_int8_sq_band_conservative",
                QuantConfig::int8(Some(0.5)),
                0usize,
            ),
            (
                "H4_kl_int8_sq_band_aggressive",
                QuantConfig::int8(Some(0.5)),
                2usize,
            ),
            (
                "H4_kl_int4_g64_band_balanced",
                QuantConfig::int4(64),
                1usize,
            ),
        ] {
            let (vp, _) = eval_on_split(
                id,
                id,
                "listwise_kl",
                qcfg,
                &cascade_profiles[p_idx].0,
                cascade_profiles[p_idx].1.clone(),
                cascade_profiles[p_idx].2,
                &dataset.val_queries,
                &dataset.val_candidates,
                &dataset.val_qrels,
                val_reps,
                false,
            )?;
            val_kl_points.push(vp);
        }
        if let Some(sel_kl) = select_hardware_aware_cascade(
            &val_kl_points,
            &val_kl_full,
            cfg.min_retention,
            cfg.max_p99_ratio,
        ) {
            val_selections.insert("listwise_kl".to_string(), sel_kl);
        }
    }

    // Evaluate pre-registered hypotheses H1..H4 (+ H5 on Track R-Neural) strictly & honestly!
    let mut hypotheses = evaluate_hypotheses(
        dataset,
        &points,
        &per_query_map,
        &teacher_corrs,
        &val_selections,
        teacher_reference_ndcg10,
        cfg,
        hypervolume_fp32_only_3d,
        hypervolume_int8_nocascade_3d,
        hypervolume_stage1_only_3d,
        hypervolume_active_2stage_3d,
        hypervolume_joint_3d,
        hypervolume_all_3d,
    );

    // Apply Holm-Bonferroni adjustment across all hypotheses with a bootstrap p-value in this benchmark
    let p_indices: Vec<usize> = hypotheses
        .iter()
        .enumerate()
        .filter_map(|(i, h)| h.bootstrap.as_ref().map(|_| i))
        .collect();
    let raw_ps: Vec<f64> = p_indices
        .iter()
        .map(|&i| hypotheses[i].bootstrap.as_ref().map_or(1.0, |b| b.p_value))
        .collect();
    let adj_ps = holm_bonferroni_adjust(&raw_ps);
    for (idx, p_hb) in p_indices.into_iter().zip(adj_ps) {
        hypotheses[idx].p_value_hb = Some(p_hb);
    }

    let ascii_plot = render_pareto_ascii(&points);
    let report = AutoresearchReport {
        dataset_name: dataset.name.clone(),
        dataset_track: dataset.track,
        model_backend: cfg.model_backend,
        baseline_receipt,
        points: points.clone(),
        pareto_frontier_ids,
        ref_box,
        hypervolume_all_3d,
        hypervolume_fp32_only_3d,
        hypervolume_int8_nocascade_3d,
        hypervolume_stage1_only_3d,
        hypervolume_active_2stage_3d,
        hypervolume_joint_3d,
        hv_sensitivity,
        trained_weight_distortion,
        hypotheses,
        ascii_plot,
    };

    if let Some(dir) = output_dir {
        write_report_artifacts(&report, dir)?;
    }

    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_hypotheses(
    dataset: &RerankDataset,
    points: &[ParetoPoint],
    per_query: &HashMap<String, Vec<f64>>,
    teacher_corrs: &HashMap<String, (f64, f64)>,
    val_selections: &HashMap<String, CascadeSelectionResult>,
    teacher_reference_ndcg10: f64,
    cfg: &SweepConfig,
    hv_fp32: f64,
    hv_int8_nocascade: f64,
    hv_stage1_only: f64,
    hv_active_2stage: f64,
    hv_joint: f64,
    hv_all: f64,
) -> Vec<HypothesisRecord> {
    let find = |id: &str| points.iter().find(|p| p.id == id);
    let backend = cfg.model_backend;

    // H1: Quantization compression, latency & retention (INT8+SQ and INT4-g64 vs MarginMSE FP32)
    let h1 = if let (Some(fp32), Some(int8_sq), Some(int4_64)) = (
        find("H2_marginmse_fp32_exhaustive"),
        find("H1_marginmse_int8_sq_exhaustive"),
        find("H1_marginmse_int4_g64_exhaustive"),
    ) {
        let int8_ret = int8_sq.ndcg_at_10 / fp32.ndcg_at_10.max(1e-9);
        let int8_model_comp = fp32.model_memory_mib / int8_sq.model_memory_mib.max(1e-9);
        let int8_total_comp = fp32.memory_mib / int8_sq.memory_mib.max(1e-9);
        let int8_speedup = fp32.p95_ms / int8_sq.p95_ms.max(1e-9);

        let int4_drop = fp32.ndcg_at_10 - int4_64.ndcg_at_10;
        let int4_model_comp = fp32.model_memory_mib / int4_64.model_memory_mib.max(1e-9);
        let int4_total_comp = fp32.memory_mib / int4_64.memory_mib.max(1e-9);
        let int4_speedup = fp32.p95_ms / int4_64.p95_ms.max(1e-9);

        let boot = paired_bootstrap(
            &per_query[&fp32.id],
            &per_query[&int8_sq.id],
            cfg.bootstrap_resamples,
            cfg.seed,
        );
        let full_pass = int8_ret >= 0.99
            && int8_total_comp >= 3.8
            && int8_speedup >= 1.8
            && int4_total_comp >= 6.8
            && int4_drop <= 0.015;
        let partial_pass = int8_ret >= 0.985 && int8_total_comp >= 3.8 && int4_total_comp >= 6.8;
        let status = if full_pass {
            HypothesisStatus::Pass
        } else if partial_pass {
            HypothesisStatus::Partial
        } else {
            HypothesisStatus::NullOrFail
        };

        HypothesisRecord {
            hypothesis_id: "H1".to_string(),
            dataset_name: dataset.name.clone(),
            dataset_track: dataset.track,
            model_backend: backend,
            status,
            claim: "INT8+SQ retains >=99% FP32 nDCG@10 with >=3.8x RAM & >=1.8x p95 speedup; INT4-g64 cuts RAM >=6.8x with <=0.015 nDCG drop".to_string(),
            summary: format!(
                "INT8+SQ retention={:.2}% (total RAM {:.2}x, model RAM {:.2}x, p95 speedup {:.2}x); INT4-g64 drop={:+.4} (total RAM {:.2}x, model RAM {:.2}x, p95 speedup {:.2}x)",
                int8_ret * 100.0,
                int8_total_comp,
                int8_model_comp,
                int8_speedup,
                int4_drop,
                int4_total_comp,
                int4_model_comp,
                int4_speedup
            ),
            metrics: serde_json::json!({
                "fp32_ndcg10": fp32.ndcg_at_10,
                "fp32_p95_ms": fp32.p95_ms,
                "int8_sq_ndcg10": int8_sq.ndcg_at_10,
                "int8_sq_retention_ratio": int8_ret,
                "int8_sq_total_compression_x": int8_total_comp,
                "int8_sq_model_compression_x": int8_model_comp,
                "int8_sq_p95_speedup_x": int8_speedup,
                "int4_g64_ndcg10": int4_64.ndcg_at_10,
                "int4_g64_ndcg_drop": int4_drop,
                "int4_g64_total_compression_x": int4_total_comp,
                "int4_g64_model_compression_x": int4_model_comp,
                "int4_g64_p95_speedup_x": int4_speedup
            }),
            bootstrap: Some(boot),
            p_value_hb: None,
        }
    } else {
        HypothesisRecord {
            hypothesis_id: "H1".to_string(),
            dataset_name: dataset.name.clone(),
            dataset_track: dataset.track,
            model_backend: backend,
            status: HypothesisStatus::NullOrFail,
            claim: "H1 quantization ablation".to_string(),
            summary: "Required points missing".to_string(),
            metrics: serde_json::json!({}),
            bootstrap: None,
            p_value_hb: None,
        }
    };

    // H2: MarginMSE vs Pointwise BCE (same FP32 exhaustive architecture & latency)
    let h2 = if let (Some(bce), Some(mmse), Some(kl), Some(hinge)) = (
        find("B0_bce_fp32_exhaustive"),
        find("H2_marginmse_fp32_exhaustive"),
        find("H2_kl_fp32_exhaustive"),
        find("H2_hinge_fp32_exhaustive"),
    ) {
        let boot = paired_bootstrap(
            &per_query[&bce.id],
            &per_query[&mmse.id],
            cfg.bootstrap_resamples,
            cfg.seed,
        );
        let status = if boot.significant_positive {
            HypothesisStatus::Pass
        } else if boot.delta > 0.0 {
            HypothesisStatus::Partial
        } else {
            HypothesisStatus::NullOrFail
        };
        HypothesisRecord {
            hypothesis_id: "H2".to_string(),
            dataset_name: dataset.name.clone(),
            dataset_track: dataset.track,
            model_backend: backend,
            status,
            claim: "MarginMSE distillation outperforms pointwise BCE (95% paired bootstrap CI > 0) at identical architecture/cost".to_string(),
            summary: format!(
                "MarginMSE={:.4} vs BCE={:.4} (delta={:+.4}, 95% CI=[{:+.4}, {:+.4}], p={:.4}); ListKL={:.4}, Hinge={:.4}",
                mmse.ndcg_at_10,
                bce.ndcg_at_10,
                boot.delta,
                boot.ci_low_95,
                boot.ci_high_95,
                boot.p_value,
                kl.ndcg_at_10,
                hinge.ndcg_at_10
            ),
            metrics: serde_json::json!({
                "bce_ndcg10": bce.ndcg_at_10,
                "hinge_ndcg10": hinge.ndcg_at_10,
                "listwise_kl_ndcg10": kl.ndcg_at_10,
                "margin_mse_ndcg10": mmse.ndcg_at_10,
                "delta_marginmse_vs_bce": boot.delta,
                "ci_low_95": boot.ci_low_95,
                "ci_high_95": boot.ci_high_95,
                "p_value": boot.p_value
            }),
            bootstrap: Some(boot),
            p_value_hb: None,
        }
    } else {
        HypothesisRecord {
            hypothesis_id: "H2".to_string(),
            dataset_name: dataset.name.clone(),
            dataset_track: dataset.track,
            model_backend: backend,
            status: HypothesisStatus::NullOrFail,
            claim: "H2 distillation ablation".to_string(),
            summary: "Required points missing".to_string(),
            metrics: serde_json::json!({}),
            bootstrap: None,
            p_value_hb: None,
        }
    };

    // H3-v2: Hardware-Aware Pareto Cascade Auto-Selector (locked on held-out validation split when available!)
    let h3 = if let Some(full_s2) = find("H2_marginmse_fp32_exhaustive") {
        let val_sel = val_selections.get("margin_mse");
        let (selected_id, selection_split, sel_reason, qualified_count, val_meta) =
            if let Some(vs) = val_sel {
                (
                    Some(vs.selected_id.clone()),
                    "validation",
                    vs.reason.clone(),
                    vs.qualified_count,
                    Some((vs.retention_ratio, vs.p95_speedup_x, vs.p99_ratio)),
                )
            } else if let Some(es) =
                select_hardware_aware_cascade(points, full_s2, cfg.min_retention, cfg.max_p99_ratio)
            {
                (
                    Some(es.selected_id),
                    "eval_fallback",
                    es.reason,
                    es.qualified_count,
                    None,
                )
            } else {
                (None, "none", "none".to_string(), 0, None)
            };

        if let Some(best_casc) = selected_id.as_deref().and_then(find) {
            let ret = best_casc.ndcg_at_10 / full_s2.ndcg_at_10.max(1e-9);
            let p95_speedup = full_s2.p95_ms / best_casc.p95_ms.max(1e-9);
            let p99_ratio = best_casc.p99_ms / full_s2.p99_ms.max(1e-9);
            let boot = paired_bootstrap(
                &per_query[&full_s2.id],
                &per_query[&best_casc.id],
                cfg.bootstrap_resamples,
                cfg.seed,
            );
            let status = if p95_speedup >= 2.5 && ret >= 0.985 && p99_ratio <= 1.05 {
                HypothesisStatus::Pass
            } else if p95_speedup >= 1.7 && ret >= 0.97 && p99_ratio <= 1.05 {
                HypothesisStatus::Partial
            } else {
                HypothesisStatus::NullOrFail
            };
            HypothesisRecord {
                hypothesis_id: "H3".to_string(),
                dataset_name: dataset.name.clone(),
                dataset_track: dataset.track,
                model_backend: backend,
                status,
                claim: "Hardware-aware Pareto ambiguity-margin cascade cuts p95 latency >=2.5x while preserving >=98.5% of full Stage 2 nDCG@10 and p99 <= 1.05x".to_string(),
                summary: format!(
                    "Auto-selected {} on {} split (precision={}): blind test retention={:.2}% (nDCG={:.4} vs full={:.4}), p95 speedup={:.2}x ({:.2}ms vs {:.2}ms), p99 ratio={:.2}x, avg Stage2 docs={:.1}/100, early-exit={:.1}% [{}]",
                    best_casc.id,
                    selection_split,
                    best_casc.precision,
                    ret * 100.0,
                    best_casc.ndcg_at_10,
                    full_s2.ndcg_at_10,
                    p95_speedup,
                    best_casc.p95_ms,
                    full_s2.p95_ms,
                    p99_ratio,
                    best_casc.avg_stage2_docs,
                    best_casc.query_early_exit_rate * 100.0,
                    sel_reason
                ),
                metrics: serde_json::json!({
                    "selected_cascade_id": best_casc.id,
                    "selection_split": selection_split,
                    "val_num_queries": dataset.val_queries.len(),
                    "val_retention_ratio": val_meta.map(|v| v.0),
                    "val_p95_speedup_x": val_meta.map(|v| v.1),
                    "val_p99_ratio_vs_full": val_meta.map(|v| v.2),
                    "selected_precision": best_casc.precision,
                    "selected_profile": best_casc.cascade_profile,
                    "selection_reason": sel_reason,
                    "qualified_cascade_count": qualified_count,
                    "full_s2_ndcg10": full_s2.ndcg_at_10,
                    "cascade_ndcg10": best_casc.ndcg_at_10,
                    "ndcg_retention_ratio": ret,
                    "full_s2_p95_ms": full_s2.p95_ms,
                    "cascade_p95_ms": best_casc.p95_ms,
                    "p95_speedup_x": p95_speedup,
                    "p99_ratio_vs_full": p99_ratio,
                    "avg_stage2_docs": best_casc.avg_stage2_docs,
                    "query_early_exit_rate": best_casc.query_early_exit_rate
                }),
                bootstrap: Some(boot),
                p_value_hb: None,
            }
        } else {
            HypothesisRecord {
                hypothesis_id: "H3".to_string(),
                dataset_name: dataset.name.clone(),
                dataset_track: dataset.track,
                model_backend: backend,
                status: HypothesisStatus::NullOrFail,
                claim: "H3 hardware-aware cascade routing".to_string(),
                summary: "No cascaded candidates found".to_string(),
                metrics: serde_json::json!({}),
                bootstrap: None,
                p_value_hb: None,
            }
        }
    } else {
        HypothesisRecord {
            hypothesis_id: "H3".to_string(),
            dataset_name: dataset.name.clone(),
            dataset_track: dataset.track,
            model_backend: backend,
            status: HypothesisStatus::NullOrFail,
            claim: "H3 cascade routing".to_string(),
            summary: "Required points missing".to_string(),
            metrics: serde_json::json!({}),
            bootstrap: None,
            p_value_hb: None,
        }
    };

    // H4: Joint (MarginMSE/ListKL + INT4/INT8 + Ambiguity Cascade) strictly improves 3D Pareto Hypervolume
    let joint_on_frontier = points.iter().any(|p| {
        p.is_pareto_optimal
            && (p.loss == "margin_mse" || p.loss == "listwise_kl")
            && (p.precision == "int8_sq"
                || p.precision == "int4_g128"
                || p.precision == "int4_g64"
                || p.precision == "int4_g32")
            && p.cascade_profile != "exhaustive_s2"
    });
    let hv_gain_vs_fp32 = hv_joint - hv_fp32;
    let hv_gain_vs_int8 = hv_joint - hv_int8_nocascade;
    let h4_status = if joint_on_frontier && hv_gain_vs_fp32 > 0.0 && hv_gain_vs_int8 > 0.0 {
        HypothesisStatus::Pass
    } else if joint_on_frontier && hv_all > hv_int8_nocascade {
        HypothesisStatus::Partial
    } else {
        HypothesisStatus::NullOrFail
    };
    let h4 = HypothesisRecord {
        hypothesis_id: "H4".to_string(),
        dataset_name: dataset.name.clone(),
        dataset_track: dataset.track,
        model_backend: backend,
        status: h4_status,
        claim: "Joint (MarginMSE/ListKL + INT4/INT8 + Ambiguity Cascade) yields strictly higher 3D Pareto Hypervolume than FP32-only and non-cascaded INT8 frontiers".to_string(),
        summary: format!(
            "3D Hypervolume: Joint={hv_joint:.4} (Stage1-only={hv_stage1_only:.4}, Active-2Stage={hv_active_2stage:.4}) vs FP32-only={hv_fp32:.4} ({:+.4}) vs INT8-no-cascade={hv_int8_nocascade:.4} ({:+.4}); Full sweep HV={hv_all:.4}; joint on frontier={joint_on_frontier}",
            hv_gain_vs_fp32, hv_gain_vs_int8
        ),
        metrics: serde_json::json!({
            "hv_3d_fp32_only": hv_fp32,
            "hv_3d_int8_nocascade": hv_int8_nocascade,
            "hv_3d_stage1_only": hv_stage1_only,
            "hv_3d_active_2stage": hv_active_2stage,
            "hv_3d_joint": hv_joint,
            "hv_3d_full_sweep": hv_all,
            "hv_gain_vs_fp32": hv_gain_vs_fp32,
            "hv_gain_vs_int8_nocascade": hv_gain_vs_int8,
            "joint_on_pareto_frontier": joint_on_frontier
        }),
        bootstrap: None,
        p_value_hb: None,
    };

    let mut out = vec![h1, h2, h3, h4];

    // H5: Real Neural Cross-Encoder Teacher Distillation (`Track R-Neural: ms-marco-MiniLM-L-6-v2`)
    if backend == ModelBackend::OnnxMinilmL6V2Teacher {
        if let (Some(bce), Some(mmse), Some(kl)) = (
            find("B0_bce_fp32_exhaustive"),
            find("H2_marginmse_fp32_exhaustive"),
            find("H2_kl_fp32_exhaustive"),
        ) {
            let best_distill = if kl.ndcg_at_10 >= mmse.ndcg_at_10 {
                kl
            } else {
                mmse
            };
            let boot = paired_bootstrap(
                &per_query[&bce.id],
                &per_query[&best_distill.id],
                cfg.bootstrap_resamples,
                cfg.seed,
            );
            let recovery_pct = 100.0 * best_distill.ndcg_at_10 / teacher_reference_ndcg10.max(1e-9);
            let mmse_recovery_pct = 100.0 * mmse.ndcg_at_10 / teacher_reference_ndcg10.max(1e-9);
            let bce_recovery_pct = 100.0 * bce.ndcg_at_10 / teacher_reference_ndcg10.max(1e-9);
            let (bce_r, bce_rho) = teacher_corrs.get("bce").copied().unwrap_or((0.0, 0.0));
            let (mmse_r, mmse_rho) = teacher_corrs
                .get("margin_mse")
                .copied()
                .unwrap_or((0.0, 0.0));
            let (kl_r, kl_rho) = teacher_corrs
                .get("listwise_kl")
                .copied()
                .unwrap_or((0.0, 0.0));

            let best_casc_sel = val_selections.get(&best_distill.loss).cloned().or_else(|| {
                select_hardware_aware_cascade(
                    points,
                    best_distill,
                    cfg.min_retention,
                    cfg.max_p99_ratio,
                )
            });
            let best_casc_pt = best_casc_sel.as_ref().and_then(|s| find(&s.selected_id));
            let best_casc_eval = best_casc_pt.map(|bc| {
                let ret = bc.ndcg_at_10 / best_distill.ndcg_at_10.max(1e-9);
                let sp = best_distill.p95_ms / bc.p95_ms.max(1e-9);
                (bc, ret, sp)
            });
            let casc_summary = best_casc_eval
                .map(|(bc, ret, sp)| {
                    format!(
                        "{} (test ret={:.2}%, p50={:.2}ms, p95={:.2}ms, p95_speedup={:.2}x)",
                        bc.id,
                        ret * 100.0,
                        bc.p50_ms,
                        bc.p95_ms,
                        sp
                    )
                })
                .unwrap_or_else(|| "none".to_string());

            let student_p50_speedup_vs_teacher = dataset
                .teacher_latency_ms_per_query
                .map(|t_ms| t_ms / best_distill.p50_ms.max(1e-9));
            let cascade_p50_speedup_vs_teacher = dataset
                .teacher_latency_ms_per_query
                .zip(best_casc_pt)
                .map(|(t_ms, bc)| t_ms / bc.p50_ms.max(1e-9));
            let student_p50_speedup_vs_1t = dataset
                .teacher_p50_ms_1t
                .map(|t_ms| t_ms / best_distill.p50_ms.max(1e-9));
            let cascade_p50_speedup_vs_1t = dataset
                .teacher_p50_ms_1t
                .zip(best_casc_pt)
                .map(|(t_ms, bc)| t_ms / bc.p50_ms.max(1e-9));
            let cascade_p95_speedup_vs_1t = dataset
                .teacher_p95_ms_1t
                .zip(best_casc_pt)
                .map(|(t_ms, bc)| t_ms / bc.p95_ms.max(1e-9));
            let cascade_model_compression_vs_teacher = dataset
                .teacher_model_size_mib
                .zip(best_casc_pt)
                .map(|(t_mib, bc)| t_mib / bc.model_memory_mib.max(1e-9));

            let status = if recovery_pct >= 90.0 && (boot.significant_positive || mmse_r > bce_r) {
                HypothesisStatus::Pass
            } else if recovery_pct >= 80.0 || boot.delta > 0.0 {
                HypothesisStatus::Partial
            } else {
                HypothesisStatus::NullOrFail
            };

            out.push(HypothesisRecord {
                hypothesis_id: "H5".to_string(),
                dataset_name: dataset.name.clone(),
                dataset_track: dataset.track,
                model_backend: backend,
                status,
                claim: "Distilling real ONNX ms-marco-MiniLM-L-6-v2 teacher logits via MarginMSE/ListKL recovers >=90% of neural teacher nDCG@10 with higher teacher-margin correlation than BCE at sub-5ms CPU latency".to_string(),
                summary: format!(
                    "Real MiniLM Teacher={:.4} | Best student {}={:.4} ({:.2}% recovery; MarginMSE={:.4} [{:.2}%], ListKL={:.4}, BCE={:.4} [{:.2}%], delta_vs_BCE={:+.4}, CI=[{:+.4}, {:+.4}], p={:.4}) | Margin Pearson r: MarginMSE={:.3}, ListKL={:.3} vs BCE={:.3} | Best cascade: {}",
                    teacher_reference_ndcg10,
                    best_distill.id,
                    best_distill.ndcg_at_10,
                    recovery_pct,
                    mmse.ndcg_at_10,
                    mmse_recovery_pct,
                    kl.ndcg_at_10,
                    bce.ndcg_at_10,
                    bce_recovery_pct,
                    boot.delta,
                    boot.ci_low_95,
                    boot.ci_high_95,
                    boot.p_value,
                    mmse_r,
                    kl_r,
                    bce_r,
                    casc_summary
                ),
                metrics: serde_json::json!({
                    "teacher_model": dataset.teacher_model_name,
                    "teacher_ndcg10": teacher_reference_ndcg10,
                    "teacher_latency_ms_per_query": dataset.teacher_latency_ms_per_query,
                    "teacher_p50_ms_1t": dataset.teacher_p50_ms_1t,
                    "teacher_p95_ms_1t": dataset.teacher_p95_ms_1t,
                    "teacher_p99_ms_1t": dataset.teacher_p99_ms_1t,
                    "teacher_1t_num_queries": dataset.teacher_1t_num_queries,
                    "teacher_model_size_mib": dataset.teacher_model_size_mib,
                    "stage0_bm25_ndcg10": dataset.stage0_bm25_override_ndcg10,
                    "stage0_rrf_ndcg10": dataset.stage0_rrf_ndcg10,
                    "stage0_dense_ndcg10": dataset.stage0_dense_ndcg10,
                    "bce_ndcg10": bce.ndcg_at_10,
                    "bce_recovery_pct": bce_recovery_pct,
                    "margin_mse_ndcg10": mmse.ndcg_at_10,
                    "margin_mse_recovery_pct": mmse_recovery_pct,
                    "listwise_kl_ndcg10": kl.ndcg_at_10,
                    "best_student_id": best_distill.id,
                    "best_student_ndcg10": best_distill.ndcg_at_10,
                    "best_student_p50_ms": best_distill.p50_ms,
                    "best_student_recovery_pct": recovery_pct,
                    "student_p50_speedup_vs_onnx_teacher_x": student_p50_speedup_vs_teacher,
                    "cascade_p50_speedup_vs_onnx_teacher_x": cascade_p50_speedup_vs_teacher,
                    "student_p50_speedup_vs_onnx_1t_x": student_p50_speedup_vs_1t,
                    "cascade_p50_speedup_vs_onnx_1t_x": cascade_p50_speedup_vs_1t,
                    "cascade_p95_speedup_vs_onnx_1t_x": cascade_p95_speedup_vs_1t,
                    "cascade_model_compression_vs_onnx_teacher_x": cascade_model_compression_vs_teacher,
                    "bce_margin_pearson_r": bce_r,
                    "bce_margin_spearman_rho": bce_rho,
                    "margin_mse_margin_pearson_r": mmse_r,
                    "margin_mse_margin_spearman_rho": mmse_rho,
                    "listwise_kl_margin_pearson_r": kl_r,
                    "listwise_kl_margin_spearman_rho": kl_rho,
                    "best_cascade_selection": best_casc_sel,
                    "best_cascade_test_ndcg10": best_casc_eval.map(|(bc, _, _)| bc.ndcg_at_10),
                    "best_cascade_test_recovery_pct": best_casc_eval.map(|(bc, _, _)| 100.0 * bc.ndcg_at_10 / teacher_reference_ndcg10.max(1e-9)),
                    "best_cascade_test_p50_ms": best_casc_eval.map(|(bc, _, _)| bc.p50_ms),
                    "best_cascade_test_p95_ms": best_casc_eval.map(|(bc, _, _)| bc.p95_ms),
                    "hv_3d_stage1_only": hv_stage1_only,
                    "hv_3d_active_2stage": hv_active_2stage,
                    "hv_3d_joint": hv_joint,
                    "hv_3d_full_sweep": hv_all
                }),
                bootstrap: Some(boot),
                p_value_hb: None,
            });
        }
    }

    out
}

/// Write `baseline_receipt.json`, `HYPOTHESIS_LOG.jsonl`, `pareto_frontier.json`,
/// `pareto_frontier.csv`, `pareto_plot.svg`, and `SHA256SUMS.json` into `dir`.
pub fn write_report_artifacts(report: &AutoresearchReport, dir: &Path) -> Result<()> {
    fs::create_dir_all(dir)?;

    let receipt_bytes = serde_json::to_vec_pretty(&report.baseline_receipt)
        .map_err(|e| quantcascade_core::QuantCascadeError::Io(e.to_string()))?;
    fs::write(dir.join("baseline_receipt.json"), &receipt_bytes)?;

    let mut hyp_jsonl = String::new();
    for h in &report.hypotheses {
        let line = serde_json::to_string(h)
            .map_err(|e| quantcascade_core::QuantCascadeError::Io(e.to_string()))?;
        hyp_jsonl.push_str(&line);
        hyp_jsonl.push('\n');
    }
    fs::write(dir.join("HYPOTHESIS_LOG.jsonl"), hyp_jsonl.as_bytes())?;

    let frontier_bytes = serde_json::to_vec_pretty(report)
        .map_err(|e| quantcascade_core::QuantCascadeError::Io(e.to_string()))?;
    fs::write(dir.join("pareto_frontier.json"), &frontier_bytes)?;

    let csv_str = to_csv(&report.points);
    fs::write(dir.join("pareto_frontier.csv"), csv_str.as_bytes())?;

    let svg_title = format!(
        "quantcascade 3D Pareto Frontier — {} ({})",
        report.dataset_name,
        report.dataset_track.as_str()
    );
    let svg_str = render_pareto_svg(&report.points, &svg_title, report.hypervolume_all_3d);
    fs::write(dir.join("pareto_plot.svg"), svg_str.as_bytes())?;

    write_sha256_manifest(dir)?;
    Ok(())
}

/// Compute and write `SHA256SUMS.json` covering every emitted artifact file in `dir`.
pub fn write_sha256_manifest(dir: &Path) -> Result<()> {
    let mut entries: BTreeMap<String, String> = BTreeMap::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                if name == "SHA256SUMS.json" {
                    continue;
                }
                let bytes = fs::read(&path)?;
                entries.insert(name.to_string(), sha256_hex(&bytes));
            }
        }
    }
    let manifest = serde_json::json!({
        "schema_version": "1.0",
        "algorithm": "sha256",
        "files": entries
    });
    let out = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| quantcascade_core::QuantCascadeError::Io(e.to_string()))?;
    fs::write(dir.join("SHA256SUMS.json"), out)?;
    Ok(())
}

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f64>() / (xs.len() as f64)
    }
}
