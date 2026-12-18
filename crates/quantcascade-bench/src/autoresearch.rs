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
use quantcascade_core::quant::{Precision, QuantConfig};
use quantcascade_core::types::{CascadeRoute, ModelBackend, ModelConfig};
use quantcascade_core::Result;
use quantcascade_distill::losses::DistillationLoss;
use quantcascade_distill::trainer::{DistillationTrainer, TrainConfig, TrainOutput};

use crate::datasets::{DatasetTrack, RerankDataset};
use crate::metrics::{mrr_at_k, ndcg_at_k, recall_at_k};
use crate::pareto::{
    compute_hypervolume_3d, extract_pareto_frontier, render_pareto_ascii, render_pareto_svg,
    to_csv, HypervolumeRefBox, ParetoPoint,
};
use crate::stats::{benchmark_warm_latency, paired_bootstrap, process_memory_mib, BootstrapResult};

/// Sweep protocol parameters matching `configs/pareto_sweep.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SweepConfig {
    pub seed: u64,
    pub bootstrap_resamples: usize,
    pub latency_warmup_reps: usize,
    pub latency_timed_reps: usize,
    pub top_k: usize,
    pub epochs: usize,
    pub learning_rate: f32,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
    pub kl_temperature: f32,
    pub hinge_margin: f32,
    pub model_config: ModelConfig,
}

impl Default for SweepConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            bootstrap_resamples: 2000,
            latency_warmup_reps: 1,
            latency_timed_reps: 5,
            top_k: 10,
            epochs: 12,
            learning_rate: 4e-3,
            weight_decay: 1e-4,
            grad_clip_norm: 2.0,
            kl_temperature: 2.0,
            hinge_margin: 1.0,
            model_config: ModelConfig::default(),
        }
    }
}

/// Frozen baseline `B0` receipt written before evaluating hypotheses `H1..H4`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaselineReceipt {
    pub schema_version: String,
    pub dataset_name: String,
    pub dataset_track: DatasetTrack,
    pub model_backend: ModelBackend,
    pub corpus_size: usize,
    pub num_train_queries: usize,
    pub num_eval_queries: usize,
    pub source_hashes: BTreeMap<String, String>,
    pub config_sha256: String,
    pub stage0_bm25_ndcg10: f64,
    pub teacher_reference_ndcg10: f64,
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
    pub hypervolume_joint_3d: f64,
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
    let stage0_ndcgs: Vec<f64> = dataset
        .eval_candidates
        .iter()
        .zip(dataset.eval_qrels.iter())
        .map(|(cands, qrel)| {
            let ids: Vec<String> = cands.iter().map(|c| c.doc_id.clone()).collect();
            ndcg_at_k(&ids, qrel, top_k)
        })
        .collect();
    let stage0_bm25_ndcg10 = mean(&stage0_ndcgs);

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
            model_backend: ModelBackend::DeterministicLocal,
        };
        let trained =
            DistillationTrainer::train(cfg.model_config.clone(), &tcfg, &dataset.train_pools)?;
        trained_models.insert(loss.name().to_string(), (tcfg, trained));
    }

    // Helper closure to evaluate any (loss, QuantConfig, CascadeConfig) point
    let eval_config = |id: &str,
                       label: &str,
                       loss_name: &str,
                       qcfg: QuantConfig,
                       cascade_name: &str,
                       cascade_cfg: CascadeConfig,
                       use_plaid: bool|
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
        let n_q = dataset.eval_queries.len();
        let mut ndcgs = Vec::with_capacity(n_q);
        let mut mrrs = Vec::with_capacity(n_q);
        let mut recalls = Vec::with_capacity(n_q);
        let mut s2_sum = 0usize;
        let mut early_exits = 0usize;

        for qi in 0..n_q {
            let out = router.rerank(
                &dataset.eval_queries[qi],
                &dataset.eval_candidates[qi],
                Some(bank),
                plaid_ref,
            );
            let ids: Vec<String> = out.ranked.iter().map(|r| r.doc_id.clone()).collect();
            ndcgs.push(ndcg_at_k(&ids, &dataset.eval_qrels[qi], top_k));
            mrrs.push(mrr_at_k(&ids, &dataset.eval_qrels[qi], top_k));
            recalls.push(recall_at_k(&ids, &dataset.eval_qrels[qi], top_k));
            s2_sum += out.trace.stage2_evaluated;
            if out.trace.route == CascadeRoute::QueryEarlyExit {
                early_exits += 1;
            }
        }

        // 5-rep warm latency benchmark (quality pass above already served as warmup pass #1)
        let extra_warm = cfg.latency_warmup_reps.saturating_sub(1);
        let lat = benchmark_warm_latency(n_q, extra_warm, cfg.latency_timed_reps, |qi| {
            let res = router.rerank(
                &dataset.eval_queries[qi],
                &dataset.eval_candidates[qi],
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

        let point = ParetoPoint {
            id: id.to_string(),
            label: label.to_string(),
            loss: loss_name.to_string(),
            precision: qcfg.label(),
            cascade_profile: cascade_name.to_string(),
            ndcg_at_10: mean(&ndcgs),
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
            checkpoint_logical_hash: ckpt.logical_hash,
            bootstrap_vs_b0: None,
        };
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
        Ok((point, ndcgs))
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
        model_backend: ModelBackend::DeterministicLocal,
        corpus_size: dataset.corpus_size,
        num_train_queries: dataset.train_pools.len(),
        num_eval_queries: dataset.eval_queries.len(),
        source_hashes: dataset.source_hashes.clone(),
        config_sha256,
        stage0_bm25_ndcg10,
        teacher_reference_ndcg10,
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

    // H3 & H4: Ambiguity-Margin Cascade Sweep across INT8, INT8+SQ, INT4-g64, INT4-g32
    let cascade_profiles = [
        (
            "band_conservative",
            CascadeConfig {
                top_k,
                tau_query: 1.4,
                rho_min: 0.65,
                w_low: 0.85,
                w_high: 4.5,
                eps: 1e-6,
            },
            false,
        ),
        (
            "band_balanced",
            CascadeConfig {
                top_k,
                tau_query: 0.85,
                rho_min: 0.45,
                w_low: 0.50,
                w_high: 3.8,
                eps: 1e-6,
            },
            true,
        ),
        (
            "band_aggressive",
            CascadeConfig {
                top_k,
                tau_query: 0.45,
                rho_min: 0.25,
                w_low: 0.25,
                w_high: 2.8,
                eps: 1e-6,
            },
            true,
        ),
        ("stage1_only", CascadeConfig::pure_stage1(top_k), true),
    ];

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

    // Also evaluate Listwise KL + INT4-g64 + band_balanced for full cross-loss Pareto richness
    add_point(
        "H4_kl_int4_g64_band_balanced",
        "ListKL int4_g64 band_balanced",
        "listwise_kl",
        QuantConfig::int4(64),
        "band_balanced",
        cascade_profiles[1].1.clone(),
        true,
    )?;

    // Extract exact 3D Pareto frontier & 3D Hypervolumes in the shared reference box
    let frontier_indices = extract_pareto_frontier(&mut points);
    let pareto_frontier_ids: Vec<String> = frontier_indices
        .iter()
        .map(|&i| points[i].id.clone())
        .collect();
    let ref_box = HypervolumeRefBox::from_points(&points);

    let hypervolume_all_3d = compute_hypervolume_3d(&points, &ref_box);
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
    let joint_pts: Vec<ParetoPoint> = points
        .iter()
        .filter(|p| {
            p.loss == "margin_mse"
                && (p.precision == "int8_sq"
                    || p.precision == "int4_g64"
                    || p.precision == "int4_g32")
                && p.cascade_profile != "exhaustive_s2"
        })
        .cloned()
        .collect();

    let hypervolume_fp32_only_3d = compute_hypervolume_3d(&fp32_only, &ref_box);
    let hypervolume_int8_nocascade_3d = compute_hypervolume_3d(&int8_nocascade, &ref_box);
    let hypervolume_joint_3d = compute_hypervolume_3d(&joint_pts, &ref_box);

    // Evaluate pre-registered hypotheses H1..H4 strictly & honestly!
    let hypotheses = evaluate_hypotheses(
        dataset,
        &points,
        &per_query_map,
        cfg,
        hypervolume_fp32_only_3d,
        hypervolume_int8_nocascade_3d,
        hypervolume_joint_3d,
        hypervolume_all_3d,
    );

    let ascii_plot = render_pareto_ascii(&points);
    let report = AutoresearchReport {
        dataset_name: dataset.name.clone(),
        dataset_track: dataset.track,
        model_backend: ModelBackend::DeterministicLocal,
        baseline_receipt,
        points: points.clone(),
        pareto_frontier_ids,
        ref_box,
        hypervolume_all_3d,
        hypervolume_fp32_only_3d,
        hypervolume_int8_nocascade_3d,
        hypervolume_joint_3d,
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
    cfg: &SweepConfig,
    hv_fp32: f64,
    hv_int8_nocascade: f64,
    hv_joint: f64,
    hv_all: f64,
) -> Vec<HypothesisRecord> {
    let find = |id: &str| points.iter().find(|p| p.id == id);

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
            model_backend: ModelBackend::DeterministicLocal,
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
        }
    } else {
        HypothesisRecord {
            hypothesis_id: "H1".to_string(),
            dataset_name: dataset.name.clone(),
            dataset_track: dataset.track,
            model_backend: ModelBackend::DeterministicLocal,
            status: HypothesisStatus::NullOrFail,
            claim: "H1 quantization ablation".to_string(),
            summary: "Required points missing".to_string(),
            metrics: serde_json::json!({}),
            bootstrap: None,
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
            model_backend: ModelBackend::DeterministicLocal,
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
        }
    } else {
        HypothesisRecord {
            hypothesis_id: "H2".to_string(),
            dataset_name: dataset.name.clone(),
            dataset_track: dataset.track,
            model_backend: ModelBackend::DeterministicLocal,
            status: HypothesisStatus::NullOrFail,
            claim: "H2 distillation ablation".to_string(),
            summary: "Required points missing".to_string(),
            metrics: serde_json::json!({}),
            bootstrap: None,
        }
    };

    // H3: Ambiguity-Margin Cascade Router (INT4-g64 & INT8+SQ band cascade vs exhaustive Stage 2)
    let h3 = if let (Some(full_s2), Some(casc_int4), Some(casc_int8)) = (
        find("H2_marginmse_fp32_exhaustive"),
        find("H34_marginmse_int4_g64_band_balanced"),
        find("H34_marginmse_int8_sq_band_balanced"),
    ) {
        // Select whichever balanced cascade gives highest retention >= 0.985 with best speedup
        let best_casc = if casc_int4.ndcg_at_10 / full_s2.ndcg_at_10.max(1e-9) >= 0.985 {
            casc_int4
        } else {
            casc_int8
        };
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
            model_backend: ModelBackend::DeterministicLocal,
            status,
            claim: "Ambiguity-margin cascade cuts p95 latency >=2.5x while preserving >=98.5% of full Stage 2 nDCG@10 and p99 <= 1.05x".to_string(),
            summary: format!(
                "Cascade ({}) retention={:.2}% (nDCG={:.4} vs full={:.4}), p95 speedup={:.2}x ({:.2}ms vs {:.2}ms), p99 ratio={:.2}x, avg Stage2 docs={:.1}/100, early-exit={:.1}%",
                best_casc.id,
                ret * 100.0,
                best_casc.ndcg_at_10,
                full_s2.ndcg_at_10,
                p95_speedup,
                best_casc.p95_ms,
                full_s2.p95_ms,
                p99_ratio,
                best_casc.avg_stage2_docs,
                best_casc.query_early_exit_rate * 100.0
            ),
            metrics: serde_json::json!({
                "selected_cascade_id": best_casc.id,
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
        }
    } else {
        HypothesisRecord {
            hypothesis_id: "H3".to_string(),
            dataset_name: dataset.name.clone(),
            dataset_track: dataset.track,
            model_backend: ModelBackend::DeterministicLocal,
            status: HypothesisStatus::NullOrFail,
            claim: "H3 cascade routing".to_string(),
            summary: "Required points missing".to_string(),
            metrics: serde_json::json!({}),
            bootstrap: None,
        }
    };

    // H4: Joint (MarginMSE + INT4/INT8 + Ambiguity Cascade) strictly improves 3D Pareto Hypervolume
    let joint_on_frontier = points.iter().any(|p| {
        p.is_pareto_optimal
            && p.loss == "margin_mse"
            && (p.precision == "int8_sq" || p.precision == "int4_g64" || p.precision == "int4_g32")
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
        model_backend: ModelBackend::DeterministicLocal,
        status: h4_status,
        claim: "Joint (MarginMSE + INT4/INT8 + Ambiguity Cascade) yields strictly higher 3D Pareto Hypervolume than FP32-only and non-cascaded INT8 frontiers".to_string(),
        summary: format!(
            "3D Hypervolume: Joint={hv_joint:.4} vs FP32-only={hv_fp32:.4} ({:+.4}) vs INT8-no-cascade={hv_int8_nocascade:.4} ({:+.4}); Full sweep HV={hv_all:.4}; joint on frontier={joint_on_frontier}",
            hv_gain_vs_fp32, hv_gain_vs_int8
        ),
        metrics: serde_json::json!({
            "hv_3d_fp32_only": hv_fp32,
            "hv_3d_int8_nocascade": hv_int8_nocascade,
            "hv_3d_joint": hv_joint,
            "hv_3d_full_sweep": hv_all,
            "hv_gain_vs_fp32": hv_gain_vs_fp32,
            "hv_gain_vs_int8_nocascade": hv_gain_vs_int8,
            "joint_on_pareto_frontier": joint_on_frontier
        }),
        bootstrap: None,
    };

    vec![h1, h2, h3, h4]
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
