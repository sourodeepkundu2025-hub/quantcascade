//! `quantcascade` CLI: `distill | quantize | rerank | pareto | eval | hash-verify`.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

use quantcascade_bench::autoresearch::{
    run_autoresearch_sweep, write_sha256_manifest, HypothesisRecord, SweepConfig,
};
use quantcascade_bench::datasets::{
    generate_synth_hardneg_dataset, load_beir_neural_teacher_dataset, load_beir_rerank_dataset,
};
use quantcascade_bench::metrics::{mrr_at_k, ndcg_at_k, recall_at_k};
use quantcascade_bench::pareto::{render_pareto_svg, to_csv};
use quantcascade_bench::stats::benchmark_warm_latency;
use quantcascade_core::cascade::{CascadeConfig, CascadeRouter};
use quantcascade_core::checkpoint::{QcrCheckpoint, QcrHeader};
use quantcascade_core::maxsim::{MaxSimScorer, PlaidCentroidIndex, QuantizedTokenBank};
use quantcascade_core::quant::QuantConfig;
use quantcascade_core::types::{ModelBackend, ModelConfig};
use quantcascade_distill::losses::DistillationLoss;
use quantcascade_distill::trainer::{DistillationTrainer, TrainConfig};

#[derive(Parser)]
#[command(
    name = "quantcascade",
    version,
    about = "Multi-precision quantized & MarginMSE-distilled cascade reranker and 3D Pareto engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Distill a compact cross-interaction student and export a deterministic `.qcr` checkpoint.
    Distill {
        /// Loss objective: margin_mse | listwise_kl | pairwise_hinge | bce
        #[arg(long, default_value = "margin_mse")]
        loss: String,
        /// Target precision: fp32 | fp16_sim | int8 | int8_sq | int4_g32 | int4_g64 | int4_g128
        #[arg(long, default_value = "fp32")]
        precision: String,
        /// Optional BEIR dataset directory (if omitted, uses synthetic Track S train split)
        #[arg(long)]
        beir_dir: Option<PathBuf>,
        /// Output `.qcr` checkpoint path
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 12)]
        epochs: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Re-quantize an existing `.qcr` checkpoint (containing FP32 master weights) to a new precision.
    Quantize {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        /// Target precision: fp32 | fp16_sim | int8 | int8_sq | int4_g32 | int4_g64 | int4_g128
        #[arg(long)]
        precision: String,
    },
    /// Run a single `.qcr` checkpoint through the ambiguity-margin cascade on Track S or BEIR Track R.
    Rerank {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        beir_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 0.85)]
        tau_query: f32,
        #[arg(long, default_value_t = 0.45)]
        rho_min: f32,
        #[arg(long, default_value_t = 0.50)]
        w_low: f32,
        #[arg(long, default_value_t = 3.8)]
        w_high: f32,
        #[arg(long, default_value_t = 10)]
        top_k: usize,
    },
    /// Run full `/autoresearch` `B0` + `H1..H4` 3D Pareto frontier sweep on Track S or Track R BEIR.
    Pareto {
        /// Dataset mode: `synth` (Track S 500x100) or `beir` (Track R real BEIR directory)
        #[arg(long, default_value = "synth")]
        dataset: String,
        /// Optional protocol config JSON (`configs/pareto_sweep.json`)
        #[arg(long)]
        config: Option<PathBuf>,
        /// Path to BEIR directory (required when `--dataset beir`)
        #[arg(long)]
        beir_dir: Option<PathBuf>,
        /// Optional real ONNX cross-encoder teacher JSONL (`minilm_ce_*_top100.jsonl`) for Track R-Neural (`H5`)
        #[arg(long)]
        teacher_jsonl: Option<PathBuf>,
        /// Model backend provenance label (`deterministic_local | onnx_minilm_l6_v2_teacher | onnx_neural`)
        #[arg(long, default_value = "deterministic_local")]
        model_backend: String,
        /// Optional human-readable teacher model identifier for receipts
        #[arg(long, default_value = "Xenova/ms-marco-MiniLM-L-6-v2")]
        teacher_model_name: String,
        /// Dataset label (e.g. `scifact`, `nfcorpus`, `quantcascade-synth-hardneg`)
        #[arg(long)]
        name: Option<String>,
        /// Directory where `baseline_receipt.json`, `HYPOTHESIS_LOG.jsonl`, `pareto_frontier.*`,
        /// `pareto_plot.svg`, and `SHA256SUMS.json` will be emitted.
        #[arg(long, default_value = "results")]
        output_dir: PathBuf,
        #[arg(long, default_value_t = 12)]
        epochs: usize,
        #[arg(long, default_value_t = 500)]
        synth_eval_queries: usize,
        #[arg(long, default_value_t = 240)]
        train_queries: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Run Track R-Neural distillation & 3D Pareto sweeps against real ONNX MiniLM teacher JSONLs.
    EvalNeural {
        /// Optional protocol config JSON (`configs/pareto_sweep.json`)
        #[arg(long)]
        config: Option<PathBuf>,
        /// Optional single-thread ONNX teacher latency JSON (`results/onnx_teacher_1t_latency.json`)
        #[arg(long)]
        teacher_1t_json: Option<PathBuf>,
        /// Output directory (preserves existing files, merges Track R-Neural into HYPOTHESIS_LOG.jsonl,
        /// writes `pareto_neural_{scifact,nfcorpus}.{json,csv,svg}` and updates `SHA256SUMS.json`).
        #[arg(long, default_value = "results")]
        output_dir: PathBuf,
        /// Path to real BEIR `scifact` directory
        #[arg(long)]
        scifact_dir: Option<PathBuf>,
        /// Path to real ONNX MiniLM teacher JSONL for BEIR `scifact`
        #[arg(long)]
        scifact_teacher_jsonl: Option<PathBuf>,
        /// Path to real BEIR `nfcorpus` directory
        #[arg(long)]
        nfcorpus_dir: Option<PathBuf>,
        /// Path to real ONNX MiniLM teacher JSONL for BEIR `nfcorpus`
        #[arg(long)]
        nfcorpus_teacher_jsonl: Option<PathBuf>,
        /// Model backend provenance label
        #[arg(long, default_value = "onnx_minilm_l6_v2_teacher")]
        model_backend: String,
        /// Teacher model provenance identifier
        #[arg(long, default_value = "Xenova/ms-marco-MiniLM-L-6-v2")]
        teacher_model_name: String,
        #[arg(long, default_value_t = 14)]
        epochs: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Run combined Track S + multiple Track R BEIR datasets into a unified `results/` directory.
    Eval {
        /// Optional protocol config JSON (`configs/pareto_sweep.json`)
        #[arg(long)]
        config: Option<PathBuf>,
        /// Output directory for unified receipts, combined HYPOTHESIS_LOG.jsonl, Pareto files & SHA256SUMS.json.
        #[arg(long, default_value = "results")]
        output_dir: PathBuf,
        /// Optional path to real BEIR `scifact` directory
        #[arg(long)]
        scifact_dir: Option<PathBuf>,
        /// Optional path to real BEIR `nfcorpus` directory
        #[arg(long)]
        nfcorpus_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 14)]
        epochs: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Verify `.qcr` integrity and print its canonical SHA-256 `logical_hash`.
    HashVerify {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        compare: Option<PathBuf>,
    },
}

fn parse_precision(s: &str) -> Result<QuantConfig, String> {
    match s {
        "fp32" => Ok(QuantConfig::fp32()),
        "fp16_sim" => Ok(QuantConfig::fp16_sim()),
        "int8" => Ok(QuantConfig::int8(None)),
        "int8_sq" => Ok(QuantConfig::int8(Some(0.5))),
        "int4_g32" => Ok(QuantConfig::int4(32)),
        "int4_g64" => Ok(QuantConfig::int4(64)),
        "int4_g128" => Ok(QuantConfig::int4(128)),
        other => Err(format!(
            "unsupported precision '{other}' (expected fp32|fp16_sim|int8|int8_sq|int4_g32|int4_g64|int4_g128)"
        )),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Commands::Distill {
            loss,
            precision,
            beir_dir,
            output,
            epochs,
            seed,
        } => {
            let loss_obj = DistillationLoss::from_name(&loss, 2.0, 1.0)
                .ok_or_else(|| format!("unknown loss '{loss}'"))?;
            let qcfg = parse_precision(&precision)?;
            let model_cfg = ModelConfig::default();
            let ds = if let Some(dir) = beir_dir {
                load_beir_rerank_dataset("beir_custom", &dir, &model_cfg, 100, 200, seed)
                    .map_err(|e| e.to_string())?
            } else {
                generate_synth_hardneg_dataset(&model_cfg, 160, 100, 100, seed)
            };
            let tcfg = TrainConfig {
                loss: loss_obj,
                epochs,
                seed,
                model_backend: ModelBackend::DeterministicLocal,
                ..TrainConfig::default()
            };
            let trained = DistillationTrainer::train(model_cfg, &tcfg, &ds.train_pools)
                .map_err(|e| e.to_string())?;
            let ckpt =
                DistillationTrainer::export_checkpoint(&trained, &tcfg, qcfg, true, Some(&output))
                    .map_err(|e| e.to_string())?;
            println!(
                "exported {} | loss={} | precision={} | logical_hash={} | bytes={}",
                output.display(),
                loss_obj.name(),
                qcfg.label(),
                ckpt.logical_hash,
                ckpt.reranker.memory_bytes()
            );
            Ok(())
        }
        Commands::Quantize {
            input,
            output,
            precision,
        } => {
            let ckpt = QcrCheckpoint::load_from_path(&input).map_err(|e| e.to_string())?;
            let master = ckpt.fp32_master.ok_or_else(|| {
                "input checkpoint does not embed FP32 master weights; distill with master export first"
                    .to_string()
            })?;
            let qcfg = parse_precision(&precision)?;
            let quant = master.quantize(qcfg, None).map_err(|e| e.to_string())?;
            let header = QcrHeader {
                quant_config: qcfg,
                has_fp32_master: false,
                ..ckpt.header
            };
            let out_ckpt = QcrCheckpoint::build(header, quant, None).map_err(|e| e.to_string())?;
            out_ckpt.save_to_path(&output).map_err(|e| e.to_string())?;
            println!(
                "quantized {} -> {} | precision={} | logical_hash={} | weight_bytes={}",
                input.display(),
                output.display(),
                qcfg.label(),
                out_ckpt.logical_hash,
                out_ckpt.reranker.memory_bytes()
            );
            Ok(())
        }
        Commands::Rerank {
            checkpoint,
            beir_dir,
            tau_query,
            rho_min,
            w_low,
            w_high,
            top_k,
        } => {
            let ckpt = QcrCheckpoint::load_from_path(&checkpoint).map_err(|e| e.to_string())?;
            let ds = if let Some(dir) = beir_dir {
                load_beir_rerank_dataset("beir_eval", &dir, &ckpt.header.model_config, 100, 64, 42)
                    .map_err(|e| e.to_string())?
            } else {
                generate_synth_hardneg_dataset(&ckpt.header.model_config, 64, 200, 100, 42)
            };
            let bank = QuantizedTokenBank::build(&ds.bank_tokens, ckpt.header.quant_config)
                .map_err(|e| e.to_string())?;
            let plaid = PlaidCentroidIndex::build(
                &ds.bank_tokens,
                ckpt.header.model_config.plaid_centroids,
                42,
            );
            let router = CascadeRouter::new(
                MaxSimScorer {
                    projection: None,
                    stage0_prior_weight: 0.30,
                    plaid_prune_top_m: Some(64),
                },
                ckpt.reranker,
                CascadeConfig {
                    top_k,
                    tau_query,
                    rho_min,
                    w_low,
                    w_high,
                    eps: 1e-6,
                },
            );
            let mut ndcgs = Vec::new();
            let mut mrrs = Vec::new();
            let mut recalls = Vec::new();
            let mut s2_total = 0usize;
            for qi in 0..ds.eval_queries.len() {
                let out = router.rerank(
                    &ds.eval_queries[qi],
                    &ds.eval_candidates[qi],
                    Some(&bank),
                    Some(&plaid),
                );
                let ids: Vec<String> = out.ranked.iter().map(|r| r.doc_id.clone()).collect();
                ndcgs.push(ndcg_at_k(&ids, &ds.eval_qrels[qi], top_k));
                mrrs.push(mrr_at_k(&ids, &ds.eval_qrels[qi], top_k));
                recalls.push(recall_at_k(&ids, &ds.eval_qrels[qi], top_k));
                s2_total += out.trace.stage2_evaluated;
            }
            let lat = benchmark_warm_latency(ds.eval_queries.len(), 1, 5, |qi| {
                let r = router.rerank(
                    &ds.eval_queries[qi],
                    &ds.eval_candidates[qi],
                    Some(&bank),
                    Some(&plaid),
                );
                std::hint::black_box(r.ranked.len());
            });
            let mean = |v: &[f64]| v.iter().sum::<f64>() / (v.len().max(1) as f64);
            println!(
                "dataset={} ({}) | nDCG@{}={:.4} | MRR@{}={:.4} | Recall@{}={:.4} | p50={:.2}ms | p95={:.2}ms | avg_s2={:.1} | hash={}",
                ds.name,
                ds.track.as_str(),
                top_k,
                mean(&ndcgs),
                top_k,
                mean(&mrrs),
                top_k,
                mean(&recalls),
                lat.p50_ms.median,
                lat.p95_ms.median,
                s2_total as f64 / ds.eval_queries.len().max(1) as f64,
                ckpt.logical_hash
            );
            Ok(())
        }
        Commands::Pareto {
            config,
            dataset,
            beir_dir,
            teacher_jsonl,
            model_backend,
            teacher_model_name,
            name,
            output_dir,
            epochs,
            synth_eval_queries,
            train_queries,
            seed,
        } => {
            let backend = ModelBackend::parse_label(&model_backend)
                .ok_or_else(|| format!("unsupported --model-backend '{model_backend}'"))?;
            let mut sweep_cfg = if let Some(ref cfg_path) = config {
                SweepConfig::from_protocol_file(cfg_path).map_err(|e| e.to_string())?
            } else {
                SweepConfig::default()
            };
            sweep_cfg.seed = seed;
            sweep_cfg.epochs = epochs;
            sweep_cfg.model_backend =
                if teacher_jsonl.is_some() && backend == ModelBackend::DeterministicLocal {
                    ModelBackend::OnnxMinilmL6V2Teacher
                } else {
                    backend
                };
            let ds = match dataset.as_str() {
                "synth" => generate_synth_hardneg_dataset(
                    &sweep_cfg.model_config,
                    train_queries,
                    synth_eval_queries,
                    100,
                    seed,
                ),
                "beir" => {
                    let dir = beir_dir
                        .ok_or_else(|| "--beir-dir is required when --dataset beir".to_string())?;
                    let ds_name = name.unwrap_or_else(|| {
                        dir.file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("beir")
                            .to_string()
                    });
                    if let Some(tpath) = teacher_jsonl {
                        load_beir_neural_teacher_dataset(
                            &ds_name,
                            &dir,
                            &tpath,
                            &teacher_model_name,
                            &sweep_cfg.model_config,
                            train_queries,
                            seed,
                        )
                        .map_err(|e| e.to_string())?
                    } else {
                        load_beir_rerank_dataset(
                            &ds_name,
                            &dir,
                            &sweep_cfg.model_config,
                            100,
                            train_queries,
                            seed,
                        )
                        .map_err(|e| e.to_string())?
                    }
                }
                other => {
                    return Err(format!(
                        "unsupported --dataset '{other}' (expected synth|beir)"
                    ));
                }
            };
            let report = run_autoresearch_sweep(&ds, &sweep_cfg, Some(&output_dir))
                .map_err(|e| e.to_string())?;
            println!("{}", report.ascii_plot);
            for h in &report.hypotheses {
                println!("[{}] {:?}: {}", h.hypothesis_id, h.status, h.summary);
            }
            println!(
                "artifacts written to {} (3D HV={:.4}, frontier={}/{})",
                output_dir.display(),
                report.hypervolume_all_3d,
                report.pareto_frontier_ids.len(),
                report.points.len()
            );
            Ok(())
        }
        Commands::EvalNeural {
            config,
            teacher_1t_json,
            output_dir,
            scifact_dir,
            scifact_teacher_jsonl,
            nfcorpus_dir,
            nfcorpus_teacher_jsonl,
            model_backend,
            teacher_model_name,
            epochs,
            seed,
        } => {
            fs::create_dir_all(&output_dir).map_err(|e| e.to_string())?;
            let backend = ModelBackend::parse_label(&model_backend)
                .ok_or_else(|| format!("unsupported --model-backend '{model_backend}'"))?;
            let mut sweep_cfg = if let Some(ref cfg_path) = config {
                SweepConfig::from_protocol_file(cfg_path).map_err(|e| e.to_string())?
            } else {
                SweepConfig::default()
            };
            sweep_cfg.seed = seed;
            sweep_cfg.epochs = epochs;
            sweep_cfg.model_backend = backend;

            let teacher_1t_val: Option<serde_json::Value> = match teacher_1t_json {
                Some(ref p) => {
                    let raw = fs::read_to_string(p).map_err(|e| e.to_string())?;
                    Some(serde_json::from_str(&raw).map_err(|e| e.to_string())?)
                }
                None => None,
            };
            let apply_1t = |ds: &mut quantcascade_bench::datasets::RerankDataset, key: &str| {
                if let Some(ref root) = teacher_1t_val {
                    if let Some(entry) = root.get("datasets").and_then(|d| d.get(key)) {
                        ds.teacher_p50_ms_1t =
                            entry.get("p50_ms").and_then(serde_json::Value::as_f64);
                        ds.teacher_p95_ms_1t =
                            entry.get("p95_ms").and_then(serde_json::Value::as_f64);
                        ds.teacher_p99_ms_1t =
                            entry.get("p99_ms").and_then(serde_json::Value::as_f64);
                        ds.teacher_1t_num_queries = entry
                            .get("num_queries")
                            .and_then(serde_json::Value::as_u64)
                            .map(|n| n as usize);
                    }
                }
            };

            let mut neural_reports = Vec::new();

            if let (Some(dir), Some(tpath)) = (scifact_dir, scifact_teacher_jsonl) {
                eprintln!(
                    "[eval-neural] starting Track R-Neural (beir-scifact + MiniLM-L-6-v2)..."
                );
                let mut ds = load_beir_neural_teacher_dataset(
                    "beir-scifact-neural",
                    &dir,
                    &tpath,
                    &teacher_model_name,
                    &sweep_cfg.model_config,
                    240,
                    seed,
                )
                .map_err(|e| e.to_string())?;
                apply_1t(&mut ds, "scifact");
                let rep =
                    run_autoresearch_sweep(&ds, &sweep_cfg, None).map_err(|e| e.to_string())?;
                fs::write(
                    output_dir.join("pareto_neural_scifact.json"),
                    serde_json::to_vec_pretty(&rep).map_err(|e| e.to_string())?,
                )
                .map_err(|e| e.to_string())?;
                fs::write(
                    output_dir.join("pareto_neural_scifact.csv"),
                    to_csv(&rep.points),
                )
                .map_err(|e| e.to_string())?;
                fs::write(
                    output_dir.join("pareto_neural_scifact.svg"),
                    render_pareto_svg(
                        &rep.points,
                        "quantcascade v0.3 3D Pareto — BEIR SciFact (Track R-Neural: MiniLM-L-6-v2)",
                        rep.hypervolume_all_3d,
                    ),
                )
                .map_err(|e| e.to_string())?;
                neural_reports.push(rep);
            }

            if let (Some(dir), Some(tpath)) = (nfcorpus_dir, nfcorpus_teacher_jsonl) {
                eprintln!(
                    "[eval-neural] starting Track R-Neural (beir-nfcorpus + MiniLM-L-6-v2)..."
                );
                let mut ds = load_beir_neural_teacher_dataset(
                    "beir-nfcorpus-neural",
                    &dir,
                    &tpath,
                    &teacher_model_name,
                    &sweep_cfg.model_config,
                    240,
                    seed,
                )
                .map_err(|e| e.to_string())?;
                apply_1t(&mut ds, "nfcorpus");
                let rep =
                    run_autoresearch_sweep(&ds, &sweep_cfg, None).map_err(|e| e.to_string())?;
                fs::write(
                    output_dir.join("pareto_neural_nfcorpus.json"),
                    serde_json::to_vec_pretty(&rep).map_err(|e| e.to_string())?,
                )
                .map_err(|e| e.to_string())?;
                fs::write(
                    output_dir.join("pareto_neural_nfcorpus.csv"),
                    to_csv(&rep.points),
                )
                .map_err(|e| e.to_string())?;
                fs::write(
                    output_dir.join("pareto_neural_nfcorpus.svg"),
                    render_pareto_svg(
                        &rep.points,
                        "quantcascade v0.3 3D Pareto — BEIR NFCorpus (Track R-Neural: MiniLM-L-6-v2)",
                        rep.hypervolume_all_3d,
                    ),
                )
                .map_err(|e| e.to_string())?;
                neural_reports.push(rep);
            }

            if neural_reports.is_empty() {
                return Err("provide at least one (--scifact-dir & --scifact-teacher-jsonl) or (--nfcorpus-dir & --nfcorpus-teacher-jsonl)".to_string());
            }

            // Write Track R-Neural baseline receipt bundle
            let receipts: Vec<_> = neural_reports.iter().map(|r| &r.baseline_receipt).collect();
            let receipt_bundle = serde_json::json!({
                "schema_version": "1.1",
                "project": "quantcascade",
                "model_backend": backend.as_str(),
                "teacher_model": teacher_model_name,
                "baselines": receipts
            });
            fs::write(
                output_dir.join("neural_baseline_receipt.json"),
                serde_json::to_vec_pretty(&receipt_bundle).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;

            // Merge Track R-Neural hypotheses cleanly into HYPOTHESIS_LOG.jsonl (idempotent: preserves v0.1 entries!)
            let hyp_path = output_dir.join("HYPOTHESIS_LOG.jsonl");
            let mut merged: Vec<HypothesisRecord> = Vec::new();
            let new_keys: std::collections::HashSet<(String, ModelBackend)> = neural_reports
                .iter()
                .map(|r| (r.dataset_name.clone(), r.model_backend))
                .collect();
            if hyp_path.exists() {
                if let Ok(existing) = fs::read_to_string(&hyp_path) {
                    for line in existing.lines() {
                        let t = line.trim();
                        if t.is_empty() {
                            continue;
                        }
                        if let Ok(rec) = serde_json::from_str::<HypothesisRecord>(t) {
                            if !new_keys.contains(&(rec.dataset_name.clone(), rec.model_backend)) {
                                merged.push(rec);
                            }
                        }
                    }
                }
            }
            for rep in &neural_reports {
                merged.extend(rep.hypotheses.iter().cloned());
            }
            let mut hyp_out = String::new();
            for rec in &merged {
                hyp_out.push_str(&serde_json::to_string(rec).map_err(|e| e.to_string())?);
                hyp_out.push('\n');
            }
            fs::write(&hyp_path, hyp_out.as_bytes()).map_err(|e| e.to_string())?;

            // Recompute SHA256SUMS.json over ALL files in output_dir
            write_sha256_manifest(&output_dir).map_err(|e| e.to_string())?;

            for rep in &neural_reports {
                println!(
                    "\n=== {} ({}) | RRF={:.4} | BGE={:.4} | RealMiniLM={:.4} | B0={:.4} | HV_3D={:.4} ===",
                    rep.dataset_name,
                    rep.dataset_track.as_str(),
                    rep.baseline_receipt.stage0_rrf_ndcg10.unwrap_or(0.0),
                    rep.baseline_receipt.stage0_dense_ndcg10.unwrap_or(0.0),
                    rep.baseline_receipt.teacher_reference_ndcg10,
                    rep.baseline_receipt.b0_point.ndcg_at_10,
                    rep.hypervolume_all_3d
                );
                println!("{}", rep.ascii_plot);
                for h in &rep.hypotheses {
                    println!("  [{}] {:?}: {}", h.hypothesis_id, h.status, h.summary);
                }
            }
            Ok(())
        }
        Commands::Eval {
            config,
            output_dir,
            scifact_dir,
            nfcorpus_dir,
            epochs,
            seed,
        } => {
            fs::create_dir_all(&output_dir).map_err(|e| e.to_string())?;
            let mut sweep_cfg = if let Some(ref cfg_path) = config {
                SweepConfig::from_protocol_file(cfg_path).map_err(|e| e.to_string())?
            } else {
                SweepConfig::default()
            };
            sweep_cfg.seed = seed;
            sweep_cfg.epochs = epochs;

            let mut all_reports = Vec::new();
            let mut all_hyps_jsonl = String::new();

            // Track S: quantcascade-synth-hardneg (500 eval queries x 100 hard-negative candidates)
            eprintln!("[eval] starting Track S (quantcascade-synth-hardneg 500x100)...");
            let ds_synth =
                generate_synth_hardneg_dataset(&sweep_cfg.model_config, 240, 500, 100, seed);
            let rep_synth =
                run_autoresearch_sweep(&ds_synth, &sweep_cfg, None).map_err(|e| e.to_string())?;
            eprintln!(
                "[eval] finished Track S: B0={:.4} HV_3D={:.4}",
                rep_synth.baseline_receipt.b0_point.ndcg_at_10, rep_synth.hypervolume_all_3d
            );
            fs::write(
                output_dir.join("pareto_synth.json"),
                serde_json::to_vec_pretty(&rep_synth).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            fs::write(
                output_dir.join("pareto_synth.csv"),
                to_csv(&rep_synth.points),
            )
            .map_err(|e| e.to_string())?;
            fs::write(
                output_dir.join("pareto_plot_synth.svg"),
                render_pareto_svg(
                    &rep_synth.points,
                    "quantcascade 3D Pareto — quantcascade-synth-hardneg (Track S)",
                    rep_synth.hypervolume_all_3d,
                ),
            )
            .map_err(|e| e.to_string())?;
            for h in &rep_synth.hypotheses {
                all_hyps_jsonl.push_str(&serde_json::to_string(h).map_err(|e| e.to_string())?);
                all_hyps_jsonl.push('\n');
            }
            all_reports.push(rep_synth);

            // Track R: Real BEIR SciFact
            if let Some(dir) = scifact_dir {
                eprintln!("[eval] starting Track R (BEIR scifact)...");
                let ds_sf = load_beir_rerank_dataset(
                    "beir-scifact",
                    &dir,
                    &sweep_cfg.model_config,
                    100,
                    240,
                    seed,
                )
                .map_err(|e| e.to_string())?;
                let rep_sf =
                    run_autoresearch_sweep(&ds_sf, &sweep_cfg, None).map_err(|e| e.to_string())?;
                eprintln!(
                    "[eval] finished Track R scifact: B0={:.4} HV_3D={:.4}",
                    rep_sf.baseline_receipt.b0_point.ndcg_at_10, rep_sf.hypervolume_all_3d
                );
                fs::write(
                    output_dir.join("pareto_scifact.json"),
                    serde_json::to_vec_pretty(&rep_sf).map_err(|e| e.to_string())?,
                )
                .map_err(|e| e.to_string())?;
                fs::write(
                    output_dir.join("pareto_scifact.csv"),
                    to_csv(&rep_sf.points),
                )
                .map_err(|e| e.to_string())?;
                fs::write(
                    output_dir.join("pareto_plot_scifact.svg"),
                    render_pareto_svg(
                        &rep_sf.points,
                        "quantcascade 3D Pareto — BEIR SciFact (Track R)",
                        rep_sf.hypervolume_all_3d,
                    ),
                )
                .map_err(|e| e.to_string())?;
                for h in &rep_sf.hypotheses {
                    all_hyps_jsonl.push_str(&serde_json::to_string(h).map_err(|e| e.to_string())?);
                    all_hyps_jsonl.push('\n');
                }
                all_reports.push(rep_sf);
            }

            // Track R: Real BEIR NFCorpus
            if let Some(dir) = nfcorpus_dir {
                eprintln!("[eval] starting Track R (BEIR nfcorpus)...");
                let ds_nf = load_beir_rerank_dataset(
                    "beir-nfcorpus",
                    &dir,
                    &sweep_cfg.model_config,
                    100,
                    240,
                    seed,
                )
                .map_err(|e| e.to_string())?;
                let rep_nf =
                    run_autoresearch_sweep(&ds_nf, &sweep_cfg, None).map_err(|e| e.to_string())?;
                eprintln!(
                    "[eval] finished Track R nfcorpus: B0={:.4} HV_3D={:.4}",
                    rep_nf.baseline_receipt.b0_point.ndcg_at_10, rep_nf.hypervolume_all_3d
                );
                fs::write(
                    output_dir.join("pareto_nfcorpus.json"),
                    serde_json::to_vec_pretty(&rep_nf).map_err(|e| e.to_string())?,
                )
                .map_err(|e| e.to_string())?;
                fs::write(
                    output_dir.join("pareto_nfcorpus.csv"),
                    to_csv(&rep_nf.points),
                )
                .map_err(|e| e.to_string())?;
                fs::write(
                    output_dir.join("pareto_plot_nfcorpus.svg"),
                    render_pareto_svg(
                        &rep_nf.points,
                        "quantcascade 3D Pareto — BEIR NFCorpus (Track R)",
                        rep_nf.hypervolume_all_3d,
                    ),
                )
                .map_err(|e| e.to_string())?;
                for h in &rep_nf.hypotheses {
                    all_hyps_jsonl.push_str(&serde_json::to_string(h).map_err(|e| e.to_string())?);
                    all_hyps_jsonl.push('\n');
                }
                all_reports.push(rep_nf);
            }

            // Write canonical top-level required receipts & primary Pareto artifacts
            let receipts: Vec<_> = all_reports.iter().map(|r| &r.baseline_receipt).collect();
            let receipt_bundle = serde_json::json!({
                "schema_version": "1.0",
                "project": "quantcascade",
                "model_backend": "deterministic_local",
                "baselines": receipts
            });
            fs::write(
                output_dir.join("baseline_receipt.json"),
                serde_json::to_vec_pretty(&receipt_bundle).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;

            fs::write(
                output_dir.join("HYPOTHESIS_LOG.jsonl"),
                all_hyps_jsonl.as_bytes(),
            )
            .map_err(|e| e.to_string())?;

            // Primary Pareto showcase files: prefer BEIR SciFact if present, else Track S
            let primary = all_reports
                .iter()
                .find(|r| r.dataset_name == "beir-scifact")
                .unwrap_or(&all_reports[0]);
            fs::write(
                output_dir.join("pareto_frontier.json"),
                serde_json::to_vec_pretty(&all_reports).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            fs::write(
                output_dir.join("pareto_frontier.csv"),
                to_csv(&primary.points),
            )
            .map_err(|e| e.to_string())?;
            fs::write(
                output_dir.join("pareto_plot.svg"),
                render_pareto_svg(
                    &primary.points,
                    &format!(
                        "quantcascade 3D Pareto Frontier — {} ({})",
                        primary.dataset_name,
                        primary.dataset_track.as_str()
                    ),
                    primary.hypervolume_all_3d,
                ),
            )
            .map_err(|e| e.to_string())?;

            write_sha256_manifest(&output_dir).map_err(|e| e.to_string())?;

            for rep in &all_reports {
                println!(
                    "\n=== {} ({}) | Stage0={:.4} | Teacher={:.4} | B0={:.4} | HV_3D={:.4} ===",
                    rep.dataset_name,
                    rep.dataset_track.as_str(),
                    rep.baseline_receipt.stage0_bm25_ndcg10,
                    rep.baseline_receipt.teacher_reference_ndcg10,
                    rep.baseline_receipt.b0_point.ndcg_at_10,
                    rep.hypervolume_all_3d
                );
                println!("{}", rep.ascii_plot);
                for h in &rep.hypotheses {
                    println!("  [{}] {:?}: {}", h.hypothesis_id, h.status, h.summary);
                }
            }
            Ok(())
        }
        Commands::HashVerify {
            checkpoint,
            compare,
        } => {
            let ckpt1 = QcrCheckpoint::load_from_path(&checkpoint).map_err(|e| e.to_string())?;
            println!(
                "verified {} | logical_hash={} | precision={} | loss={}",
                checkpoint.display(),
                ckpt1.logical_hash,
                ckpt1.header.quant_config.label(),
                ckpt1.header.loss_name
            );
            if let Some(other) = compare {
                let ckpt2 = QcrCheckpoint::load_from_path(&other).map_err(|e| e.to_string())?;
                if ckpt1.logical_hash != ckpt2.logical_hash {
                    return Err(format!(
                        "logical_hash MISMATCH: {} != {}",
                        ckpt1.logical_hash, ckpt2.logical_hash
                    ));
                }
                println!(
                    "MATCH: dual-build logical_hash identical ({})",
                    ckpt1.logical_hash
                );
            }
            Ok(())
        }
    }
}
