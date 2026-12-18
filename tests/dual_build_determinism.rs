//! Clean-room dual-build `.qcr` `logical_hash` determinism & fail-closed corruption test.

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use quantcascade_bench::datasets::generate_synth_hardneg_dataset;
use quantcascade_core::checkpoint::QcrCheckpoint;
use quantcascade_core::quant::QuantConfig;
use quantcascade_core::types::{ModelBackend, ModelConfig};
use quantcascade_distill::losses::DistillationLoss;
use quantcascade_distill::trainer::{DistillationTrainer, TrainConfig};

#[test]
fn dual_build_qcr_logical_hash_is_bit_identical_and_tamper_evident() {
    let cfg = ModelConfig {
        token_dim: 64,
        proj_dim: 32,
        num_heads: 4,
        mlp_hidden1: 48,
        mlp_hidden2: 24,
        max_query_tokens: 10,
        max_doc_tokens: 16,
        plaid_centroids: 8,
    };
    let tcfg = TrainConfig {
        loss: DistillationLoss::MarginMse {
            min_teacher_gap: 0.02,
        },
        epochs: 4,
        batch_size: 4,
        learning_rate: 4e-3,
        min_learning_rate: 2e-4,
        weight_decay: 1e-4,
        grad_clip_norm: 2.0,
        seed: 42,
        model_backend: ModelBackend::DeterministicLocal,
    };

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir_a = std::env::temp_dir().join(format!("qc_dual_a_{nonce}"));
    let dir_b = std::env::temp_dir().join(format!("qc_dual_b_{nonce}"));
    fs::create_dir_all(&dir_a).expect("mkdir a");
    fs::create_dir_all(&dir_b).expect("mkdir b");

    // Two completely independent clean builds from scratch
    let ds_a = generate_synth_hardneg_dataset(&cfg, 16, 8, 24, 42);
    let trained_a =
        DistillationTrainer::train(cfg.clone(), &tcfg, &ds_a.train_pools).expect("tr a");

    let ds_b = generate_synth_hardneg_dataset(&cfg, 16, 8, 24, 42);
    let trained_b = DistillationTrainer::train(cfg, &tcfg, &ds_b.train_pools).expect("tr b");

    for qcfg in [
        QuantConfig::fp32(),
        QuantConfig::fp16_sim(),
        QuantConfig::int8(Some(0.5)),
        QuantConfig::int4(64),
    ] {
        let fname = format!("student_{}.qcr", qcfg.label());
        let path_a = dir_a.join(&fname);
        let path_b = dir_b.join(&fname);

        let ckpt_a =
            DistillationTrainer::export_checkpoint(&trained_a, &tcfg, qcfg, true, Some(&path_a))
                .expect("export a");
        let ckpt_b =
            DistillationTrainer::export_checkpoint(&trained_b, &tcfg, qcfg, true, Some(&path_b))
                .expect("export b");

        assert_eq!(
            ckpt_a.logical_hash,
            ckpt_b.logical_hash,
            "dual-build logical_hash mismatch for {}",
            qcfg.label()
        );

        let bytes_a = fs::read(&path_a).expect("read a");
        let bytes_b = fs::read(&path_b).expect("read b");
        assert_eq!(
            bytes_a,
            bytes_b,
            "dual-build .qcr binary bytes differ for {}",
            qcfg.label()
        );

        // Reload and verify integrity
        let loaded = QcrCheckpoint::load_from_path(&path_a).expect("load verified .qcr");
        assert_eq!(loaded.logical_hash, ckpt_a.logical_hash);

        // Tamper one byte and confirm fail-closed SHA-256 rejection
        let mut tampered = bytes_a;
        let mid = tampered.len() / 2;
        tampered[mid] ^= 0xFF;
        assert!(
            QcrCheckpoint::from_bytes(&tampered).is_err(),
            "corrupted .qcr must fail SHA-256 verification"
        );
    }

    let _ = fs::remove_dir_all(&dir_a);
    let _ = fs::remove_dir_all(&dir_b);
}
