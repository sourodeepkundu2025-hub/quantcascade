//! Integration tests verifying:
//! 1. Exact analytical backpropagation against central finite differences.
//! 2. MarginMSE distillation strictly improves teacher-margin Pearson/Spearman
//!    correlation and blind held-out test `nDCG@10`.
//! 3. Exact 3D Pareto Hypervolume against analytical box volumes.

use std::sync::Arc;

use quantcascade_bench::datasets::generate_synth_hardneg_dataset;
use quantcascade_bench::metrics::{ndcg_at_k, pearson_corr, spearman_corr};
use quantcascade_bench::pareto::{
    compute_hypervolume_3d, extract_pareto_frontier, HypervolumeRefBox, ParetoPoint,
};
use quantcascade_core::cross_reranker::{CrossRerankerFp32, CrossRerankerGrads};
use quantcascade_core::quant::QuantConfig;
use quantcascade_core::tokenizer::LocalTokenEncoder;
use quantcascade_core::types::{CandidateDoc, ModelBackend, ModelConfig};
use quantcascade_distill::losses::DistillationLoss;
use quantcascade_distill::trainer::{DistillationTrainer, TrainConfig};

#[test]
fn analytical_backprop_matches_central_finite_differences() {
    let cfg = ModelConfig {
        token_dim: 32,
        proj_dim: 16,
        num_heads: 4,
        mlp_hidden1: 16,
        mlp_hidden2: 8,
        max_query_tokens: 6,
        max_doc_tokens: 10,
        plaid_centroids: 8,
    };
    let mut model = CrossRerankerFp32::init_deterministic(cfg.clone(), 123).expect("init");
    let enc = LocalTokenEncoder::new(cfg.token_dim, 77);
    let query = enc.encode_query("q0", "smoothquant int4 reduces latency", 6, None);
    let doc = CandidateDoc {
        doc_id: "d0".to_string(),
        stage0_rank: 2,
        stage0_score: 7.5,
        stage0_dense_score: None,
        tokens: Arc::new(enc.encode_text(
            "quantization study smoothquant int4 reduces tail latency in production",
            10,
            None,
        )),
        bank_index: None,
    };

    let cache = model.forward_with_cache(&query, &doc);
    let mut grads = CrossRerankerGrads::zeros(&cfg);
    model.backward(&query, &doc, &cache, 1.0, &mut grads);

    let eps = 1e-3f32;
    let check_param = |m: &mut CrossRerankerFp32,
                       getter: fn(&mut CrossRerankerFp32, usize) -> &mut f32,
                       idx: usize,
                       ana: f32,
                       label: &str| {
        let orig = *getter(m, idx);
        *getter(m, idx) = orig + eps;
        let f_plus = m.forward_with_cache(&query, &doc).logit;
        *getter(m, idx) = orig - eps;
        let f_minus = m.forward_with_cache(&query, &doc).logit;
        *getter(m, idx) = orig;
        let num = (f_plus - f_minus) / (2.0 * eps);
        let err = (num - ana).abs();
        let tol = 3e-3 + 2e-2 * num.abs().max(ana.abs());
        assert!(
            err <= tol,
            "gradient check failed for {label}[{idx}]: analytical={ana}, numerical={num}, err={err}"
        );
    };

    for idx in [0, 7, 19, 63, 127] {
        check_param(&mut model, |m, i| &mut m.w_q[i], idx, grads.w_q[idx], "w_q");
        check_param(&mut model, |m, i| &mut m.w_k[i], idx, grads.w_k[idx], "w_k");
    }
    for idx in [0, 11, 45, 99] {
        check_param(&mut model, |m, i| &mut m.w1[i], idx, grads.w1[idx], "w1");
    }
    for idx in [0, 5, 19, 41] {
        check_param(&mut model, |m, i| &mut m.w2[i], idx, grads.w2[idx], "w2");
    }
    for (idx, &g_val) in grads.w_out.iter().enumerate().take(cfg.mlp_hidden2) {
        check_param(&mut model, |m, i| &mut m.w_out[i], idx, g_val, "w_out");
    }
    check_param(&mut model, |m, _| &mut m.b_out, 0, grads.b_out, "b_out");
}

#[test]
fn margin_mse_distillation_improves_correlation_and_test_ndcg() {
    let cfg = ModelConfig {
        token_dim: 64,
        proj_dim: 32,
        num_heads: 4,
        mlp_hidden1: 64,
        mlp_hidden2: 32,
        max_query_tokens: 12,
        max_doc_tokens: 24,
        plaid_centroids: 16,
    };
    let ds = generate_synth_hardneg_dataset(&cfg, 60, 40, 40, 42);

    // Measure untrained student correlation & test nDCG@10
    let untrained = CrossRerankerFp32::init_deterministic(cfg.clone(), 42)
        .expect("init")
        .quantize(QuantConfig::fp32(), None)
        .expect("fp32");

    let eval_model =
        |reranker: &quantcascade_core::cross_reranker::CrossReranker| -> (f64, f64, f64) {
            let mut s_margins = Vec::new();
            let mut t_margins = Vec::new();
            let mut ndcg_sum = 0.0;
            for qi in 0..ds.eval_queries.len() {
                let scores = reranker.score_all(&ds.eval_queries[qi], &ds.eval_candidates[qi]);
                let t_scores = &ds.eval_teacher_scores[qi];
                for i in 0..scores.len().min(12) {
                    for j in (i + 1)..scores.len().min(12) {
                        s_margins.push(f64::from(scores[i] - scores[j]));
                        t_margins.push(f64::from(t_scores[i] - t_scores[j]));
                    }
                }
                let mut order: Vec<usize> = (0..scores.len()).collect();
                order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
                let ids: Vec<String> = order
                    .into_iter()
                    .map(|i| ds.eval_candidates[qi][i].doc_id.clone())
                    .collect();
                ndcg_sum += ndcg_at_k(&ids, &ds.eval_qrels[qi], 10);
            }
            (
                pearson_corr(&s_margins, &t_margins),
                spearman_corr(&s_margins, &t_margins),
                ndcg_sum / (ds.eval_queries.len() as f64),
            )
        };

    let (p0, s0, ndcg0) = eval_model(&untrained);

    let tcfg = TrainConfig {
        loss: DistillationLoss::MarginMse {
            min_teacher_gap: 0.02,
        },
        epochs: 10,
        batch_size: 8,
        learning_rate: 5e-3,
        min_learning_rate: 3e-4,
        weight_decay: 1e-4,
        grad_clip_norm: 2.0,
        seed: 42,
        model_backend: ModelBackend::DeterministicLocal,
    };
    let trained = DistillationTrainer::train(cfg, &tcfg, &ds.train_pools).expect("train");
    assert!(
        trained.history.last().unwrap().mean_loss < trained.history[0].mean_loss,
        "training MarginMSE loss must decrease across epochs"
    );

    let student = trained
        .model
        .quantize(QuantConfig::fp32(), None)
        .expect("fp32");
    let (p1, s1, ndcg1) = eval_model(&student);

    assert!(
        p1 > p0 + 0.15 && p1 > 0.70,
        "MarginMSE must strictly improve teacher-margin Pearson r: before={p0:.4}, after={p1:.4}"
    );
    assert!(
        s1 > s0 + 0.15 && s1 > 0.70,
        "MarginMSE must strictly improve teacher-margin Spearman rho: before={s0:.4}, after={s1:.4}"
    );
    assert!(
        ndcg1 > ndcg0 + 0.10,
        "MarginMSE must strictly improve blind held-out nDCG@10: before={ndcg0:.4}, after={ndcg1:.4}"
    );
}

#[test]
fn exact_3d_hypervolume_matches_analytical_union_of_boxes() {
    let ref_box = HypervolumeRefBox {
        min_ndcg: 0.0,
        max_ndcg: 1.0,
        ref_p95_ms: 10.0,
        ref_memory_mib: 10.0,
    };
    let make_pt = |id: &str, q: f64, t: f64, m: f64| ParetoPoint {
        id: id.to_string(),
        label: id.to_string(),
        loss: "margin_mse".to_string(),
        precision: "fp32".to_string(),
        cascade_profile: "exhaustive".to_string(),
        ndcg_at_10: q,
        mrr_at_10: q,
        recall_at_10: q,
        p50_ms: t,
        p50_iqr_ms: 0.0,
        p95_ms: t,
        p95_iqr_ms: 0.0,
        p99_ms: t,
        p99_iqr_ms: 0.0,
        qps: 100.0,
        memory_mib: m,
        model_memory_mib: m,
        bank_memory_mib: 0.0,
        avg_stage2_docs: 100.0,
        query_early_exit_rate: 0.0,
        is_pareto_optimal: false,
        teacher_recovery_pct: None,
        checkpoint_logical_hash: "h".to_string(),
        bootstrap_vs_b0: None,
        bootstrap_vs_fp32: None,
    };

    // Normalized box A: (0.8, 0.5, 0.6) -> vol = 0.24
    // Normalized box B: (0.5, 0.9, 0.4) -> vol = 0.18
    // Intersection: (0.5, 0.5, 0.4) -> vol = 0.10
    // Exact union volume = 0.24 + 0.18 - 0.10 = 0.32
    let mut pts = vec![
        make_pt("A", 0.8, 5.0, 4.0),
        make_pt("B", 0.5, 1.0, 6.0),
        make_pt("C_dom", 0.4, 6.0, 7.0), // strictly dominated by A
    ];
    let frontier = extract_pareto_frontier(&mut pts);
    assert_eq!(frontier.len(), 2);
    assert!(pts[0].is_pareto_optimal);
    assert!(pts[1].is_pareto_optimal);
    assert!(!pts[2].is_pareto_optimal);

    let hv = compute_hypervolume_3d(&pts, &ref_box);
    assert!(
        (hv - 0.32).abs() < 1e-12,
        "exact 3D hypervolume mismatch: got {hv}, expected 0.32"
    );
}
