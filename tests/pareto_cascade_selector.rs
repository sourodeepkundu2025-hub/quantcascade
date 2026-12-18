//! Regression tests for v0.2 upgrades:
//! 1. Hardware-aware Pareto cascade auto-selector (`H3-v2`) picks latency-optimal
//!    precision dynamically across CPU profiles (Zen 2 without INT4 VNNI vs INT4-accelerated)
//!    while enforcing retention & tail-latency (`p99`) guardrails.
//! 2. Real ONNX MiniLM teacher JSONL loader (`load_beir_neural_teacher_dataset`) cleanly
//!    ingests BEIR corpus/queries/qrels + teacher logits with SHA-256 receipts & zero leakage.

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use quantcascade_bench::datasets::{load_beir_neural_teacher_dataset, DatasetTrack};
use quantcascade_bench::pareto::{select_hardware_aware_cascade, ParetoPoint};
use quantcascade_core::types::ModelConfig;

fn make_point(
    id: &str,
    precision: &str,
    profile: &str,
    ndcg: f64,
    p95: f64,
    p99: f64,
    mem: f64,
) -> ParetoPoint {
    ParetoPoint {
        id: id.to_string(),
        label: id.to_string(),
        loss: "margin_mse".to_string(),
        precision: precision.to_string(),
        cascade_profile: profile.to_string(),
        ndcg_at_10: ndcg,
        mrr_at_10: ndcg,
        recall_at_10: ndcg,
        p50_ms: p95 * 0.7,
        p50_iqr_ms: 0.05,
        p95_ms: p95,
        p95_iqr_ms: 0.10,
        p99_ms: p99,
        p99_iqr_ms: 0.15,
        qps: 1000.0 / p95.max(0.01),
        memory_mib: mem,
        model_memory_mib: mem * 0.1,
        bank_memory_mib: mem * 0.9,
        avg_stage2_docs: if profile == "exhaustive_s2" {
            100.0
        } else {
            25.0
        },
        query_early_exit_rate: 0.05,
        is_pareto_optimal: false,
        teacher_recovery_pct: Some(ndcg * 100.0),
        checkpoint_logical_hash: "deadbeef".to_string(),
        bootstrap_vs_b0: None,
        bootstrap_vs_fp32: None,
    }
}

#[test]
fn pareto_cascade_selector_adapts_to_hardware_latency_and_enforces_guardrails() {
    let full_fp32 = make_point(
        "full_fp32",
        "fp32",
        "exhaustive_s2",
        0.600,
        6.00,
        7.00,
        60.0,
    );

    // Profile A: Zen 2-like CPU (lacks INT4 VNNI -> INT8+SQ cascade is fastest qualifying config)
    let zen2_points = vec![
        full_fp32.clone(),
        // Slow INT4 cascade (passes retention, fails p99 guardrail and slow p95)
        make_point(
            "int4_balanced",
            "int4_g64",
            "band_balanced",
            0.598,
            12.0,
            14.0,
            8.5,
        ),
        // Too-aggressive stage1_only (fast, but fails >= 98.5% retention guardrail: 0.540/0.600 = 90%)
        make_point("int8_s1", "int8_sq", "stage1_only", 0.540, 0.35, 0.45, 15.5),
        // Qualifying conservative INT8+SQ cascade (ret 99.67%, p95 2.40ms)
        make_point(
            "int8_cons",
            "int8_sq",
            "band_conservative",
            0.598,
            2.40,
            3.10,
            15.5,
        ),
        // Qualifying faster aggressive INT8+SQ cascade (ret 99.17% >= 98.5%, p95 1.80ms -> WINNER!)
        make_point(
            "int8_agg",
            "int8_sq",
            "band_aggressive",
            0.595,
            1.80,
            2.30,
            15.6,
        ),
    ];
    let sel_zen2 =
        select_hardware_aware_cascade(&zen2_points, &full_fp32, 0.985, 1.05).expect("selection");
    assert!(sel_zen2.meets_constraints);
    assert_eq!(sel_zen2.selected_id, "int8_agg");
    assert_eq!(sel_zen2.selected_precision, "int8_sq");
    assert_eq!(sel_zen2.qualified_count, 2);
    assert!(sel_zen2.p95_speedup_x > 3.3);

    // Profile B: Hardware with native INT4 dot-product acceleration (INT4 beats INT8 on p95 & RAM)
    let int4_hw_points = vec![
        full_fp32.clone(),
        make_point(
            "int8_agg",
            "int8_sq",
            "band_aggressive",
            0.595,
            1.80,
            2.30,
            15.6,
        ),
        make_point(
            "int4_agg",
            "int4_g64",
            "band_aggressive",
            0.594,
            1.10,
            1.45,
            8.5,
        ),
    ];
    let sel_int4 =
        select_hardware_aware_cascade(&int4_hw_points, &full_fp32, 0.985, 1.05).expect("selection");
    assert!(sel_int4.meets_constraints);
    assert_eq!(sel_int4.selected_id, "int4_agg");
    assert_eq!(sel_int4.selected_precision, "int4_g64");

    // Profile C: Honest fallback when NO cascade meets retention >= 98.5%
    let weak_points = vec![
        full_fp32.clone(),
        make_point("weak_a", "int8_sq", "band_balanced", 0.550, 2.0, 2.5, 15.5),
        make_point(
            "weak_b",
            "int8_sq",
            "band_conservative",
            0.580,
            2.8,
            3.3,
            15.5,
        ),
    ];
    let sel_fb =
        select_hardware_aware_cascade(&weak_points, &full_fp32, 0.985, 1.05).expect("fallback");
    assert!(!sel_fb.meets_constraints);
    assert_eq!(sel_fb.qualified_count, 0);
    assert_eq!(sel_fb.selected_id, "weak_b");
}

#[test]
fn neural_teacher_jsonl_loader_parses_real_schema_and_hashes_sources() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let root = std::env::temp_dir().join(format!("qc_neural_loader_{nonce}"));
    let qrels_dir = root.join("qrels");
    fs::create_dir_all(&qrels_dir).expect("mkdir");

    fs::write(
        root.join("corpus.jsonl"),
        concat!(
            "{\"_id\":\"d1\",\"title\":\"Statins reduce LDL\",\"text\":\"Clinical trials show statins reduce LDL cholesterol and cardiovascular mortality.\"}\n",
            "{\"_id\":\"d2\",\"title\":\"Statin side effects\",\"text\":\"Unrelated survey of muscle enzyme baselines without mortality outcome.\"}\n",
            "{\"_id\":\"d3\",\"title\":\"Crispr gene editing\",\"text\":\"CRISPR Cas9 enables targeted genomic base editing in mammalian cells.\"}\n"
        ),
    )
    .expect("corpus");
    fs::write(
        root.join("queries.jsonl"),
        concat!(
            "{\"_id\":\"q_tr\",\"text\":\"Do statins reduce cardiovascular mortality?\"}\n",
            "{\"_id\":\"q_te\",\"text\":\"How does CRISPR enable base editing?\"}\n"
        ),
    )
    .expect("queries");
    fs::write(
        qrels_dir.join("test.tsv"),
        "query-id\tcorpus-id\tscore\nq_te\td3\t1\n",
    )
    .expect("qrels");

    let teacher_path = root.join("minilm_ce_mini_top100.jsonl");
    fs::write(
        &teacher_path,
        concat!(
            "{\"query_id\":\"q_tr\",\"split\":\"train\",\"candidates\":[",
            "{\"doc_id\":\"d1\",\"teacher_logit\":6.5,\"rel\":1.0,\"bm25_score\":12.0,\"bge_score\":0.85,\"rrf_score\":0.032},",
            "{\"doc_id\":\"d2\",\"teacher_logit\":-1.2,\"rel\":0.0,\"bm25_score\":9.5,\"bge_score\":0.52,\"rrf_score\":0.025},",
            "{\"doc_id\":\"d3\",\"teacher_logit\":-8.4,\"rel\":0.0,\"bm25_score\":0.0,\"bge_score\":0.11,\"rrf_score\":0.008}",
            "]}\n",
            "{\"query_id\":\"q_te\",\"split\":\"test\",\"candidates\":[",
            "{\"doc_id\":\"d3\",\"teacher_logit\":7.2,\"rel\":1.0,\"bm25_score\":11.2,\"bge_score\":0.88,\"rrf_score\":0.032},",
            "{\"doc_id\":\"d1\",\"teacher_logit\":-7.1,\"rel\":0.0,\"bm25_score\":1.0,\"bge_score\":0.19,\"rrf_score\":0.015},",
            "{\"doc_id\":\"d2\",\"teacher_logit\":-8.0,\"rel\":0.0,\"bm25_score\":0.5,\"bge_score\":0.14,\"rrf_score\":0.010}",
            "]}\n"
        ),
    )
    .expect("teacher jsonl");

    let cfg = ModelConfig {
        token_dim: 64,
        proj_dim: 32,
        num_heads: 4,
        mlp_hidden1: 32,
        mlp_hidden2: 16,
        max_query_tokens: 8,
        max_doc_tokens: 16,
        plaid_centroids: 4,
    };
    let ds = load_beir_neural_teacher_dataset(
        "mini-neural",
        &root,
        &teacher_path,
        "Xenova/ms-marco-MiniLM-L-6-v2",
        &cfg,
        10,
        42,
    )
    .expect("load neural dataset");

    assert_eq!(ds.track, DatasetTrack::RealPublicBeirNeural);
    assert_eq!(ds.train_pools.len(), 1);
    assert_eq!(ds.eval_queries.len(), 1);
    assert_eq!(ds.eval_candidates[0].len(), 3);
    assert!(ds.eval_candidates[0][0].stage0_dense_score.is_some());
    assert_eq!(ds.stage0_rrf_ndcg10, Some(1.0));
    assert_eq!(ds.stage0_dense_ndcg10, Some(1.0));
    assert!(ds.source_hashes.contains_key("minilm_ce_mini_top100.jsonl"));
    assert!(ds.source_hashes.contains_key("corpus.jsonl"));
    assert_eq!(ds.stage0_bm25_override_ndcg10, Some(1.0));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn neural_loader_carves_disjoint_validation_split_and_reads_teacher_latency() {
    use std::collections::HashSet;

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos())
        ^ 0x99;
    let root = std::env::temp_dir().join(format!("qc_neural_valsplit_{nonce}"));
    let qrels_dir = root.join("qrels");
    fs::create_dir_all(&qrels_dir).expect("mkdir");

    fs::write(
        root.join("corpus.jsonl"),
        concat!(
            "{\"_id\":\"d1\",\"title\":\"Doc one\",\"text\":\"Alpha beta gamma evidence study.\"}\n",
            "{\"_id\":\"d2\",\"title\":\"Doc two\",\"text\":\"Delta epsilon zeta control study.\"}\n",
            "{\"_id\":\"d3\",\"title\":\"Doc three\",\"text\":\"Theta iota kappa decoy abstract.\"}\n"
        ),
    )
    .expect("corpus");

    let mut q_lines = String::new();
    let mut t_lines = String::new();
    for i in 0..30 {
        q_lines.push_str(&format!(
            "{{\"_id\":\"q_tr_{i}\",\"text\":\"alpha evidence query {i}\"}}\n"
        ));
        t_lines.push_str(&format!(
            "{{\"query_id\":\"q_tr_{i}\",\"split\":\"train\",\"candidates\":[\
            {{\"doc_id\":\"d1\",\"teacher_logit\":5.0,\"rel\":1.0,\"bm25_score\":10.0,\"bge_score\":0.82,\"rrf_score\":0.032}},\
            {{\"doc_id\":\"d2\",\"teacher_logit\":-1.0,\"rel\":0.0,\"bm25_score\":6.0,\"bge_score\":0.41,\"rrf_score\":0.020}},\
            {{\"doc_id\":\"d3\",\"teacher_logit\":-6.0,\"rel\":0.0,\"bm25_score\":1.0,\"bge_score\":0.10,\"rrf_score\":0.010}}\
            ]}}\n"
        ));
    }
    q_lines.push_str("{\"_id\":\"q_te_0\",\"text\":\"delta control query\"}\n");
    // Make RRF rank d2 #1 (rel=1.0 -> nDCG=1.0), while BM25 ranks d1 #1 and d2 #2 (nDCG=1/log2(3) ~ 0.6309)
    t_lines.push_str(
        "{\"query_id\":\"q_te_0\",\"split\":\"test\",\"candidates\":[\
        {\"doc_id\":\"d2\",\"teacher_logit\":6.0,\"rel\":1.0,\"bm25_score\":4.0,\"bge_score\":0.90,\"rrf_score\":0.033},\
        {\"doc_id\":\"d1\",\"teacher_logit\":-2.0,\"rel\":0.0,\"bm25_score\":12.0,\"bge_score\":0.30,\"rrf_score\":0.020},\
        {\"doc_id\":\"d3\",\"teacher_logit\":-7.0,\"rel\":0.0,\"bm25_score\":1.0,\"bge_score\":0.12,\"rrf_score\":0.010}\
        ]}\n",
    );

    fs::write(root.join("queries.jsonl"), &q_lines).expect("queries");
    fs::write(
        qrels_dir.join("test.tsv"),
        "query-id\tcorpus-id\tscore\nq_te_0\td2\t1\n",
    )
    .expect("qrels");

    let teacher_path = root.join("minilm_ce_scifact_top100.jsonl");
    fs::write(&teacher_path, &t_lines).expect("teacher");
    fs::write(
        root.join("minilm_ce_summary.json"),
        "{\"datasets\":{\"scifact\":{\"train_queries\":240,\"test_queries\":300,\"elapsed_sec\":540.0}}}",
    )
    .expect("summary");

    let cfg = ModelConfig {
        token_dim: 64,
        proj_dim: 32,
        num_heads: 4,
        mlp_hidden1: 32,
        mlp_hidden2: 16,
        max_query_tokens: 8,
        max_doc_tokens: 16,
        plaid_centroids: 4,
    };
    let ds = load_beir_neural_teacher_dataset(
        "beir-scifact-neural",
        &root,
        &teacher_path,
        "Xenova/ms-marco-MiniLM-L-6-v2",
        &cfg,
        100,
        42,
    )
    .expect("load neural dataset");

    // 30 train rows -> 24 train_pools + 6 strictly disjoint held-out validation queries
    assert_eq!(ds.train_pools.len(), 24);
    assert_eq!(ds.val_queries.len(), 6);
    assert_eq!(ds.eval_queries.len(), 1);

    let tr_ids: HashSet<&str> = ds
        .train_pools
        .iter()
        .map(|p| p.query.query_id.as_str())
        .collect();
    let val_ids: HashSet<&str> = ds.val_queries.iter().map(|q| q.query_id.as_str()).collect();
    let te_ids: HashSet<&str> = ds
        .eval_queries
        .iter()
        .map(|q| q.query_id.as_str())
        .collect();
    assert!(tr_ids.is_disjoint(&val_ids));
    assert!(tr_ids.is_disjoint(&te_ids));
    assert!(val_ids.is_disjoint(&te_ids));

    // Verify distinct BM25 vs RRF Stage 0 scores & auto-parsed ONNX teacher latency (540s / 540q = 1000ms/q)
    assert_eq!(ds.stage0_rrf_ndcg10, Some(1.0));
    let bm25 = ds.stage0_bm25_override_ndcg10.expect("bm25 override");
    assert!(
        (bm25 - (1.0 / 3.0_f64.log2())).abs() < 1e-6,
        "expected BM25 rank-2 nDCG, got {bm25}"
    );
    let lat = ds.teacher_latency_ms_per_query.expect("teacher latency");
    assert!((lat - 1000.0).abs() < 1e-6);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn selector_memory_tie_band_holm_bonferroni_and_protocol_config_parity() {
    use std::path::Path;

    use quantcascade_bench::autoresearch::SweepConfig;
    use quantcascade_bench::stats::holm_bonferroni_adjust;

    // 1. Memory-aware 5% p95 tie-band: FP32 (0.27ms, 60.7 MiB) vs INT8+SQ (0.28ms, 15.8 MiB) -> INT8+SQ wins!
    let full = make_point("full", "fp32", "exhaustive_s2", 0.65, 6.50, 7.80, 60.5);
    let pts = vec![
        full.clone(),
        make_point("fp32_s1", "fp32", "stage1_only", 0.70, 0.27, 0.35, 60.71),
        make_point("int8_s1", "int8_sq", "stage1_only", 0.70, 0.28, 0.36, 15.80),
        make_point("int4_s1", "int4_g64", "stage1_only", 0.70, 0.69, 1.01, 8.70),
    ];
    let sel = select_hardware_aware_cascade(&pts, &full, 0.985, 1.05).expect("tie-band");
    assert!(sel.meets_constraints);
    assert_eq!(sel.selected_id, "int8_s1");
    assert_eq!(sel.selected_precision, "int8_sq");

    // 2. Holm-Bonferroni monotonicity & exact step-down values
    let adj = holm_bonferroni_adjust(&[0.022, 0.0005, 0.6332, 0.0065]);
    assert!((adj[1] - 0.0020).abs() < 1e-12); // 0.0005 * 4
    assert!((adj[3] - 0.0195).abs() < 1e-12); // 0.0065 * 3
    assert!((adj[0] - 0.0440).abs() < 1e-12); // 0.022 * 2
    assert!((adj[2] - 0.6332).abs() < 1e-12); // 0.6332 * 1

    // 3. configs/pareto_sweep.json matches SweepConfig::default() 1-to-1 (zero config drift!)
    let cfg_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("configs/pareto_sweep.json");
    let loaded = SweepConfig::from_protocol_file(&cfg_path).expect("load pareto_sweep.json");
    let def = SweepConfig::default();
    assert_eq!(loaded.seed, def.seed);
    assert_eq!(loaded.bootstrap_resamples, def.bootstrap_resamples);
    assert_eq!(loaded.val_timed_reps, def.val_timed_reps);
    assert!((loaded.min_retention - def.min_retention).abs() < 1e-9);
    assert_eq!(loaded.cascade_profiles.len(), def.cascade_profiles.len());
    for (a, b) in loaded
        .cascade_profiles
        .iter()
        .zip(def.cascade_profiles.iter())
    {
        assert_eq!(a.name, b.name);
        assert!((a.w_low - b.w_low).abs() < 1e-6);
        assert!((a.w_high - b.w_high).abs() < 1e-6);
        assert_eq!(a.use_plaid, b.use_plaid);
    }
}
