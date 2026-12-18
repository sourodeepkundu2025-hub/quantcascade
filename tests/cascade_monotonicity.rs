//! Integration tests verifying strict cascade monotonicity & boundary equivalence:
//! - `tau = infinity` (with infinite band) == exact full Stage 2 parity (order & scores).
//! - `tau = 0.0, rho_min = -1.0` == exact pure Stage 1 MaxSim parity (zero Stage 2 calls).
//! - Intermediate thresholds monotonically reduce Stage 2 evaluations.

use quantcascade_bench::datasets::generate_synth_hardneg_dataset;
use quantcascade_core::cascade::{CascadeConfig, CascadeRouter};
use quantcascade_core::cross_reranker::CrossRerankerFp32;
use quantcascade_core::maxsim::{MaxSimScorer, QuantizedTokenBank};
use quantcascade_core::quant::QuantConfig;
use quantcascade_core::types::{CascadeRoute, ModelConfig};

#[test]
fn cascade_endpoints_match_stage1_and_stage2_exactly_and_scale_monotonically() {
    let cfg = ModelConfig {
        token_dim: 64,
        proj_dim: 32,
        num_heads: 4,
        mlp_hidden1: 48,
        mlp_hidden2: 24,
        max_query_tokens: 10,
        max_doc_tokens: 20,
        plaid_centroids: 16,
    };
    let ds = generate_synth_hardneg_dataset(&cfg, 10, 25, 50, 77);
    let stage1 = MaxSimScorer::default();
    let stage2 = CrossRerankerFp32::init_deterministic(cfg, 42)
        .expect("init")
        .quantize(QuantConfig::int8(None), None)
        .expect("int8");
    let bank = QuantizedTokenBank::build(&ds.bank_tokens, QuantConfig::int8(None)).expect("bank");

    let router_full = CascadeRouter::new(
        stage1.clone(),
        stage2.clone(),
        CascadeConfig::exhaustive_stage2(10),
    );
    let router_s1 = CascadeRouter::new(
        stage1.clone(),
        stage2.clone(),
        CascadeConfig::pure_stage1(10),
    );
    let router_cons = CascadeRouter::new(
        stage1.clone(),
        stage2.clone(),
        CascadeConfig {
            top_k: 10,
            tau_query: 2.0,
            rho_min: 0.7,
            w_low: 1.0,
            w_high: 4.0,
            eps: 1e-6,
        },
    );
    let router_agg = CascadeRouter::new(
        stage1.clone(),
        stage2.clone(),
        CascadeConfig {
            top_k: 10,
            tau_query: 0.35,
            rho_min: 0.1,
            w_low: 0.25,
            w_high: 2.0,
            eps: 1e-6,
        },
    );

    let mut total_full = 0usize;
    let mut total_cons = 0usize;
    let mut total_agg = 0usize;
    let mut total_s1 = 0usize;

    for qi in 0..ds.eval_queries.len() {
        let q = &ds.eval_queries[qi];
        let cands = &ds.eval_candidates[qi];

        // 1. tau = infinity => EXACT match with direct Stage 2 exhaustive reranking
        let out_full = router_full.rerank(q, cands, Some(&bank), None);
        assert_eq!(out_full.trace.route, CascadeRoute::FullStage2);
        assert_eq!(out_full.trace.stage2_evaluated, cands.len());

        let direct_s2 = stage2.score_all_with_bank(q, cands, Some(&bank));
        let mut s2_order: Vec<usize> = (0..cands.len()).collect();
        s2_order.sort_by(|&a, &b| {
            direct_s2[b]
                .total_cmp(&direct_s2[a])
                .then_with(|| cands[a].doc_id.cmp(&cands[b].doc_id))
        });
        for (rank, &idx) in s2_order.iter().enumerate() {
            assert_eq!(out_full.ranked[rank].doc_id, cands[idx].doc_id);
            assert!(
                (out_full.ranked[rank].final_score - direct_s2[idx]).abs() < 1e-6,
                "score mismatch at rank {rank}"
            );
        }

        // 2. tau = 0.0, rho_min = -1.0 => EXACT match with pure Stage 1 MaxSim (0 Stage 2 calls)
        let out_s1 = router_s1.rerank(q, cands, Some(&bank), None);
        assert_eq!(out_s1.trace.route, CascadeRoute::QueryEarlyExit);
        assert_eq!(out_s1.trace.stage2_evaluated, 0);

        let (direct_s1, _) = stage1.score_candidates(q, cands, Some(&bank), None);
        let mut s1_order: Vec<usize> = (0..cands.len()).collect();
        s1_order.sort_by(|&a, &b| {
            direct_s1[b]
                .total_cmp(&direct_s1[a])
                .then_with(|| cands[a].doc_id.cmp(&cands[b].doc_id))
        });
        for (rank, &idx) in s1_order.iter().enumerate() {
            assert_eq!(out_s1.ranked[rank].doc_id, cands[idx].doc_id);
            assert!((out_s1.ranked[rank].final_score - direct_s1[idx]).abs() < 1e-6);
        }

        // 3. Intermediate band routing monotonicity
        let out_cons = router_cons.rerank(q, cands, Some(&bank), None);
        let out_agg = router_agg.rerank(q, cands, Some(&bank), None);

        assert!(out_agg.trace.stage2_evaluated <= out_cons.trace.stage2_evaluated);
        assert!(out_cons.trace.stage2_evaluated <= out_full.trace.stage2_evaluated);

        total_full += out_full.trace.stage2_evaluated;
        total_cons += out_cons.trace.stage2_evaluated;
        total_agg += out_agg.trace.stage2_evaluated;
        total_s1 += out_s1.trace.stage2_evaluated;
    }

    assert_eq!(total_s1, 0);
    assert!(
        total_agg < total_cons && total_cons < total_full,
        "expected strict cascade reduction: s1={total_s1} < agg={total_agg} < cons={total_cons} < full={total_full}"
    );
}
