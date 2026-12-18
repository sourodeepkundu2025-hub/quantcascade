//! Integration tests verifying multi-precision quantization distortion bounds,
//! SmoothQuant outlier mitigation, fused INT4 nibble-unpack MAC accuracy,
//! compression ratios, and strict monotonic ordering `g=32 <= g=64 <= g=128`.

use quantcascade_core::quant::int4::Int4Matrix;
use quantcascade_core::quant::int8::Int8Matrix;
use quantcascade_core::quant::{measure_distortion, QuantConfig, QuantizedMatrix};
use quantcascade_core::tokenizer::splitmix64;

fn synthetic_weight_matrix(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut state = splitmix64(seed);
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        // Vary channel magnitude across rows and inject localized sub-block variations
        // so finer group sizes g=32 < g=64 < g=128 strictly capture local dynamic range.
        let row_gain = 0.25 + ((r % 7) as f32) * 0.2;
        for c in 0..cols {
            state = splitmix64(state);
            let u1 = ((state >> 11) as f64 / ((1u64 << 53) as f64)) as f32;
            state = splitmix64(state);
            let u2 = ((state >> 11) as f64 / ((1u64 << 53) as f64)) as f32;
            let tri = (u1 + u2 - 1.0) * row_gain;
            // Inject localized block-level scale shifts every 32 columns
            let block_scale = if (c / 32) % 4 == 0 { 3.5 } else { 0.45 };
            out.push(tri * block_scale);
        }
    }
    out
}

#[test]
fn quantization_error_bounds_and_int4_group_monotonicity() {
    let rows = 128;
    let cols = 256;
    let weights = synthetic_weight_matrix(rows, cols, 42);

    let q_fp16 = QuantizedMatrix::quantize(rows, cols, &weights, QuantConfig::fp16_sim(), None)
        .expect("fp16 quant");
    let q_int8 = QuantizedMatrix::quantize(rows, cols, &weights, QuantConfig::int8(None), None)
        .expect("int8 quant");
    let q_int4_32 = QuantizedMatrix::quantize(rows, cols, &weights, QuantConfig::int4(32), None)
        .expect("int4 g32 quant");
    let q_int4_64 = QuantizedMatrix::quantize(rows, cols, &weights, QuantConfig::int4(64), None)
        .expect("int4 g64 quant");
    let q_int4_128 = QuantizedMatrix::quantize(rows, cols, &weights, QuantConfig::int4(128), None)
        .expect("int4 g128 quant");

    let d_fp16 = measure_distortion(rows, cols, &weights, &q_fp16);
    let d_int8 = measure_distortion(rows, cols, &weights, &q_int8);
    let d_g32 = measure_distortion(rows, cols, &weights, &q_int4_32);
    let d_g64 = measure_distortion(rows, cols, &weights, &q_int4_64);
    let d_g128 = measure_distortion(rows, cols, &weights, &q_int4_128);

    // Precision accuracy hierarchy: FP16 < INT8 < INT4-g32 <= INT4-g64 <= INT4-g128
    assert!(d_fp16.mse < 1e-6, "FP16 MSE too high: {}", d_fp16.mse);
    assert!(
        d_fp16.mean_row_cosine > 0.99999,
        "FP16 cosine too low: {}",
        d_fp16.mean_row_cosine
    );
    assert!(
        d_int8.mse < 5e-4,
        "INT8 per-channel MSE too high: {}",
        d_int8.mse
    );
    assert!(
        d_int8.mean_row_cosine > 0.999,
        "INT8 cosine too low: {}",
        d_int8.mean_row_cosine
    );

    // Strict monotonic INT4 groupwise ordering: g=32 <= g=64 <= g=128
    assert!(
        d_g32.mse <= d_g64.mse && d_g64.mse <= d_g128.mse,
        "expected monotonic INT4 MSE g32 ({}) <= g64 ({}) <= g128 ({})",
        d_g32.mse,
        d_g64.mse,
        d_g128.mse
    );
    assert!(
        d_g32.mean_row_cosine >= d_g64.mean_row_cosine
            && d_g64.mean_row_cosine >= d_g128.mean_row_cosine,
        "expected monotonic INT4 cosine g32 ({}) >= g64 ({}) >= g128 ({})",
        d_g32.mean_row_cosine,
        d_g64.mean_row_cosine,
        d_g128.mean_row_cosine
    );
    assert!(
        d_g64.mean_row_cosine > 0.97,
        "INT4-g64 cosine unexpectedly low: {}",
        d_g64.mean_row_cosine
    );

    // Exact compression ratio guarantees
    assert!(
        d_fp16.compression_ratio >= 1.99,
        "FP16 compression ratio: {}",
        d_fp16.compression_ratio
    );
    assert!(
        d_int8.compression_ratio >= 3.85,
        "INT8 compression ratio: {}",
        d_int8.compression_ratio
    );
    assert!(
        d_g64.compression_ratio >= 7.0,
        "INT4-g64 compression ratio: {}",
        d_g64.compression_ratio
    );
}

#[test]
fn smoothquant_reduces_activation_outlier_matvec_error() {
    let rows = 64;
    let cols = 128;
    let weights = synthetic_weight_matrix(rows, cols, 1337);

    // Construct input vector with two strong activation outlier channels (the exact SmoothQuant regime)
    let mut x = vec![0.15f32; cols];
    for (c, v) in x.iter_mut().enumerate() {
        *v = if c == 3 || c == 77 {
            42.0 * if c == 3 { 1.0 } else { -1.0 }
        } else {
            (((c as f32) * 0.37).sin()) * 0.2
        };
    }
    let act_max: Vec<f32> = x.iter().map(|v| v.abs().max(0.05)).collect();

    // Exact FP32 reference y = W * x
    let mut y_ref = vec![0.0f32; rows];
    for r in 0..rows {
        let mut s = 0.0f32;
        for c in 0..cols {
            s += weights[r * cols + c] * x[c];
        }
        y_ref[r] = s;
    }

    let plain_i8 = Int8Matrix::from_f32(rows, cols, &weights, None, None).expect("plain int8");
    let sq_i8 = Int8Matrix::from_f32(rows, cols, &weights, Some(&act_max), Some(0.5))
        .expect("smoothquant int8");

    let mut y_plain = vec![0.0f32; rows];
    let mut y_sq = vec![0.0f32; rows];
    plain_i8.matvec(&x, &mut y_plain);
    sq_i8.matvec(&x, &mut y_sq);

    let mse_plain: f64 = y_ref
        .iter()
        .zip(y_plain.iter())
        .map(|(&a, &b)| f64::from(a - b).powi(2))
        .sum::<f64>()
        / (rows as f64);
    let mse_sq: f64 = y_ref
        .iter()
        .zip(y_sq.iter())
        .map(|(&a, &b)| f64::from(a - b).powi(2))
        .sum::<f64>()
        / (rows as f64);

    assert!(
        mse_sq < mse_plain,
        "SmoothQuant should strictly reduce outlier matvec MSE: sq={mse_sq} vs plain={mse_plain}"
    );
}

#[test]
fn int4_fused_unpack_matches_dequantized_matvec() {
    let rows = 33; // odd row count exercises tail path too
    let cols = 128;
    let weights = synthetic_weight_matrix(rows, cols, 999);
    let mat = Int4Matrix::from_f32(rows, cols, 64, &weights).expect("int4");
    let dequant = mat.dequantize_all();

    let x: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.19).cos()).collect();
    for r in 0..rows {
        let fused = mat.fused_dot_row_f32(r, &x);
        let mut ref_dot = 0.0f32;
        for c in 0..cols {
            ref_dot += dequant[r * cols + c] * x[c];
        }
        assert!(
            (fused - ref_dot).abs() < 1e-4,
            "row {r} fused INT4 dot mismatch: fused={fused} vs ref={ref_dot}"
        );
    }
}

#[test]
fn quantized_stage1_and_stage2_never_read_fp32_doc_tokens_when_bank_present() {
    use std::sync::Arc;

    use quantcascade_core::cascade::{CascadeConfig, CascadeRouter};
    use quantcascade_core::cross_reranker::{CrossRerankerFp32, SmoothQuantStats};
    use quantcascade_core::maxsim::{MaxSimScorer, QuantizedTokenBank};
    use quantcascade_core::tokenizer::{CorpusIdf, LocalTokenEncoder};
    use quantcascade_core::types::{CandidateDoc, ModelConfig, TokenMatrix};

    let cfg = ModelConfig::default();
    let docs_txt = [
        "statins reduce low density lipoprotein cholesterol and cardiovascular mortality in clinical trials",
        "crispr cas9 base editing enables precise nucleotide conversion in mammalian cells",
        "smoothquant channel migration balances activation and weight quantization ranges cleanly",
        "unrelated background abstract covering maritime navigation and historical cartography",
    ];
    let idf = CorpusIdf::build(docs_txt.iter().copied());
    let enc = LocalTokenEncoder::new(cfg.token_dim, 42);
    let q = enc.encode_query(
        "q_poison",
        "how statins reduce cholesterol and cardiovascular mortality",
        cfg.max_query_tokens,
        Some(&idf),
    );
    let doc_mats: Vec<TokenMatrix> = docs_txt
        .iter()
        .map(|t| enc.encode_text(t, cfg.max_doc_tokens, Some(&idf)))
        .collect();

    let clean_cands: Vec<CandidateDoc> = doc_mats
        .iter()
        .enumerate()
        .map(|(i, m)| CandidateDoc {
            doc_id: format!("d{i}"),
            stage0_rank: i,
            stage0_score: 10.0 - (i as f32) * 2.0,
            stage0_dense_score: Some(1.2 - (i as f32) * 0.6),
            tokens: Arc::new(m.clone()),
            bank_index: Some(i),
        })
        .collect();

    // Poison EVERY single FP32 element of CandidateDoc.tokens.data with f32::NAN!
    let poisoned_cands: Vec<CandidateDoc> = clean_cands
        .iter()
        .map(|c| {
            let mut bad = (*c.tokens).clone();
            bad.data.fill(f32::NAN);
            CandidateDoc {
                doc_id: c.doc_id.clone(),
                stage0_rank: c.stage0_rank,
                stage0_score: c.stage0_score,
                stage0_dense_score: c.stage0_dense_score,
                tokens: Arc::new(bad),
                bank_index: c.bank_index,
            }
        })
        .collect();

    let fp32_model = CrossRerankerFp32::init_deterministic(cfg.clone(), 42).expect("init");
    let sq_stats = SmoothQuantStats {
        w_q_act_max: vec![0.4f32; cfg.token_dim],
        w_k_act_max: vec![0.4f32; cfg.token_dim],
        w1_act_max: vec![1.2f32; cfg.mlp_input_dim()],
        w2_act_max: vec![0.9f32; cfg.mlp_hidden1],
    };

    let all_precisions = [
        QuantConfig::fp32(),
        QuantConfig::fp16_sim(),
        QuantConfig::int8(None),
        QuantConfig::int8(Some(0.5)),
        QuantConfig::int4(128),
        QuantConfig::int4(64),
        QuantConfig::int4(32),
    ];

    for qcfg in all_precisions {
        let bank = QuantizedTokenBank::build(&doc_mats, qcfg).expect("build bank");
        let sq_ref = qcfg.smoothquant_alpha.map(|_| &sq_stats);
        let reranker = fp32_model.quantize(qcfg, sq_ref).expect("quantize");
        let s1 = MaxSimScorer::default();

        // 1. Stage 1 MaxSim isolation
        let (s1_clean, _) = s1.score_candidates(&q, &clean_cands, Some(&bank), None);
        let (s1_poison, _) = s1.score_candidates(&q, &poisoned_cands, Some(&bank), None);
        for i in 0..clean_cands.len() {
            assert!(
                s1_poison[i].is_finite(),
                "{} Stage 1 produced NaN/Inf on doc {i}",
                qcfg.label()
            );
            assert_eq!(
                s1_clean[i].to_bits(),
                s1_poison[i].to_bits(),
                "{} Stage 1 diverged when FP32 doc.tokens was poisoned",
                qcfg.label()
            );
        }

        // 2. Stage 2 CrossReranker (W_K + raw match features) isolation
        let s2_clean = reranker.score_all_with_bank(&q, &clean_cands, Some(&bank));
        let s2_poison = reranker.score_all_with_bank(&q, &poisoned_cands, Some(&bank));
        for i in 0..clean_cands.len() {
            assert!(
                s2_poison[i].is_finite(),
                "{} Stage 2 produced NaN/Inf on doc {i}",
                qcfg.label()
            );
            assert_eq!(
                s2_clean[i].to_bits(),
                s2_poison[i].to_bits(),
                "{} Stage 2 read FP32 doc.tokens instead of QuantizedTokenBank!",
                qcfg.label()
            );
        }

        // 3. Full CascadeRouter isolation
        let router = CascadeRouter::new(s1, reranker, CascadeConfig::exhaustive_stage2(4));
        let out_clean = router.rerank(&q, &clean_cands, Some(&bank), None);
        let out_poison = router.rerank(&q, &poisoned_cands, Some(&bank), None);
        assert_eq!(out_clean.ranked.len(), out_poison.ranked.len());
        for (a, b) in out_clean.ranked.iter().zip(out_poison.ranked.iter()) {
            assert_eq!(a.doc_id, b.doc_id);
            assert_eq!(a.final_score.to_bits(), b.final_score.to_bits());
        }
    }
}
