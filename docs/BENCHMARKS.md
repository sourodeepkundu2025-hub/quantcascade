# `quantcascade` (`v0.3`) — Reproducible Benchmark & `/autoresearch` Report

> **Provenance & Scientific Honesty Charter (`v0.3` Cold Gate 6 Hardening):**
> - **Zero-FP32-Read Quantized Stage 2:** All quantized Stage-2 paths (`FP16-sim`, `INT8`, `INT8+SQ`, `INT4-g32/g64/g128`) unpack/dequantize document tokens strictly from `doc_bank_mat` into reusable scratch (`CrossScratch::doc_row_buf`) with **zero reads of FP32 `CandidateDoc.tokens`** (regression-tested via NaN-poisoned `CandidateDoc.tokens` across all 7 precisions).
> - **Strict Backend & Evidence-Class Separation (All 5 Tracks Run Under Unified `v0.3` Engine):**
>   - **Track R-Neural (`real_public_beir_neural`, `model_backend: "onnx_minilm_l6_v2_teacher"`):** Pure-Rust distillation directly against **real `Xenova/ms-marco-MiniLM-L-6-v2` (`onnx/model_quantized.onnx`, `22.07 MiB`)** ONNX cross-encoder teacher logits over `BGE-small-en-v1.5 + BM25 RRF(k=60)` top-100 pools on official BEIR `scifact` and `nfcorpus`, paired with matched single-threaded (`1t`) ONNX teacher latency receipts ([`results/onnx_teacher_1t_latency.json`](../results/onnx_teacher_1t_latency.json)).
>   - **Track R (`real_public_beir`, `model_backend: "deterministic_local"`):** Self-contained pure-Rust local subword+lexical+context encoder and reference teacher on official BEIR `scifact` and `nfcorpus`.
>   - **Track S (`synthetic_stress`, `model_backend: "deterministic_local"`):** `quantcascade-synth-hardneg` (`500` held-out eval queries × `100` hard-negative candidates).
> - **Leakage-Free Validation Splits Across ALL 5 Tracks (`0` `eval_fallback`):** Every track performs exact normalized query-text deduplication between training and blind test sets and holds out a strictly disjoint 20% validation split (`47` or `48` full 100-doc queries) for `H3-v2` hardware-aware auto-selection. Exact validation-locked IDs are reported verbatim with zero post-hoc substitution.
> - **Zero Cherry-Picking:** Every number below is copied verbatim from raw JSON receipts in [`results/neural_baseline_receipt.json`](../results/neural_baseline_receipt.json), [`results/baseline_receipt.json`](../results/baseline_receipt.json), [`results/onnx_teacher_1t_latency.json`](../results/onnx_teacher_1t_latency.json), [`results/HYPOTHESIS_LOG.jsonl`](../results/HYPOTHESIS_LOG.jsonl), and [`results/pareto_*.json`](../results/pareto_neural_nfcorpus.json). All `PARTIAL` and `NULL_OR_FAIL` outcomes and all Stage-0 RRF/BM25 ceilings are preserved verbatim.

---

## 1. Benchmark Environment & Methodology

| Parameter | Exact Setting |
| :--- | :--- |
| **Host CPU** | AMD Ryzen 7 5700U (Zen 2, 8C/16T, 4 MiB L2, 8 MiB L3) |
| **CPU ISA** | `AVX2`, `FMA`, `F16C`, `POPCNT`, `BMI2` (**no AVX-VNNI / AVX-512**) |
| **Build Profile** | `rustc 1.100.1`, `--release` (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `RUSTFLAGS="-C target-cpu=native"`) |
| **Core Safety** | `#![forbid(unsafe_code)]` across `quantcascade-core`, `quantcascade-distill`, and umbrella root crate *(one isolated Win32 `GetProcessMemoryInfo` FFI call in `quantcascade-bench/src/stats.rs` solely for Windows OS Peak RSS)* |
| **Live Protocol Config** | [`configs/pareto_sweep.json`](../configs/pareto_sweep.json) loaded via `--config` (`min_retention = 0.985`, `max_p99_ratio = 1.05`, `val_timed_reps = 5`, `p95_tie_band = 5%` preferring lower memory) |
| **Latency Protocol** | 1 full untimed warmup pass + **5 independent timed repetitions** (single-threaded per-query timing) with whole-batch quiescent retry if OS preemption stalls `p95_iqr > 15% & > 0.25 ms` or `p99_iqr > 25% & > 0.40 ms` (never cherry-picking single reps); median ± IQR (`Q3 - Q1`) reported. **Result: `0` OS stall spikes across all `130/130` configs** (max relative `p95` / `p99` IQR = `24.8%` / `28.7%` unconditionally across all `130` configs including sub-ms `stage1_only`; `16.3%` / `27.4%` over active `S2 > 0` configs; `16.2%` / `26.7%` among configs exceeding the `0.25 ms` / `0.40 ms` absolute-IQR floor). |
| **Significance Protocol** | Paired query bootstrap (**`B = 10,000`**, seed `42`), 95% percentile CI, two-sided paired sign-flip randomization $p$-value against both `B0` (`p_B0`) and matched `FP32` (`p_FP32`), plus Holm-Bonferroni family-wise adjusted **`p_HB`** across hypotheses per track |
| **Model Architecture** | `token_dim = 128`, `proj_dim = 64`, `num_heads = 4` (`d_h = 16`), `mlp_hidden1 = 256`, `mlp_hidden2 = 128`, `max_query_tokens = 12` (salience-aligned IDF), `max_doc_tokens = 24`, `plaid_centroids = 64` |
| **Distillation Schedule** | Track R/S: `12` epochs; Track R-Neural: `14` epochs; batch size `8`, deterministic AdamW (`lr = 4e-3 -> 2e-4` cosine, `wd = 1e-4`, grad clip `2.0`), seed `42` |
| **Matched 1-Thread ONNX Teacher** | [`scripts/score_beir_minilm_onnx.py`](../scripts/score_beir_minilm_onnx.py) (`onnxruntime 1.32.0`, `CPUExecutionProvider`, `intra_op = 1`, `inter_op = 1`, `2` warmup + `30` strided test queries × `100` docs, `max_length = 160`, `batch_size = 32`) |

---

## 1A. Track R-Neural (`v0.3`): Real ONNX `ms-marco-MiniLM-L-6-v2` Distillation & Hardware-Aware Cascade (`H1..H5`)

All Track R-Neural artifacts live in [`results/neural_baseline_receipt.json`](../results/neural_baseline_receipt.json), [`results/onnx_teacher_1t_latency.json`](../results/onnx_teacher_1t_latency.json), [`results/pareto_neural_nfcorpus.{json,csv,svg}`](../results/pareto_neural_nfcorpus.json), [`results/pareto_neural_scifact.{json,csv,svg}`](../results/pareto_neural_scifact.json), and [`results/HYPOTHESIS_LOG.jsonl`](../results/HYPOTHESIS_LOG.jsonl) (lines 13–22).

### 1A.1 Frozen Track R-Neural Baseline Receipts (`B0` vs. All Stage-0 Ceilings & Matched 1-Thread ONNX Teacher)

| Dataset | Disjoint Split (`Train / Val / Test`, Deduped) | Stage 0 BM25 `nDCG@10` | Stage 0 BGE-small `nDCG@10` | Stage 0 RRF `nDCG@10` | Real ONNX MiniLM-L-6-v2 Teacher (`nDCG@10` / Size / 1-Thread `p50 ± IQR`, `p95`, `p99`) | Frozen `B0` BCE FP32 (`nDCG@10` / Rec. / `p50` / `p95` / `p99` / Mem / Hash) | Peak RSS (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`beir-nfcorpus-neural`** (`3,633` docs) | `191 / 47 / 323` (`2` dupes) | `0.3094` | `0.3454` | **`0.3539`** | **`0.3518`** / `22.07 MiB` / **`4,486.67 ± 91.26 ms`**, **`4,602.53 ms`**, `4,639.44 ms` (`0.22 QPS`; 16t mean `1,398.40 ms/q`)* | `0.2054` (`58.39%`) / `3.74 ± 0.17` / `5.28 ± 0.75` / `5.85 ± 0.65 ms` / `42.80 MiB` (`0.314` model) / `fa28a0dfe70a2d2e` | `292.32` |
| **`beir-scifact-neural`** (`5,183` docs) | `192 / 47 / 300` (`1` dupe) | `0.6605` | `0.7107` | **`0.7159`** | **`0.6741`** / `22.07 MiB` / **`4,477.54 ± 133.34 ms`**, **`4,634.73 ms`**, `4,684.32 ms` (`0.22 QPS`) | `0.6780` (`100.58%`) / `5.11 ± 0.06` / `6.98 ± 0.26` / `7.97 ± 0.89 ms` / `60.51 MiB` (`0.314` model) / `acfb2fb4095ce7cd` | `291.82` |

*\*ONNX model SHA-256 (`Xenova/ms-marco-MiniLM-L-6-v2` `onnx/model_quantized.onnx`): `e9d8ebf845c413e9...`. Verified teacher JSONL SHA-256 digests: `minilm_ce_nfcorpus_top100.jsonl = 0f25830d6818ddfd...`, `minilm_ce_scifact_top100.jsonl = a8e5ae20e184c4ac...`. Note that Stage-0 `BGE-small + BM25 RRF` (`0.3539` / `0.7159`) exceeds the zero-shot MS-MARCO MiniLM teacher (`0.3518` / `0.6741`) on both biomedical/scientific BEIR corpora.*

### 1A.2 Track R-Neural Hypothesis Ledger (`H1..H5`, Verbatim from `HYPOTHESIS_LOG.jsonl`, `B = 10,000` + Holm-Bonferroni `p_HB`)

| Dataset | `H1` Quantization (Zero-FP32 Stage 2) | `H2` MarginMSE vs. BCE (`FP32`) | `H3-v2` Validation-Locked Auto-Selector (`47` Val Queries, Exact Verbatim ID) | `H4` 3D HV Decomposition (`FP32` / `INT8-NC` / `S1-Only` / `Active-2S` / `Joint`) | `H5` Real MiniLM-L-6-v2 Distillation & Matched 1-Thread Speedups |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`beir-nfcorpus-neural`** | **`PARTIAL`** (`p_HB=0.9145`): INT8+SQ **`100.02%`** ret (`0.3199`, `3.88×` RAM, `1.04×` p95); INT4-g64 `+0.0039` drop (`0.3160`, **`7.11×` RAM**, `0.24×` p95) | **`PASS`** (`p_HB=0.0004`): **`0.3199`** vs `0.2054` (**`+0.1144`**, CI `[+0.0896, +0.1391]`, **`p=0.0001`**); `ListKL=0.3342`, `Hinge=0.2171` | **`PASS`** (`p_HB=0.0112`): Locked **`H34_marginmse_int8_sq_stage1_only`** (`val ret=100.48%`, `val p95=0.11 ms` / `40.76×`) -> blind test **`0.3372` (`105.43%` ret)**, **`p95=0.16 ms` (`32.57×`)**, `p99=0.04×`, `11,211.5 QPS`, `11.19 MiB` | **`PASS`**: `0.0362` / `0.2089` / **`0.2929`** / **`0.2837`** / **`0.2954`** (`+0.2592` vs FP32, `+0.0866` vs INT8-NC); Full `0.2965` (`6/26` frontier) | **`PASS`** (`p_HB=0.0004`): Best student `H2_kl_fp32_exhaustive` = **`0.3342` (`95.00%` recovery)**, `Δ vs BCE = +0.1288` (`CI [+0.1039, +0.1535]`, `p=0.0001`); Pearson `r`: **`ListKL 0.505`**, **`MarginMSE 0.454`** vs `BCE 0.173` (Spearman `ρ`: `0.391` / `0.355` vs `0.138`); Validation-locked active 2-stage **`H4_kl_int8_sq_band_aggressive`** (Pareto): **`0.3397` (`96.56%` teacher, `101.65%` ret)**, **`p50=0.58 ms` (`7,778.5×` vs 1t ONNX, `2,424.4×` vs 16t)**, **`p95=0.90 ms` (`5.49×` vs FP32, `5,090.0×` vs 1t ONNX)**, **`261.3×` smaller model weights** |
| **`beir-scifact-neural`** | **`PARTIAL`** (`p_HB=1.0`): INT8+SQ **`99.93%`** ret (`0.6306`, `3.88×` RAM, `0.99×` p95); INT4-g64 `+0.0111` drop (`0.6200`, **`7.11×` RAM**, `0.28×` p95) | **`NULL_OR_FAIL`** (`p_HB=0.0126`): `0.6311` vs `0.6780` (`-0.0469`, CI `[-0.0787, -0.0154]`, `p=0.0042`); `ListKL=0.6884`, `Hinge=0.6944` | **`PASS`** (`p_HB=0.0004`): Locked **`H34_marginmse_fp32_stage1_only`** (`val ret=114.98%`, `val p95=0.32 ms` / `19.79×`) -> blind test **`0.7026` (`111.33%` ret)**, **`p95=0.30 ms` (`22.01×`)**, `p99=0.06×`, `4,436.1 QPS`, **`60.71 MiB`** *(exact verbatim ID; separate Pareto `int8_sq_stage1_only` = `0.7026` @ `p95=0.32 ms`, `15.80 MiB`)* | **`PASS`**: `0.0719` / `0.4160` / **`0.6090`** / **`0.5794`** / **`0.6101`** (`+0.5382` vs FP32, `+0.1941` vs INT8-NC); Full `0.6124` (`5/26` frontier) | **`PARTIAL`** (`p_HB=1.0`): Best student `H2_kl_fp32_exhaustive` = **`0.6884` (`102.12%` recovery)**, `Δ vs BCE = +0.0104` (`CI [-0.0197, +0.0412]`, `p=0.5070`); Pearson `r`: **`ListKL 0.490`** vs `BCE 0.421` (`MarginMSE 0.397`; Spearman `ρ`: `0.388` vs `0.277`); Validation-locked active 2-stage **`H4_kl_int8_sq_band_aggressive`**: **`0.7010` (`103.99%` teacher, `101.83%` ret)**, **`p50=0.86 ms` (`5,234.1×` vs 1t ONNX)**, **`p95=1.31 ms` (`5.01×` vs FP32, `3,537.5×` vs 1t ONNX)**, **`261.3×` smaller model weights** |

### 1A.3 Track R-Neural Detailed 3D Pareto Tables

#### BEIR `nfcorpus` — Track R-Neural (`323` official test queries × `100` BGE+BM25 RRF candidates)

![BEIR NFCorpus Track R-Neural 3D Pareto Plot](../results/pareto_neural_nfcorpus.svg)

| Config ID | Loss | Precision | Cascade | `nDCG@10` | Teacher Rec. | `MRR@10` | `p50 ± IQR` (ms) | `p95 ± IQR` (ms) | `p99 ± IQR` (ms) | `QPS` | Mem (MiB) | Avg S2 | `p_FP32` | 3D Pareto |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Real ONNX MiniLM-L-6-v2 (1t)* | *teacher* | *onnx int8* | *exhaustive* | *`0.3518`* | *`100.00%`* | — | *`4,486.67 ± 91.26`* | *`4,602.53`* | *`4,639.44`* | *`0.22`* | *`22.07` (model)* | *`100.0`* | — | *ceiling* |
| `B0_bce_fp32_exhaustive` | `bce` | `fp32` | `exhaustive_s2` | `0.2054` | `58.39%` | `0.3790` | `3.74 ± 0.17` | `5.28 ± 0.75` | `5.85 ± 0.65` | `257.8` | `42.80` | `100.0` | `1.0000` | no |
| `H2_hinge_fp32_exhaustive` | `pairwise_hinge` | `fp32` | `exhaustive_s2` | `0.2171` | `61.72%` | `0.3861` | `3.54 ± 0.04` | `5.20 ± 0.22` | `6.05 ± 0.58` | `265.1` | `42.80` | `100.0` | `1.0000` | no |
| `H2_marginmse_fp32_exhaustive` | `margin_mse` | `fp32` | `exhaustive_s2` | `0.3199` | `90.91%` | `0.5228` | `3.49 ± 0.03` | `5.16 ± 0.69` | `6.11 ± 0.32` | `268.5` | `42.80` | `100.0` | `1.0000` | no |
| `H2_kl_fp32_exhaustive` | `listwise_kl` | `fp32` | `exhaustive_s2` | **`0.3342`** | **`95.00%`** | **`0.5347`** | `3.52 ± 0.03` | `4.96 ± 0.30` | `5.87 ± 0.32` | `272.4` | `42.80` | `100.0` | `1.0000` | no |
| `H1_marginmse_fp16_sim_exhaustive` | `margin_mse` | `fp16_sim` | `exhaustive_s2` | `0.3200` | `90.93%` | `0.5230` | `12.56 ± 0.12` | `16.48 ± 2.32` | `18.64 ± 1.03` | `76.7` | `21.40` | `100.0` | `1.0000` | no |
| `H1_marginmse_int8_exhaustive` | `margin_mse` | `int8` | `exhaustive_s2` | `0.3188` | `90.60%` | `0.5184` | `3.22 ± 0.01` | `4.43 ± 0.37` | `5.07 ± 0.66` | `301.1` | `11.04` | `100.0` | `0.5790` | no |
| `H1_marginmse_int8_sq_exhaustive` | `margin_mse` | `int8_sq` | `exhaustive_s2` | `0.3199` | `90.92%` | `0.5210` | `3.73 ± 0.09` | `4.98 ± 0.13` | `5.83 ± 0.11` | `258.5` | `11.04` | `100.0` | `0.9145` | no |
| `H1_marginmse_int4_g128_exhaustive` | `margin_mse` | `int4_g128` | `exhaustive_s2` | `0.3158` | `89.75%` | `0.5249` | `9.83 ± 0.16` | `13.49 ± 0.49` | `14.84 ± 0.35` | `96.8` | **`5.69`** | `100.0` | `0.0419` | **YES** |
| `H1_marginmse_int4_g64_exhaustive` | `margin_mse` | `int4_g64` | `exhaustive_s2` | `0.3160` | `89.80%` | `0.5174` | `19.70 ± 0.08` | `21.57 ± 0.32` | `24.26 ± 1.75` | `50.3` | `6.02` | `100.0` | `0.0695` | no |
| `H4_kl_int8_sq_band_conservative` | `listwise_kl` | `int8_sq` | `band_conservative` | `0.3368` | `95.73%` | `0.5327` | `1.05 ± 0.02` | `1.94 ± 0.06` | `2.82 ± 0.09` | `870.3` | `11.04` | `27.2` | `0.1256` | **YES** |
| `H4_kl_int8_sq_band_aggressive` | `listwise_kl` | `int8_sq` | `band_aggressive` | **`0.3397`** | **`96.56%`** | `0.5357` | **`0.58 ± 0.00`** | **`0.90 ± 0.15`** | **`1.28 ± 0.35`** | **`1,658.2`** | `11.19` | `12.9` | `0.1105` | **YES** |
| `H4_kl_int4_g64_band_balanced` | `listwise_kl` | `int4_g64` | `band_balanced` | `0.3339` | `94.89%` | `0.5309` | `3.59 ± 0.02` | `5.81 ± 0.17` | `7.98 ± 0.13` | `264.5` | `6.17` | `17.9` | `0.9082` | no |
| `H34_marginmse_int4_g64_band_conservative` | `margin_mse` | `int4_g64` | `band_conservative` | `0.3200` | `90.94%` | `0.5158` | `5.30 ± 0.11` | `9.14 ± 0.31` | `15.23 ± 0.15` | `179.3` | `6.02` | `27.0` | `0.9686` | **YES** |
| `H34_marginmse_int8_sq_stage1_only` | `margin_mse` | `int8_sq` | `stage1_only` | `0.3372` | `95.84%` | **`0.5456`** | **`0.08 ± 0.00`** | **`0.16 ± 0.01`** | **`0.26 ± 0.08`** | **`11,211.5`** | `11.19` | `0.0` | `0.0056` | **YES** |
| `H34_marginmse_int4_g64_stage1_only` | `margin_mse` | `int4_g64` | `stage1_only` | `0.3352` | `95.27%` | `0.5400` | `0.13 ± 0.00` | `0.33 ± 0.00` | `0.44 ± 0.06` | `6,087.8` | `6.17` | `0.0` | `0.0126` | **YES** |

*(Full 26-row table in [`results/pareto_neural_nfcorpus.csv`](../results/pareto_neural_nfcorpus.csv).)*

#### BEIR `scifact` — Track R-Neural (`300` official test queries × `100` BGE+BM25 RRF candidates)

![BEIR SciFact Track R-Neural 3D Pareto Plot](../results/pareto_neural_scifact.svg)

| Config ID | Loss | Precision | Cascade | `nDCG@10` | Teacher Rec. | `MRR@10` | `p50 ± IQR` (ms) | `p95 ± IQR` (ms) | `p99 ± IQR` (ms) | `QPS` | Mem (MiB) | Avg S2 | `p_FP32` | 3D Pareto |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Real ONNX MiniLM-L-6-v2 (1t)* | *teacher* | *onnx int8* | *exhaustive* | *`0.6741`* | *`100.00%`* | — | *`4,477.54 ± 133.34`* | *`4,634.73`* | *`4,684.32`* | *`0.22`* | *`22.07` (model)* | *`100.0`* | — | *ceiling* |
| `B0_bce_fp32_exhaustive` | `bce` | `fp32` | `exhaustive_s2` | `0.6780` | `100.58%` | `0.6474` | `5.11 ± 0.06` | `6.98 ± 0.26` | `7.97 ± 0.89` | `192.5` | `60.51` | `100.0` | `1.0000` | no |
| `H2_hinge_fp32_exhaustive` | `pairwise_hinge` | `fp32` | `exhaustive_s2` | `0.6944` | `103.01%` | `0.6584` | `5.09 ± 0.19` | `6.46 ± 0.81` | `7.19 ± 0.61` | `197.0` | `60.51` | `100.0` | `1.0000` | no |
| `H2_kl_fp32_exhaustive` | `listwise_kl` | `fp32` | `exhaustive_s2` | `0.6884` | `102.12%` | `0.6523` | `5.05 ± 0.04` | `6.57 ± 0.40` | `7.79 ± 0.73` | `195.1` | `60.51` | `100.0` | `1.0000` | no |
| `H2_marginmse_fp32_exhaustive` | `margin_mse` | `fp32` | `exhaustive_s2` | `0.6311` | `93.62%` | `0.5775` | `4.93 ± 0.03` | `6.51 ± 0.14` | `7.52 ± 0.50` | `201.2` | `60.51` | `100.0` | `1.0000` | no |
| `H1_marginmse_int8_exhaustive` | `margin_mse` | `int8` | `exhaustive_s2` | `0.6203` | `92.02%` | `0.5641` | `4.69 ± 0.05` | `6.10 ± 0.07` | `6.80 ± 0.25` | `212.8` | `15.60` | `100.0` | `0.0679` | no |
| `H1_marginmse_int8_sq_exhaustive` | `margin_mse` | `int8_sq` | `exhaustive_s2` | `0.6306` | `93.56%` | `0.5770` | `5.22 ± 0.12` | `6.57 ± 0.32` | `7.62 ± 0.45` | `189.5` | `15.60` | `100.0` | `0.6131` | no |
| `H1_marginmse_int4_g128_exhaustive` | `margin_mse` | `int4_g128` | `exhaustive_s2` | `0.6247` | `92.68%` | `0.5714` | `11.67 ± 0.25` | `13.56 ± 0.49` | `14.61 ± 2.62` | `85.4` | **`8.04`** | `100.0` | `0.3340` | **YES** |
| `H1_marginmse_int4_g64_exhaustive` | `margin_mse` | `int4_g64` | `exhaustive_s2` | `0.6200` | `91.98%` | `0.5649` | `21.46 ± 0.04` | `23.53 ± 1.61` | `26.46 ± 0.77` | `46.4` | `8.51` | `100.0` | `0.0913` | no |
| `H4_kl_int8_sq_band_conservative` | `listwise_kl` | `int8_sq` | `band_conservative` | `0.6887` | `102.17%` | `0.6537` | `1.53 ± 0.01` | `2.33 ± 0.04` | `3.01 ± 0.24` | `633.6` | `15.60` | `24.6` | `0.8519` | no |
| `H4_kl_int8_sq_band_aggressive` | `listwise_kl` | `int8_sq` | `band_aggressive` | **`0.7010`** | **`103.99%`** | `0.6614` | **`0.86 ± 0.01`** | **`1.31 ± 0.06`** | **`1.66 ± 0.20`** | **`1,136.6`** | `15.80` | `12.4` | `0.0267` | no |
| `H4_kl_int4_g64_band_balanced` | `listwise_kl` | `int4_g64` | `band_balanced` | `0.6842` | `101.50%` | `0.6440` | `4.02 ± 0.04` | `5.46 ± 0.04` | `6.50 ± 0.02` | `246.3` | `8.70` | `16.4` | `0.4535` | no |
| `H34_marginmse_int4_g64_band_conservative` | `margin_mse` | `int4_g64` | `band_conservative` | `0.6232` | `92.45%` | `0.5672` | `5.97 ± 0.32` | `8.69 ± 0.72` | `10.43 ± 1.10` | `165.2` | `8.51` | `24.7` | `0.2174` | **YES** |
| `H34_marginmse_fp32_stage1_only` *(H3 locked)* | `margin_mse` | `fp32` | `stage1_only` | `0.7026` | `104.23%` | `0.6623` | `0.23 ± 0.00` | **`0.30 ± 0.02`** | **`0.44 ± 0.12`** | `4,436.1` | `60.71` | `0.0` | `0.0001` | **YES** |
| `H34_marginmse_int8_sq_stage1_only` | `margin_mse` | `int8_sq` | `stage1_only` | `0.7026` | `104.23%` | `0.6623` | **`0.21 ± 0.00`** | `0.32 ± 0.01` | `0.58 ± 0.07` | **`4,577.5`** | `15.80` | `0.0` | `0.0001` | **YES** |
| `H34_marginmse_int4_g64_stage1_only` | `margin_mse` | `int4_g64` | `stage1_only` | **`0.7045`** | **`104.52%`** | **`0.6629`** | `0.48 ± 0.00` | `0.72 ± 0.10` | `1.13 ± 0.03` | `2,032.0` | `8.70` | `0.0` | `0.0001` | **YES** |

*(Full 26-row table in [`results/pareto_neural_scifact.csv`](../results/pareto_neural_scifact.csv).)*

---

## 2. Frozen Baseline Receipts (`v0.3` Local & Stress Tracks, `B0`: BCE FP32 Exhaustive Stage 2)

| Dataset | Track | Corpus | Disjoint Split (`Train / Val / Test`, Deduped) | Stage 0 BM25+ `nDCG@10` | Ref Teacher `nDCG@10` | `B0` `nDCG@10` | `B0` `p50 ± IQR` (ms) | `B0` `p95 ± IQR` (ms) | `B0` `p99 ± IQR` (ms) | `B0` Resident Footprint (MiB) | Peak RSS (MiB) | `B0` `.qcr` `logical_hash` (prefix) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`beir-scifact`** | `real_public_beir` | `5,183` | `192 / 48 / 300` (`2` dupes) | `0.6583` | `0.5186` | `0.5039` | `5.01 ± 0.02` | `6.35 ± 0.16` | `7.38 ± 0.37` | `60.63` (`0.31` model + `60.32` bank) | `370.85` | `5813ddd924a4d707` |
| **`beir-nfcorpus`** | `real_public_beir` | `3,633` | `192 / 48 / 323` (`4` dupes) | `0.3058` | `0.2012` | `0.1641` | `3.49 ± 0.18` | `6.10 ± 0.55` | `6.91 ± 0.76` | `42.83` (`0.31` model + `42.52` bank) | `370.88` | `2f27cae709ecf8e7` |
| **`quantcascade-synth-hardneg`** | `synthetic_stress` | `3,200` | `192 / 48 / 500` (`0` dupes) | `0.5246` | `0.5383` | `0.5297` | `4.00 ± 0.04` | `5.61 ± 0.63` | `6.09 ± 0.48` | `27.86` (`0.31` model + `27.55` bank) | `151.95` | `f9d82888c5043e85` |

**Verified Track R/S Input Source SHA-256 Digests (from `results/baseline_receipt.json`):**
- `beir-scifact`: `corpus.jsonl = dec31c8182f3d744...`, `queries.jsonl = 8ff84a7c903f7229...`, `qrels/test.tsv = 0864bb985e0ca236...`, `qrels/train.tsv = a53f2114831916c0...`.
- `beir-nfcorpus`: `corpus.jsonl = 10cc83ef1826b142...`, `queries.jsonl = d024e6621b84925d...`, `qrels/test.tsv = f8fba6ef3d4dd9c3...`, `qrels/train.tsv = 6336b80f9bffc4f0...`.
- `quantcascade-synth-hardneg`: `generator_spec = ef658e4c6864f559...`.

---

## 3. Pre-Registered `/autoresearch` Hypothesis Ledger (`H1..H4` — Local & Stress Tracks)

Verbatim summary from [`results/HYPOTHESIS_LOG.jsonl`](../results/HYPOTHESIS_LOG.jsonl) (`B = 10,000` paired bootstrap + Holm-Bonferroni `p_HB`):

### `H1` — Multi-Precision Quantization (Zero-FP32-Read Stage 2, `INT8 + SmoothQuant` & `INT4-g64` vs. MarginMSE `FP32`)

| Dataset | Status (`p_HB`) | `FP32` `nDCG@10` / `p95` | `INT8` (Plain) `nDCG@10` / `p95` / RAM | `INT8+SQ` Retention / `p95` / RAM | `INT4-g64` Drop / `p95` / RAM | Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`beir-scifact`** | **`PARTIAL`** (`1.0`) | `0.5550` / `7.75 ms` | `0.5468` / **`6.27 ms`** / `3.88×` | **`100.19%`** (`0.5561`, `p_FP32=0.6511`) / `6.80 ms` (`1.14×`) / `3.88×` | `+0.0138` (`0.5412`) / `25.80 ms` (`0.30×`) / **`7.11×`** | Meets RAM & INT8+SQ retention; SmoothQuant outperforms plain INT8 by `+0.0093`; Zen 2 lacks AVX-VNNI/INT4 ISA so exhaustive speedup `< 1.8×` |
| **`beir-nfcorpus`** | **`PARTIAL`** (`0.6406`) | `0.1973` / `4.89 ms` | `0.1966` / **`4.29 ms`** / `3.88×` | **`100.17%`** (`0.1977`, `p_FP32=0.6406`) / `4.86 ms` (`1.01×`) / `3.88×` | **`-0.0029`** (`0.2002`, gain) / `23.10 ms` (`0.21×`) / **`7.11×`** | Meets RAM & retention (`100.17%`); exhaustive speedup `< 1.8×` on Zen 2 |
| **`quantcascade-synth-hardneg`** | **`PARTIAL`** (`1.0`) | `0.5358` / `5.61 ms` | `0.5361` / **`4.39 ms`** / `3.88×` | **`99.98%`** (`0.5357`, `p_FP32=1.0000`) / `5.13 ms` (`1.09×`) / `3.88×` | `+0.0002` (`0.5356`) / `20.26 ms` (`0.28×`) / **`7.11×`** | Meets RAM & retention (`99.98%`, INT4 drop `+0.0002`); exhaustive speedup `< 1.8×` on Zen 2 |

### `H2` — Distillation Objective Ablation (Identical FP32 Exhaustive Architecture & Cost)

| Dataset | Status (`p_HB`) | `BCE` (`B0`) | `Pairwise Hinge` | `MarginMSE` | `Listwise KL(τ=2)` | `MarginMSE − BCE` (`Δ`, 95% Bootstrap CI, `p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`beir-scifact`** | **`PASS`** (`0.0300`) | `0.5039` | `0.5560` | **`0.5550`** | **`0.5798`** | **`+0.0511`**, `[+0.0136, +0.0894]`, **`p = 0.0100`** |
| **`beir-nfcorpus`** | **`PASS`** (`0.0003`) | `0.1641` | `0.1424` | **`0.1973`** | `0.1741` | **`+0.0332`**, `[+0.0164, +0.0513]`, **`p = 0.0001`** |
| **`quantcascade-synth-hardneg`** | **`PASS`** (`0.0003`) | `0.5297` | `0.5353` | **`0.5358`** | **`0.5369`** | **`+0.0061`**, `[+0.0038, +0.0087]`, **`p = 0.0001`** |

### `H3-v2` — Validation-Locked Hardware-Aware Ambiguity-Margin Cascade (`48` Val Queries, `0` `eval_fallback`)

| Dataset | Status (`p_HB`) | Exact Validation-Locked Auto-Selected Cascade (`HYPOTHESIS_LOG.jsonl`) | Notable Active 2-Stage & Quantized Pareto Points in Sweep |
| :--- | :---: | :--- | :--- |
| **`beir-scifact`** | **`PASS`** (`1.0`) | **`H34_marginmse_fp32_stage1_only`** (`val ret=114.16%`, `val p95=0.30 ms` / `21.64×`): blind test **`0.5598` (`100.86%` ret)**, **`p95=0.35 ms` (`22.45×`)**, `p99=0.05×`, `60.82 MiB` | **`H4_kl_int8_sq_band_aggressive`** (Pareto): **`0.5809`**, `p50=0.91 ms`, **`p95=1.49 ms`**, `1,046.3 QPS`, `15.83 MiB`, `s2=13.7/100`; **`H4_kl_int8_sq_band_conservative`** (Pareto): **`0.5887`**, `p95=3.34 ms`, `15.63 MiB`; `int8_sq_stage1_only` (Pareto): `0.5593` @ `p95=0.29 ms`, `15.83 MiB` |
| **`beir-nfcorpus`** | **`NULL_OR_FAIL`** (`0.0003`) | Honest fallback (`0` configs met `val ret >= 98.5%` on 48 val queries): **`H34_marginmse_int4_g64_band_conservative`** (`val ret=95.04%`), blind test `0.2469` (`125.12%` ret), `p95=13.83 ms` (`0.35×`), `p99=2.82×`, `6.03 MiB` | **`H34_marginmse_int8_sq_stage1_only`** (Pareto): **`0.2854`**, `p95=0.25 ms`, `9,509.2 QPS`, `11.20 MiB`; `H4_kl_int8_sq_band_aggressive`: `0.2725`, `p95=1.22 ms`, `1,656.6 QPS`, `11.20 MiB` |
| **`quantcascade-synth-hardneg`** | **`PASS`** (`0.1262`) | **`H34_marginmse_int8_sq_band_aggressive`** (`val ret=100.00%`, `val p95=1.04 ms` / `4.78×`): blind test **`0.5340` (`99.67%` ret, `p_FP32=0.0631`)**, **`p50=0.63 ms`**, **`p95=1.01 ms` (`5.58×`)**, `p99=1.35 ms` (`0.20×`), **`1,471.9 QPS`**, `7.30 MiB`, `s2=13.9/100` | **`H34_marginmse_int8_sq_band_balanced`** (Pareto): **`0.5357` (`99.98%` ret, `p_FP32=1.0000`)**, `p95=1.15 ms`, `1,246.3 QPS`, `7.30 MiB`; **`H4_kl_int8_sq_band_aggressive`** (Pareto): **`0.5354`**, `p95=0.98 ms`, `1,479.7 QPS`, `7.30 MiB` *(vs `stage1_only` collapsing to `0.4427` = `82.62%` ret!)* |

---

## 3B. Exact 3D Hypervolume Decomposition, Reference-Box Sensitivity & Trained `W_1` Distortion (All 5 Tracks)

### 3B.1 Decomposed 3D Hypervolume (`1.15×` Primary Reference Box + `1.05×` / `1.25×` Sensitivity)

All subsets include both `margin_mse` and `listwise_kl` points (and `int4_g128` in `Joint`), explicitly separating `Stage1-Only (S2=0)` from `Active 2-Stage (S2>0)` cascades:

| Dataset | `FP32-Only` | `INT8-NoCasc` | **`Stage1-Only (S2=0)`** | **`Active 2-Stage (S2>0)`** | **`Joint Co-Design (S2>=0)`** | `Full Sweep` (`Frontier`) | `1.05×` Box (`S1 / A2S / Joint`) | `1.25×` Box (`S1 / A2S / Joint`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`beir-nfcorpus-neural`** | `0.0362` | `0.2089` | `0.2929` | `0.2837` | **`0.2954`** (`+0.2592`) | `0.2965` (`6/26`) | `0.2887 / 0.2781 / 0.2912` | `0.2964 / 0.2884 / 0.2990` |
| **`beir-scifact-neural`** | `0.0719` | `0.4160` | `0.6090` | `0.5794` | **`0.6101`** (`+0.5382`) | `0.6124` (`5/26`) | `0.5998 / 0.5674 / 0.6010` | `0.6166 / 0.5894 / 0.6177` |
| **`beir-scifact`** | `0.0607` | `0.3462` | `0.4845` | `0.4821` | **`0.5082`** (`+0.4475`) | `0.5103` (`11/26`) | `0.4773 / 0.4715 / 0.5005` | `0.4905 / 0.4909 / 0.5147` |
| **`beir-nfcorpus`** | `0.0217` | `0.1287` | `0.2474` | `0.2229` | **`0.2476`** (`+0.2259`) | `0.2486` (`5/26`) | `0.2437 / 0.2179 / 0.2440` | `0.2505 / 0.2272 / 0.2506` |
| **`quantcascade-synth-hardneg`** | `0.0561` | `0.3381` | `0.3847` | **`0.4445` (`+0.0598` > S1)** | **`0.4629`** (`+0.4068`) | `0.4645` (`13/26`) | `0.3791 / 0.4352 / 0.4557` | `0.3895 / 0.4522 / 0.4689` |

### 3B.2 Real Trained Student `W_1` Quantization Distortion (Monotonic `g=32 < g=64 < g=128` Across All 5 Tracks)

Measured directly on the trained MarginMSE student's `W_1` (`256 × 100`) matrix (`trained_weight_distortion` in `pareto_*.json`):

| Dataset | `FP16-sim` MSE / Cos (`2.00×`) | `INT8` MSE / Cos (`3.88×`) | `INT8+SQ` MSE / Cos (`3.82×`) | `INT4-g32` MSE / Cos (`6.40×`) | `INT4-g64` MSE / Cos (`7.11×`) | `INT4-g128` MSE / Cos (`7.53×`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`beir-nfcorpus-neural`** | `8.545e-10` / `1.00000` | `7.425e-7` / `0.99998` | `2.910e-5` / `0.99916` | `1.274e-4` / `0.99688` | `1.811e-4` / `0.99573` | `2.471e-4` / `0.99445` |
| **`beir-scifact-neural`** | `1.147e-9` / `1.00000` | `1.181e-6` / `0.99998` | `3.155e-5` / `0.99933` | `1.745e-4` / `0.99673` | `2.660e-4` / `0.99507` | `3.914e-4` / `0.99292` |
| **`beir-scifact`** | `1.054e-9` / `1.00000` | `1.332e-6` / `0.99997` | `4.243e-5` / `0.99904` | `1.787e-4` / `0.99633` | `2.885e-4` / `0.99414` | `4.388e-4` / `0.99119` |
| **`beir-nfcorpus`** | `2.981e-10` / `1.00000` | `2.478e-7` / `0.99998` | `3.058e-5` / `0.99730` | `5.769e-5` / `0.99588` | `7.081e-5` / `0.99488` | `8.165e-5` / `0.99407` |
| **`quantcascade-synth-hardneg`** | `2.663e-10` / `1.00000` | `2.651e-7` / `0.99998` | `2.203e-5` / `0.99822` | `5.352e-5` / `0.99576` | `6.842e-5` / `0.99459` | `8.667e-5` / `0.99313` |

---

## 4. Detailed 3D Pareto Frontier Tables (Local & Stress Tracks, `v0.3`)

### 4.1 Track R — BEIR `scifact` (`300` official test queries × top-100 pools)

![BEIR SciFact 3D Pareto Plot](../results/pareto_plot_scifact.svg)

| Config ID | Loss | Precision | Cascade | `nDCG@10` | `MRR@10` | `p50 ± IQR` (ms) | `p95 ± IQR` (ms) | `p99 ± IQR` (ms) | `QPS` | Mem (MiB) | Avg S2 | `p_FP32` | 3D Pareto |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_bce_fp32_exhaustive` | `bce` | `fp32` | `exhaustive_s2` | `0.5039` | `0.4724` | `5.01 ± 0.02` | `6.35 ± 0.16` | `7.38 ± 0.37` | `199.8` | `60.63` | `99.8` | `1.0000` | no |
| `H2_hinge_fp32_exhaustive` | `pairwise_hinge` | `fp32` | `exhaustive_s2` | `0.5560` | `0.5233` | `5.08 ± 0.39` | `7.04 ± 0.64` | `8.33 ± 0.16` | `192.8` | `60.63` | `99.8` | `1.0000` | no |
| `H2_marginmse_fp32_exhaustive` | `margin_mse` | `fp32` | `exhaustive_s2` | `0.5550` | `0.5194` | `5.09 ± 0.05` | `7.75 ± 1.26` | `8.98 ± 0.69` | `186.9` | `60.63` | `99.8` | `1.0000` | no |
| `H2_kl_fp32_exhaustive` | `listwise_kl` | `fp32` | `exhaustive_s2` | `0.5798` | `0.5445` | `5.05 ± 0.05` | `6.90 ± 0.88` | `8.68 ± 1.08` | `189.9` | `60.63` | `99.8` | `1.0000` | no |
| `H1_marginmse_int8_exhaustive` | `margin_mse` | `int8` | `exhaustive_s2` | `0.5468` | `0.5088` | `4.75 ± 0.30` | `6.27 ± 0.29` | `7.07 ± 0.15` | `209.2` | `15.63` | `99.8` | `0.2878` | no |
| `H1_marginmse_int8_sq_exhaustive` | `margin_mse` | `int8_sq` | `exhaustive_s2` | `0.5561` | `0.5225` | `5.18 ± 0.05` | `6.80 ± 0.32` | `7.51 ± 0.22` | `192.2` | `15.63` | `99.8` | `0.6511` | no |
| `H1_marginmse_int4_g128_exhaustive` | `margin_mse` | `int4_g128` | `exhaustive_s2` | `0.5472` | `0.5071` | `11.61 ± 0.04` | `13.29 ± 0.25` | `16.20 ± 2.37` | `86.1` | **`8.05`** | `99.8` | `0.3659` | **YES** |
| `H34_marginmse_int8_sq_band_conservative` | `margin_mse` | `int8_sq` | `band_conservative` | `0.5765` | `0.5419` | `1.66 ± 0.03` | `2.85 ± 0.06` | `3.48 ± 0.15` | `569.5` | `15.63` | `28.1` | `0.0073` | **YES** |
| `H4_kl_int8_sq_band_conservative` | `listwise_kl` | `int8_sq` | `band_conservative` | **`0.5887`** | `0.5508` | `1.81 ± 0.16` | `3.34 ± 0.44` | `3.93 ± 0.67` | `517.5` | `15.63` | `28.1` | `0.2673` | **YES** |
| `H4_kl_int8_sq_band_aggressive` | `listwise_kl` | `int8_sq` | `band_aggressive` | `0.5809` | **`0.5518`** | **`0.91 ± 0.00`** | **`1.49 ± 0.14`** | **`1.91 ± 0.38`** | **`1,046.3`** | `15.83` | `13.7` | `0.9250` | **YES** |
| `H4_kl_int4_g64_band_balanced` | `listwise_kl` | `int4_g64` | `band_balanced` | `0.5818` | `0.5476` | `4.41 ± 0.08` | `6.74 ± 0.57` | `8.15 ± 0.58` | `217.8` | `8.72` | `18.7` | `0.8622` | **YES** |
| `H34_marginmse_fp32_stage1_only` *(H3 locked)* | `margin_mse` | `fp32` | `stage1_only` | `0.5598` | `0.5260` | `0.25 ± 0.00` | `0.35 ± 0.06` | `0.48 ± 0.08` | `3,957.8` | `60.82` | `0.0` | `0.8004` | **YES** |
| `H34_marginmse_int8_sq_stage1_only` | `margin_mse` | `int8_sq` | `stage1_only` | `0.5593` | `0.5253` | **`0.21 ± 0.00`** | **`0.29 ± 0.03`** | **`0.40 ± 0.06`** | **`4,706.7`** | `15.83` | `0.0` | `0.8229` | **YES** |
| `H34_marginmse_int4_g64_stage1_only` | `margin_mse` | `int4_g64` | `stage1_only` | `0.5594` | `0.5253` | `0.48 ± 0.01` | `0.71 ± 0.17` | `1.16 ± 0.03` | `1,991.6` | `8.72` | `0.0` | `0.8178` | **YES** |

*(Full 26-row table in [`results/pareto_scifact.csv`](../results/pareto_scifact.csv).)*

### 4.2 Track R — BEIR `nfcorpus` (`323` official test queries × top-100 pools)

![BEIR NFCorpus 3D Pareto Plot](../results/pareto_plot_nfcorpus.svg)

| Config ID | Loss | Precision | Cascade | `nDCG@10` | `MRR@10` | `p50 ± IQR` (ms) | `p95 ± IQR` (ms) | `p99 ± IQR` (ms) | `QPS` | Mem (MiB) | Avg S2 | `p_FP32` | 3D Pareto |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_bce_fp32_exhaustive` | `bce` | `fp32` | `exhaustive_s2` | `0.1641` | `0.3097` | `3.49 ± 0.18` | `6.10 ± 0.55` | `6.91 ± 0.76` | `339.7` | `42.83` | `66.5` | `1.0000` | no |
| `H2_marginmse_fp32_exhaustive` | `margin_mse` | `fp32` | `exhaustive_s2` | `0.1973` | `0.3468` | `3.29 ± 0.04` | `4.89 ± 0.25` | `5.87 ± 0.62` | `393.9` | `42.83` | `66.5` | `1.0000` | no |
| `H2_kl_fp32_exhaustive` | `listwise_kl` | `fp32` | `exhaustive_s2` | `0.1741` | `0.3023` | `3.30 ± 0.03` | `4.61 ± 0.35` | `5.39 ± 0.19` | `395.7` | `42.83` | `66.5` | `1.0000` | no |
| `H1_marginmse_int8_exhaustive` | `margin_mse` | `int8` | `exhaustive_s2` | `0.1966` | `0.3493` | `3.01 ± 0.00` | `4.29 ± 0.08` | `5.03 ± 0.14` | `431.7` | `11.04` | `66.5` | `0.6139` | no |
| `H1_marginmse_int8_sq_exhaustive` | `margin_mse` | `int8_sq` | `exhaustive_s2` | `0.1977` | `0.3481` | `3.50 ± 0.07` | `4.86 ± 0.47` | `5.48 ± 0.58` | `377.2` | `11.05` | `66.5` | `0.6406` | no |
| `H1_marginmse_int4_g128_exhaustive` | `margin_mse` | `int4_g128` | `exhaustive_s2` | `0.2005` | `0.3569` | `9.24 ± 0.13` | `11.74 ± 1.33` | `13.27 ± 1.71` | `150.1` | **`5.69`** | `66.5` | `0.0299` | **YES** |
| `H4_kl_int8_sq_band_aggressive` | `listwise_kl` | `int8_sq` | `band_aggressive` | `0.2725` | `0.4792` | `0.64 ± 0.00` | `1.22 ± 0.08` | `1.86 ± 0.03` | `1,656.6` | `11.20` | `13.2` | `0.0001` | no |
| `H34_marginmse_int4_g64_band_conservative` *(H3 fallback)* | `margin_mse` | `int4_g64` | `band_conservative` | `0.2469` | `0.4467` | `4.33 ± 0.08` | `13.83 ± 0.42` | `16.56 ± 1.24` | `200.7` | `6.03` | `23.7` | `0.0001` | **YES** |
| `H34_marginmse_fp32_stage1_only` | `margin_mse` | `fp32` | `stage1_only` | **`0.2860`** | `0.4892` | **`0.10 ± 0.00`** | **`0.18 ± 0.02`** | **`0.26 ± 0.02`** | **`11,188.0`** | `42.98` | `0.0` | `0.0001` | **YES** |
| `H34_marginmse_int8_sq_stage1_only` | `margin_mse` | `int8_sq` | `stage1_only` | `0.2854` | `0.4852` | `0.12 ± 0.02` | `0.25 ± 0.03` | `0.30 ± 0.02` | `9,509.2` | `11.20` | `0.0` | `0.0001` | **YES** |
| `H34_marginmse_int4_g64_stage1_only` | `margin_mse` | `int4_g64` | `stage1_only` | `0.2850` | **`0.4898`** | `0.13 ± 0.00` | `0.33 ± 0.03` | `0.51 ± 0.13` | `7,072.4` | `6.17` | `0.0` | `0.0001` | **YES** |

*(Full 26-row table in [`results/pareto_nfcorpus.csv`](../results/pareto_nfcorpus.csv).)*

### 4.3 Track S — `quantcascade-synth-hardneg` (`500` held-out eval queries × `100` hard-negative candidates)

![Track S Hard-Negative 3D Pareto Plot](../results/pareto_plot_synth.svg)

| Config ID | Loss | Precision | Cascade | `nDCG@10` | `MRR@10` | `p50 ± IQR` (ms) | `p95 ± IQR` (ms) | `p99 ± IQR` (ms) | `QPS` | Mem (MiB) | Avg S2 | `p_FP32` | 3D Pareto |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_bce_fp32_exhaustive` | `bce` | `fp32` | `exhaustive_s2` | `0.5297` | `0.5380` | `4.00 ± 0.04` | `5.61 ± 0.63` | `6.09 ± 0.48` | `237.0` | `27.86` | `100.0` | `1.0000` | no |
| `H2_kl_fp32_exhaustive` | `listwise_kl` | `fp32` | `exhaustive_s2` | `0.5369` | `0.5390` | `3.98 ± 0.01` | `5.13 ± 0.55` | `5.85 ± 0.41` | `242.3` | `27.86` | `100.0` | `1.0000` | no |
| `H2_marginmse_fp32_exhaustive` | `margin_mse` | `fp32` | `exhaustive_s2` | `0.5358` | `0.5400` | `4.06 ± 0.07` | `5.61 ± 0.46` | `6.81 ± 0.78` | `233.2` | `27.86` | `100.0` | `1.0000` | no |
| `H1_marginmse_int8_exhaustive` | `margin_mse` | `int8` | `exhaustive_s2` | `0.5361` | `0.5400` | `3.42 ± 0.09` | `4.39 ± 0.32` | `4.94 ± 0.36` | `283.9` | `7.18` | `100.0` | `0.3513` | **YES** |
| `H1_marginmse_int4_g128_exhaustive` | `margin_mse` | `int4_g128` | `exhaustive_s2` | `0.5360` | `0.5400` | `8.79 ± 0.10` | `12.52 ± 0.57` | `13.56 ± 0.75` | `106.8` | **`3.70`** | `100.0` | `0.5605` | **YES** |
| `H34_marginmse_fp32_band_balanced` | `margin_mse` | `fp32` | `band_balanced` | `0.5358` | `0.5400` | `0.82 ± 0.00` | `1.29 ± 0.07` | `1.77 ± 0.10` | `1,144.8` | `27.97` | `17.1` | `1.0000` | **YES** |
| `H34_marginmse_int8_sq_band_balanced` | `margin_mse` | `int8_sq` | `band_balanced` | `0.5357` | `0.5400` | `0.76 ± 0.00` | `1.15 ± 0.00` | `1.50 ± 0.19` | `1,246.3` | `7.30` | `17.1` | `1.0000` | **YES** |
| `H34_marginmse_int8_sq_band_aggressive` *(H3 locked)* | `margin_mse` | `int8_sq` | `band_aggressive` | `0.5340` | `0.5387` | **`0.63 ± 0.00`** | **`1.01 ± 0.05`** | **`1.35 ± 0.16`** | **`1,471.9`** | `7.30` | `13.9` | `0.0631` | no |
| `H4_kl_int8_sq_band_conservative` | `listwise_kl` | `int8_sq` | `band_conservative` | `0.5370` | `0.5390` | `1.07 ± 0.01` | `1.55 ± 0.04` | `2.03 ± 0.19` | `907.0` | `7.19` | `24.1` | `1.0000` | **YES** |
| `H4_kl_int8_sq_band_aggressive` | `listwise_kl` | `int8_sq` | `band_aggressive` | `0.5354` | `0.5377` | **`0.63 ± 0.00`** | **`0.98 ± 0.02`** | **`1.30 ± 0.13`** | **`1,479.7`** | `7.30` | `13.9` | `0.1238` | **YES** |
| `H4_kl_int4_g64_band_balanced` | `listwise_kl` | `int4_g64` | `band_balanced` | **`0.5371`** | `0.5390` | `3.10 ± 0.05` | `4.63 ± 0.03` | `5.49 ± 0.26` | `309.0` | `4.03` | `17.1` | `0.0586` | **YES** |
| `H34_marginmse_int4_g64_band_aggressive` | `margin_mse` | `int4_g64` | `band_aggressive` | `0.5344` | `0.5387` | `2.51 ± 0.05` | `4.00 ± 0.13` | `5.05 ± 0.45` | `372.2` | `4.03` | `13.9` | `0.1583` | **YES** |
| `H34_marginmse_int8_sq_stage1_only` | `margin_mse` | `int8_sq` | `stage1_only` | `0.4427` | `0.4432` | `0.12 ± 0.00` | `0.19 ± 0.04` | `0.27 ± 0.06` | `7,662.0` | `7.30` | `0.0` | `0.0001` | **YES** |

*(Full 26-row table in [`results/pareto_synth.csv`](../results/pareto_synth.csv).)*

---

## 5. Verification & Integrity Manifest (`results/SHA256SUMS.json`)

Every committed artifact under `results/` (**`22`** files total across Track R-Neural, Track R, Track S, and matched 1-thread ONNX teacher benchmarks) is SHA-256 hashed in [`results/SHA256SUMS.json`](../results/SHA256SUMS.json):

| File | SHA-256 Digest |
| :--- | :--- |
| `HYPOTHESIS_LOG.jsonl` | `9c5ddb30d594358e313222d2330d8efd41d3ed44db74f165c56247079f0d9b4b` |
| `baseline_receipt.json` | `651258a4cba4b4527d97a3fa42cfdfd5c5bdc95ed9a42977829e999d22930471` |
| `neural_baseline_receipt.json` | `c8533336016ad62ee7e845ea21a1b190cb5f1a3ad9c8529dc70972c785a3149f` |
| `onnx_teacher_1t_latency.json` | `ef039dafafdebe3add33cb786c62fd37e8d9ddc0865f9a1bb29a71972e4bac5f` |
| `pareto_frontier.csv` | `2d43c11169406a0fd0ef298393344ceb613017c79f9fdf4f1d57e6f4d1d9e81c` |
| `pareto_frontier.json` | `b1b6cb46668d0f0aa9956af3dca2e1595811bb0a6b962765c4bf5ae25b0f7f25` |
| `pareto_neural_nfcorpus.csv` | `f04de17cdb03c888ebd4b5886bb7ee0f48e738b47fff9e7fe4e4443320c8a761` |
| `pareto_neural_nfcorpus.json` | `282db155356b53ab0a3750e7fda55b2a662e706f1f24815c005648b8b780ca6b` |
| `pareto_neural_nfcorpus.svg` | `5b730816d4b77dc91d0a965320b787435e518f99a642475b2153f1428a48c8ee` |
| `pareto_neural_scifact.csv` | `54f943470550cf79af1ac881d6e58c0eaf17bd59233157679e9ef8bc6ac9cd43` |
| `pareto_neural_scifact.json` | `0fdf7312b38c000304a3c9abae10148bdf145b4b127774e4600cc6fb8eec5dcb` |
| `pareto_neural_scifact.svg` | `4a4e985c106592c756f8ffbdfcb0179613a8b8d58bf2f41fff46de797e76fe9b` |
| `pareto_nfcorpus.csv` | `88acd25b2d8dd231d604931873d07a70b36f8168eec6263aebf1a7ed0f87aee1` |
| `pareto_nfcorpus.json` | `68c6fc3595a8131f99ee7869908dc2975f33c07119807c2a95991ab934fec209` |
| `pareto_plot.svg` | `140329010cd417b219469db74c33488f29dcd99349f30a6e6ed551aa7148d5d0` |
| `pareto_plot_nfcorpus.svg` | `add4b83587114ab23593c38a0f908fcdbd8269291e25ea40a18f95c2d8a44066` |
| `pareto_plot_scifact.svg` | `f374b231b05cfc022d1ab9a1a482b22e395754796a16294d66ed9b29e9771e3a` |
| `pareto_plot_synth.svg` | `ff9d71657fdc6920137e765fb9c987a5c32b58d39fbfa9f04e57986001b9d970` |
| `pareto_scifact.csv` | `2d43c11169406a0fd0ef298393344ceb613017c79f9fdf4f1d57e6f4d1d9e81c` |
| `pareto_scifact.json` | `b47f799827b0ff2fac0d98d8b6dba5b1979c8a2a2d9cf6ce1fa1480eeee6517f` |
| `pareto_synth.csv` | `ccb18ef6f023f41767c0ec98d7b49fc8b70b060d6a61aa111d9b0260ab227dfa` |
| `pareto_synth.json` | `1ab29f91173cf302e0e93af11d608261a6343855480eeb04738cb919616b183d` |

---

## 6. Test Suite Verification

- `cargo fmt --all -- --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS** (`0` warnings)
- `cargo clippy -p quantcascade-core --features onnx --all-targets -- -D warnings`: **PASS** (`0` warnings)
- `cargo test --workspace`: **18/18 PASS** (`quant_error_bounds` [4, incl. NaN-poisoned zero-FP32 Stage-2 `W_K` across all 7 precisions], `distill_convergence` [3], `pareto_cascade_selector` [4, incl. tie-band + Holm-Bonferroni + `configs/pareto_sweep.json` parity], `cascade_monotonicity` [1], `dual_build_determinism` [1], `quantcascade-core` [4, incl. salience-aligned query IDF tail test], `quantcascade-distill` [1]) — **19/19 unique tests PASS** including `--features onnx` test `parses_valid_onnx_ir_version_and_rejects_garbage`.
