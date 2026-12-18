# `quantcascade` — Reproducible Benchmark & `/autoresearch` Report

> **Provenance & Scientific Honesty Charter:**
> - **Strict Backend & Evidence-Class Separation:**
>   - **Track R-Neural (`real_public_beir_neural`, `model_backend: "onnx_minilm_l6_v2_teacher"`, v0.2):** Pure-Rust distillation directly against **real `Xenova/ms-marco-MiniLM-L-6-v2` (`onnx/model_quantized.onnx`, `22.07 MiB`)** ONNX cross-encoder teacher logits over `BGE-small-en-v1.5 + BM25 RRF(k=60)` top-100 pools on official BEIR `scifact` and `nfcorpus`, with a strictly disjoint 3-way `train / validation / blind test` split (`192 / 48 / 300` or `323`) so `H3-v2` hardware-aware cascade auto-selection never peeks at blind test metrics.
>   - **Track R (`real_public_beir`, `model_backend: "deterministic_local"`, v0.1):** Self-contained pure-Rust local subword+lexical+context encoder and reference teacher on official BEIR `scifact` and `nfcorpus`.
>   - **Track S (`synthetic_stress`, `model_backend: "deterministic_local"`, v0.1):** `quantcascade-synth-hardneg` (`500` held-out eval queries × `100` hard-negative candidates).
> - **Zero Cherry-Picking:** Every metric below is copied verbatim from raw JSON receipts in [`results/neural_baseline_receipt.json`](../results/neural_baseline_receipt.json), [`results/baseline_receipt.json`](../results/baseline_receipt.json), [`results/HYPOTHESIS_LOG.jsonl`](../results/HYPOTHESIS_LOG.jsonl), and [`results/pareto_*.json`](../results/pareto_neural_nfcorpus.json). All `PARTIAL` and `NULL_OR_FAIL` outcomes are preserved verbatim.

---

## 1. Benchmark Environment & Methodology

| Parameter | Exact Setting |
| :--- | :--- |
| **Host CPU** | AMD Ryzen 7 5700U (Zen 2, 8C/16T, 4 MiB L2, 8 MiB L3) |
| **CPU ISA** | `AVX2`, `FMA`, `F16C`, `POPCNT`, `BMI2` (**no AVX-VNNI / AVX-512**) |
| **Build Profile** | `rustc 1.100.1`, `--release` (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `RUSTFLAGS="-C target-cpu=native"`) |
| **Core Safety** | `#![forbid(unsafe_code)]` across `quantcascade-core`, `quantcascade-distill`, and umbrella crate |
| **Latency Protocol** | 1 full untimed warmup pass + **5 independent timed repetitions** (single-threaded per-query timing); median ± IQR (`Q3 - Q1`) reported |
| **Significance Protocol** | Paired query bootstrap (`B = 2,000`, seed `42`), 95% percentile CI, two-sided paired sign-flip randomization $p$-value |
| **Model Architecture** | `token_dim = 128`, `proj_dim = 64`, `num_heads = 4` (`d_h = 16`), `mlp_hidden1 = 256`, `mlp_hidden2 = 128`, `max_query_tokens = 12`, `max_doc_tokens = 24`, `plaid_centroids = 64` |
| **Distillation Schedule** | v0.1: `12` epochs; v0.2 Track R-Neural: `14` epochs; batch size `8`, deterministic AdamW (`lr = 4e-3 -> 2e-4` cosine, `wd = 1e-4`, grad clip `2.0`), seed `42` |

---

## 1A. Track R-Neural (`v0.2`): Real ONNX `ms-marco-MiniLM-L-6-v2` Distillation & Hardware-Aware Cascade (`H1..H5`)

All Track R-Neural artifacts live in [`results/neural_baseline_receipt.json`](../results/neural_baseline_receipt.json), [`results/pareto_neural_nfcorpus.{json,csv,svg}`](../results/pareto_neural_nfcorpus.json), [`results/pareto_neural_scifact.{json,csv,svg}`](../results/pareto_neural_scifact.json), and [`results/HYPOTHESIS_LOG.jsonl`](../results/HYPOTHESIS_LOG.jsonl) (lines 13–22).

### 1A.1 Frozen Track R-Neural Baseline Receipts (`B0` vs. Stage 0 & Real ONNX Teacher Ceiling)

| Dataset | Split (`Train / Val / Test`) | Stage 0 BM25 `nDCG@10` | Stage 0 BGE-small `nDCG@10` | Stage 0 RRF `nDCG@10` | Real ONNX MiniLM-L-6-v2 Teacher (`nDCG@10` / Size / Latency) | Frozen `B0` BCE FP32 (`nDCG@10` / Recovery / `p50` / `p95` / Mem) | Peak RSS (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`beir-nfcorpus-neural`** (`3,633` docs) | `192 / 48 / 323` | `0.3094` | `0.3454` | `0.3539` | **`0.3518`** / `22.07 MiB` / `1,398.40 ms/q`* | `0.2255` (`64.08%`) / `3.85 ± 0.24 ms` / `6.23 ± 0.35 ms` / `42.80 MiB` (`0.314` model) | `291.63` |
| **`beir-scifact-neural`** (`5,183` docs) | `192 / 48 / 300` | `0.6605` | `0.7107` | `0.7159` | **`0.6741`** / `22.07 MiB` / *(reused export)* | `0.6690` (`99.24%`) / `5.08 ± 0.16 ms` / `7.56 ± 1.13 ms` / `60.51 MiB` (`0.314` model) | `290.65` |

*\*NFCorpus ONNX teacher latency (`1,398.40 ms/query`) is measured wall-clock amortized over `563` queries (`56,300` pairs at `72.9 pairs/s` across `4` ONNX Runtime CPU workers × `4` intra-op threads on the identical Ryzen 7 5700U host). Verified teacher JSONL SHA-256 digests: `minilm_ce_nfcorpus_top100.jsonl = 0f25830d6818ddfd...`, `minilm_ce_scifact_top100.jsonl = a8e5ae20e184c4ac...`.*

### 1A.2 Track R-Neural Hypothesis Ledger (`H1..H5`, Verbatim from `HYPOTHESIS_LOG.jsonl`)

| Dataset | `H1` Quantization | `H2` MarginMSE vs. BCE (`FP32`) | `H3-v2` Validation-Locked Auto-Selector (`48` Val Queries, Zero Test Peeking) | `H4` 3D Hypervolume (`Joint` vs. `FP32` / `INT8-NoCasc`) | `H5` Real MiniLM-L-6-v2 Distillation & Teacher-Margin Correlation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`beir-nfcorpus-neural`** | **`PARTIAL`**: INT8+SQ **`99.94%`** ret (`0.3236`, `3.88×` RAM, `0.99×` p95); INT4-g64 **`-0.0033` drop** (`0.3272`, **`7.11×` RAM**, `0.19×` p95) | **`PASS`**: **`0.3238`** vs `0.2255` (**`+0.0984`**, CI `[+0.0753, +0.1217]`, **`p = 0.0005`**); `ListKL = 0.3393`, `Hinge = 0.1939` | **`PASS`**: Locked `H34_marginmse_int8_sq_stage1_only` (`val ret = 107.51%`, `val p95 = 0.11 ms` / `41.86×`) -> blind test **`0.3372` (`104.13%` ret)**, **`p95 = 0.16 ms` (`33.12×`)**, `p99 = 0.03×`, `10,500.8 QPS` | **`PASS`**: **`0.2939`** vs `0.0381` (**`+0.2558`**) / `0.2156` (**`+0.0783`**); Full **`0.2961`** (`9/26` frontier) | **`PASS`**: Best student `H2_kl_fp32_exhaustive` = **`0.3393` (`96.42%` recovery)**, `Δ vs BCE = +0.1138` (`CI [+0.0908, +0.1386]`, **`p = 0.0005`**); Pearson `r`: **`ListKL 0.497`**, **`MarginMSE 0.438`** vs `BCE 0.187` (Spearman `ρ`: `0.385` / `0.347` vs `0.138`); Validation-locked active cascade **`H4_kl_int8_sq_band_aggressive`**: **`0.3383` (`96.14%` teacher, `99.70%` ret)**, **`p50 = 0.63 ms` (`2,232.8×` faster than ONNX teacher)**, **`p95 = 0.91 ms` (`5.62×` vs FP32)**, **`261.3×` smaller model weights** |
| **`beir-scifact-neural`** | **`PARTIAL`**: INT8+SQ **`100.19%`** ret (`0.6127`, `3.88×` RAM, `0.89×` p95); INT4-g64 `+0.0012` drop (`0.6103`, **`7.11×` RAM**, `0.25×` p95) | **`NULL_OR_FAIL`**: `0.6115` vs `0.6690` (`-0.0575`, CI `[-0.0917, -0.0228]`, `p = 0.0015`); `ListKL = 0.6771`, `Hinge = 0.6735` | **`PASS`**: Locked `H34_marginmse_fp32_stage1_only` (`val ret = 112.14%`, `val p95 = 0.27 ms` / `23.84×`) -> blind test **`0.7014` (`114.71%` ret)**, **`p95 = 0.35 ms` (`18.82×`)**, `p99 = 0.05×` | **`PASS`**: **`0.6100`** vs `0.0717` (**`+0.5383`**) / `0.4112` (**`+0.1988`**); Full **`0.6122`** (`4/26` frontier) | **`PARTIAL`**: Best student `H2_kl_fp32_exhaustive` = **`0.6771` (`100.45%` recovery)**, `Δ vs BCE = +0.0081` (`CI [-0.0228, +0.0400]`, `p = 0.6332`); Pearson `r`: **`ListKL 0.483`** vs `BCE 0.422` (`MarginMSE 0.376`; Spearman `ρ`: `0.390` vs `0.281`); Validation-locked active cascade **`H4_kl_int8_sq_band_aggressive`**: **`0.6837` (`101.43%` teacher, `100.98%` ret)**, **`p50 = 0.86 ms`**, **`p95 = 1.30 ms` (`4.86×` vs FP32)**, **`261.3×` smaller model weights** |

### 1A.3 Track R-Neural Detailed 3D Pareto Tables

#### BEIR `nfcorpus` — Track R-Neural (`323` official test queries × `100` BGE+BM25 RRF candidates)

![BEIR NFCorpus Track R-Neural 3D Pareto Plot](../results/pareto_neural_nfcorpus.svg)

| Config ID | Loss | Precision | Cascade | `nDCG@10` | Teacher Rec. | `MRR@10` | `p50 ± IQR` (ms) | `p95 ± IQR` (ms) | `QPS` | Mem (MiB) | Avg S2 Docs | 3D Pareto |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Real ONNX MiniLM-L-6-v2* | *teacher* | *onnx int8* | *exhaustive* | *`0.3518`* | *`100.00%`* | *`0.5654`* | *`1,398.40`** | — | *`0.7`** | *`22.07` (model)* | *`100.0`* | *ceiling* |
| `B0_bce_fp32_exhaustive` | `bce` | `fp32` | `exhaustive_s2` | `0.2255` | `64.08%` | `0.3920` | `3.85 ± 0.24` | `6.23 ± 0.35` | `234.9` | `42.80` | `100.0` | no |
| `H2_hinge_fp32_exhaustive` | `pairwise_hinge` | `fp32` | `exhaustive_s2` | `0.1939` | `55.11%` | `0.3384` | `3.53 ± 0.04` | `4.90 ± 0.17` | `273.5` | `42.80` | `100.0` | no |
| `H2_marginmse_fp32_exhaustive` | `margin_mse` | `fp32` | `exhaustive_s2` | `0.3238` | `92.04%` | `0.5297` | `3.60 ± 0.28` | `5.25 ± 0.50` | `265.2` | `42.80` | `100.0` | no |
| `H2_kl_fp32_exhaustive` | `listwise_kl` | `fp32` | `exhaustive_s2` | **`0.3393`** | **`96.42%`** | **`0.5538`** | `3.53 ± 0.10` | `5.11 ± 0.44` | `270.7` | `42.80` | `100.0` | **YES** |
| `H1_marginmse_int8_exhaustive` | `margin_mse` | `int8` | `exhaustive_s2` | `0.3239` | `92.07%` | `0.5298` | `3.61 ± 0.71` | `4.89 ± 0.91` | `268.1` | `11.04` | `100.0` | no |
| `H1_marginmse_int8_sq_exhaustive` | `margin_mse` | `int8_sq` | `exhaustive_s2` | `0.3236` | `91.98%` | `0.5291` | `3.76 ± 0.20` | `5.30 ± 0.16` | `247.2` | `11.04` | `100.0` | no |
| `H1_marginmse_int4_g128_exhaustive` | `margin_mse` | `int4_g128` | `exhaustive_s2` | `0.3281` | `93.26%` | `0.5378` | `10.67 ± 1.48` | `15.15 ± 103.70` | `83.3` | **`5.69`** | `100.0` | **YES** |
| `H1_marginmse_int4_g64_exhaustive` | `margin_mse` | `int4_g64` | `exhaustive_s2` | `0.3272` | `92.99%` | `0.5341` | `20.60 ± 0.61` | `27.53 ± 188.26` | `46.0` | `6.02` | `100.0` | no |
| `H4_kl_int8_sq_band_conservative` | `listwise_kl` | `int8_sq` | `band_conservative` | `0.3383` | `96.14%` | `0.5507` | `1.13 ± 0.01` | `2.09 ± 0.14` | `812.2` | `11.04` | `27.2` | **YES** |
| `H4_kl_int8_sq_band_aggressive` | `listwise_kl` | `int8_sq` | `band_aggressive` | **`0.3383`** | **`96.14%`** | `0.5457` | **`0.63 ± 0.04`** | **`0.91 ± 0.09`** | **`1,563.6`** | `11.19` | `12.9` | **YES** |
| `H4_kl_int4_g64_band_balanced` | `listwise_kl` | `int4_g64` | `band_balanced` | `0.3375` | `95.91%` | `0.5439` | `3.57 ± 0.05` | `6.01 ± 0.02` | `265.9` | `6.17` | `17.9` | **YES** |
| `H34_marginmse_int4_g64_band_aggressive` | `margin_mse` | `int4_g64` | `band_aggressive` | `0.3354` | `95.32%` | `0.5393` | `2.93 ± 0.10` | `4.55 ± 0.59` | `325.7` | `6.17` | `12.9` | **YES** |
| `H34_marginmse_int8_sq_stage1_only` | `margin_mse` | `int8_sq` | `stage1_only` | `0.3372` | `95.84%` | `0.5456` | **`0.09 ± 0.01`** | **`0.16 ± 0.03`** | **`10,500.8`** | `11.19` | `0.0` | **YES** |
| `H34_marginmse_int4_g64_stage1_only` | `margin_mse` | `int4_g64` | `stage1_only` | `0.3352` | `95.27%` | `0.5400` | `0.14 ± 0.00` | `0.34 ± 0.03` | `5,974.0` | `6.17` | `0.0` | **YES** |

*(Full 26-row table in [`results/pareto_neural_nfcorpus.csv`](../results/pareto_neural_nfcorpus.csv).)*

#### BEIR `scifact` — Track R-Neural (`300` official test queries × `100` BGE+BM25 RRF candidates)

![BEIR SciFact Track R-Neural 3D Pareto Plot](../results/pareto_neural_scifact.svg)

| Config ID | Loss | Precision | Cascade | `nDCG@10` | Teacher Rec. | `MRR@10` | `p50 ± IQR` (ms) | `p95 ± IQR` (ms) | `QPS` | Mem (MiB) | Avg S2 Docs | 3D Pareto |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Real ONNX MiniLM-L-6-v2* | *teacher* | *onnx int8* | *exhaustive* | *`0.6741`* | *`100.00%`* | *`0.6385`* | — | — | — | *`22.07` (model)* | *`100.0`* | *ceiling* |
| `B0_bce_fp32_exhaustive` | `bce` | `fp32` | `exhaustive_s2` | `0.6690` | `99.24%` | `0.6374` | `5.08 ± 0.16` | `7.56 ± 1.13` | `189.6` | `60.51` | `100.0` | no |
| `H2_hinge_fp32_exhaustive` | `pairwise_hinge` | `fp32` | `exhaustive_s2` | `0.6735` | `99.91%` | `0.6303` | `5.50 ± 0.22` | `8.46 ± 1.23` | `164.7` | `60.51` | `100.0` | no |
| `H2_kl_fp32_exhaustive` | `listwise_kl` | `fp32` | `exhaustive_s2` | `0.6771` | `100.45%` | `0.6308` | `4.93 ± 0.06` | `6.34 ± 0.10` | `200.7` | `60.51` | `100.0` | no |
| `H2_marginmse_fp32_exhaustive` | `margin_mse` | `fp32` | `exhaustive_s2` | `0.6115` | `90.72%` | `0.5610` | `5.02 ± 0.05` | `6.68 ± 0.30` | `197.4` | `60.51` | `100.0` | no |
| `H1_marginmse_int8_sq_exhaustive` | `margin_mse` | `int8_sq` | `exhaustive_s2` | `0.6127` | `90.89%` | `0.5626` | `5.49 ± 0.25` | `7.52 ± 0.75` | `177.1` | `15.60` | `100.0` | no |
| `H1_marginmse_int4_g128_exhaustive` | `margin_mse` | `int4_g128` | `exhaustive_s2` | `0.6065` | `89.97%` | `0.5542` | `11.67 ± 0.03` | `14.36 ± 0.57` | `84.5` | **`8.04`** | `100.0` | **YES** |
| `H4_kl_int8_sq_band_conservative` | `listwise_kl` | `int8_sq` | `band_conservative` | `0.6789` | `100.72%` | `0.6307` | `1.52 ± 0.01` | `2.38 ± 0.01` | `627.8` | `15.60` | `24.7` | no |
| `H4_kl_int8_sq_band_aggressive` | `listwise_kl` | `int8_sq` | `band_aggressive` | `0.6837` | `101.43%` | `0.6356` | **`0.86 ± 0.01`** | **`1.30 ± 0.09`** | **`1,123.9`** | `15.80` | `12.5` | no |
| `H4_kl_int4_g64_band_balanced` | `listwise_kl` | `int4_g64` | `band_balanced` | `0.6854` | `101.68%` | `0.6362` | `4.02 ± 0.03` | `5.43 ± 0.22` | `244.3` | `8.70` | `16.4` | no |
| `H34_marginmse_int8_sq_stage1_only` | `margin_mse` | `int8_sq` | `stage1_only` | `0.7014` | `104.06%` | `0.6597` | **`0.21 ± 0.00`** | **`0.28 ± 0.00`** | **`4,784.4`** | `15.80` | `0.0` | **YES** |
| `H34_marginmse_int4_g64_stage1_only` | `margin_mse` | `int4_g64` | `stage1_only` | **`0.7029`** | **`104.28%`** | **`0.6606`** | `0.48 ± 0.00` | `0.69 ± 0.04` | `2,056.4` | `8.70` | `0.0` | **YES** |

*(Full 26-row table in [`results/pareto_neural_scifact.csv`](../results/pareto_neural_scifact.csv).)*

---

## 2. Frozen Baseline Receipts (`v0.1` Local & Stress Tracks, `B0`: BCE FP32 Exhaustive Stage 2)

| Dataset | Track | Corpus | Train / Eval Queries | Stage 0 BM25+ `nDCG@10` | Ref Teacher `nDCG@10` | `B0` `nDCG@10` | `B0` `p50 ± IQR` (ms) | `B0` `p95 ± IQR` (ms) | `B0` Resident Footprint (MiB) | B0-Phase Process Peak RSS (MiB) | `B0` `.qcr` `logical_hash` (prefix) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`beir-scifact`** | `real_public_beir` | `5,183` | `240 / 300` | `0.6583` | `0.5806` | `0.5305` | `5.06 ± 0.06` | `6.57 ± 0.39` | `60.71` (`0.31` model + `60.40` bank) | `369.52` | `95eb1a7652d37d72` |
| **`beir-nfcorpus`** | `real_public_beir` | `3,633` | `240 / 323` | `0.3058` | `0.2198` | `0.1895` | `3.17 ± 0.01` | `4.77 ± 0.06` | `42.81` (`0.31` model + `42.50` bank) | `369.53` | `5d141f8ad97691f2` |
| **`quantcascade-synth-hardneg`** | `synthetic_stress` | `3,200` | `240 / 500` | `0.5246` | `0.5383` | `0.5268` | `3.58 ± 0.12` | `5.23 ± 32.31`* | `27.86` (`0.31` model + `27.55` bank) | `151.27` | `6945bc6896abf3ec` |

*\*Note: `p95 IQR = 32.31 ms` on the very first Track S `B0` rep reflects transient Windows host scheduling jitter while sibling processes finished on the machine; subsequent Track S reps had tight IQRs (`0.03–0.32 ms`).*

**Verified Track R Input Source SHA-256 Digests (from `results/baseline_receipt.json`):**
- `beir-scifact`: `corpus.jsonl = dec31c8182f3d744...`, `queries.jsonl = 8ff84a7c903f7229...`, `qrels/test.tsv = 0864bb985e0ca236...`, `qrels/train.tsv = a53f2114831916c0...`.
- `beir-nfcorpus`: `corpus.jsonl = 10cc83ef1826b142...`, `queries.jsonl = d024e6621b84925d...`, `qrels/test.tsv = f8fba6ef3d4dd9c3...`, `qrels/train.tsv = 6336b80f9bffc4f0...`.
- `quantcascade-synth-hardneg`: `generator_spec = 47a1fda9479cc09f...`.

---

## 3. Pre-Registered `/autoresearch` Hypothesis Ledger (`H1..H4`)

Verbatim summary from [`results/HYPOTHESIS_LOG.jsonl`](../results/HYPOTHESIS_LOG.jsonl):

### `H1` — Multi-Precision Quantization (`INT8 + SmoothQuant` & `INT4-g64` vs. MarginMSE `FP32`)

| Dataset | Status | `FP32` `nDCG@10` / `p95` | `INT8` (Plain) `nDCG@10` / `p95` / RAM | `INT8+SQ` Retention / `p95` / RAM | `INT4-g64` Drop / `p95` / RAM | Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`beir-scifact`** | **`PARTIAL`** | `0.5835` / `6.53 ms` | `0.5808` / **`6.27 ms`** / `3.88×` | **`99.62%`** (`0.5813`, `p=0.4653`) / `7.28 ms` (`0.90×`) / `3.88×` | `+0.0186` (`0.5649`) / `25.77 ms` (`0.25×`) / **`7.11×`** | Meets RAM (`3.88×`, `7.11×`) & INT8+SQ retention (`99.62%`), SmoothQuant beats plain INT8; Zen 2 lacks AVX-VNNI/INT4 ISA so exhaustive speedup `< 1.8×` |
| **`beir-nfcorpus`** | **`PARTIAL`** | `0.1931` / `4.74 ms` | `0.1950` / **`4.61 ms`** / `3.88×` | **`100.15%`** (`0.1934`, `p=0.5492`) / `5.23 ms` (`0.91×`) / `3.88×` | **`-0.0110`** (`0.2041`, gain!) / `22.37 ms` (`0.21×`) / **`7.11×`** | Meets RAM & retention (`100.15%`, INT4-g64 beats FP32 by `+0.0110`); exhaustive speedup `< 1.8×` on Zen 2 |
| **`quantcascade-synth-hardneg`** | **`PARTIAL`** | `0.5356` / `4.78 ms` | `0.5355` / **`4.64 ms`** / `3.88×` | **`99.99%`** (`0.5356`, `p=1.0000`) / `5.09 ms` (`0.94×`) / `3.88×` | **`+0.0000`** (`0.5356`) / `19.21 ms` (`0.25×`) / **`7.11×`** | Meets RAM (`3.88×`, `7.11×`) & retention (`99.99%`, INT4 drop `8.5e-6`); exhaustive speedup `< 1.8×` on Zen 2 |

### `H2` — Distillation Objective Ablation (Identical FP32 Exhaustive Architecture & Cost)

| Dataset | Status | `BCE` (`B0`) | `Pairwise Hinge` | `MarginMSE` | `Listwise KL(τ=2)` | `MarginMSE − BCE` (`Δ`, 95% Bootstrap CI, `p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`beir-scifact`** | **`PASS`** | `0.5305` | `0.5813` | **`0.5835`** | **`0.6175`** | **`+0.0531`**, `[+0.0155, +0.0906]`, **`p = 0.0065`** |
| **`beir-nfcorpus`** | **`PARTIAL`** | `0.1895` | `0.1801` | `0.1931` | **`0.1971`** | `+0.0036`, `[-0.0103, +0.0182]`, `p = 0.6297` *(honest null CI)* |
| **`quantcascade-synth-hardneg`** | **`PASS`** | `0.5268` | `0.5343` | **`0.5356`** | **`0.5372`** | **`+0.0088`**, `[+0.0063, +0.0115]`, **`p = 0.0005`** |

### `H3` — Top-$k$ Ambiguity-Margin Cascade Router

| Dataset | Auto-Eval Status | Auto-Selected Cascade (`HYPOTHESIS_LOG.jsonl`) | Best Measured Balanced/Selective Cascade Point in Sweep |
| :--- | :---: | :--- | :--- |
| **`beir-scifact`** | **`NULL_OR_FAIL`** | `H34_marginmse_int8_sq_band_balanced`: `99.21%` ret (`0.5789`), `5.10 ms` (`1.28×`), `avg_s2 = 62.7/100` | **`H34_marginmse_int8_sq_band_conservative`** (**Pareto-optimal**): **`0.5878` (`100.74%` ret!)**, `p50 = 1.80 ms`, **`p95 = 2.96 ms` (`2.21×` vs FP32, `2.46×` vs INT8+SQ)**, `avg_s2 = 27.9/100`, `525.7 QPS`, `15.66 MiB` |
| **`beir-nfcorpus`** | **`NULL_OR_FAIL`** | `H34_marginmse_int4_g64_band_balanced`: **`125.13%` ret** (`0.2416` vs `0.1931`, `p = 0.0005`), `14.44 ms` (`0.33×` vs FP32 due to INT4 unpack), `avg_s2 = 35.2/100`, `early_exit = 6.2%` | **`H34_marginmse_int8_sq_band_aggressive`**: **`0.2505` (`129.7%` ret)**, `p50 = 1.00 ms`, **`p95 = 2.66 ms` (`1.79×` vs FP32)**, `avg_s2 = 23.6/100`, `early_exit = 7.4%`; **`int8_sq_stage1_only`**: **`0.2854` at `0.20 ms` p95 (`12,156 QPS`)** |
| **`quantcascade-synth-hardneg`** | **`NULL_OR_FAIL`** | `H34_marginmse_int4_g64_band_balanced`: **`100.00%` ret** (`0.5356`), `9.50 ms` (`0.50×` vs FP32, `2.02×` vs INT4-g64), `avg_s2 = 37.4/100` | **`H34_marginmse_int8_sq_band_aggressive`** (**Pareto-optimal**): **`0.5356` (`99.99%` ret!)**, `p50 = 0.98 ms`, **`p95 = 1.50 ms` (`3.18×` vs FP32, `3.39×` vs INT8+SQ!)**, `p99 = 1.90 ms` (`0.35×`), `avg_s2 = 20.8/100`, **`975.6 QPS`**, `7.30 MiB` |

*Honest Diagnostic:* Two distinct engineering insights emerge directly from `H3`:
1. The automated `H3` rule in `evaluate_hypotheses` prioritized `int4_g64_band_balanced` whenever it passed `>= 98.5%` retention, penalizing wall-clock speedup on Zen 2 where software INT4 nibble unpack is `4×` slower per doc than INT8 `vpmaddwd`. Pairing the same ambiguity-margin band router with **INT8+SmoothQuant** achieves **`3.18×` p95 speedup at `99.99%` retention** on Track S (`1.50 ms`) and **`2.21×` p95 speedup at `100.74%` retention** on BEIR SciFact (`2.96 ms`).
2. `band_conservative` (`use_plaid = false`) escalated fewer candidates (`27.9` vs `62.7` on SciFact) than `band_balanced` (`use_plaid = true`) because PLAID coarse pruning tightened Stage 1 score dispersion $\sigma$ over the truncated pool, widening the relative band `[s_(k) - w_low * sigma, s_(k) + w_high * sigma]`. Disabling PLAID before Stage 1 variance estimation (or normalizing $\sigma$ over the full unpruned pool) is a clean next optimization!

### `H4` — Exact 3D Pareto Frontier Hypervolume (`nDCG@10 ↑, p95_ms ↓, memory_MiB ↓`)

| Dataset | Status | `HV_3D` (FP32-Only) | `HV_3D` (INT8 No-Cascade) | `HV_3D` (Joint: MarginMSE + INT4/8 + Cascade) | `Δ HV` vs. FP32 | `Δ HV` vs. INT8-NoCasc | Full Sweep `HV_3D` | Frontier Points |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`beir-scifact`** | **`PASS`** | `0.0665` | `0.3720` | **`0.5035`** | **`+0.4371`** | **`+0.1315`** | `0.5217` | `9 / 24` |
| **`beir-nfcorpus`** | **`PASS`** | `0.0219` | `0.1268` | **`0.2482`** | **`+0.2263`** | **`+0.1214`** | `0.2491` | `6 / 24` |
| **`quantcascade-synth-hardneg`** | **`PASS`** | `0.0573` | `0.3339` | **`0.4588`** | **`+0.4015`** | **`+0.1249`** | `0.4615` | `14 / 24` |

---

## 4. Detailed 3D Pareto Frontier Tables

### 4.1 Track R — BEIR `scifact` (`300` official test queries × top-100 pools)

![BEIR SciFact 3D Pareto Plot](../results/pareto_plot_scifact.svg)

| Config ID | Loss | Precision | Cascade | `nDCG@10` | `MRR@10` | `R@10` | `p50 ± IQR` (ms) | `p95 ± IQR` (ms) | `QPS` | Mem (MiB) | Avg S2 Docs | 3D Pareto |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_bce_fp32_exhaustive` | `bce` | `fp32` | `exhaustive_s2` | `0.5305` | `0.5002` | `0.6462` | `5.06 ± 0.06` | `6.57 ± 0.39` | `195.4` | `60.71` | `99.8` | no |
| `H2_hinge_fp32_exhaustive` | `pairwise_hinge` | `fp32` | `exhaustive_s2` | `0.5813` | `0.5409` | `0.7298` | `4.91 ± 0.07` | `6.49 ± 0.23` | `202.6` | `60.71` | `99.8` | no |
| `H2_marginmse_fp32_exhaustive` | `margin_mse` | `fp32` | `exhaustive_s2` | `0.5835` | `0.5425` | `0.7312` | `5.01 ± 0.06` | `6.53 ± 0.25` | `198.9` | `60.71` | `99.8` | no |
| `H2_kl_fp32_exhaustive` | `listwise_kl` | `fp32` | `exhaustive_s2` | `0.6175` | `0.5719` | `0.7735` | `5.01 ± 0.14` | `7.13 ± 37.62` | `195.7` | `60.71` | `99.8` | **YES** |
| `H1_marginmse_fp16_sim_exhaustive` | `margin_mse` | `fp16_sim` | `exhaustive_s2` | `0.5835` | `0.5425` | `0.7312` | `15.34 ± 0.14` | `19.87 ± 151.09` | `62.6` | `30.36` | `99.8` | no |
| `H1_marginmse_int8_exhaustive` | `margin_mse` | `int8` | `exhaustive_s2` | `0.5808` | `0.5295` | `0.7612` | `5.04 ± 0.09` | `6.27 ± 0.22` | `200.0` | `15.65` | `99.8` | **YES** |
| `H1_marginmse_int8_sq_exhaustive` | `margin_mse` | `int8_sq` | `exhaustive_s2` | `0.5813` | `0.5402` | `0.7279` | `5.58 ± 0.09` | `7.28 ± 0.26` | `177.3` | `15.66` | `99.8` | no |
| `H1_marginmse_int4_g128_exhaustive` | `margin_mse` | `int4_g128` | `exhaustive_s2` | `0.5691` | `0.5243` | `0.7246` | `12.15 ± 0.05` | `14.90 ± 0.28` | `81.8` | `8.07` | `99.8` | **YES** |
| `H1_marginmse_int4_g64_exhaustive` | `margin_mse` | `int4_g64` | `exhaustive_s2` | `0.5649` | `0.5171` | `0.7312` | `22.19 ± 0.23` | `25.77 ± 1.32` | `44.7` | `8.54` | `99.8` | no |
| `H1_marginmse_int4_g32_exhaustive` | `margin_mse` | `int4_g32` | `exhaustive_s2` | `0.5705` | `0.5259` | `0.7279` | `23.55 ± 0.13` | `29.57 ± 2.27` | `41.7` | `9.49` | `99.8` | no |
| `H34_marginmse_int8_sq_band_conservative` | `margin_mse` | `int8_sq` | `band_conservative` | **`0.5878`** | `0.5455` | `0.7410` | **`1.80 ± 0.02`** | **`2.96 ± 0.15`** | **`525.7`** | `15.66` | `27.9` | **YES** |
| `H34_marginmse_int4_g64_band_conservative` | `margin_mse` | `int4_g64` | `band_conservative` | `0.5728` | `0.5296` | `0.7263` | `6.84 ± 0.04` | `11.14 ± 0.07` | `140.1` | `8.54` | `28.0` | **YES** |
| `H4_kl_int4_g64_band_balanced` | `listwise_kl` | `int4_g64` | `band_balanced` | **`0.6198`** | **`0.5758`** | **`0.7784`** | `14.77 ± 0.09` | `16.93 ± 0.30` | `68.4` | **`8.73`** | `62.6` | **YES** |
| `H34_marginmse_int8_sq_stage1_only` | `margin_mse` | `int8_sq` | `stage1_only` | `0.5444` | `0.5098` | `0.6839` | `0.24 ± 0.01` | `0.43 ± 0.02` | `4,020.4` | `15.85` | `0.0` | **YES** |
| `H34_marginmse_int4_g64_stage1_only` | `margin_mse` | `int4_g64` | `stage1_only` | `0.5464` | `0.5123` | `0.6839` | `0.54 ± 0.02` | `0.95 ± 0.09` | `1,777.5` | `8.73` | `0.0` | **YES** |
| `H34_marginmse_fp32_stage1_only` | `margin_mse` | `fp32` | `stage1_only` | `0.5451` | `0.5107` | `0.6839` | `0.26 ± 0.01` | `0.37 ± 0.07` | `3,754.7` | `60.90` | `0.0` | **YES** |

*(Full 24-row table in [`results/pareto_scifact.csv`](../results/pareto_scifact.csv).)*

### 4.2 Track R — BEIR `nfcorpus` (`323` official test queries × top-100 pools)

![BEIR NFCorpus 3D Pareto Plot](../results/pareto_plot_nfcorpus.svg)

| Config ID | Loss | Precision | Cascade | `nDCG@10` | `MRR@10` | `R@10` | `p50 ± IQR` (ms) | `p95 ± IQR` (ms) | `QPS` | Mem (MiB) | Avg S2 Docs | 3D Pareto |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_bce_fp32_exhaustive` | `bce` | `fp32` | `exhaustive_s2` | `0.1895` | `0.3239` | `0.0935` | `3.17 ± 0.01` | `4.77 ± 0.06` | `402.2` | `42.81` | `66.5` | no |
| `H2_marginmse_fp32_exhaustive` | `margin_mse` | `fp32` | `exhaustive_s2` | `0.1931` | `0.3453` | `0.0901` | `3.13 ± 0.08` | `4.74 ± 0.42` | `414.5` | `42.81` | `66.5` | no |
| `H2_kl_fp32_exhaustive` | `listwise_kl` | `fp32` | `exhaustive_s2` | `0.1971` | `0.3484` | `0.0876` | `3.16 ± 0.02` | `4.76 ± 0.17` | `404.6` | `42.81` | `66.5` | no |
| `H1_marginmse_int8_exhaustive` | `margin_mse` | `int8` | `exhaustive_s2` | `0.1950` | `0.3488` | `0.0913` | `3.18 ± 0.11` | `4.61 ± 32.68` | `402.7` | `11.04` | `66.5` | no |
| `H1_marginmse_int4_g128_exhaustive` | `margin_mse` | `int4_g128` | `exhaustive_s2` | `0.2020` | `0.3612` | `0.0931` | `9.41 ± 0.14` | `11.88 ± 0.15` | `145.9` | **`5.69`** | `66.5` | **YES** |
| `H34_marginmse_int8_sq_band_aggressive` | `margin_mse` | `int8_sq` | `band_aggressive` | `0.2505` | `0.4288` | `0.1128` | `1.00 ± 0.04` | `2.66 ± 0.11` | `904.3` | `11.19` | `23.6` | no |
| `H34_marginmse_int4_g64_band_conservative` | `margin_mse` | `int4_g64` | `band_conservative` | `0.2597` | `0.4580` | `0.1191` | `4.45 ± 0.07` | `14.10 ± 0.40` | `193.5` | `6.02` | `23.7` | **YES** |
| `H34_marginmse_int8_sq_stage1_only` | `margin_mse` | `int8_sq` | `stage1_only` | `0.2854` | `0.4843` | `0.1281` | **`0.08 ± 0.01`** | **`0.20 ± 0.02`** | **`12,156.2`** | `11.19` | `0.0` | **YES** |
| `H34_marginmse_int4_g64_stage1_only` | `margin_mse` | `int4_g64` | `stage1_only` | `0.2851` | `0.4888` | `0.1288` | `0.15 ± 0.01` | `0.38 ± 0.02` | `6,315.1` | `6.17` | `0.0` | **YES** |
| `H34_marginmse_int4_g32_stage1_only` | `margin_mse` | `int4_g32` | `stage1_only` | `0.2852` | `0.4853` | `0.1278` | `0.18 ± 0.01` | `0.49 ± 0.01` | `4,867.5` | `6.84` | `0.0` | **YES** |
| `H34_marginmse_fp32_stage1_only` | `margin_mse` | `fp32` | `stage1_only` | **`0.2861`** | **`0.4886`** | `0.1282` | `0.12 ± 0.01` | `0.23 ± 0.02` | `9,173.8` | `42.96` | `0.0` | **YES** |

*(Full 24-row table in [`results/pareto_nfcorpus.csv`](../results/pareto_nfcorpus.csv).)*

### 4.3 Track S — `quantcascade-synth-hardneg` (`500` held-out eval queries × `100` hard-negative candidates)

![Track S Hard-Negative 3D Pareto Plot](../results/pareto_plot_synth.svg)

| Config ID | Loss | Precision | Cascade | `nDCG@10` | `p50 ± IQR` (ms) | `p95 ± IQR` (ms) | `p99 ± IQR` (ms) | `QPS` | Mem (MiB) | Avg S2 Docs | 3D Pareto |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_bce_fp32_exhaustive` | `bce` | `fp32` | `exhaustive_s2` | `0.5268` | `3.58 ± 0.12` | `5.23 ± 32.31` | `6.53 ± 47.16` | `256.2` | `27.86` | `100.0` | no |
| `H2_kl_fp32_exhaustive` | `listwise_kl` | `fp32` | `exhaustive_s2` | **`0.5372`** | `3.53 ± 0.03` | `4.88 ± 41.01` | `5.49 ± 55.47` | `265.9` | `27.86` | `100.0` | **YES** |
| `H2_marginmse_fp32_exhaustive` | `margin_mse` | `fp32` | `exhaustive_s2` | `0.5356` | `3.44 ± 0.02` | `4.78 ± 0.30` | `5.50 ± 37.26` | `273.4` | `27.86` | `100.0` | **YES** |
| `H1_marginmse_int8_exhaustive` | `margin_mse` | `int8` | `exhaustive_s2` | `0.5355` | `3.46 ± 0.00` | `4.64 ± 0.16` | `5.01 ± 0.23` | `274.1` | `7.18` | `100.0` | **YES** |
| `H1_marginmse_int4_g128_exhaustive` | `margin_mse` | `int4_g128` | `exhaustive_s2` | `0.5359` | `8.77 ± 0.06` | `10.73 ± 0.16` | `12.15 ± 0.15` | `109.6` | **`3.70`** | `100.0` | **YES** |
| `H34_marginmse_fp32_band_balanced` | `margin_mse` | `fp32` | `band_balanced` | `0.5356` | `1.45 ± 0.01` | `2.17 ± 0.12` | `2.66 ± 0.21` | `659.5` | `27.97` | `37.4` | **YES** |
| `H34_marginmse_int8_sq_band_conservative` | `margin_mse` | `int8_sq` | `band_conservative` | `0.5356` | `1.15 ± 0.01` | `1.70 ± 0.10` | `2.13 ± 0.03` | `834.9` | `7.19` | `24.1` | **YES** |
| `H34_marginmse_int8_sq_band_aggressive` | `margin_mse` | `int8_sq` | `band_aggressive` | `0.5356` | **`0.98 ± 0.02`** | **`1.50 ± 0.07`** | **`1.90 ± 0.15`** | **`975.6`** | `7.30` | `20.8` | **YES** |
| `H34_marginmse_int4_g64_band_aggressive` | `margin_mse` | `int4_g64` | `band_aggressive` | `0.5356` | `3.90 ± 0.03` | `5.69 ± 0.02` | `6.40 ± 0.08` | `250.6` | `4.03` | `20.7` | **YES** |
| `H4_kl_int4_g64_band_balanced` | `listwise_kl` | `int4_g64` | `band_balanced` | `0.5370` | `6.68 ± 0.07` | `9.55 ± 0.14` | `10.32 ± 0.19` | `145.4` | `4.03` | `37.4` | **YES** |
| `H34_marginmse_int8_sq_stage1_only` | `margin_mse` | `int8_sq` | `stage1_only` | `0.4427` | `0.13 ± 0.00` | `0.23 ± 0.01` | `0.37 ± 0.10` | `6,483.6` | `7.30` | `0.0` | **YES** |
| `H34_marginmse_int4_g64_stage1_only` | `margin_mse` | `int4_g64` | `stage1_only` | `0.4433` | `0.29 ± 0.00` | `0.48 ± 0.01` | `0.57 ± 0.04` | `3,220.8` | `4.03` | `0.0` | **YES** |

*(Full 24-row table in [`results/pareto_synth.csv`](../results/pareto_synth.csv).)*

---

## 5. Verification & Integrity Manifest (`results/SHA256SUMS.json`)

Every committed artifact under `results/` (`21` files total across v0.1 Track R/S + v0.2 Track R-Neural) is SHA-256 hashed in [`results/SHA256SUMS.json`](../results/SHA256SUMS.json):

| File | SHA-256 Digest |
| :--- | :--- |
| `HYPOTHESIS_LOG.jsonl` | `2dd2832409d499fd67348d5ee49be72267b2084156e0d4c4ec8a0d1a05ef78da` |
| `baseline_receipt.json` | `834a9383faf3f59ae62eb55fac42cc252605e64735823326f7eb8f14793e2d25` |
| `neural_baseline_receipt.json` | `d991cfd80f609700fbae94b1935cf71f9d0fc683909660c4cf535eb3a3508153` |
| `pareto_frontier.csv` | `a5d2e9b286685fb5c26a7a71c172fc631d2cc556e2b556f9e4eb5aa9bcd0701d` |
| `pareto_frontier.json` | `c11af076c97d9efd7d733a9e2845f115ebe75e93be935fc42c79d3b91b166888` |
| `pareto_neural_nfcorpus.csv` | `e75a83c36f79432867f81eceba81570fec947da9692dc809c4c859b57b41f846` |
| `pareto_neural_nfcorpus.json` | `afa2b1b340bd18427a3cd1fd7547896422a8c6d9a1f1e274ac0645a3a3aecc19` |
| `pareto_neural_nfcorpus.svg` | `97087dc3aae723285db310f1f1e88bf18ffcdb98c05d7bf063ae1b24e12c21a9` |
| `pareto_neural_scifact.csv` | `438d312336b70beb20ff137dc6a60e18aa193d32ba42b70f244d9ee034bdf593` |
| `pareto_neural_scifact.json` | `ea83a433f7c0299ad74307ac426293c5a6995215a090be95e3dec8ab61ac49fb` |
| `pareto_neural_scifact.svg` | `7429d9c2fd21fc03b40eefcb00e46cf1541f236727922a522608ac77a8b8d8d9` |
| `pareto_nfcorpus.csv` | `ff27816044c05034844cdbdb51af1fa7a7b8cdc591d2f00154e42b7e88cb8f84` |
| `pareto_nfcorpus.json` | `f601398df0d2b7d34435bd4233f5cb38e4e450d2ff35ccf8d0d052cf840e78e8` |
| `pareto_plot.svg` | `2e0806dab79e44d215ff6673adef4ce0c785c35118c2c6ff02b2cd21caae3a96` |
| `pareto_plot_nfcorpus.svg` | `70287330858e6c24e3abba52d16a6501b057124c9ca7412d0c893869c6d96fcc` |
| `pareto_plot_scifact.svg` | `a2e50870b8320e1159f72853f96f71237d7c5beb7274797cd6f00e51f01ebf02` |
| `pareto_plot_synth.svg` | `9e8620879b25f4ceb193c46f790d6dcaf1684817d127003f705778cdef4e4843` |
| `pareto_scifact.csv` | `a5d2e9b286685fb5c26a7a71c172fc631d2cc556e2b556f9e4eb5aa9bcd0701d` |
| `pareto_scifact.json` | `58ef536deeae440c0da635c43023cc35564dbe0d92650797096878d06d99f7d7` |
| `pareto_synth.csv` | `89c71fb87d6be8d6503da3bc8ec53a91cdfa4b3ecf5cb4c0a8dc8643305a973d` |
| `pareto_synth.json` | `81d8c362161d3665d97cf8f9f94fd145aeb75b881b9493182a1b3a14ad5a85d2` |

---

## 6. Test Suite Verification

- `cargo fmt --all -- --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS** (`0` warnings)
- `cargo clippy -p quantcascade-core --features onnx --all-targets -- -D warnings`: **PASS** (`0` warnings)
- `cargo test --workspace`: **15/15 PASS** (`quant_error_bounds` [3], `distill_convergence` [3], `pareto_cascade_selector` [3], `cascade_monotonicity` [1], `dual_build_determinism` [1], `quantcascade-core` [3], `quantcascade-distill` [1]) — **16/16 unique tests PASS** including `--features onnx` test `parses_valid_onnx_ir_version_and_rejects_garbage`.
