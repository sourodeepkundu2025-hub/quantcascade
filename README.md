# `quantcascade`

**Multi-Precision Quantized & MarginMSE-Distilled Cascade Reranker + 3D Pareto Frontier Engine in Pure Rust**

[![Rust Edition 2021](https://img.shields.io/badge/rust-2021%20%7C%20MSRV%201.80+-orange.svg)](https://www.rust-lang.org/)
[![Core Safety](https://img.shields.io/badge/quantcascade--core-%23!%5Bforbid(unsafe__code)%5D-brightgreen.svg)](crates/quantcascade-core/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`quantcascade` (`v0.3`) is a self-contained, reproducible Rust Search ML engine built to study and optimize the second-stage reranking latency/memory/quality Pareto frontier of modern web and RAG search engines:

1. **Four-Precision Zero-FP32-Read Safe Rust Quantization Kernels**:
   - `FP32`, bit-exact IEEE-754 `FP16-sim` (round-to-nearest-even with subnormal handling), per-channel symmetric `INT8` + **SmoothQuant** channel migration with 8-lane `[i32; 8]` AVX2 `vpmaddwd`-friendly integer accumulation, and groupwise `INT4` ($g \in \{32, 64, 128\}$) signed nibble packing (`2` weights/byte) with fused nibble-unpack MAC.
   - **Verified zero-FP32 fallback in quantized Stage 2:** Both Stage 1 MaxSim and Stage 2 cross-attention (`W_K` document projection and raw match kernels) unpack/dequantize strictly from the quantized document bank (`doc_bank_mat`) into reusable per-query scratch (`CrossScratch::doc_row_buf`) with **zero reads of FP32 `CandidateDoc.tokens`**, regression-tested with NaN-poisoned FP32 token buffers across all 7 precisions.
2. **Two-Stage Unified Reranking Architecture**:
   - **Stage 1:** ColBERT-style late-interaction **MaxSim** with **PLAID-inspired k-means++ centroid pruning** and multi-precision quantized document token banks, using shared salience-aligned query/document IDF tokenization (`LocalTokenEncoder::select_salience_tokens`).
   - **Stage 2:** Distilled **Multi-Head Cross-Interaction Reranker** computing query-document token affinity $A^{(h)}_{i,j} = (\mathbf{q}_i^\top W_Q^\top W_K \mathbf{d}_j)/\sqrt{d_h}$, cross-attention pooling, top-1/top-2 match kernels, term-coverage gating, phrase diagonal coherence, and a 2-layer GELU MLP head across all 7 precisions.
3. **Pure-Rust Analytical Backpropagation Distillation Trainer (`quantcascade-distill`)**:
   - Exact closed-form analytical backpropagation (verified against central finite differences) + deterministic **AdamW** + cosine LR schedule + global L2 gradient clipping + deterministic index-ordered `rayon` minibatch reduction.
   - Supports **Top-Anchored Scale-Normalized MarginMSE** (Hofstätter et al., 2020), **Listwise KL($\tau$)**, **Pairwise Hinge**, and **Pointwise BCE** against both `deterministic_local` and real ONNX cross-encoder teacher logits (`--teacher-jsonl`, e.g., `Xenova/ms-marco-MiniLM-L-6-v2` scored via [`scripts/score_beir_minilm_onnx.py`](scripts/score_beir_minilm_onnx.py)), exporting versioned `.qcr` binary checkpoints with canonical SHA-256 `logical_hash` (dual-build bit-for-bit identical).
4. **Top-$k$ Ambiguity-Margin Cascade Router (`cascade.rs`) + Hardware-Aware Validation-Locked Auto-Selector (`H3-v2`)**:
   - Computes the normalized Stage 1 top-$k$ decision-boundary margin $\Delta_k(q) = (s_{(k)} - s_{(k+1)}) / (\sigma + \epsilon)$ strictly over evaluated Stage 1 candidates and Stage 0/Stage 1 top-$k$ Kendall rank agreement $\rho_k(q)$.
   - Performs **query-level early exit** when $\Delta_k(q) \ge \tau_{\text{query}} \wedge \rho_k(q) \ge \rho_{\min}$ (zero Stage 2 calls), and **candidate-band selective escalation** over $[s_{(k)} - w_{\text{low}}\sigma,\, s_{(k)} + w_{\text{high}}\sigma]$ otherwise.
   - **Leakage-free `H3-v2` Auto-Selector (`select_hardware_aware_cascade`):** Live-loads [`configs/pareto_sweep.json`](configs/pareto_sweep.json) (`min_retention = 0.985`, `val_timed_reps = 5`), measures host `p95_ms`, `p99_ms`, and `nDCG@10` strictly on a disjoint held-out validation split across **all 5 datasets** (`0` `eval_fallback`, exact normalized query-text train/test dedup), applies a 5% `p95` tie-band preferring lower memory, and reports the exact locked configuration ID verbatim without substitution.
5. **Exact 3D Pareto Frontier & Decomposed Hypervolume Explorer (`quantcascade-bench`)**:
   - Extracts exact non-dominated configurations over `(nDCG@10 ↑, p95_ms ↓, memory_MiB ↓)`, computes **exact 3D normalized Hypervolume** via Z-sweep Klee's Measure explicitly decomposed into `FP32-Only`, `INT8-NoCasc`, **`Stage1-Only (S2=0)`**, **`Active 2-Stage (S2>0)`**, and **`Joint Co-Design (S2>=0)`** across `1.05× / 1.15× / 1.25×` reference boxes, runs quiescent **5-rep warm median ± IQR** latency + OS Peak RSS telemetry and **paired query bootstrap (`B = 10,000`, seed `42`)** with Holm-Bonferroni adjusted $p$-values (`p_HB`), and renders standalone SVG + ASCII Pareto charts.

---

## Architecture

```mermaid
flowchart LR
    S0["Stage 0 Candidates<br/>(BM25 / BGE+BM25 RRF Top-100)"] --> S1["Stage 1: Quantized ColBERT MaxSim<br/>(FP32 / FP16-sim / INT8 / INT4 + PLAID)"]
    S1 --> G{"Top-k Ambiguity-Margin Router<br/>Δk(q) = (s_(k) - s_(k+1)) / (σ + ε)"}
    G -->|"Δk ≥ τ_query ∧ ρ_k ≥ ρ_min<br/>(Query Early Exit)"| OUT["Final Ranked Top-k<br/>+ CascadeTrace"]
    G -->|"Uncertain Band Only<br/>[s_(k) - w_low·σ, s_(k) + w_high·σ]"| S2["Stage 2: Distilled Cross-Interaction Reranker<br/>(Zero-FP32-Read doc_bank_mat:<br/>FP32 / FP16-sim / INT8+SQ / INT4)"]
    S2 --> OUT
    OUT --> P["3D Pareto Frontier Explorer<br/>(nDCG@10 ↑, p95 ms ↓, MiB ↓)<br/>Decomposed 3D HV + SVG + SHA256"]
```

---

## Workspace Structure

```text
quantcascade/
├── Cargo.toml                         # Workspace + umbrella re-export crate (#![forbid(unsafe_code)])
├── configs/pareto_sweep.json          # Live single-source-of-truth sweep & selector protocol (--config)
├── scripts/score_beir_minilm_onnx.py  # Reproducible ONNX Runtime MiniLM-L-6-v2 scorer + 1-thread latency benchmark
├── crates/
│   ├── quantcascade-core/             # #![forbid(unsafe_code)] kernels, MaxSim, CrossReranker, Cascade, .qcr, --features onnx
│   ├── quantcascade-distill/          # #![forbid(unsafe_code)] MarginMSE/ListKL/Hinge/BCE exact backprop trainer + AdamW
│   ├── quantcascade-bench/            # 3D Pareto + decomposed HV, H3-v2 auto-selector, quiescent 5-rep timing, B=10,000 bootstrap + HB
│   └── quantcascade-cli/              # `quantcascade distill | quantize | rerank | pareto | eval | eval-neural | hash-verify`
├── docs/
│   ├── BENCHMARKS.md                  # Full Track R-Neural, Track R & Track S tables, H1-H5 honest ledger, HV decomposition, SHA-256 table
│   └── ci.workflow.yml                # Reference CI workflow definition
├── results/                           # Committed JSON/CSV/SVG receipts + onnx_teacher_1t_latency.json + SHA256SUMS.json (22 files)
└── tests/
    ├── quant_error_bounds.rs          # FP16/INT8/SmoothQuant/INT4 bounds, monotonic g=32<=64<=128, NaN-poison zero-FP32 Stage-2 W_K test
    ├── distill_convergence.rs         # Finite-diff backprop check, MarginMSE convergence, exact 3D HV test
    ├── cascade_monotonicity.rs        # tau=inf == exact Stage 2; tau=0 == exact Stage 1; monotonic call reduction
    ├── dual_build_determinism.rs      # Two clean builds -> bit-identical .qcr & logical_hash + tamper rejection
    └── pareto_cascade_selector.rs     # H3-v2 tie-band auto-selector, Holm-Bonferroni, configs/pareto_sweep.json parity & neural JSONL tests
```

> **Safety & ONNX Scope Note:** `#![forbid(unsafe_code)]` is enforced on `quantcascade-core`, `quantcascade-distill`, and the umbrella root crate; `quantcascade-bench/src/stats.rs` uses one isolated Win32 FFI call (`GetProcessMemoryInfo`) exclusively for Windows process Peak RSS measurement. The Cargo `--features onnx` flag enables zero-dependency ONNX header/IR validation and JSONL teacher-logit loading in `quantcascade-core::onnx_adapter`, while actual `onnxruntime` cross-encoder inference and 1-thread teacher benchmarking are provided by [`scripts/score_beir_minilm_onnx.py`](scripts/score_beir_minilm_onnx.py).

---

## Key Measured Results (`v0.3` Quiescent 5-Track Benchmark — Zero-FP32-Read Stage 2)

All 5 tracks were executed cleanly in release mode (`RUSTFLAGS="-C target-cpu=native"`, AMD Ryzen 7 5700U Zen 2, quiescent 5-rep warm median ± IQR with zero OS stall spikes across all `130/130` configs, `B = 10,000` paired query bootstrap with seed `42`, Holm-Bonferroni `p_HB`, live `--config configs/pareto_sweep.json`). Evidence classes (`real_public_beir_neural` with `onnx_minilm_l6_v2_teacher`, `real_public_beir` with `deterministic_local`, and `synthetic_stress`) are **strictly separated**; all `PARTIAL` and `NULL_OR_FAIL` outcomes are preserved verbatim in [`results/HYPOTHESIS_LOG.jsonl`](results/HYPOTHESIS_LOG.jsonl).

### Track R-Neural — Real ONNX `ms-marco-MiniLM-L-6-v2` Cross-Encoder Distillation (`H1..H5`)

Distilled directly from **real `Xenova/ms-marco-MiniLM-L-6-v2` (`onnx/model_quantized.onnx`, `22.07 MiB`)** ONNX teacher logits over real `BGE-small-en-v1.5 + BM25 RRF(k=60)` top-100 pools with strictly disjoint `train / validation / blind test` splits and exact normalized query-text deduplication (`results/neural_baseline_receipt.json`, `results/onnx_teacher_1t_latency.json`, `results/pareto_neural_{nfcorpus,scifact}.json`):

![quantcascade v0.3 3D Pareto — BEIR NFCorpus (Track R-Neural: MiniLM-L-6-v2)](results/pareto_neural_nfcorpus.svg)

| Dataset (`real_public_beir_neural`) | Stage-0 Ceilings (`BM25 / BGE / RRF`) | Real ONNX MiniLM-L-6-v2 Teacher (Matched 1-Thread CPU) | Frozen `B0` (BCE FP32) | Best Distilled Student (`FP32`) | Validation-Locked Active 2-Stage `INT8+SQ` (`H4_kl_int8_sq_band_aggressive`) | `H3-v2` Validation-Locked Auto-Selector (Exact Verbatim ID) | 3D HV Decomposition (`FP32` / `Stage1-Only` / `Active-2Stage` / `Joint`) | `H5` Verdict |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- | :--- | :---: |
| **`beir-nfcorpus-neural`** (`191/47/323`, `2` dupes deduped) | `0.3094 / 0.3454 / 0.3539` | **`0.3518`** (`p50=4,486.7 ms`, `p95=4,602.5 ms`, `22.07 MiB`)* | `0.2054` (`58.39%`, `p95=5.28 ms`, `r=0.173`) | **`ListKL 0.3342`** (**`95.00%`**, `+0.1288`, `p_HB=0.0004`, `r=0.505`); **`MarginMSE 0.3199`** (`90.91%`, `+0.1144`, `p_HB=0.0004`, `r=0.454`, `H2 PASS`) | **`0.3397`** (**`96.56%` teacher**, `101.65%` ret, Pareto), **`p50=0.58 ms`** (**`7,778.5×`** vs 1t ONNX), **`p95=0.90 ms`** (**`5.49×`** vs FP32, **`5,090.0×`** vs 1t ONNX), `p99=1.28 ms`, `1,658.2 QPS`, `11.19 MiB` (`261.3×` smaller weights, `s2=12.9/100`) | **`PASS`** (`p_HB=0.0112`): `H34_marginmse_int8_sq_stage1_only` -> **`0.3372`** (`105.43%` ret), **`p95=0.16 ms` (`32.57×`)**, `11,211.5 QPS`, `11.19 MiB` | `0.0362` / **`0.2929`** / **`0.2837`** / **`0.2954`** (`+0.2592` vs FP32, `6/26` frontier) | **`PASS`** |
| **`beir-scifact-neural`** (`192/47/300`, `1` dupe deduped) | `0.6605 / 0.7107 / 0.7159` | **`0.6741`** (`p50=4,477.5 ms`, `p95=4,634.7 ms`, `22.07 MiB`)* | `0.6780` (`100.58%`, `p95=6.98 ms`, `r=0.421`) | **`ListKL 0.6884`** (**`102.12%`**, `+0.0104`, `p_HB=1.0`, **`r=0.490`**); `MarginMSE 0.6311` (`93.62%`, `p_HB=0.0126`, `H2 NULL_OR_FAIL`) | **`0.7010`** (**`103.99%` teacher**, `101.83%` ret), **`p50=0.86 ms`** (**`5,234.1×`** vs 1t ONNX), **`p95=1.31 ms`** (**`5.01×`** vs FP32, **`3,537.5×`** vs 1t ONNX), `p99=1.66 ms`, `1,136.6 QPS`, `15.80 MiB` (`261.3×` smaller weights, `s2=12.4/100`) | **`PASS`** (`p_HB=0.0004`): **`H34_marginmse_fp32_stage1_only`** -> **`0.7026`** (`111.33%` ret), **`p95=0.30 ms` (`22.01×`)**, `4,436.1 QPS`, `60.71 MiB` *(separate Pareto `int8_sq_stage1_only`: `0.7026` @ `p95=0.32 ms`, `15.80 MiB`)* | `0.0719` / **`0.6090`** / **`0.5794`** / **`0.6101`** (`+0.5382` vs FP32, `5/26` frontier) | **`PARTIAL`** |

*\*Matched 1-thread ONNX teacher latency (`intra_op=1, inter_op=1`, `CPUExecutionProvider`, `onnxruntime 1.32.0`, `2` warmup + `30` strided test queries × `100` docs, `max_length=160`, `batch_size=32`) measured via [`scripts/score_beir_minilm_onnx.py`](scripts/score_beir_minilm_onnx.py) and stored in [`results/onnx_teacher_1t_latency.json`](results/onnx_teacher_1t_latency.json). On NFCorpus, 16-thread amortized bulk scoring (`4` workers × `4` threads) is `1,398.40 ms/q` (`2,424.4×` slower than `H4_kl_int8_sq_band_aggressive`). Note also that Stage-0 `BGE-small + BM25 RRF` (`0.3539` / `0.7159`) exceeds both the zero-shot MS-MARCO MiniLM teacher and distilled students — this benchmark explicitly studies student-vs-teacher compression and 3D Pareto co-design rather than claiming a SOTA BEIR ceiling.*

### Track R & Track S — Pure-Rust Self-Contained Reference (`model_backend: "deterministic_local"`, `v0.3`)

![quantcascade 3D Pareto Frontier — BEIR SciFact (Local Track R)](results/pareto_plot.svg)

| Dataset (`dataset_track`) | Disjoint Split (`Train / Val / Test`) | Frozen `B0` (BCE FP32) | `H1` Quantization (Zero-FP32 Stage 2) | `H2` MarginMSE vs. BCE | `H3-v2` Validation-Locked Auto-Selector (`0` `eval_fallback`) | `H4` 3D HV (`FP32` / `Stage1-Only` / `Active-2Stage` / `Joint`) |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **`beir-scifact`** (`real_public_beir`) | `192 / 48 / 300` (`2` dupes) | `0.5039` (`p95=6.35 ms`, `60.63 MiB`) | **`PARTIAL`**: INT8+SQ `100.19%` ret (`p95=6.80 ms`, `1.14×`, `3.88×` RAM); INT4-g64 `+0.0138` drop (`7.11×` RAM, `0.30×`) | **`PASS`**: **`+0.0511`** (`0.5550` vs `0.5039`, `p=0.0100`, `p_HB=0.0300`); ListKL **`0.5798`** | **`PASS`**: **`H34_marginmse_fp32_stage1_only`** -> `0.5598` (`100.86%` ret), **`p95=0.35 ms` (`22.45×`)**, `60.82 MiB`; active 2-stage Pareto `H4_kl_int8_sq_band_aggressive`: **`0.5809`** @ `p95=1.49 ms` (`15.83 MiB`) | **`PASS`**: `0.0607` / `0.4845` / `0.4821` / **`0.5082`** (`11/26` frontier) |
| **`beir-nfcorpus`** (`real_public_beir`) | `192 / 48 / 323` (`4` dupes) | `0.1641` (`p95=6.10 ms`, `42.83 MiB`) | **`PARTIAL`**: INT8+SQ `100.17%` ret (`p95=4.86 ms`, `1.01×`, `3.88×` RAM); INT4-g64 `-0.0029` drop (`7.11×` RAM, `0.21×`) | **`PASS`**: **`+0.0332`** (`0.1973` vs `0.1641`, `p=0.0001`, `p_HB=0.0003`); ListKL `0.1741` | **`NULL_OR_FAIL`** (honest fallback: `0` configs met `val ret >= 98.5%`): `H34_marginmse_int4_g64_band_conservative` (`val ret 95.04%`, test `0.2469`, `p95=13.83 ms`, `0.35×`); Pareto `int8_sq_stage1_only`: `0.2854` @ `p95=0.25 ms` | **`PASS`**: `0.0217` / `0.2474` / `0.2229` / **`0.2476`** (`5/26` frontier) |
| **`quantcascade-synth-hardneg`** (`synthetic_stress`) | `192 / 48 / 500` (`0` dupes) | `0.5297` (`p95=5.61 ms`, `27.86 MiB`) | **`PARTIAL`**: INT8+SQ `99.98%` ret (`p95=5.13 ms`, `1.09×`, `3.88×` RAM); INT4-g64 `+0.0002` drop (`7.11×` RAM, `0.28×`) | **`PASS`**: **`+0.0061`** (`0.5358` vs `0.5297`, `p=0.0001`, `p_HB=0.0003`); ListKL **`0.5369`** | **`PASS`** (`p_HB=0.1262`): **`H34_marginmse_int8_sq_band_aggressive`** -> **`0.5340`** (`99.67%` ret), **`p95=1.01 ms` (`5.58×`)**, `p99=1.35 ms` (`0.20×`), `1,471.9 QPS`, `7.30 MiB`, `s2=13.9/100` *(whereas `stage1_only` collapses to `0.4427` = `82.62%` ret!)* | **`PASS`**: `0.0561` / `0.3847` / **`0.4445` (`+0.0598` > S1!)** / **`0.4629`** (`13/26` frontier) |

### Honest Hardware & Scientific Notes

- **Why standalone `INT8` (`0.99×–1.14×` vs FP32) and `INT4` (`0.21×–0.30×` vs FP32) do not hit `1.8×` exhaustive speedup on Zen 2:** AMD Ryzen 7 5700U (Zen 2) provides 256-bit AVX2 `vfmadd231ps` (`16` FP32 FLOPs/cycle) but **lacks AVX-VNNI (`vpdpbusd`) and native INT4 dot instructions**. With zero-FP32-read Stage-2 `W_K` dequantization, our safe `INT8+SQ` kernel matches FP32 wall-clock latency while cutting memory **`3.88×`**, whereas software INT4 nibble unpacking trades latency for **`7.11×–7.53×`** RAM compression. Pairing **INT8+SmoothQuant with the Ambiguity-Margin Cascade** unlocks true sub-1.5 ms speedups (**`5.49×` p95** to `0.90 ms` on Neural NFCorpus; **`5.01×` p95** to `1.31 ms` on Neural SciFact; **`5.58×` p95** to `1.01 ms` on Track S Hard-Negatives).
- **Stage-1-Only vs. Active 2-Stage 3D Hypervolume Decomposition:** Decomposing 3D HV explicitly separates the easy-pool regime (real BEIR corpora with strong RRF/BM25 pools, where `Stage1-Only` captures `0.2929` vs `0.2837` Active 2-Stage on Neural NFCorpus and `0.6090` vs `0.5794` on Neural SciFact) from the hard-negative ambiguity regime (`quantcascade-synth-hardneg`), where `Stage1-Only` collapses to `0.4427` (`82.62%` ret) and **Active 2-Stage selective escalation** (`0.4445` HV) beats `Stage1-Only` (`0.3847` HV) by **`+0.0598`**.

See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for complete 26-config Track R-Neural, Track R, and Track S Pareto tables, `p50/p95/p99 ± IQR` latencies, `1.05×/1.15×/1.25×` HV sensitivity, real trained `W_1` distortion, `B = 10,000` paired bootstrap `p_vs_FP32` / Holm-Bonferroni `p_HB`, and all `22/22` verified SHA-256 receipts.

---

## Quickstart & Reproduction

```bash
# 1. Verify formatting, clippy (zero warnings), optional onnx feature, and all 19 unique tests (18 workspace + 1 onnx)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p quantcascade-core --features onnx --all-targets -- -D warnings
cargo test --workspace
cargo test -p quantcascade-core --features onnx

# 2. Build optimized release binary (use RUSTFLAGS="-C target-cpu=native" for host AVX2/FMA)
cargo build --release -p quantcascade-cli

# 3. Distill a deterministic MarginMSE student & verify dual-build logical_hash
./target/release/quantcascade distill --loss margin_mse --precision int8_sq --output student_a.qcr
./target/release/quantcascade distill --loss margin_mse --precision int8_sq --output student_b.qcr
./target/release/quantcascade hash-verify --checkpoint student_a.qcr --compare student_b.qcr

# 4. Re-quantize a master checkpoint to groupwise INT4 (g=64)
./target/release/quantcascade quantize --input student_a.qcr --output student_int4.qcr --precision int4_g64

# 5. Run Track S synthetic hard-negative Pareto sweep using the live protocol config (zero external data needed)
./target/release/quantcascade pareto --dataset synth --config configs/pareto_sweep.json --output-dir results_local

# 6. Measure matched 1-thread ONNX MiniLM-L-6-v2 latency & run Track R-Neural distillation + 3D Pareto sweep
python scripts/score_beir_minilm_onnx.py bench-1t \
  --model-dir path/to/minilm-l6-v2 \
  --scifact-dir path/to/beir/scifact --scifact-pool path/to/minilm_ce_scifact_top100.jsonl \
  --nfcorpus-dir path/to/beir/nfcorpus --nfcorpus-pool path/to/minilm_ce_nfcorpus_top100.jsonl \
  --output results/onnx_teacher_1t_latency.json

./target/release/quantcascade eval-neural \
  --config configs/pareto_sweep.json \
  --teacher-1t-json results/onnx_teacher_1t_latency.json \
  --output-dir results \
  --scifact-dir path/to/beir/scifact \
  --scifact-teacher-jsonl path/to/minilm_ce_scifact_top100.jsonl \
  --nfcorpus-dir path/to/beir/nfcorpus \
  --nfcorpus-teacher-jsonl path/to/minilm_ce_nfcorpus_top100.jsonl \
  --model-backend onnx_minilm_l6_v2_teacher \
  --epochs 14 --seed 42
```

---

## Primary Literature Lineage

- **Hofstätter et al. (2020):** *Improving Efficient Neural Ranking Models with Cross-Architecture Knowledge Distillation* (MarginMSE, arXiv:2010.02666).
- **Santhanam et al. (2022):** *ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction* (NAACL 2022) & *PLAID: An Efficient Engine for Late Interaction Retrieval* (CIKM 2022).
- **Xiao et al. (2023):** *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models* (ICML 2023).
- **Xin et al. (2020):** *Early Exiting BERT for Efficient Document Ranking* (SustaiNLP 2020).
- **Thakur et al. (2021):** *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models* (NeurIPS 2021).

---

## License

MIT License — see [`LICENSE`](LICENSE).
