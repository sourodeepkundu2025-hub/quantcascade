# `quantcascade`

**Multi-Precision Quantized & MarginMSE-Distilled Cascade Reranker + 3D Pareto Frontier Engine in Pure Rust**

[![Rust Edition 2021](https://img.shields.io/badge/rust-2021%20%7C%20MSRV%201.80+-orange.svg)](https://www.rust-lang.org/)
[![Core Safety](https://img.shields.io/badge/quantcascade--core-%23!%5Bforbid(unsafe__code)%5D-brightgreen.svg)](crates/quantcascade-core/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`quantcascade` is a self-contained, reproducible Rust Search ML engine built to study and optimize the core second-stage ranking bottleneck of modern web/RAG search engines (targeting the sub-10 ms reranking budget inside Perplexity Photon's ~160 ms p50 / 230 ms p95 search envelope):

1. **Four-Precision Safe Rust Quantization Kernels** (`FP32`, bit-exact IEEE-754 `FP16-sim`, per-channel symmetric `INT8` + **SmoothQuant** channel migration with 8-lane `[i32; 8]` AVX2 `vpmaddwd`-friendly integer accumulation, and groupwise `INT4` $g \in \{32, 64, 128\}$ signed nibble packing with fused nibble-unpack MAC).
2. **Two-Stage Unified Reranking Architecture**:
   - **Stage 1:** ColBERT-style late-interaction **MaxSim** with **PLAID-inspired k-means++ centroid pruning** and multi-precision quantized document token banks.
   - **Stage 2:** Distilled **Multi-Head Cross-Interaction Reranker** computing query-document token affinity $A^{(h)}_{i,j} = (\mathbf{q}_i^\top W_Q^\top W_K \mathbf{d}_j)/\sqrt{d_h}$, cross-attention pooling, top-1/top-2 match kernels, term-coverage gating, phrase diagonal coherence, and a 2-layer GELU MLP head across all 4 precisions.
3. **Pure-Rust Analytical Backpropagation Distillation Trainer (`quantcascade-distill`)**:
   - Exact closed-form analytical backpropagation (verified against central finite differences) + deterministic **AdamW** + cosine LR schedule + global L2 gradient clipping + deterministic index-ordered `rayon` minibatch reduction.
   - Supports **Top-Anchored Scale-Normalized MarginMSE** (Hofstätter et al., 2020), **Listwise KL($\tau$)**, **Pairwise Hinge**, and **Pointwise BCE** against BOTH `deterministic_local` and real ONNX Cross-Encoder teacher logits (`--teacher-jsonl`, e.g., `Xenova/ms-marco-MiniLM-L-6-v2`), exporting versioned `.qcr` binary checkpoints with canonical SHA-256 `logical_hash` (dual-build bit-for-bit identical!).
4. **Novel Top-$k$ Ambiguity-Margin Cascade Router (`cascade.rs`) + Hardware-Aware Pareto Auto-Selector (`H3-v2`)**:
   - Computes the normalized Stage 1 top-$k$ decision-boundary margin $\Delta_k(q) = (s_{(k)} - s_{(k+1)}) / (\sigma + \epsilon)$ strictly over evaluated Stage 1 candidates (preventing PLAID tail-offset variance inflation) and Stage 0/Stage 1 top-$k$ Kendall rank agreement $\rho_k(q)$.
   - Performs **query-level early exit** when $\Delta_k(q) \ge \tau_{\text{query}} \wedge \rho_k(q) \ge \rho_{\min}$ (zero Stage 2 calls), and **candidate-band selective escalation** over $[s_{(k)} - w_{\text{low}}\sigma,\, s_{(k)} + w_{\text{high}}\sigma]$ otherwise.
   - **Leakage-free `H3-v2` Auto-Selector (`select_hardware_aware_cascade`):** Calibrates actual measured host `p95_ms`, `p99_ms`, and `nDCG@10` retention strictly on a disjoint held-out validation split (`0` blind-test peeking!) and locks the fastest qualifying cascade configuration for the host ISA (`INT8+SQ` on Zen 2 lacking INT4 VNNI; switches automatically to `INT4` on hardware with native INT4 dot-product acceleration).
5. **Exact 3D Pareto Frontier & Hypervolume Explorer (`quantcascade-bench`)**:
   - Extracts exact non-dominated configurations over `(nDCG@10 ↑, p95_ms ↓, memory_MiB ↓)`, computes **exact 3D normalized Hypervolume** via Z-sweep Klee's Measure (zero Monte Carlo noise), runs **5-rep warm median ± IQR** latency + OS Peak RSS telemetry and **paired query bootstrap (`B = 2,000`, seed `42`)**, and renders standalone SVG + ASCII Pareto charts.

---

## Architecture

```mermaid
flowchart LR
    S0["Stage 0 Candidates<br/>(BM25+ Top-100 Pool)"] --> S1["Stage 1: Quantized ColBERT MaxSim<br/>(FP32 / FP16-sim / INT8 / INT4 + PLAID)"]
    S1 --> G{"Top-k Ambiguity-Margin Router<br/>Δk(q) = (s_(k) - s_(k+1)) / (σ + ε)"}
    G -->|"Δk ≥ τ_query ∧ ρ_k ≥ ρ_min<br/>(Query Early Exit)"| OUT["Final Ranked Top-k<br/>+ CascadeTrace"]
    G -->|"Uncertain Band Only<br/>[s_(k) - w_low·σ, s_(k) + w_high·σ]"| S2["Stage 2: MarginMSE-Distilled<br/>Multi-Head Cross-Interaction Reranker<br/>(FP32 / FP16-sim / INT8+SQ / INT4)"]
    S2 --> OUT
    OUT --> P["3D Pareto Frontier Explorer<br/>(nDCG@10 ↑, p95 ms ↓, MiB ↓)<br/>Exact 3D Hypervolume + SVG + SHA256"]
```

---

## Workspace Structure

```text
quantcascade/
├── Cargo.toml                         # Workspace + umbrella re-export crate
├── configs/pareto_sweep.json          # Pre-registered autoresearch sweep protocol
├── crates/
│   ├── quantcascade-core/             # #![forbid(unsafe_code)] kernels, MaxSim, CrossReranker, Cascade, .qcr, --features onnx
│   ├── quantcascade-distill/          # #![forbid(unsafe_code)] MarginMSE/ListKL/Hinge/BCE exact backprop trainer + AdamW
│   ├── quantcascade-bench/            # 3D Pareto + exact HV, H3-v2 auto-selector, 5-rep warm latency/RSS, B=2000 bootstrap, Track R/R-Neural/S loaders
│   └── quantcascade-cli/              # `quantcascade distill | quantize | rerank | pareto | eval | eval-neural | hash-verify`
├── docs/BENCHMARKS.md                 # Full Track R-Neural, Track R & Track S tables, H1-H5 honest ledger, hardware analysis
├── results/                           # Committed JSON/CSV/SVG receipts + SHA256SUMS.json (21 files)
└── tests/
    ├── quant_error_bounds.rs          # FP16/INT8/SmoothQuant/INT4 bounds & monotonic g=32 <= g=64 <= g=128
    ├── distill_convergence.rs         # Finite-diff backprop check, MarginMSE convergence, exact 3D HV test
    ├── cascade_monotonicity.rs        # tau=inf == exact Stage 2; tau=0 == exact Stage 1; monotonic call reduction
    ├── dual_build_determinism.rs      # Two clean builds -> bit-identical .qcr & logical_hash + tamper rejection
    └── pareto_cascade_selector.rs     # H3-v2 hardware-aware auto-selector + neural JSONL schema/val-split tests
```

---

## Key Measured Results (`v0.2` Track R-Neural + `v0.1` Local & Stress Tracks)

All experiments were executed in release mode (`RUSTFLAGS="-C target-cpu=native"`, AMD Ryzen 7 5700U Zen 2, 5-rep warm median ± IQR, `B = 2,000` paired query bootstrap with seed `42`). Evidence classes (`real_public_beir_neural` with `onnx_minilm_l6_v2_teacher`, `real_public_beir` with `deterministic_local`, and `synthetic_stress`) are **strictly separated**; all `PARTIAL` and `NULL_OR_FAIL` outcomes are preserved verbatim in [`results/HYPOTHESIS_LOG.jsonl`](results/HYPOTHESIS_LOG.jsonl).

### Track R-Neural — Real ONNX `ms-marco-MiniLM-L-6-v2` Cross-Encoder Distillation (`H1..H5`, `v0.2`)

Distilled directly from **real `Xenova/ms-marco-MiniLM-L-6-v2` (`onnx/model_quantized.onnx`, `22.07 MiB`)** ONNX teacher logits over real `BGE-small-en-v1.5 + BM25 RRF(k=60)` top-100 pools (`192` train / `48` strictly disjoint held-out validation for leakage-free `H3-v2` / `300` or `323` blind official BEIR test queries; receipts in [`results/neural_baseline_receipt.json`](results/neural_baseline_receipt.json), [`results/pareto_neural_nfcorpus.json`](results/pareto_neural_nfcorpus.json), and [`results/pareto_neural_scifact.json`](results/pareto_neural_scifact.json)):

![quantcascade v0.2 3D Pareto — BEIR NFCorpus (Track R-Neural: MiniLM-L-6-v2)](results/pareto_neural_nfcorpus.svg)

| Dataset (`real_public_beir_neural`) | Real MiniLM Teacher Ceiling | Frozen `B0` (BCE FP32) | Best Distilled Student (`FP32`) | Validation-Locked `INT8+SQ` Band Cascade (`H4_kl_int8_sq_band_aggressive`) | `H3-v2` Validation-Locked Auto-Selector | `H4` 3D Hypervolume (`Joint` vs. `FP32` / `INT8-NoCasc`) | `H5` Verdict |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :---: |
| **`beir-nfcorpus-neural`** (`323 × 100`) | `0.3518` (`1,398.4 ms/q`*, `22.07 MiB`) | `0.2255` (`64.08%`, `r=0.187`) | **`ListKL 0.3393`** (**`96.42%`**, `+0.1138`, `p=0.0005`, `r=0.497`); **`MarginMSE 0.3238`** (`92.04%`, `+0.0984`, `p=0.0005`, `r=0.438`, `H2 PASS`) | **`0.3383`** (**`96.14%` teacher**, `99.70%` ret), **`p50=0.63 ms`**, **`p95=0.91 ms`** (`5.62×` vs FP32, **`2,232.8×` vs ONNX teacher***), `1,563.6 QPS`, `11.19 MiB` (`0.084 MiB` weights = **`261.3×` smaller**) | **`PASS`**: `int8_sq_stage1_only` -> `0.3372` (`104.13%` ret), **`p95=0.16 ms` (`33.12×`)**, `10,500.8 QPS` | **`PASS`**: **`0.2939`** vs `0.0381` (**`+0.2558`**) / `0.2156` (**`+0.0783`**); Full `0.2961` (`9/26` frontier) | **`PASS`** |
| **`beir-scifact-neural`** (`300 × 100`) | `0.6741` (`22.07 MiB`; RRF=`0.7159`, BGE=`0.7107`) | `0.6690` (`99.24%`, `r=0.422`) | **`ListKL 0.6771`** (**`100.45%`**, `+0.0081`, `p=0.6332`, **`r=0.483`**); `MarginMSE 0.6115` (`90.72%`, `H2 NULL_OR_FAIL`) | **`0.6837`** (**`101.43%` teacher**, `100.98%` ret), **`p50=0.86 ms`**, **`p95=1.30 ms`** (`4.86×` vs FP32), `1,123.9 QPS`, `15.80 MiB` (`0.084 MiB` weights = **`261.3×` smaller**, `12.5/100` S2 docs) | **`PASS`**: `fp32_stage1_only` -> `0.7014` (`114.71%` ret), **`p95=0.35 ms` (`18.82×`)** (`int8_sq_stage1_only`: `0.7014` @ `0.28 ms`, `4,784.4 QPS`) | **`PASS`**: **`0.6100`** vs `0.0717` (**`+0.5383`**) / `0.4112` (**`+0.1988`**); Full `0.6122` (`4/26` frontier) | **`PARTIAL`** |

*\*ONNX teacher latency (`1,398.40 ms/query`) is measured wall-clock amortized across `563` NFCorpus queries (`56,300` pairs at `72.9 pairs/s` using `4` ONNX Runtime CPU workers × `4` intra-op threads on the same Zen 2 host); single-query serial ONNX latency is higher still.*

### Track R & Track S — Pure-Rust Self-Contained Reference (`model_backend: "deterministic_local"`, `v0.1`)

![quantcascade 3D Pareto Frontier — BEIR SciFact (Local Track R)](results/pareto_plot.svg)

### Cross-Dataset `/autoresearch` Summary (`H1..H4` vs. Frozen `B0`)

| Dataset (`dataset_track`) | Eval Pool | Frozen `B0` (BCE FP32) | `H1` Quantization | `H2` MarginMSE vs. BCE | `H3` Ambiguity Cascade | `H4` 3D Hypervolume (`Joint` vs. `FP32` / `INT8-NoCasc`) |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **`beir-scifact`** (`real_public_beir`) | `300 × 100` (`5,183` docs) | `0.5305` (`6.57 ms`, `60.71 MiB`) | **`PARTIAL`**: INT8 `6.27 ms` (`3.88×` RAM, `99.54%` ret); INT8+SQ `99.62%` ret; INT4-g64 `7.11×` RAM (`-0.0186`) | **`PASS`**: **`+0.0531`** (`0.5835` vs `0.5305`, CI `[+0.0155, +0.0906]`, `p=0.0065`); ListKL **`0.6175`** | **`NULL_OR_FAIL`** on auto `band_balanced` (`1.28×`, `99.21%`); best `int8_sq_band_conservative` hits **`0.5878` (`100.74%`) at `2.96 ms` (`2.21×` vs FP32)** | **`PASS`**: **`0.5035`** vs `0.0665` (**`+0.4371`**) / `0.3720` (**`+0.1315`**); Full `0.5217` |
| **`beir-nfcorpus`** (`real_public_beir`) | `323 × 100` (`3,633` docs) | `0.1895` (`4.77 ms`, `42.81 MiB`) | **`PARTIAL`**: INT8 `4.61 ms` (`3.88×` RAM, `100.98%` ret); INT8+SQ `100.15%` ret; INT4-g64 `7.11×` RAM (`+0.0110`) | **`PARTIAL`**: `+0.0036` (`0.1931` vs `0.1895`, CI `[-0.0103, +0.0182]`, `p=0.6297` — honest null CI) | **`NULL_OR_FAIL`** on auto `int4_g64_band_balanced` (`125.13%` ret, `0.33×`); `int8_sq_band_aggressive` hits **`0.2505` at `2.66 ms` (`1.79×`)**, `stage1_only` hits **`0.2854` at `0.20 ms`** | **`PASS`**: **`0.2482`** vs `0.0219` (**`+0.2263`**) / `0.1268` (**`+0.1214`**); Full `0.2491` |
| **`quantcascade-synth-hardneg`** (`synthetic_stress`) | `500 × 100` (`3,200` docs) | `0.5268` (`5.23 ms`, `27.86 MiB`) | **`PARTIAL`**: INT8 `4.64 ms` (`3.88×` RAM, `99.98%` ret); INT8+SQ `99.99%` ret; INT4-g64 `7.11×` RAM (`drop=0.0000`) | **`PASS`**: **`+0.0088`** (`0.5356` vs `0.5268`, CI `[+0.0063, +0.0115]`, `p=0.0005`); ListKL **`0.5372`** | **`NULL_OR_FAIL`** on auto `int4_g64_band_balanced` (`100.00%` ret, `0.50×`); **`int8_sq_band_aggressive`** hits **`0.5356` (`99.99%`) at `1.50 ms` (`3.18×` vs FP32, `975.6 QPS`)** | **`PASS`**: **`0.4588`** vs `0.0573` (**`+0.4015`**) / `0.3339` (**`+0.1249`**); Full `0.4615` |

### Honest Hardware & Scientific Notes

- **Why standalone `INT8` (`1.03×–1.04×` vs FP32) and `INT4` (`0.19×–0.25×` vs FP32) do not hit `1.8×` wall-clock speedup without cascade on Zen 2:** The test CPU (AMD Ryzen 7 5700U, Zen 2) supports 256-bit AVX2 `vfmadd231ps` (`16` FP32 FLOPs/cycle) but **lacks AVX-VNNI (`vpdpbusd`) and native INT4 dot instructions**. Our safe 8-lane `[i32; 8]` `vpmaddwd` INT8 kernel matches/slightly beats AVX2 FP32 while cutting RAM **`3.88×`**, whereas software INT4 nibble unpacking trades latency for **`7.11×–7.53×`** RAM compression. Combining **INT8+SmoothQuant with the Ambiguity-Margin Cascade** unlocks the true sub-2 ms speedup (**`5.62×` p95 speedup** to `0.91 ms` on Track R-Neural NFCorpus at `96.14%` teacher recovery; **`4.86×` p95 speedup** to `1.30 ms` on Track R-Neural SciFact at `101.43%` teacher recovery; **`3.18×` p95 speedup** on Track S at `99.99%` retention).
- **Regime discovery between real neural cross-encoder distillation (`ListKL` vs `MarginMSE` vs `BCE`) and zero-shot teacher domain shift:** On multi-positive BEIR NFCorpus, binary `BCE` collapses to `0.2255` (`64.08%` recovery), while distilling real `ms-marco-MiniLM-L-6-v2` logits lifts student `nDCG@10` to **`0.3238`** (`MarginMSE`, `+0.0984`, `p = 0.0005`) and **`0.3393`** (`ListKL`, **`96.42%` recovery**, `+0.1138`, `p = 0.0005`, Pearson `r = 0.497` vs `0.187`). On single-positive BEIR SciFact, zero-shot MS-MARCO MiniLM (`0.6741`) trails BGE-small+BM25 RRF (`0.7159`) due to biomedical domain shift; `ListKL` still recovers `100.45%` (`0.6771`, `r = 0.483` > BCE `0.422`) while pairwise `MarginMSE` underperforms (`0.6115`, logged honestly as `H2 NULL_OR_FAIL`), and our leakage-free validation-split `H3-v2` auto-selector automatically detects when Stage 1 early-exit (`0.7014` @ `0.28–0.35 ms`) is strictly Pareto-superior to exhaustive Stage 2.

See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for full Track R-Neural (`26`-config), Track R (`24`-config), and Track S Pareto tables, 5-rep warm latency IQR statistics, paired bootstrap CIs, and verified SHA-256 receipts (`21/21` files).

---

## Quickstart & Reproduction

```bash
# 1. Verify formatting, clippy (zero warnings), optional onnx feature, and all 16 unique tests (15 workspace + 1 onnx)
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

# 5. Run Track S synthetic hard-negative Pareto sweep (zero external data needed)
./target/release/quantcascade pareto --dataset synth --output-dir results_local

# 6. Run Track R-Neural real ONNX MiniLM-L-6-v2 distillation & 3D Pareto sweep
./target/release/quantcascade eval-neural \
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
