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
   - Supports **MarginMSE** (Hofstätter et al., 2020), **Listwise KL($\tau$)**, **Pairwise Hinge**, and **Pointwise BCE**, exporting versioned `.qcr` binary checkpoints with canonical SHA-256 `logical_hash` (dual-build bit-for-bit identical!).
4. **Novel Top-$k$ Ambiguity-Margin Cascade Router (`cascade.rs`)**:
   - Computes the normalized Stage 1 top-$k$ decision-boundary margin $\Delta_k(q) = (s_{(k)} - s_{(k+1)}) / (\sigma + \epsilon)$ and Stage 0/Stage 1 top-$k$ Kendall rank agreement $\rho_k(q)$.
   - Performs **query-level early exit** when $\Delta_k(q) \ge \tau_{\text{query}} \wedge \rho_k(q) \ge \rho_{\min}$ (zero Stage 2 calls), and **candidate-band selective escalation** over $[s_{(k)} - w_{\text{low}}\sigma,\, s_{(k)} + w_{\text{high}}\sigma]$ otherwise.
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
│   ├── quantcascade-bench/            # 3D Pareto + exact HV, 5-rep warm latency/RSS, B=2000 bootstrap, Track R/S loaders
│   └── quantcascade-cli/              # `quantcascade distill | quantize | rerank | pareto | eval | hash-verify`
├── docs/BENCHMARKS.md                 # Full Track R & Track S tables, H1-H4 honest ledger, hardware analysis
├── results/                           # Committed JSON/CSV/SVG receipts + SHA256SUMS.json
└── tests/
    ├── quant_error_bounds.rs          # FP16/INT8/SmoothQuant/INT4 bounds & monotonic g=32 <= g=64 <= g=128
    ├── distill_convergence.rs         # Finite-diff backprop check, MarginMSE convergence, exact 3D HV test
    ├── cascade_monotonicity.rs        # tau=inf == exact Stage 2; tau=0 == exact Stage 1; monotonic call reduction
    └── dual_build_determinism.rs      # Two clean builds -> bit-identical .qcr & logical_hash + tamper rejection
```

---

## Key Measured Results (`model_backend: "deterministic_local"`)

All experiments were executed in release mode (`RUSTFLAGS="-C target-cpu=native"`, AMD Ryzen 7 5700U Zen 2, 5-rep warm median ± IQR, `B = 2,000` paired query bootstrap with seed `42`, frozen `B0` receipts in [`results/baseline_receipt.json`](results/baseline_receipt.json) and [`results/HYPOTHESIS_LOG.jsonl`](results/HYPOTHESIS_LOG.jsonl)). Track R (real public BEIR) and Track S (`synthetic_stress`) are strictly separated; all null and partial results are preserved verbatim.

### 3D Pareto Frontier (`beir-scifact`, Track R)

![quantcascade 3D Pareto Frontier — BEIR SciFact](results/pareto_plot.svg)

### Cross-Dataset `/autoresearch` Summary (`H1..H4` vs. Frozen `B0`)

| Dataset (`dataset_track`) | Eval Pool | Frozen `B0` (BCE FP32) | `H1` Quantization | `H2` MarginMSE vs. BCE | `H3` Ambiguity Cascade | `H4` 3D Hypervolume (`Joint` vs. `FP32` / `INT8-NoCasc`) |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **`beir-scifact`** (`real_public_beir`) | `300 × 100` (`5,183` docs) | `0.5305` (`6.57 ms`, `60.71 MiB`) | **`PARTIAL`**: INT8 `6.27 ms` (`3.88×` RAM, `99.54%` ret); INT8+SQ `99.62%` ret; INT4-g64 `7.11×` RAM (`-0.0186`) | **`PASS`**: **`+0.0531`** (`0.5835` vs `0.5305`, CI `[+0.0155, +0.0906]`, `p=0.0065`); ListKL **`0.6175`** | **`NULL_OR_FAIL`** on auto `band_balanced` (`1.28×`, `99.21%`); best `int8_sq_band_conservative` hits **`0.5878` (`100.74%`) at `2.96 ms` (`2.21×` vs FP32)** | **`PASS`**: **`0.5035`** vs `0.0665` (**`+0.4371`**) / `0.3720` (**`+0.1315`**); Full `0.5217` |
| **`beir-nfcorpus`** (`real_public_beir`) | `323 × 100` (`3,633` docs) | `0.1895` (`4.77 ms`, `42.81 MiB`) | **`PARTIAL`**: INT8 `4.61 ms` (`3.88×` RAM, `100.98%` ret); INT8+SQ `100.15%` ret; INT4-g64 `7.11×` RAM (`+0.0110`) | **`PARTIAL`**: `+0.0036` (`0.1931` vs `0.1895`, CI `[-0.0103, +0.0182]`, `p=0.6297` — honest null CI) | **`NULL_OR_FAIL`** on auto `int4_g64_band_balanced` (`125.13%` ret, `0.33×`); `int8_sq_band_aggressive` hits **`0.2505` at `2.66 ms` (`1.79×`)**, `stage1_only` hits **`0.2854` at `0.20 ms`** | **`PASS`**: **`0.2482`** vs `0.0219` (**`+0.2263`**) / `0.1268` (**`+0.1214`**); Full `0.2491` |
| **`quantcascade-synth-hardneg`** (`synthetic_stress`) | `500 × 100` (`3,200` docs) | `0.5268` (`5.23 ms`, `27.86 MiB`) | **`PARTIAL`**: INT8 `4.64 ms` (`3.88×` RAM, `99.98%` ret); INT8+SQ `99.99%` ret; INT4-g64 `7.11×` RAM (`drop=0.0000`) | **`PASS`**: **`+0.0088`** (`0.5356` vs `0.5268`, CI `[+0.0063, +0.0115]`, `p=0.0005`); ListKL **`0.5372`** | **`NULL_OR_FAIL`** on auto `int4_g64_band_balanced` (`100.00%` ret, `0.50×`); **`int8_sq_band_aggressive`** hits **`0.5356` (`99.99%`) at `1.50 ms` (`3.18×` vs FP32, `975.6 QPS`)** | **`PASS`**: **`0.4588`** vs `0.0573` (**`+0.4015`**) / `0.3339` (**`+0.1249`**); Full `0.4615` |

### Honest Hardware & Scientific Notes

- **Why standalone `INT8` (`1.03×–1.04×` vs FP32) and `INT4` (`0.21×–0.25×` vs FP32) do not hit `1.8×` wall-clock speedup without cascade on Zen 2:** The test CPU (AMD Ryzen 7 5700U, Zen 2) supports 256-bit AVX2 `vfmadd231ps` (`16` FP32 FLOPs/cycle) but **lacks AVX-VNNI (`vpdpbusd`) and native INT4 dot instructions**. Our safe 8-lane `[i32; 8]` `vpmaddwd` INT8 kernel matches/slightly beats AVX2 FP32 (`4.64 ms` vs `4.78 ms` on Track S; `6.27 ms` vs `6.53 ms` on SciFact) while cutting RAM **`3.88×`**, whereas software INT4 nibble unpacking trades latency for **`7.11×–7.53×`** RAM compression. Combining **INT8+SmoothQuant with the Ambiguity-Margin Cascade** unlocks the true wall-clock speedup (**`3.18×` p95 speedup** on Track S at `99.99%` retention; **`2.21×` p95 speedup** on SciFact at `100.74%` retention).
- **`deterministic_local` vs. pretrained neural checkpoints:** All reported numbers use `"model_backend": "deterministic_local"` (zero external downloads required for CI reproducibility). On real BEIR `scifact` and `nfcorpus`, exact-term Stage 0 BM25+ (`0.6583` / `0.3058`) remains above the local subword-hashed student (`0.6198` / `0.2854`). To distill from external pretrained cross-encoders (e.g., `ms-marco-MiniLM-L-6-v2` or `bge-reranker-v2-m3`), build with `--features onnx` and load exported ONNX teacher scores via `quantcascade_core::onnx_adapter::OnnxScoreTable` (automatically stamping `"model_backend": "onnx_neural"`).

See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for full 24-configuration Pareto tables, 5-rep warm latency IQR statistics, paired bootstrap CIs, and verified artifact SHA-256 receipts.

---

## Quickstart & Reproduction

```bash
# 1. Verify formatting, clippy (zero warnings), optional onnx feature, and all 13 tests (12 workspace + 1 onnx)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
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

# 6. Run combined Track S + real public BEIR Track R evaluation
./target/release/quantcascade eval \
  --output-dir results \
  --scifact-dir path/to/beir/scifact \
  --nfcorpus-dir path/to/beir/nfcorpus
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
