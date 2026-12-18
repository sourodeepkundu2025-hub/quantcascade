//! `quantcascade` — Pure-Rust Multi-Precision Quantized & MarginMSE-Distilled
//! Cascade Reranker and 3D Pareto Frontier Engine.
//!
//! This umbrella crate re-exports the core quantization/reranking/cascade engine
//! ([`core`]), the exact analytical backpropagation distillation trainer
//! ([`distill`]), and the 3D Pareto frontier & scientific evaluation harness
//! ([`bench`]).

#![forbid(unsafe_code)]

pub use quantcascade_bench as bench;
pub use quantcascade_core as core;
pub use quantcascade_distill as distill;
