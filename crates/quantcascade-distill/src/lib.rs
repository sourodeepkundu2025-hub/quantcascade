//! `quantcascade-distill`: Pure-Rust exact analytical backpropagation distillation
//! trainer supporting MarginMSE (Hofstätter et al. 2020), Listwise KL(tau),
//! Pairwise Hinge, and Pointwise BCE with deterministic AdamW and `.qcr` export.

#![forbid(unsafe_code)]

pub mod losses;
pub mod optim;
pub mod trainer;
