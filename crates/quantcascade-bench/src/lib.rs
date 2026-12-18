//! `quantcascade-bench`: 3D Pareto frontier & exact hypervolume explorer,
//! 5-rep warm latency harness with peak RSS, paired query bootstrap (B=2000),
//! Track R (BEIR) & Track S (hard-negative) loaders, and `/autoresearch` runner.

pub mod autoresearch;
pub mod datasets;
pub mod metrics;
pub mod pareto;
pub mod stats;
