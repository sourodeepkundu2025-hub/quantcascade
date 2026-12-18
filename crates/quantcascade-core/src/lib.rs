//! `quantcascade-core`: Pure-Rust, `#![forbid(unsafe_code)]` multi-precision
//! quantization kernels, ColBERT-style late-interaction MaxSim, distilled
//! cross-interaction reranker, and top-k ambiguity-margin cascade router.

#![forbid(unsafe_code)]

pub mod cascade;
pub mod checkpoint;
pub mod cross_reranker;
pub mod maxsim;
pub mod onnx_adapter;
pub mod quant;
pub mod tokenizer;
pub mod types;

use std::fmt;

/// Unified error type for `quantcascade-core`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantCascadeError {
    /// Dimension mismatch or invalid tensor/matrix shape.
    ShapeMismatch(String),
    /// Unsupported quantization parameter (e.g. invalid INT4 group size).
    InvalidQuantConfig(String),
    /// Checkpoint format, magic, version, or SHA-256 integrity failure.
    CheckpointError(String),
    /// I/O error message.
    Io(String),
    /// Optional ONNX adapter or backend error.
    BackendError(String),
}

impl fmt::Display for QuantCascadeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch(msg) => write!(f, "shape mismatch: {msg}"),
            Self::InvalidQuantConfig(msg) => write!(f, "invalid quantization config: {msg}"),
            Self::CheckpointError(msg) => write!(f, "checkpoint error: {msg}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
            Self::BackendError(msg) => write!(f, "backend error: {msg}"),
        }
    }
}

impl std::error::Error for QuantCascadeError {}

impl From<std::io::Error> for QuantCascadeError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

pub type Result<T> = std::result::Result<T, QuantCascadeError>;
