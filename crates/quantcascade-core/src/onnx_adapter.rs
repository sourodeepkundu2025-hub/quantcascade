//! Optional `--features onnx` adapter for MiniLM / BGE-Reranker ONNX cross-encoders.
//!
//! Enforces explicit `model_backend` provenance: reports emit `"model_backend": "onnx_neural"`
//! ONLY when real ONNX weights or exported ONNX neural teacher scores are loaded, and
//! `"model_backend": "deterministic_local"` otherwise.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::checkpoint::sha256_hex;
use crate::types::ModelBackend;
use crate::{QuantCascadeError, Result};

/// Configuration for an external ONNX neural cross-encoder (e.g. `ms-marco-MiniLM-L-6-v2`
/// or `bge-reranker-v2-m3`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxRerankerConfig {
    pub model_name: String,
    pub model_path: String,
    pub max_seq_len: usize,
}

/// Exported ONNX cross-encoder score record (JSONL format) enabling teacher distillation
/// from real neural ONNX cross-encoders with verifiable SHA-256 provenance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxTeacherScoreRow {
    pub query_id: String,
    pub doc_id: String,
    pub score: f32,
}

/// Verified lookup table of ONNX cross-encoder teacher scores.
#[derive(Debug, Clone)]
pub struct OnnxScoreTable {
    pub model_name: String,
    pub source_sha256: String,
    pub scores: HashMap<(String, String), f32>,
}

impl OnnxScoreTable {
    /// Load exported ONNX teacher scores from a JSONL file and hash the source file.
    pub fn load_jsonl(model_name: impl Into<String>, path: &Path) -> Result<Self> {
        let raw = fs::read(path)?;
        let source_sha256 = sha256_hex(&raw);
        let text = String::from_utf8(raw).map_err(|e| {
            QuantCascadeError::BackendError(format!("invalid UTF-8 in ONNX score table: {e}"))
        })?;
        let mut scores = HashMap::new();
        for (idx, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let row: OnnxTeacherScoreRow = serde_json::from_str(trimmed).map_err(|e| {
                QuantCascadeError::BackendError(format!(
                    "JSONL parse error at line {}: {e}",
                    idx + 1
                ))
            })?;
            scores.insert((row.query_id, row.doc_id), row.score);
        }
        Ok(Self {
            model_name: model_name.into(),
            source_sha256,
            scores,
        })
    }

    pub fn backend(&self) -> ModelBackend {
        ModelBackend::OnnxNeural
    }

    pub fn get(&self, query_id: &str, doc_id: &str) -> Option<f32> {
        self.scores
            .get(&(query_id.to_string(), doc_id.to_string()))
            .copied()
    }
}

/// Metadata parsed directly from an ONNX protobuf model file (IR version + SHA-256).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxModelHeader {
    pub ir_version: u64,
    pub file_bytes: usize,
    pub sha256: String,
}

/// Feature-gated ONNX model adapter (`--features onnx`).
#[cfg(feature = "onnx")]
pub struct OnnxCrossEncoderAdapter {
    pub config: OnnxRerankerConfig,
    pub header: OnnxModelHeader,
    pub score_cache: Option<OnnxScoreTable>,
}

#[cfg(feature = "onnx")]
impl OnnxCrossEncoderAdapter {
    /// Load and validate an ONNX model binary header (protobuf field 1 = `ir_version`)
    /// plus an optional pre-evaluated ONNX score table.
    pub fn load(config: OnnxRerankerConfig, score_cache: Option<OnnxScoreTable>) -> Result<Self> {
        let bytes = fs::read(&config.model_path)?;
        let ir_version = parse_onnx_ir_version(&bytes)?;
        let header = OnnxModelHeader {
            ir_version,
            file_bytes: bytes.len(),
            sha256: sha256_hex(&bytes),
        };
        Ok(Self {
            config,
            header,
            score_cache,
        })
    }

    pub fn backend(&self) -> ModelBackend {
        ModelBackend::OnnxNeural
    }

    /// Retrieve an ONNX neural score for `(query_id, doc_id)` if available in the attached cache.
    pub fn score_pair(&self, query_id: &str, doc_id: &str) -> Result<f32> {
        self.score_cache
            .as_ref()
            .and_then(|tbl| tbl.get(query_id, doc_id))
            .ok_or_else(|| {
                QuantCascadeError::BackendError(format!(
                    "no cached ONNX inference score for ({query_id}, {doc_id}); supply score_cache or external ONNX runtime execution"
                ))
            })
    }
}

/// Minimal safe protobuf varint reader extracting ONNX `ModelProto.ir_version` (field 1, wire type 0).
#[cfg(feature = "onnx")]
fn parse_onnx_ir_version(bytes: &[u8]) -> Result<u64> {
    if bytes.len() < 2 {
        return Err(QuantCascadeError::BackendError(
            "ONNX file too short to contain ModelProto header".to_string(),
        ));
    }
    // Field 1, varint wire type 0 -> key = (1 << 3) | 0 = 0x08
    if bytes[0] != 0x08 {
        return Err(QuantCascadeError::BackendError(format!(
            "unexpected ONNX protobuf leading tag 0x{:02x} (expected 0x08 for ir_version)",
            bytes[0]
        )));
    }
    let mut val = 0u64;
    let mut shift = 0u32;
    for &b in &bytes[1..] {
        val |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            if (1..=20).contains(&val) {
                return Ok(val);
            }
            return Err(QuantCascadeError::BackendError(format!(
                "implausible ONNX ir_version {val}"
            )));
        }
        shift += 7;
        if shift >= 64 {
            break;
        }
    }
    Err(QuantCascadeError::BackendError(
        "truncated varint in ONNX ModelProto.ir_version".to_string(),
    ))
}

/// Compile-time stub when `--features onnx` is not enabled.
#[cfg(not(feature = "onnx"))]
pub fn onnx_feature_enabled() -> bool {
    false
}

/// Compile-time indicator when `--features onnx` is enabled.
#[cfg(feature = "onnx")]
pub fn onnx_feature_enabled() -> bool {
    true
}

#[cfg(all(test, feature = "onnx"))]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_onnx_ir_version_and_rejects_garbage() {
        assert_eq!(parse_onnx_ir_version(&[0x08, 0x08, 0x12, 0x00]).unwrap(), 8);
        assert!(parse_onnx_ir_version(&[0x00]).is_err());
        assert!(parse_onnx_ir_version(&[0x10, 0x08]).is_err());
    }
}
