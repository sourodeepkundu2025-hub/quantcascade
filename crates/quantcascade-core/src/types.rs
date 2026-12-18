//! Core domain types for `quantcascade-core`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Explicit model provenance label required by the scientific honesty charter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelBackend {
    /// Pure-Rust deterministic local embeddings and learned Rust distillation weights.
    DeterministicLocal,
    /// External ONNX neural cross-encoder (MiniLM / BGE-Reranker) via `--features onnx`.
    OnnxNeural,
    /// Pure-Rust student distilled from real ONNX `cross-encoder/ms-marco-MiniLM-L-6-v2` teacher logits.
    OnnxMinilmL6V2Teacher,
}

impl ModelBackend {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::DeterministicLocal => "deterministic_local",
            Self::OnnxNeural => "onnx_neural",
            Self::OnnxMinilmL6V2Teacher => "onnx_minilm_l6_v2_teacher",
        }
    }

    pub fn parse_label(s: &str) -> Option<Self> {
        match s {
            "deterministic_local" => Some(Self::DeterministicLocal),
            "onnx_neural" => Some(Self::OnnxNeural),
            "onnx_minilm_l6_v2_teacher" => Some(Self::OnnxMinilmL6V2Teacher),
            _ => None,
        }
    }
}

/// Architecture hyperparameters for `quantcascade` Stage 1 & Stage 2 rerankers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Input token embedding dimensionality `D` (multiple of 32).
    pub token_dim: usize,
    /// Multi-head cross-attention projection dimension `d_p` (divisible by `num_heads`).
    pub proj_dim: usize,
    /// Number of cross-attention heads `H`.
    pub num_heads: usize,
    /// First hidden layer width of the 2-layer GELU MLP head.
    pub mlp_hidden1: usize,
    /// Second hidden layer width of the 2-layer GELU MLP head.
    pub mlp_hidden2: usize,
    /// Maximum query tokens retained per query.
    pub max_query_tokens: usize,
    /// Maximum document tokens retained per document.
    pub max_doc_tokens: usize,
    /// Number of PLAID-style k-means centroids for Stage 1 coarse pruning.
    pub plaid_centroids: usize,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            token_dim: 128,
            proj_dim: 64,
            num_heads: 4,
            mlp_hidden1: 256,
            mlp_hidden2: 128,
            max_query_tokens: 12,
            max_doc_tokens: 24,
            plaid_centroids: 64,
        }
    }
}

impl ModelConfig {
    /// Fixed input feature dimensionality to the 2-layer GELU MLP head:
    /// `num_heads * 6` (multi-head attention/top-2/entropy/bigram)
    /// + `16` (match kernels, term-coverage gating, lexical prior, length)
    /// + `proj_dim` (Hadamard cross-attention vector)
    /// + `24` (smooth absolute difference features).
    ///
    /// With default `num_heads = 4, proj_dim = 64`: `24 + 16 + 64 + 24 = 128`.
    pub fn mlp_input_dim(&self) -> usize {
        self.num_heads * 6 + 16 + self.proj_dim + 24
    }

    /// Per-head dimensionality `d_h = proj_dim / num_heads`.
    pub fn head_dim(&self) -> usize {
        self.proj_dim / self.num_heads.max(1)
    }
}

/// Dense row-major FP32 token matrix (`num_tokens x dim`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenMatrix {
    pub num_tokens: usize,
    pub dim: usize,
    pub data: Vec<f32>,
}

impl TokenMatrix {
    pub fn new(num_tokens: usize, dim: usize, data: Vec<f32>) -> Self {
        debug_assert_eq!(num_tokens * dim, data.len());
        Self {
            num_tokens,
            dim,
            data,
        }
    }

    #[inline]
    pub fn row(&self, idx: usize) -> &[f32] {
        let start = idx * self.dim;
        &self.data[start..start + self.dim]
    }

    pub fn memory_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<f32>()
    }
}

/// Encoded query token matrix with normalized per-token IDF weights (`sum == 1.0`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryTokens {
    pub query_id: String,
    pub tokens: TokenMatrix,
    pub idf_weights: Vec<f32>,
}

/// Candidate document entering Stage 1 / Stage 2 reranking from Stage 0 retrieval.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateDoc {
    pub doc_id: String,
    /// Zero-based Stage 0 rank (e.g. BM25+).
    pub stage0_rank: usize,
    /// Stage 0 lexical/hybrid retrieval score.
    pub stage0_score: f32,
    /// Optional per-query z-normalized Stage 0 neural dense score (e.g. BGE-small-en-v1.5).
    #[serde(default)]
    pub stage0_dense_score: Option<f32>,
    /// Encoded FP32 token embeddings (shared via Arc across candidate pools to keep RSS lean).
    pub tokens: Arc<TokenMatrix>,
    /// Optional index into a pre-quantized corpus token bank for fast Stage 1 MaxSim.
    pub bank_index: Option<usize>,
}

/// A single reranked output document with provenance of which stage produced its final order.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RankedCandidate {
    pub doc_id: String,
    pub final_score: f32,
    pub stage0_score: f32,
    pub stage1_score: f32,
    pub stage2_score: Option<f32>,
    pub escalated_to_stage2: bool,
}

/// Decision path taken by the top-k ambiguity-margin cascade router for a query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CascadeRoute {
    /// Exited immediately after Stage 1 (zero Stage 2 calls).
    QueryEarlyExit,
    /// Selective boundary band escalated to Stage 2.
    BandSelectiveEscalation,
    /// All candidates escalated to Stage 2 (exhaustive).
    FullStage2,
}

/// Diagnostic trace emitted per query by the cascade router.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CascadeTrace {
    pub route: CascadeRoute,
    pub delta_k: f32,
    pub stage1_std: f32,
    pub kendall_top_k: f32,
    pub total_candidates: usize,
    pub stage1_evaluated: usize,
    pub stage2_evaluated: usize,
    pub high_confidence_top: usize,
    pub low_confidence_tail: usize,
}

/// Full reranking output for one query.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankOutput {
    pub query_id: String,
    pub ranked: Vec<RankedCandidate>,
    pub trace: CascadeTrace,
}
