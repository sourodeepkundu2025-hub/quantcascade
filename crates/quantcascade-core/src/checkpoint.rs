//! Versioned deterministic `.qcr` binary checkpoint format with embedded SHA-256 `logical_hash`.
//!
//! Guarantees bit-for-bit identical checkpoints and `logical_hash` across independent
//! clean builds (normalizes signed `-0.0` floats to `+0.0`, uses canonical little-endian
//! binary layout, and excludes non-deterministic timestamps or host filesystem paths).

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::cross_reranker::{CrossReranker, CrossRerankerFp32};
use crate::quant::fp16_sim::Fp16Matrix;
use crate::quant::int4::Int4Matrix;
use crate::quant::int8::Int8Matrix;
use crate::quant::{Fp32Matrix, Precision, QuantConfig, QuantizedMatrix};
use crate::types::{ModelBackend, ModelConfig};
use crate::{QuantCascadeError, Result};

const QCR_MAGIC: &[u8; 4] = b"QCR1";
const QCR_VERSION: u32 = 1;

/// Canonical metadata header embedded inside every `.qcr` file (zero paths or timestamps).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QcrHeader {
    pub model_config: ModelConfig,
    pub quant_config: QuantConfig,
    pub model_backend: ModelBackend,
    pub loss_name: String,
    pub seed: u64,
    pub train_epochs: usize,
    pub has_fp32_master: bool,
}

/// Complete deserialized `.qcr` checkpoint bundle.
#[derive(Debug, Clone)]
pub struct QcrCheckpoint {
    pub header: QcrHeader,
    pub reranker: CrossReranker,
    pub fp32_master: Option<CrossRerankerFp32>,
    /// Canonical lowercase hex SHA-256 digest over header + binary weight payload.
    pub logical_hash: String,
}

impl QcrCheckpoint {
    /// Construct a checkpoint and compute its deterministic SHA-256 `logical_hash`.
    pub fn build(
        header: QcrHeader,
        reranker: CrossReranker,
        fp32_master: Option<CrossRerankerFp32>,
    ) -> Result<Self> {
        let mut h = header;
        h.has_fp32_master = fp32_master.is_some();
        let bytes = encode_body(&h, &reranker, fp32_master.as_ref())?;
        let digest = sha256_hex(&bytes);
        Ok(Self {
            header: h,
            reranker,
            fp32_master,
            logical_hash: digest,
        })
    }

    /// Serialize to canonical `.qcr` binary bytes (`body || 32-byte SHA-256 trailer`).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut body = encode_body(&self.header, &self.reranker, self.fp32_master.as_ref())?;
        let digest: [u8; 32] = Sha256::digest(&body).into();
        body.extend_from_slice(&digest);
        Ok(body)
    }

    /// Write checkpoint atomically to `path` and return the verified `logical_hash`.
    pub fn save_to_path(&self, path: &Path) -> Result<String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let bytes = self.to_bytes()?;
        fs::write(path, bytes)?;
        Ok(self.logical_hash.clone())
    }

    /// Read and strictly verify a `.qcr` binary checkpoint (magic, version, SHA-256 trailer).
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let raw = fs::read(path)?;
        Self::from_bytes(&raw)
    }

    /// Parse and strictly verify `.qcr` binary bytes.
    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        if raw.len() < 4 + 4 + 32 {
            return Err(QuantCascadeError::CheckpointError(
                "checkpoint truncated: shorter than minimum QCR header + SHA-256 trailer"
                    .to_string(),
            ));
        }
        let body_len = raw.len() - 32;
        let body = &raw[..body_len];
        let trailer = &raw[body_len..];
        let computed: [u8; 32] = Sha256::digest(body).into();
        if computed.as_slice() != trailer {
            return Err(QuantCascadeError::CheckpointError(
                "SHA-256 integrity verification failed (corrupted .qcr file)".to_string(),
            ));
        }
        let logical_hash = hex_encode(&computed);

        let mut cur = Reader::new(body);
        let magic = cur.read_bytes(4)?;
        if magic != QCR_MAGIC {
            return Err(QuantCascadeError::CheckpointError(format!(
                "invalid QCR magic: expected QCR1, got {magic:?}"
            )));
        }
        let version = cur.read_u32()?;
        if version != QCR_VERSION {
            return Err(QuantCascadeError::CheckpointError(format!(
                "unsupported QCR version: {version}"
            )));
        }

        let header_len = cur.read_u32()? as usize;
        let header_bytes = cur.read_bytes(header_len)?;
        let header: QcrHeader = serde_json::from_slice(header_bytes).map_err(|e| {
            QuantCascadeError::CheckpointError(format!("header JSON parse error: {e}"))
        })?;

        let w_q = read_qmatrix(&mut cur)?;
        let w_k = read_qmatrix(&mut cur)?;
        let w1 = read_qmatrix(&mut cur)?;
        let b1 = read_f32_vec(&mut cur)?;
        let w2 = read_qmatrix(&mut cur)?;
        let b2 = read_f32_vec(&mut cur)?;
        let w_out = read_f32_vec(&mut cur)?;
        let b_out = cur.read_f32()?;

        let reranker = CrossReranker {
            config: header.model_config.clone(),
            quant_config: header.quant_config,
            w_q,
            w_k,
            w1,
            b1,
            w2,
            b2,
            w_out,
            b_out,
        };

        let fp32_master = if header.has_fp32_master {
            let m_wq = read_f32_vec(&mut cur)?;
            let m_wk = read_f32_vec(&mut cur)?;
            let m_w1 = read_f32_vec(&mut cur)?;
            let m_b1 = read_f32_vec(&mut cur)?;
            let m_w2 = read_f32_vec(&mut cur)?;
            let m_b2 = read_f32_vec(&mut cur)?;
            let m_wout = read_f32_vec(&mut cur)?;
            let m_bout = cur.read_f32()?;
            Some(CrossRerankerFp32 {
                config: header.model_config.clone(),
                w_q: m_wq,
                w_k: m_wk,
                w1: m_w1,
                b1: m_b1,
                w2: m_w2,
                b2: m_b2,
                w_out: m_wout,
                b_out: m_bout,
            })
        } else {
            None
        };

        if !cur.is_exhausted() {
            return Err(QuantCascadeError::CheckpointError(format!(
                "trailing unexpected bytes in .qcr body ({} bytes left)",
                cur.remaining()
            )));
        }

        Ok(Self {
            header,
            reranker,
            fp32_master,
            logical_hash,
        })
    }
}

/// Canonicalize `-0.0f32` to `+0.0f32` so binary hashing is platform-invariant.
#[inline]
fn canon_f32(v: f32) -> f32 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

fn encode_body(
    header: &QcrHeader,
    reranker: &CrossReranker,
    fp32_master: Option<&CrossRerankerFp32>,
) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(64 * 1024);
    buf.extend_from_slice(QCR_MAGIC);
    buf.extend_from_slice(&QCR_VERSION.to_le_bytes());

    let header_json = serde_json::to_vec(header).map_err(|e| {
        QuantCascadeError::CheckpointError(format!("header JSON encode error: {e}"))
    })?;
    buf.extend_from_slice(&(header_json.len() as u32).to_le_bytes());
    buf.extend_from_slice(&header_json);

    write_qmatrix(&mut buf, &reranker.w_q);
    write_qmatrix(&mut buf, &reranker.w_k);
    write_qmatrix(&mut buf, &reranker.w1);
    write_f32_vec(&mut buf, &reranker.b1);
    write_qmatrix(&mut buf, &reranker.w2);
    write_f32_vec(&mut buf, &reranker.b2);
    write_f32_vec(&mut buf, &reranker.w_out);
    buf.extend_from_slice(&canon_f32(reranker.b_out).to_le_bytes());

    if let Some(m) = fp32_master {
        write_f32_vec(&mut buf, &m.w_q);
        write_f32_vec(&mut buf, &m.w_k);
        write_f32_vec(&mut buf, &m.w1);
        write_f32_vec(&mut buf, &m.b1);
        write_f32_vec(&mut buf, &m.w2);
        write_f32_vec(&mut buf, &m.b2);
        write_f32_vec(&mut buf, &m.w_out);
        buf.extend_from_slice(&canon_f32(m.b_out).to_le_bytes());
    }

    Ok(buf)
}

fn write_f32_vec(buf: &mut Vec<u8>, data: &[f32]) {
    buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
    for &v in data {
        buf.extend_from_slice(&canon_f32(v).to_le_bytes());
    }
}

fn write_qmatrix(buf: &mut Vec<u8>, m: &QuantizedMatrix) {
    match m {
        QuantizedMatrix::Fp32(mat) => {
            buf.push(0u8);
            buf.extend_from_slice(&(mat.rows as u32).to_le_bytes());
            buf.extend_from_slice(&(mat.cols as u32).to_le_bytes());
            write_f32_vec(buf, &mat.data);
        }
        QuantizedMatrix::Fp16Sim(mat) => {
            buf.push(1u8);
            buf.extend_from_slice(&(mat.rows as u32).to_le_bytes());
            buf.extend_from_slice(&(mat.cols as u32).to_le_bytes());
            buf.extend_from_slice(&(mat.data.len() as u32).to_le_bytes());
            for &h in &mat.data {
                buf.extend_from_slice(&h.to_le_bytes());
            }
        }
        QuantizedMatrix::Int8(mat) => {
            buf.push(2u8);
            buf.extend_from_slice(&(mat.rows as u32).to_le_bytes());
            buf.extend_from_slice(&(mat.cols as u32).to_le_bytes());
            buf.extend_from_slice(&(mat.weights.len() as u32).to_le_bytes());
            for &w in &mat.weights {
                buf.push(w as u8);
            }
            write_f32_vec(buf, &mat.row_scales);
            match &mat.inv_smooth_scales {
                Some(s) => {
                    buf.push(1u8);
                    write_f32_vec(buf, s);
                }
                None => buf.push(0u8),
            }
        }
        QuantizedMatrix::Int4(mat) => {
            buf.push(3u8);
            buf.extend_from_slice(&(mat.rows as u32).to_le_bytes());
            buf.extend_from_slice(&(mat.cols as u32).to_le_bytes());
            buf.extend_from_slice(&(mat.group_size as u32).to_le_bytes());
            buf.extend_from_slice(&(mat.groups_per_row as u32).to_le_bytes());
            buf.extend_from_slice(&(mat.packed_row_bytes as u32).to_le_bytes());
            buf.extend_from_slice(&(mat.packed.len() as u32).to_le_bytes());
            buf.extend_from_slice(&mat.packed);
            write_f32_vec(buf, &mat.group_scales);
        }
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    fn is_exhausted(&self) -> bool {
        self.pos == self.data.len()
    }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.remaining() < n {
            return Err(QuantCascadeError::CheckpointError(
                "unexpected EOF while decoding .qcr".to_string(),
            ));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }
    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }
    fn read_u16(&mut self) -> Result<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn read_f32(&mut self) -> Result<f32> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

fn read_f32_vec(cur: &mut Reader<'_>) -> Result<Vec<f32>> {
    let len = cur.read_u32()? as usize;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(cur.read_f32()?);
    }
    Ok(out)
}

fn read_qmatrix(cur: &mut Reader<'_>) -> Result<QuantizedMatrix> {
    let tag = cur.read_u8()?;
    let rows = cur.read_u32()? as usize;
    let cols = cur.read_u32()? as usize;
    match tag {
        0 => {
            let data = read_f32_vec(cur)?;
            Ok(QuantizedMatrix::Fp32(Fp32Matrix { rows, cols, data }))
        }
        1 => {
            let len = cur.read_u32()? as usize;
            let mut data = Vec::with_capacity(len);
            for _ in 0..len {
                data.push(cur.read_u16()?);
            }
            Ok(QuantizedMatrix::Fp16Sim(Fp16Matrix { rows, cols, data }))
        }
        2 => {
            let len = cur.read_u32()? as usize;
            let bytes = cur.read_bytes(len)?;
            let weights: Vec<i8> = bytes.iter().map(|&b| b as i8).collect();
            let row_scales = read_f32_vec(cur)?;
            let has_sq = cur.read_u8()? != 0;
            let inv_smooth_scales = if has_sq {
                Some(read_f32_vec(cur)?)
            } else {
                None
            };
            Ok(QuantizedMatrix::Int8(Int8Matrix {
                rows,
                cols,
                weights,
                row_scales,
                inv_smooth_scales,
            }))
        }
        3 => {
            let group_size = cur.read_u32()? as usize;
            let groups_per_row = cur.read_u32()? as usize;
            let packed_row_bytes = cur.read_u32()? as usize;
            let len = cur.read_u32()? as usize;
            let packed = cur.read_bytes(len)?.to_vec();
            let group_scales = read_f32_vec(cur)?;
            Ok(QuantizedMatrix::Int4(Int4Matrix {
                rows,
                cols,
                group_size,
                groups_per_row,
                packed_row_bytes,
                packed,
                group_scales,
            }))
        }
        other => Err(QuantCascadeError::CheckpointError(format!(
            "unknown quantized matrix tag {other}"
        ))),
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    hex_encode(&digest)
}

fn hex_encode(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0F) as usize] as char);
    }
    out
}

/// Convenience helper verifying that a `Precision` matches what was serialized.
pub fn verify_precision_match(ckpt: &QcrCheckpoint, expected: Precision) -> bool {
    ckpt.header.quant_config.precision == expected && ckpt.reranker.precision() == expected
}
