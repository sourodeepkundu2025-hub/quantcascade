//! Multi-precision quantization abstractions (`Fp32`, `Fp16Sim`, `Int8PerChannel`, `Int4Groupwise`).

pub mod fp16_sim;
pub mod int4;
pub mod int8;

use serde::{Deserialize, Serialize};

use crate::quant::fp16_sim::Fp16Matrix;
use crate::quant::int4::Int4Matrix;
use crate::quant::int8::Int8Matrix;
use crate::{QuantCascadeError, Result};

/// Supported numerical weight/token precisions in `quantcascade`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Precision {
    /// Full 32-bit IEEE-754 floating point.
    Fp32,
    /// Exact IEEE-754 binary16 round-to-nearest-even simulation (`u16` storage).
    Fp16Sim,
    /// Per-output-channel symmetric INT8 (`i8`) with `i32` accumulation.
    Int8PerChannel,
    /// Groupwise symmetric INT4 (`g in {32, 64, 128}`) packed 2 nibbles/byte.
    Int4Groupwise(usize),
}

impl Precision {
    pub fn short_name(&self) -> String {
        match self {
            Self::Fp32 => "fp32".to_string(),
            Self::Fp16Sim => "fp16_sim".to_string(),
            Self::Int8PerChannel => "int8".to_string(),
            Self::Int4Groupwise(g) => format!("int4_g{g}"),
        }
    }
}

/// Full quantization configuration including optional SmoothQuant migration strength.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QuantConfig {
    pub precision: Precision,
    /// Optional SmoothQuant channel-migration exponent `alpha in [0, 1]` (e.g. `0.5`).
    pub smoothquant_alpha: Option<f32>,
}

impl QuantConfig {
    pub fn fp32() -> Self {
        Self {
            precision: Precision::Fp32,
            smoothquant_alpha: None,
        }
    }

    pub fn fp16_sim() -> Self {
        Self {
            precision: Precision::Fp16Sim,
            smoothquant_alpha: None,
        }
    }

    pub fn int8(smoothquant_alpha: Option<f32>) -> Self {
        Self {
            precision: Precision::Int8PerChannel,
            smoothquant_alpha,
        }
    }

    pub fn int4(group_size: usize) -> Self {
        Self {
            precision: Precision::Int4Groupwise(group_size),
            smoothquant_alpha: None,
        }
    }

    pub fn label(&self) -> String {
        match (self.precision, self.smoothquant_alpha) {
            (Precision::Int8PerChannel, Some(_)) => "int8_sq".to_string(),
            _ => self.precision.short_name(),
        }
    }
}

/// FP32 dense row-major matrix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fp32Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Fp32Matrix {
    pub fn from_f32(rows: usize, cols: usize, values: &[f32]) -> Result<Self> {
        if values.len() != rows * cols {
            return Err(QuantCascadeError::ShapeMismatch(format!(
                "Fp32Matrix expected {} elements ({rows}x{cols}), got {}",
                rows * cols,
                values.len()
            )));
        }
        Ok(Self {
            rows,
            cols,
            data: values.to_vec(),
        })
    }

    pub fn memory_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<f32>()
    }

    #[inline]
    pub fn dequantize_row_into(&self, row_idx: usize, dst: &mut [f32]) {
        debug_assert_eq!(dst.len(), self.cols);
        dst.copy_from_slice(&self.data[row_idx * self.cols..(row_idx + 1) * self.cols]);
    }

    #[inline]
    pub fn dot_row(&self, row_idx: usize, x: &[f32]) -> f32 {
        dot_f32(
            &self.data[row_idx * self.cols..(row_idx + 1) * self.cols],
            x,
        )
    }

    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        for (r, slot) in out.iter_mut().enumerate() {
            *slot = self.dot_row(r, x);
        }
    }
}

/// Auto-vectorization-friendly safe FP32 dot product.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;

    let ac = a.chunks_exact(8);
    let bc = b.chunks_exact(8);
    let ar = ac.remainder();
    let br = bc.remainder();

    for (x, y) in ac.zip(bc) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
        s4 += x[4] * y[4];
        s5 += x[5] * y[5];
        s6 += x[6] * y[6];
        s7 += x[7] * y[7];
    }
    let mut tail = 0.0f32;
    for (&x, &y) in ar.iter().zip(br.iter()) {
        tail += x * y;
    }
    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + tail
}

/// Unified multi-precision weight/token matrix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum QuantizedMatrix {
    Fp32(Fp32Matrix),
    Fp16Sim(Fp16Matrix),
    Int8(Int8Matrix),
    Int4(Int4Matrix),
}

impl QuantizedMatrix {
    /// Quantize a row-major FP32 matrix according to `cfg` (with optional SmoothQuant activation maxima).
    pub fn quantize(
        rows: usize,
        cols: usize,
        values: &[f32],
        cfg: QuantConfig,
        act_channel_max: Option<&[f32]>,
    ) -> Result<Self> {
        match cfg.precision {
            Precision::Fp32 => Ok(Self::Fp32(Fp32Matrix::from_f32(rows, cols, values)?)),
            Precision::Fp16Sim => Ok(Self::Fp16Sim(Fp16Matrix::from_f32(rows, cols, values)?)),
            Precision::Int8PerChannel => Ok(Self::Int8(Int8Matrix::from_f32(
                rows,
                cols,
                values,
                act_channel_max,
                cfg.smoothquant_alpha,
            )?)),
            Precision::Int4Groupwise(g) => {
                Ok(Self::Int4(Int4Matrix::from_f32(rows, cols, g, values)?))
            }
        }
    }

    pub fn precision(&self) -> Precision {
        match self {
            Self::Fp32(_) => Precision::Fp32,
            Self::Fp16Sim(_) => Precision::Fp16Sim,
            Self::Int8(_) => Precision::Int8PerChannel,
            Self::Int4(m) => Precision::Int4Groupwise(m.group_size),
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Fp32(m) => m.rows,
            Self::Fp16Sim(m) => m.rows,
            Self::Int8(m) => m.rows,
            Self::Int4(m) => m.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Fp32(m) => m.cols,
            Self::Fp16Sim(m) => m.cols,
            Self::Int8(m) => m.cols,
            Self::Int4(m) => m.cols,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Fp32(m) => m.memory_bytes(),
            Self::Fp16Sim(m) => m.memory_bytes(),
            Self::Int8(m) => m.memory_bytes(),
            Self::Int4(m) => m.memory_bytes(),
        }
    }

    pub fn dequantize_all(&self) -> Vec<f32> {
        match self {
            Self::Fp32(m) => m.data.clone(),
            Self::Fp16Sim(m) => m.dequantize_all(),
            Self::Int8(m) => m.dequantize_all(),
            Self::Int4(m) => m.dequantize_all(),
        }
    }

    /// Zero-allocation dequantization of row `row_idx` into `dst`.
    #[inline]
    pub fn dequantize_row_into(&self, row_idx: usize, dst: &mut [f32]) {
        match self {
            Self::Fp32(m) => m.dequantize_row_into(row_idx, dst),
            Self::Fp16Sim(m) => m.dequantize_row_into(row_idx, dst),
            Self::Int8(m) => m.dequantize_row_into(row_idx, dst),
            Self::Int4(m) => m.dequantize_row_into(row_idx, dst),
        }
    }

    /// Matrix-vector product `out = W * x`.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Fp32(m) => m.matvec(x, out),
            Self::Fp16Sim(m) => m.matvec(x, out),
            Self::Int8(m) => m.matvec(x, out),
            Self::Int4(m) => m.matvec(x, out),
        }
    }

    /// Matrix-vector product strictly from a pre-quantized `i8` activation vector with ZERO
    /// FP32 input reads. Returns `true` when executed directly, or `false` if this matrix
    /// requires FP32/FP16/SmoothQuant activation scaling via [`Self::matvec`].
    pub fn matvec_prequantized_only(&self, x_q: &[i8], x_scale: f32, out: &mut [f32]) -> bool {
        match self {
            Self::Fp32(_) | Self::Fp16Sim(_) => false,
            Self::Int8(m) => {
                if m.inv_smooth_scales.is_some() {
                    false
                } else {
                    if x_scale == 0.0 {
                        out.fill(0.0);
                    } else {
                        m.matvec_prequantized(x_q, x_scale, out);
                    }
                    true
                }
            }
            Self::Int4(m) => {
                if x_scale == 0.0 {
                    out.fill(0.0);
                } else {
                    m.matvec_prequantized(x_q, x_scale, out);
                }
                true
            }
        }
    }

    /// Matrix-vector product reusing a pre-quantized `i8` activation when applicable.
    /// Falls back to FP32 `x` when SmoothQuant input scaling or FP32/FP16 is active.
    pub fn matvec_with_cached_i8(&self, x: &[f32], x_q: &[i8], x_scale: f32, out: &mut [f32]) {
        if !self.matvec_prequantized_only(x_q, x_scale, out) {
            self.matvec(x, out);
        }
    }
}

/// Summary of quantization reconstruction distortion against original FP32 weights.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DistortionStats {
    pub mse: f64,
    pub max_abs_error: f64,
    pub mean_row_cosine: f64,
    pub compression_ratio: f64,
}

/// Compute exact reconstruction distortion metrics between `original` FP32 and `quantized`.
pub fn measure_distortion(
    rows: usize,
    cols: usize,
    original: &[f32],
    quantized: &QuantizedMatrix,
) -> DistortionStats {
    let recon = quantized.dequantize_all();
    let mut se = 0.0f64;
    let mut max_err = 0.0f64;
    for (&o, &r) in original.iter().zip(recon.iter()) {
        let diff = (f64::from(o) - f64::from(r)).abs();
        se += diff * diff;
        if diff > max_err {
            max_err = diff;
        }
    }
    let mse = se / (original.len().max(1) as f64);

    let mut cos_sum = 0.0f64;
    let mut valid_rows = 0usize;
    for r in 0..rows {
        let o_row = &original[r * cols..(r + 1) * cols];
        let q_row = &recon[r * cols..(r + 1) * cols];
        let mut dot = 0.0f64;
        let mut no = 0.0f64;
        let mut nq = 0.0f64;
        for (&a, &b) in o_row.iter().zip(q_row.iter()) {
            dot += f64::from(a) * f64::from(b);
            no += f64::from(a) * f64::from(a);
            nq += f64::from(b) * f64::from(b);
        }
        if no > 1e-18 && nq > 1e-18 {
            cos_sum += dot / (no.sqrt() * nq.sqrt());
            valid_rows += 1;
        }
    }
    let mean_row_cosine = if valid_rows > 0 {
        cos_sum / (valid_rows as f64)
    } else {
        1.0
    };

    let fp32_bytes = (rows * cols * std::mem::size_of::<f32>()) as f64;
    let compression_ratio = fp32_bytes / (quantized.memory_bytes().max(1) as f64);

    DistortionStats {
        mse,
        max_abs_error: max_err,
        mean_row_cosine,
        compression_ratio,
    }
}
