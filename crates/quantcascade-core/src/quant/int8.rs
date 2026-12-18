//! Per-channel symmetric INT8 quantization, optional SmoothQuant channel-migration
//! scaling (Xiao et al., ICML 2023), and safe tiled `i32` integer accumulation.

use serde::{Deserialize, Serialize};

use crate::{QuantCascadeError, Result};

/// Quantize a single FP32 vector symmetrically into `i8` (`[-127, +127]`) returning scale `s_x`.
#[inline]
pub fn quantize_vector_i8(x: &[f32], out: &mut [i8]) -> f32 {
    debug_assert_eq!(x.len(), out.len());
    let mut max_abs = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs < 1e-12 {
        out.fill(0);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
        *dst = q;
    }
    scale
}

/// Quantize `x` with pre-computed SmoothQuant inverse migration scales (`x_j * inv_smooth[j]`).
#[inline]
pub fn quantize_vector_i8_smoothed(x: &[f32], inv_smooth: &[f32], out: &mut [i8]) -> f32 {
    debug_assert_eq!(x.len(), out.len());
    debug_assert_eq!(x.len(), inv_smooth.len());
    let mut max_abs = 0.0f32;
    for (&v, &s) in x.iter().zip(inv_smooth.iter()) {
        let a = (v * s).abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs < 1e-12 {
        out.fill(0);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    for ((dst, &v), &s) in out.iter_mut().zip(x.iter()).zip(inv_smooth.iter()) {
        let q = ((v * s) * inv_scale).round().clamp(-127.0, 127.0) as i8;
        *dst = q;
    }
    scale
}

/// Fast safe `i32` integer-accumulated dot product over two equal-length `i8` slices.
///
/// Uses an 8-lane `[i32; 8]` pairwise accumulator over `chunks_exact(16)` so LLVM cleanly
/// lowers the loop to 256-bit AVX2 `vpmaddwd` (`16` INT8 MACs/inst) with zero `unsafe`.
#[inline]
pub fn dot_i8_i32(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    let mut lanes = [0i32; 8];
    let a_chunks = a.chunks_exact(16);
    let b_chunks = b.chunks_exact(16);
    let a_rem = a_chunks.remainder();
    let b_rem = b_chunks.remainder();

    for (ac, bc) in a_chunks.zip(b_chunks) {
        for k in 0..8 {
            let p0 = i32::from(i16::from(ac[2 * k]) * i16::from(bc[2 * k]));
            let p1 = i32::from(i16::from(ac[2 * k + 1]) * i16::from(bc[2 * k + 1]));
            lanes[k] += p0 + p1;
        }
    }
    let mut acc = (lanes[0] + lanes[1])
        + (lanes[2] + lanes[3])
        + (lanes[4] + lanes[5])
        + (lanes[6] + lanes[7]);
    for (&av, &bv) in a_rem.iter().zip(b_rem.iter()) {
        acc += i32::from(i16::from(av) * i16::from(bv));
    }
    acc
}

/// Per-output-channel symmetric INT8 matrix with optional SmoothQuant channel migration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Int8Matrix {
    pub rows: usize,
    pub cols: usize,
    /// Row-major signed 8-bit weights (`rows * cols` bytes).
    pub weights: Vec<i8>,
    /// Per-output-channel scale factors (`rows` floats).
    pub row_scales: Vec<f32>,
    /// Optional SmoothQuant inverse migration scales (`1.0 / s_j`) applied to input activations.
    pub inv_smooth_scales: Option<Vec<f32>>,
}

impl Int8Matrix {
    /// Quantize an FP32 row-major matrix (`rows x cols`) with per-channel symmetric INT8.
    ///
    /// When `act_channel_max` (`len == cols`) and `smooth_alpha` (`alpha in [0, 1]`) are
    /// provided, computes SmoothQuant migration scales:
    /// `s_j = max(|a_j|, eps)^alpha / max(|w_j|, eps)^(1 - alpha)`,
    /// migrates weights `W'_{c,j} = W_{c,j} * s_j`, and caches `inv_smooth_scales[j] = 1 / s_j`.
    pub fn from_f32(
        rows: usize,
        cols: usize,
        values: &[f32],
        act_channel_max: Option<&[f32]>,
        smooth_alpha: Option<f32>,
    ) -> Result<Self> {
        if values.len() != rows * cols {
            return Err(QuantCascadeError::ShapeMismatch(format!(
                "Int8Matrix expected {} elements ({rows}x{cols}), got {}",
                rows * cols,
                values.len()
            )));
        }

        let (smooth_scales, inv_smooth_scales) = match (act_channel_max, smooth_alpha) {
            (Some(act_max), Some(alpha)) => {
                if act_max.len() != cols {
                    return Err(QuantCascadeError::ShapeMismatch(format!(
                        "SmoothQuant activation stats length {} != cols {cols}",
                        act_max.len()
                    )));
                }
                let alpha = alpha.clamp(0.0, 1.0);
                let mut w_col_max = vec![0.0f32; cols];
                for r in 0..rows {
                    let row = &values[r * cols..(r + 1) * cols];
                    for (c, &w) in row.iter().enumerate() {
                        let a = w.abs();
                        if a > w_col_max[c] {
                            w_col_max[c] = a;
                        }
                    }
                }
                let eps = 1e-5f32;
                let mut s = Vec::with_capacity(cols);
                let mut inv_s = Vec::with_capacity(cols);
                for c in 0..cols {
                    let a_m = act_max[c].abs().max(eps);
                    let w_m = w_col_max[c].max(eps);
                    let sj = (a_m.powf(alpha) / w_m.powf(1.0 - alpha)).clamp(1e-3, 1e3);
                    s.push(sj);
                    inv_s.push(1.0 / sj);
                }
                (Some(s), Some(inv_s))
            }
            _ => (None, None),
        };

        let mut weights = vec![0i8; rows * cols];
        let mut row_scales = vec![0.0f32; rows];

        for r in 0..rows {
            let src = &values[r * cols..(r + 1) * cols];
            let dst = &mut weights[r * cols..(r + 1) * cols];
            let mut max_abs = 0.0f32;
            if let Some(ref s) = smooth_scales {
                for (&v, &sj) in src.iter().zip(s.iter()) {
                    let a = (v * sj).abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
            } else {
                for &v in src {
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
            }

            if max_abs < 1e-12 {
                row_scales[r] = 0.0;
                continue;
            }
            let scale = max_abs / 127.0;
            let inv_scale = 127.0 / max_abs;
            row_scales[r] = scale;
            if let Some(ref s) = smooth_scales {
                for ((d, &v), &sj) in dst.iter_mut().zip(src.iter()).zip(s.iter()) {
                    *d = ((v * sj) * inv_scale).round().clamp(-127.0, 127.0) as i8;
                }
            } else {
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }

        Ok(Self {
            rows,
            cols,
            weights,
            row_scales,
            inv_smooth_scales,
        })
    }

    /// Resident storage footprint in bytes (weights + per-channel scales + optional SmoothQuant scales).
    pub fn memory_bytes(&self) -> usize {
        self.weights.len()
            + self.row_scales.len() * std::mem::size_of::<f32>()
            + self
                .inv_smooth_scales
                .as_ref()
                .map_or(0, |v| v.len() * std::mem::size_of::<f32>())
    }

    /// Dequantize weights back to the original un-migrated FP32 space.
    pub fn dequantize_all(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.dequantize_row_into(r, &mut out[r * self.cols..(r + 1) * self.cols]);
        }
        out
    }

    /// Zero-allocation dequantization of row `row_idx` into `dst`.
    #[inline]
    pub fn dequantize_row_into(&self, row_idx: usize, dst: &mut [f32]) {
        debug_assert_eq!(dst.len(), self.cols);
        let s = self.row_scales[row_idx];
        let src = &self.weights[row_idx * self.cols..(row_idx + 1) * self.cols];
        if let Some(ref inv_sm) = self.inv_smooth_scales {
            for ((d, &q), &ism) in dst.iter_mut().zip(src.iter()).zip(inv_sm.iter()) {
                *d = f32::from(q) * s * ism;
            }
        } else {
            for (d, &q) in dst.iter_mut().zip(src.iter()) {
                *d = f32::from(q) * s;
            }
        }
    }

    /// Dot product of quantized row `row_idx` with an already-quantized `i8` vector `x_q`.
    #[inline]
    pub fn dot_row_prequantized(&self, row_idx: usize, x_q: &[i8], x_scale: f32) -> f32 {
        let row = &self.weights[row_idx * self.cols..(row_idx + 1) * self.cols];
        let acc = dot_i8_i32(row, x_q);
        (acc as f32) * (self.row_scales[row_idx] * x_scale)
    }

    /// 4-row-tiled matrix-vector product `y = W * x` using dynamic INT8 input quantization
    /// and `i32` integer accumulation (zero heap alloc for cols <= 1024).
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        if self.cols <= 1024 {
            let mut stack_buf = [0i8; 1024];
            let x_q = &mut stack_buf[..self.cols];
            let x_scale = if let Some(ref inv_sm) = self.inv_smooth_scales {
                quantize_vector_i8_smoothed(x, inv_sm, x_q)
            } else {
                quantize_vector_i8(x, x_q)
            };
            if x_scale == 0.0 {
                out.fill(0.0);
                return;
            }
            self.matvec_prequantized(x_q, x_scale, out);
        } else {
            let mut x_q = vec![0i8; self.cols];
            let x_scale = if let Some(ref inv_sm) = self.inv_smooth_scales {
                quantize_vector_i8_smoothed(x, inv_sm, &mut x_q)
            } else {
                quantize_vector_i8(x, &mut x_q)
            };
            if x_scale == 0.0 {
                out.fill(0.0);
                return;
            }
            self.matvec_prequantized(&x_q, x_scale, out);
        }
    }

    /// 4-row-tiled matrix-vector product using a pre-quantized `i8` activation vector.
    pub fn matvec_prequantized(&self, x_q: &[i8], x_scale: f32, out: &mut [f32]) {
        debug_assert_eq!(x_q.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        let cols = self.cols;
        let mut r = 0usize;
        while r + 4 <= self.rows {
            let w0 = &self.weights[r * cols..(r + 1) * cols];
            let w1 = &self.weights[(r + 1) * cols..(r + 2) * cols];
            let w2 = &self.weights[(r + 2) * cols..(r + 3) * cols];
            let w3 = &self.weights[(r + 3) * cols..(r + 4) * cols];

            let mut v0 = [0i32; 8];
            let mut v1 = [0i32; 8];
            let mut v2 = [0i32; 8];
            let mut v3 = [0i32; 8];

            let x_chunks = x_q.chunks_exact(16);
            let w0_chunks = w0.chunks_exact(16);
            let w1_chunks = w1.chunks_exact(16);
            let w2_chunks = w2.chunks_exact(16);
            let w3_chunks = w3.chunks_exact(16);
            let rem_start = (cols / 16) * 16;

            for ((((xb, r0), r1), r2), r3) in x_chunks
                .zip(w0_chunks)
                .zip(w1_chunks)
                .zip(w2_chunks)
                .zip(w3_chunks)
            {
                for k in 0..8 {
                    let x0 = i16::from(xb[2 * k]);
                    let x1 = i16::from(xb[2 * k + 1]);
                    v0[k] += i32::from(i16::from(r0[2 * k]) * x0)
                        + i32::from(i16::from(r0[2 * k + 1]) * x1);
                    v1[k] += i32::from(i16::from(r1[2 * k]) * x0)
                        + i32::from(i16::from(r1[2 * k + 1]) * x1);
                    v2[k] += i32::from(i16::from(r2[2 * k]) * x0)
                        + i32::from(i16::from(r2[2 * k + 1]) * x1);
                    v3[k] += i32::from(i16::from(r3[2 * k]) * x0)
                        + i32::from(i16::from(r3[2 * k + 1]) * x1);
                }
            }
            let mut acc0 = (v0[0] + v0[1]) + (v0[2] + v0[3]) + (v0[4] + v0[5]) + (v0[6] + v0[7]);
            let mut acc1 = (v1[0] + v1[1]) + (v1[2] + v1[3]) + (v1[4] + v1[5]) + (v1[6] + v1[7]);
            let mut acc2 = (v2[0] + v2[1]) + (v2[2] + v2[3]) + (v2[4] + v2[5]) + (v2[6] + v2[7]);
            let mut acc3 = (v3[0] + v3[1]) + (v3[2] + v3[3]) + (v3[4] + v3[5]) + (v3[6] + v3[7]);
            for i in rem_start..cols {
                let xv = i16::from(x_q[i]);
                acc0 += i32::from(i16::from(w0[i]) * xv);
                acc1 += i32::from(i16::from(w1[i]) * xv);
                acc2 += i32::from(i16::from(w2[i]) * xv);
                acc3 += i32::from(i16::from(w3[i]) * xv);
            }

            out[r] = (acc0 as f32) * (self.row_scales[r] * x_scale);
            out[r + 1] = (acc1 as f32) * (self.row_scales[r + 1] * x_scale);
            out[r + 2] = (acc2 as f32) * (self.row_scales[r + 2] * x_scale);
            out[r + 3] = (acc3 as f32) * (self.row_scales[r + 3] * x_scale);
            r += 4;
        }
        while r < self.rows {
            out[r] = self.dot_row_prequantized(r, x_q, x_scale);
            r += 1;
        }
    }
}
