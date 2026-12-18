//! Groupwise symmetric INT4 (`g in {32, 64, 128}`) signed 4-bit nibble packing
//! (`2` weights per `u8` in `[-7, +7]`) with fused nibble-unpack MAC in safe Rust.

use serde::{Deserialize, Serialize};

use crate::quant::int8::quantize_vector_i8;
use crate::{QuantCascadeError, Result};

/// Pack two signed 4-bit values `q0, q1 in [-7, +7]` into a single byte (`lo = q0`, `hi = q1`).
#[inline]
pub fn pack_i4_pair(q0: i8, q1: i8) -> u8 {
    debug_assert!((-7..=7).contains(&q0));
    debug_assert!((-7..=7).contains(&q1));
    let lo = (q0 as u8) & 0x0F;
    let hi = ((q1 as u8) & 0x0F) << 4;
    lo | hi
}

/// Unpack a byte into two signed 4-bit values `(q0, q1)` in `[-7, +7]` via arithmetic right shift.
#[inline]
pub fn unpack_i4_pair(byte: u8) -> (i8, i8) {
    let q0 = ((byte << 4) as i8) >> 4;
    let q1 = (byte as i8) >> 4;
    (q0, q1)
}

/// Groupwise INT4 matrix with packed 4-bit nibbles (`2` weights per byte).
///
/// Group size `g` must be one of `32`, `64`, or `128`.
/// Memory footprint for `g = 64` (with `f32` per-group scales):
/// `0.5 + 4/64 = 0.5625` bytes/weight = **7.11x compression** vs FP32.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Int4Matrix {
    pub rows: usize,
    pub cols: usize,
    pub group_size: usize,
    pub groups_per_row: usize,
    pub packed_row_bytes: usize,
    /// Packed signed 4-bit weights (`rows * packed_row_bytes` bytes).
    pub packed: Vec<u8>,
    /// Per-(row, group) symmetric scale factors (`rows * groups_per_row` floats).
    pub group_scales: Vec<f32>,
}

impl Int4Matrix {
    /// Quantize a row-major FP32 matrix (`rows x cols`) into groupwise packed INT4.
    pub fn from_f32(rows: usize, cols: usize, group_size: usize, values: &[f32]) -> Result<Self> {
        if !matches!(group_size, 32 | 64 | 128) {
            return Err(QuantCascadeError::InvalidQuantConfig(format!(
                "INT4 group_size must be 32, 64, or 128; got {group_size}"
            )));
        }
        if values.len() != rows * cols {
            return Err(QuantCascadeError::ShapeMismatch(format!(
                "Int4Matrix expected {} elements ({rows}x{cols}), got {}",
                rows * cols,
                values.len()
            )));
        }

        let groups_per_row = cols.div_ceil(group_size);
        let packed_row_bytes = cols.div_ceil(2);
        let mut packed = vec![0u8; rows * packed_row_bytes];
        let mut group_scales = vec![0.0f32; rows * groups_per_row];

        for r in 0..rows {
            let src_row = &values[r * cols..(r + 1) * cols];
            let dst_row = &mut packed[r * packed_row_bytes..(r + 1) * packed_row_bytes];
            for g in 0..groups_per_row {
                let start = g * group_size;
                let end = (start + group_size).min(cols);
                let mut max_abs = 0.0f32;
                for &v in &src_row[start..end] {
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
                let scale = if max_abs < 1e-12 { 0.0 } else { max_abs / 7.0 };
                group_scales[r * groups_per_row + g] = scale;
                if scale == 0.0 {
                    continue;
                }
                let inv_scale = 7.0 / max_abs;
                let mut c = start;
                while c < end {
                    let q0 = (src_row[c] * inv_scale).round().clamp(-7.0, 7.0) as i8;
                    let q1 = if c + 1 < end {
                        (src_row[c + 1] * inv_scale).round().clamp(-7.0, 7.0) as i8
                    } else {
                        0i8
                    };
                    dst_row[c / 2] = pack_i4_pair(q0, q1);
                    c += 2;
                }
            }
        }

        Ok(Self {
            rows,
            cols,
            group_size,
            groups_per_row,
            packed_row_bytes,
            packed,
            group_scales,
        })
    }

    /// Resident footprint in bytes (packed nibbles + per-group FP32 scales).
    pub fn memory_bytes(&self) -> usize {
        self.packed.len() + self.group_scales.len() * std::mem::size_of::<f32>()
    }

    /// Dequantize entire matrix back to FP32.
    pub fn dequantize_all(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.dequantize_row_into(r, &mut out[r * self.cols..(r + 1) * self.cols]);
        }
        out
    }

    /// Zero-allocation nibble unpack & dequantization of row `row_idx` into `dst`.
    #[inline]
    pub fn dequantize_row_into(&self, row_idx: usize, dst: &mut [f32]) {
        debug_assert_eq!(dst.len(), self.cols);
        let src_row =
            &self.packed[row_idx * self.packed_row_bytes..(row_idx + 1) * self.packed_row_bytes];
        for g in 0..self.groups_per_row {
            let s = self.group_scales[row_idx * self.groups_per_row + g];
            let start = g * self.group_size;
            let end = (start + self.group_size).min(self.cols);
            if s == 0.0 {
                dst[start..end].fill(0.0);
                continue;
            }
            let mut c = start;
            while c < end {
                let (q0, q1) = unpack_i4_pair(src_row[c / 2]);
                dst[c] = f32::from(q0) * s;
                if c + 1 < end {
                    dst[c + 1] = f32::from(q1) * s;
                }
                c += 2;
            }
        }
    }

    /// Fused nibble-unpack integer MAC against a pre-quantized `i8` activation vector.
    /// Zero intermediate dequantization buffer allocation.
    #[inline]
    pub fn fused_dot_row_prequantized(&self, row_idx: usize, x_q: &[i8], x_scale: f32) -> f32 {
        let p_row =
            &self.packed[row_idx * self.packed_row_bytes..(row_idx + 1) * self.packed_row_bytes];
        let scales =
            &self.group_scales[row_idx * self.groups_per_row..(row_idx + 1) * self.groups_per_row];
        let mut total = 0.0f32;

        for (g, &w_scale) in scales.iter().enumerate() {
            if w_scale == 0.0 {
                continue;
            }
            let start = g * self.group_size;
            let end = (start + self.group_size).min(self.cols);
            let byte_start = start / 2;
            let pair_count = (end - start) / 2;
            // 8-lane [i32; 8] SIMD-friendly fused nibble unpack MAC (8 packed bytes = 16 weights)
            let mut lanes = [0i32; 8];
            let p_slice = &p_row[byte_start..byte_start + pair_count];
            let x_slice = &x_q[start..start + pair_count * 2];
            let p_chunks = p_slice.chunks_exact(8);
            let x_chunks = x_slice.chunks_exact(16);
            let p_rem = p_chunks.remainder();
            let x_rem = x_chunks.remainder();
            for (pb, xb) in p_chunks.zip(x_chunks) {
                for k in 0..8 {
                    let byte = pb[k];
                    let q0 = i16::from(((byte << 4) as i8) >> 4);
                    let q1 = i16::from((byte as i8) >> 4);
                    lanes[k] += i32::from(q0 * i16::from(xb[2 * k]))
                        + i32::from(q1 * i16::from(xb[2 * k + 1]));
                }
            }
            let mut g_acc = (lanes[0] + lanes[1])
                + (lanes[2] + lanes[3])
                + (lanes[4] + lanes[5])
                + (lanes[6] + lanes[7]);
            for (k, &byte) in p_rem.iter().enumerate() {
                let q0 = i16::from(((byte << 4) as i8) >> 4);
                let q1 = i16::from((byte as i8) >> 4);
                g_acc += i32::from(q0 * i16::from(x_rem[2 * k]))
                    + i32::from(q1 * i16::from(x_rem[2 * k + 1]));
            }
            if (end - start) % 2 == 1 {
                let byte = p_row[byte_start + pair_count];
                let q0 = i16::from(((byte << 4) as i8) >> 4);
                g_acc += i32::from(q0 * i16::from(x_q[end - 1]));
            }
            total += (g_acc as f32) * w_scale;
        }
        total * x_scale
    }

    /// Fused nibble-unpack FP32 dot product (useful for high-precision diagnostic checks).
    #[inline]
    pub fn fused_dot_row_f32(&self, row_idx: usize, x: &[f32]) -> f32 {
        let p_row =
            &self.packed[row_idx * self.packed_row_bytes..(row_idx + 1) * self.packed_row_bytes];
        let scales =
            &self.group_scales[row_idx * self.groups_per_row..(row_idx + 1) * self.groups_per_row];
        let mut total = 0.0f32;
        for (g, &w_scale) in scales.iter().enumerate() {
            if w_scale == 0.0 {
                continue;
            }
            let start = g * self.group_size;
            let end = (start + self.group_size).min(self.cols);
            let byte_start = start / 2;
            let pair_count = (end - start) / 2;
            let mut g_acc = 0.0f32;
            for p in 0..pair_count {
                let (q0, q1) = unpack_i4_pair(p_row[byte_start + p]);
                let base = start + 2 * p;
                g_acc += f32::from(q0) * x[base] + f32::from(q1) * x[base + 1];
            }
            if (end - start) % 2 == 1 {
                let (q0, _) = unpack_i4_pair(p_row[byte_start + pair_count]);
                g_acc += f32::from(q0) * x[end - 1];
            }
            total += g_acc * w_scale;
        }
        total
    }

    /// Matrix-vector product `y = W * x` using dynamic INT8 input quantization + fused INT4 unpack MAC
    /// (zero heap alloc for cols <= 1024).
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        if self.cols <= 1024 {
            let mut stack_buf = [0i8; 1024];
            let x_q = &mut stack_buf[..self.cols];
            let x_scale = quantize_vector_i8(x, x_q);
            if x_scale == 0.0 {
                out.fill(0.0);
                return;
            }
            self.matvec_prequantized(x_q, x_scale, out);
        } else {
            let mut x_q = vec![0i8; self.cols];
            let x_scale = quantize_vector_i8(x, &mut x_q);
            if x_scale == 0.0 {
                out.fill(0.0);
                return;
            }
            self.matvec_prequantized(&x_q, x_scale, out);
        }
    }

    /// 2-row-tiled fused INT4 matrix-vector product against pre-quantized `i8` activation vector.
    pub fn matvec_prequantized(&self, x_q: &[i8], x_scale: f32, out: &mut [f32]) {
        debug_assert_eq!(x_q.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        let mut r = 0usize;
        while r + 2 <= self.rows {
            let p0 = &self.packed[r * self.packed_row_bytes..(r + 1) * self.packed_row_bytes];
            let p1 = &self.packed[(r + 1) * self.packed_row_bytes..(r + 2) * self.packed_row_bytes];
            let s0 = &self.group_scales[r * self.groups_per_row..(r + 1) * self.groups_per_row];
            let s1 =
                &self.group_scales[(r + 1) * self.groups_per_row..(r + 2) * self.groups_per_row];

            let mut t0 = 0.0f32;
            let mut t1 = 0.0f32;
            for g in 0..self.groups_per_row {
                let start = g * self.group_size;
                let end = (start + self.group_size).min(self.cols);
                let byte_start = start / 2;
                let pair_count = (end - start) / 2;
                let mut l0 = [0i32; 8];
                let mut l1 = [0i32; 8];
                let p0_sl = &p0[byte_start..byte_start + pair_count];
                let p1_sl = &p1[byte_start..byte_start + pair_count];
                let x_sl = &x_q[start..start + pair_count * 2];
                let p0_c = p0_sl.chunks_exact(8);
                let p1_c = p1_sl.chunks_exact(8);
                let x_c = x_sl.chunks_exact(16);
                let p0_rem = p0_c.remainder();
                let p1_rem = p1_c.remainder();
                let x_rem = x_c.remainder();
                for ((pb0, pb1), xb) in p0_c.zip(p1_c).zip(x_c) {
                    for k in 0..8 {
                        let xv0 = i16::from(xb[2 * k]);
                        let xv1 = i16::from(xb[2 * k + 1]);
                        let b0 = pb0[k];
                        let b1 = pb1[k];
                        l0[k] += i32::from(i16::from(((b0 << 4) as i8) >> 4) * xv0)
                            + i32::from(i16::from((b0 as i8) >> 4) * xv1);
                        l1[k] += i32::from(i16::from(((b1 << 4) as i8) >> 4) * xv0)
                            + i32::from(i16::from((b1 as i8) >> 4) * xv1);
                    }
                }
                let mut a0 = (l0[0] + l0[1]) + (l0[2] + l0[3]) + (l0[4] + l0[5]) + (l0[6] + l0[7]);
                let mut a1 = (l1[0] + l1[1]) + (l1[2] + l1[3]) + (l1[4] + l1[5]) + (l1[6] + l1[7]);
                for k in 0..p0_rem.len() {
                    let xv0 = i16::from(x_rem[2 * k]);
                    let xv1 = i16::from(x_rem[2 * k + 1]);
                    let b0 = p0_rem[k];
                    let b1 = p1_rem[k];
                    a0 += i32::from(i16::from(((b0 << 4) as i8) >> 4) * xv0)
                        + i32::from(i16::from((b0 as i8) >> 4) * xv1);
                    a1 += i32::from(i16::from(((b1 << 4) as i8) >> 4) * xv0)
                        + i32::from(i16::from((b1 as i8) >> 4) * xv1);
                }
                if (end - start) % 2 == 1 {
                    let xv0 = i16::from(x_q[end - 1]);
                    let b0 = p0[byte_start + pair_count];
                    let b1 = p1[byte_start + pair_count];
                    a0 += i32::from(i16::from(((b0 << 4) as i8) >> 4) * xv0);
                    a1 += i32::from(i16::from(((b1 << 4) as i8) >> 4) * xv0);
                }
                t0 += (a0 as f32) * s0[g];
                t1 += (a1 as f32) * s1[g];
            }
            out[r] = t0 * x_scale;
            out[r + 1] = t1 * x_scale;
            r += 2;
        }
        if r < self.rows {
            out[r] = self.fused_dot_row_prequantized(r, x_q, x_scale);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_nibble_pack_unpack_all_values() {
        for q0 in -7i8..=7i8 {
            for q1 in -7i8..=7i8 {
                let packed = pack_i4_pair(q0, q1);
                assert_eq!(unpack_i4_pair(packed), (q0, q1));
            }
        }
    }
}
