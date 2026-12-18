//! Exact IEEE-754 binary16 (FP16) round-to-nearest-even simulation and storage.
//!
//! Handles normals, subnormals, signed zeros, quiet NaNs, and infinities
//! bit-exactly in 100% safe Rust so FP16 mantissa-truncation quality impact is
//! isolated cleanly from hardware speed.

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::{QuantCascadeError, Result};

/// Lazily initialized bit-exact 65,536-entry IEEE-754 binary16 -> f32 lookup table.
#[inline]
fn fp16_to_f32_lut() -> &'static [f32; 65536] {
    static LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut tbl = vec![0.0f32; 65536].into_boxed_slice();
        for (i, slot) in tbl.iter_mut().enumerate() {
            *slot = f16_bits_to_f32(i as u16);
        }
        tbl.try_into().expect("exact 65536 LUT size")
    })
}

/// Convert an `f32` to exact IEEE-754 binary16 (`u16`) using round-to-nearest-even.
#[inline]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    // NaN or Infinity
    if exp == 0xFF {
        if frac != 0 {
            // Preserve quiet NaN with non-zero payload
            let payload = ((frac >> 13) as u16) | 0x0200;
            return sign | 0x7C00 | payload;
        }
        return sign | 0x7C00;
    }

    // Unbiased exponent: exp - 127; binary16 bias is 15 -> shifted exp = exp - 112.
    let half_exp = exp - 112;

    if half_exp >= 31 {
        // Overflow to +/- Inf
        return sign | 0x7C00;
    }

    if half_exp <= 0 {
        // Subnormal or underflow to zero
        if half_exp < -10 {
            // Magnitude < 2^-25 -> strictly below half of smallest subnormal (2^-24)
            return sign;
        }
        // Restore implicit leading 1 bit of normal f32 significand (24 bits)
        let mant = frac | 0x0080_0000;
        // Shift right by (14 - half_exp) bits into 10-bit subnormal mantissa
        let shift = (14 - half_exp) as u32; // in [14, 24]
        let half_mant = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);

        // Round-to-nearest-even
        let rounded = if rem > halfway || (rem == halfway && (half_mant & 1) == 1) {
            half_mant + 1
        } else {
            half_mant
        };
        // Note: if rounded == 0x0400, bit 10 sets half_exp = 1 (smallest normal 2^-14)!
        return sign | (rounded as u16);
    }

    // Normal binary16 number: round 23-bit frac to 10-bit frac (shift 13)
    let half_mant = frac >> 13;
    let rem = frac & 0x1FFF;
    let halfway = 0x1000;

    let mut rounded_mant = half_mant;
    let mut final_exp = half_exp as u32;
    if rem > halfway || (rem == halfway && (half_mant & 1) == 1) {
        rounded_mant += 1;
        if rounded_mant == 0x0400 {
            rounded_mant = 0;
            final_exp += 1;
            if final_exp >= 31 {
                return sign | 0x7C00;
            }
        }
    }

    sign | ((final_exp as u16) << 10) | (rounded_mant as u16)
}

/// Convert an IEEE-754 binary16 bit pattern (`u16`) back to exact `f32`.
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = (u32::from(h & 0x8000)) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x03FF);

    let f32_bits = if exp == 0 {
        if frac == 0 {
            // Signed zero
            sign
        } else {
            // Subnormal binary16: normalize to f32 normal
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF; // drop implicit leading 1
            let f32_exp = ((e + 127) as u32) << 23;
            sign | f32_exp | (m << 13)
        }
    } else if exp == 31 {
        if frac == 0 {
            // Infinity
            sign | 0x7F80_0000
        } else {
            // Quiet NaN
            sign | 0x7FC0_0000 | (frac << 13)
        }
    } else {
        let f32_exp = (exp + 112) << 23;
        sign | f32_exp | (frac << 13)
    };

    f32::from_bits(f32_bits)
}

/// Round-trip an `f32` value through exact IEEE-754 binary16 precision.
#[inline]
pub fn round_trip_fp16(value: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(value))
}

/// Row-major matrix stored in exact IEEE-754 binary16 (`u16`) representation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fp16Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u16>,
}

impl Fp16Matrix {
    /// Quantize a row-major `f32` slice (`rows * cols`) to IEEE-754 binary16.
    pub fn from_f32(rows: usize, cols: usize, values: &[f32]) -> Result<Self> {
        if values.len() != rows * cols {
            return Err(QuantCascadeError::ShapeMismatch(format!(
                "Fp16Matrix expected {} elements ({rows}x{cols}), got {}",
                rows * cols,
                values.len()
            )));
        }
        let data = values.iter().map(|&v| f32_to_f16_bits(v)).collect();
        Ok(Self { rows, cols, data })
    }

    /// Resident payload size in bytes (`2 * rows * cols`).
    pub fn memory_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<u16>()
    }

    /// Dequantize entire matrix back to FP32.
    pub fn dequantize_all(&self) -> Vec<f32> {
        self.data.iter().map(|&h| f16_bits_to_f32(h)).collect()
    }

    /// Zero-allocation dequantization of a single row into `dst` using the bit-exact LUT.
    #[inline]
    pub fn dequantize_row_into(&self, row_idx: usize, dst: &mut [f32]) {
        debug_assert_eq!(dst.len(), self.cols);
        let lut = fp16_to_f32_lut();
        let src = &self.data[row_idx * self.cols..(row_idx + 1) * self.cols];
        for (d, &h) in dst.iter_mut().zip(src.iter()) {
            *d = lut[usize::from(h)];
        }
    }

    /// Dot product of row `row_idx` with FP32 vector `x` using bit-exact binary16 LUT.
    #[inline]
    pub fn dot_row_f32(&self, row_idx: usize, x: &[f32]) -> f32 {
        let lut = fp16_to_f32_lut();
        let row = &self.data[row_idx * self.cols..(row_idx + 1) * self.cols];
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let chunks_r = row.chunks_exact(4);
        let chunks_x = x.chunks_exact(4);
        let rem_r = chunks_r.remainder();
        let rem_x = chunks_x.remainder();
        for (rc, xc) in chunks_r.zip(chunks_x) {
            acc0 += lut[usize::from(rc[0])] * xc[0];
            acc1 += lut[usize::from(rc[1])] * xc[1];
            acc2 += lut[usize::from(rc[2])] * xc[2];
            acc3 += lut[usize::from(rc[3])] * xc[3];
        }
        let mut tail = 0.0f32;
        for (&r, &xv) in rem_r.iter().zip(rem_x.iter()) {
            tail += lut[usize::from(r)] * xv;
        }
        (acc0 + acc1) + (acc2 + acc3) + tail
    }

    /// Matrix-vector product `y = W * x` with FP16-sim input rounding (zero heap alloc for cols <= 1024).
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        if self.cols <= 1024 {
            let mut stack_buf = [0.0f32; 1024];
            let x_fp16 = &mut stack_buf[..self.cols];
            for (dst, &v) in x_fp16.iter_mut().zip(x.iter()) {
                *dst = round_trip_fp16(v);
            }
            for (r, slot) in out.iter_mut().enumerate() {
                *slot = self.dot_row_f32(r, x_fp16);
            }
        } else {
            let x_fp16: Vec<f32> = x.iter().map(|&v| round_trip_fp16(v)).collect();
            for (r, slot) in out.iter_mut().enumerate() {
                *slot = self.dot_row_f32(r, &x_fp16);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ieee754_binary16_exact_bit_patterns() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits(65520.0), 0x7C00); // overflow -> +Inf
        assert_eq!(f32_to_f16_bits(-65520.0), 0xFC00); // overflow -> -Inf
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());

        // Smallest positive normal: 2^-14
        let min_normal = 2.0f32.powi(-14);
        assert_eq!(f32_to_f16_bits(min_normal), 0x0400);
        assert_eq!(f16_bits_to_f32(0x0400), min_normal);

        // Smallest positive subnormal: 2^-24
        let min_sub = 2.0f32.powi(-24);
        assert_eq!(f32_to_f16_bits(min_sub), 0x0001);
        assert_eq!(f16_bits_to_f32(0x0001), min_sub);

        // Round-to-nearest-even ties in subnormal regime
        assert_eq!(f32_to_f16_bits(0.5 * min_sub), 0x0000); // tie -> even (0)
        assert_eq!(f32_to_f16_bits(1.5 * min_sub), 0x0002); // tie -> even (2)
        assert_eq!(f32_to_f16_bits(2.5 * min_sub), 0x0002); // tie -> even (2)
        assert_eq!(f32_to_f16_bits(3.5 * min_sub), 0x0004); // tie -> even (4)

        // Subnormal carry into smallest normal: 1023.5 * 2^-24 -> 0x0400 (even!)
        assert_eq!(f32_to_f16_bits(1023.5 * min_sub), 0x0400);
    }
}
