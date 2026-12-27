/*
 * // Copyright (c) Radzivon Bartoshyk 6/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

use crate::hevc_transform::{MAX_TB, T4, T8, T16, T32};
use core::arch::aarch64::*;

/// Occupied scan positions, odd parity and presence of a level above one.
#[inline]
pub(crate) fn sign_group_neon(block: &[i16], stride: usize, bits: &[u16; 16]) -> (u16, bool, bool) {
    assert!(stride <= 32 && block.len() >= 3 * stride + 4);
    // SAFETY: AArch64 has NEON. Each row holds four checked samples and
    // both halves of the scan-bit table have exactly eight entries.
    unsafe {
        let p = block.as_ptr();
        let lo = vcombine_s16(vld1_s16(p), vld1_s16(p.add(stride)));
        let hi = vcombine_s16(vld1_s16(p.add(2 * stride)), vld1_s16(p.add(3 * stride)));
        let mask = vorrq_u16(
            vbicq_u16(vld1q_u16(bits.as_ptr()), vceqzq_s16(lo)),
            vbicq_u16(vld1q_u16(bits.as_ptr().add(8)), vceqzq_s16(hi)),
        );
        let max = vmaxq_u16(
            vreinterpretq_u16_s16(vabsq_s16(lo)),
            vreinterpretq_u16_s16(vabsq_s16(hi)),
        );
        // Each scan bit occurs once, so adding the lanes also ORs them.
        (
            vaddvq_u16(mask),
            vaddvq_s16(veorq_s16(lo, hi)) & 1 != 0,
            vmaxvq_u16(max) > 1,
        )
    }
}

/// Prepare independent RDOQ terms in raster order. The caller sums them
/// and prices CABAC in the original coefficient scan order.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(crate) fn prepare_rdoq_neon(
    coeff: &[i32],
    quant: Option<&[i32]>,
    flat_quant: u32,
    q_bits: u32,
    scale: f32,
    weights: Option<&[f32]>,
    levels: &mut [i16],
    uncoded: &mut [f32],
) {
    let len = coeff.len();
    assert!(len.is_multiple_of(4) && levels.len() >= len && uncoded.len() >= len);
    assert!(quant.is_none_or(|q| q.len() >= len) && weights.is_none_or(|w| w.len() >= len));
    let round = 1u64 << (q_bits - 1);
    let shift = vdupq_n_s32(-(q_bits as i32));
    let round32 = vdupq_n_u32(round as u32);
    let flat = vdupq_n_u32(flat_quant);
    let scale_vec = vdupq_n_f32(scale);

    // SAFETY: every load and store is four lanes within its checked slice.
    unsafe {
        for i in (0..len).step_by(4) {
            let magnitude = vreinterpretq_u32_s32(vabsq_s32(vld1q_s32(coeff.as_ptr().add(i))));
            let q = quant.map_or(flat, |q| {
                vreinterpretq_u32_s32(vld1q_s32(q.as_ptr().add(i)))
            });
            // Normal inter DCT coefficients and quant multipliers fit here.
            // Only narrow when both the square and rounded product fit i32.
            if q_bits > 30 || vmaxvq_u32(vorrq_u32(magnitude, q)) > i16::MAX as u32 {
                // Keep the full integer square before converting to f32.
                for pos in i..i + 4 {
                    let abs = i64::from(coeff[pos]).abs();
                    let q = quant.map_or(i64::from(flat_quant), |q| i64::from(q[pos]));
                    levels[pos] =
                        ((abs * q + round as i64) >> q_bits).clamp(0, i16::MAX as i64) as i16;
                    uncoded[pos] = (abs * abs) as f32 * scale * weights.map_or(1.0, |w| w[pos]);
                }
                continue;
            }
            let scaled = vmlaq_u32(round32, magnitude, q);
            let rounded = vshlq_s32(vreinterpretq_s32_u32(scaled), shift);
            vst1_s16(levels.as_mut_ptr().add(i), vqmovn_s32(rounded));

            let square = vmulq_u32(magnitude, magnitude);
            let dist = vmulq_f32(vcvtq_f32_u32(square), scale_vec);
            let weight = weights.map_or(vdupq_n_f32(1.0), |w| vld1q_f32(w.as_ptr().add(i)));
            vst1q_f32(uncoded.as_mut_ptr().add(i), vmulq_f32(dist, weight));
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn fwd_transform_neon(
    res: &[i32],
    n: usize,
    bit_depth: u8,
    out: &mut [i32; MAX_TB],
    tmp: &mut [i32; MAX_TB],
    intra_luma: bool,
) {
    assert!(matches!(n, 4 | 8 | 16 | 32));
    assert!(res.len() >= n * n);
    match n {
        4 => forward_block(res, bit_depth, out, tmp, &T4, intra_luma),
        8 => forward_block(res, bit_depth, out, tmp, &T8, false),
        16 => forward_block(res, bit_depth, out, tmp, &T16, false),
        32 => forward_block(res, bit_depth, out, tmp, &T32, false),
        _ => unreachable!(),
    }
}

#[target_feature(enable = "neon")]
fn forward_block<const N: usize>(
    res: &[i32],
    bit_depth: u8,
    out: &mut [i32; MAX_TB],
    tmp: &mut [i32; MAX_TB],
    matrix: &[[i32; N]; N],
    intra_luma: bool,
) {
    let shift1 = N.trailing_zeros() as i32 + bit_depth as i32 - 9;
    let shift2 = N.trailing_zeros() as i32 + 6;
    // Transpose four source rows as we load each pass. Two passes restore
    // raster order without writing a separate transposed block to scratch.
    if N == 4 {
        forward_pass4(res, tmp, shift1, intra_luma);
        forward_pass4(tmp, out, shift2, intra_luma);
    } else {
        forward_butterfly(res, tmp, matrix, shift1);
        forward_butterfly(tmp, out, matrix, shift2);
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn inv_transform_neon(
    coeff: &[i32],
    n: usize,
    bit_depth: u8,
    out: &mut [i32; MAX_TB],
    tmp: &mut [i32; MAX_TB],
    intra_luma: bool,
) {
    assert!(matches!(n, 4 | 8 | 16 | 32));
    assert!(coeff.len() >= n * n);
    match n {
        4 => inverse_block::<4>(coeff, bit_depth, out, tmp, intra_luma),
        8 => inverse_block::<8>(coeff, bit_depth, out, tmp, false),
        16 => inverse_block::<16>(coeff, bit_depth, out, tmp, false),
        32 => inverse_block::<32>(coeff, bit_depth, out, tmp, false),
        _ => unreachable!(),
    }
}

#[target_feature(enable = "neon")]
fn inverse_block<const N: usize>(
    coeff: &[i32],
    bit_depth: u8,
    out: &mut [i32; MAX_TB],
    tmp: &mut [i32; MAX_TB],
    intra_luma: bool,
) {
    // The inverse transposes on store, after rounding and clipping the
    // first pass, so each pass can read four adjacent columns directly.
    inverse_pass::<N>(coeff, tmp, InverseStage::First, intra_luma);
    inverse_pass::<N>(
        tmp,
        out,
        InverseStage::Final(20 - bit_depth as i32),
        intra_luma,
    );
}

#[inline]
#[target_feature(enable = "neon")]
fn round_shift(value: int32x4_t, shift: i32) -> int32x4_t {
    vrshlq_s32(value, vdupq_n_s32(-shift.max(0)))
}

#[inline]
#[target_feature(enable = "neon")]
fn forward_pass4(src: &[i32], dst: &mut [i32; MAX_TB], shift: i32, intra_luma: bool) {
    let x = load_forward::<4>(src, 0);
    let mut output = [vdupq_n_s32(0); 4];
    if intra_luma {
        let c0 = vaddq_s32(x[0], x[3]);
        let c1 = vaddq_s32(x[1], x[3]);
        let c2 = vsubq_s32(x[0], x[1]);
        let c3 = vmulq_n_s32(x[2], 74);
        output[0] = vaddq_s32(vaddq_s32(vmulq_n_s32(c0, 29), vmulq_n_s32(c1, 55)), c3);
        output[1] = vmulq_n_s32(vsubq_s32(vaddq_s32(x[0], x[1]), x[3]), 74);
        output[2] = vsubq_s32(vaddq_s32(vmulq_n_s32(c2, 29), vmulq_n_s32(c0, 55)), c3);
        output[3] = vaddq_s32(vsubq_s32(vmulq_n_s32(c2, 55), vmulq_n_s32(c1, 29)), c3);
    } else {
        let even = [vaddq_s32(x[0], x[3]), vaddq_s32(x[1], x[2])];
        let odd = [vsubq_s32(x[0], x[3]), vsubq_s32(x[1], x[2])];
        for k in [0usize, 2] {
            for j in 0..2 {
                output[k] = vmlaq_n_s32(output[k], even[j], T4[k][j]);
            }
        }
        for k in [1usize, 3] {
            for j in 0..2 {
                output[k] = vmlaq_n_s32(output[k], odd[j], T4[k][j]);
            }
        }
    }
    for (k, value) in output.into_iter().enumerate() {
        unsafe { vst1q_s32(dst.as_mut_ptr().add(k * 4), round_shift(value, shift)) };
    }
}

#[target_feature(enable = "neon")]
fn forward_butterfly<const N: usize>(
    src: &[i32],
    dst: &mut [i32; MAX_TB],
    matrix: &[[i32; N]; N],
    shift: i32,
) {
    let mut e = [vdupq_n_s32(0); 16];
    let mut o = [vdupq_n_s32(0); 16];
    let mut ee = [vdupq_n_s32(0); 8];
    let mut eo = [vdupq_n_s32(0); 8];
    let mut eee = [vdupq_n_s32(0); 4];
    let mut eeo = [vdupq_n_s32(0); 4];
    let mut eeee = [vdupq_n_s32(0); 2];
    let mut eeeo = [vdupq_n_s32(0); 2];
    let mut output = [vdupq_n_s32(0); N];

    for row in (0..N).step_by(4) {
        let x = load_forward::<N>(src, row);
        for k in 0..N / 2 {
            e[k] = vaddq_s32(x[k], x[N - 1 - k]);
            o[k] = vsubq_s32(x[k], x[N - 1 - k]);
        }
        for k in 0..N / 4 {
            ee[k] = vaddq_s32(e[k], e[N / 2 - 1 - k]);
            eo[k] = vsubq_s32(e[k], e[N / 2 - 1 - k]);
        }
        if N >= 16 {
            for k in 0..N / 8 {
                eee[k] = vaddq_s32(ee[k], ee[N / 4 - 1 - k]);
                eeo[k] = vsubq_s32(ee[k], ee[N / 4 - 1 - k]);
            }
        }
        if N == 32 {
            for k in 0..2 {
                eeee[k] = vaddq_s32(eee[k], eee[3 - k]);
                eeeo[k] = vsubq_s32(eee[k], eee[3 - k]);
            }
        }
        accumulate_frequencies::<N>(&mut output, &o, matrix, 1, 2, N / 2);
        accumulate_frequencies::<N>(&mut output, &eo, matrix, 2, 4, N / 4);
        match N {
            8 => accumulate_frequencies::<N>(&mut output, &ee, matrix, 0, 4, 2),
            16 => {
                accumulate_frequencies::<N>(&mut output, &eeo, matrix, 4, 8, 2);
                accumulate_frequencies::<N>(&mut output, &eee, matrix, 0, 8, 2);
            }
            32 => {
                accumulate_frequencies::<N>(&mut output, &eeo, matrix, 4, 8, 4);
                accumulate_frequencies::<N>(&mut output, &eeeo, matrix, 8, 16, 2);
                accumulate_frequencies::<N>(&mut output, &eeee, matrix, 0, 16, 2);
            }
            _ => unreachable!(),
        }
        for (k, value) in output.iter().enumerate() {
            unsafe {
                vst1q_s32(
                    dst.as_mut_ptr().add(k * N + row),
                    round_shift(*value, shift),
                )
            };
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn accumulate_frequencies<const N: usize>(
    output: &mut [int32x4_t; N],
    values: &[int32x4_t],
    matrix: &[[i32; N]; N],
    first: usize,
    step: usize,
    terms: usize,
) {
    for k in (first..N).step_by(step) {
        let mut sum = vdupq_n_s32(0);
        // In the 32-point odd part, reuse one load for four coefficients.
        // The shorter dot products already unroll to immediate constants.
        if N == 32 && terms == 16 {
            for j in (0..terms).step_by(4) {
                // SAFETY: k < 32 and j + 4 <= 16.
                let coeff = unsafe { vld1q_s32(matrix[k].as_ptr().add(j)) };
                sum = vmlaq_laneq_s32::<0>(sum, values[j], coeff);
                sum = vmlaq_laneq_s32::<1>(sum, values[j + 1], coeff);
                sum = vmlaq_laneq_s32::<2>(sum, values[j + 2], coeff);
                sum = vmlaq_laneq_s32::<3>(sum, values[j + 3], coeff);
            }
        } else {
            for j in 0..terms {
                sum = vmlaq_n_s32(sum, values[j], matrix[k][j]);
            }
        }
        output[k] = sum;
    }
}

#[derive(Clone, Copy)]
enum InverseStage {
    First,
    Final(i32),
}

#[inline]
#[target_feature(enable = "neon")]
fn inverse_pass<const N: usize>(
    src: &[i32],
    dst: &mut [i32; MAX_TB],
    stage: InverseStage,
    intra_luma: bool,
) {
    match N {
        4 => inverse_pass4(src, dst, stage, intra_luma),
        8 => inverse_butterfly8(src, dst, stage),
        16 => inverse_butterfly16(src, dst, stage),
        32 => inverse_butterfly32(src, dst, stage),
        _ => unreachable!(),
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn inverse_pass4(src: &[i32], dst: &mut [i32; MAX_TB], stage: InverseStage, intra_luma: bool) {
    let x = core::array::from_fn::<_, 4, _>(|k| unsafe { vld1q_s32(src.as_ptr().add(k * 4)) });
    let output = if intra_luma {
        let c0 = vaddq_s32(x[0], x[2]);
        let c1 = vaddq_s32(x[2], x[3]);
        let c2 = vsubq_s32(x[0], x[3]);
        let c3 = vmulq_n_s32(x[1], 74);
        [
            vaddq_s32(vaddq_s32(vmulq_n_s32(c0, 29), vmulq_n_s32(c1, 55)), c3),
            vsubq_s32(vaddq_s32(vmulq_n_s32(c2, 55), c3), vmulq_n_s32(c1, 29)),
            vmulq_n_s32(vaddq_s32(vsubq_s32(x[0], x[2]), x[3]), 74),
            vsubq_s32(vaddq_s32(vmulq_n_s32(c0, 55), vmulq_n_s32(c2, 29)), c3),
        ]
    } else {
        let even: [int32x4_t; 2] = core::array::from_fn(|k| {
            vaddq_s32(vmulq_n_s32(x[0], T4[0][k]), vmulq_n_s32(x[2], T4[2][k]))
        });
        let odd: [int32x4_t; 2] = core::array::from_fn(|k| {
            vaddq_s32(vmulq_n_s32(x[1], T4[1][k]), vmulq_n_s32(x[3], T4[3][k]))
        });
        inverse_combine::<4>(&even, &odd)
    };
    store_inverse(dst, 0, &output, stage);
}

#[inline]
#[target_feature(enable = "neon")]
fn inverse_dot<const N: usize>(
    input: &[int32x4_t; N],
    matrix: &[[i32; N]; N],
    output: usize,
    first: usize,
    step: usize,
) -> int32x4_t {
    let mut sum = vdupq_n_s32(0);
    for frequency in (first..N).step_by(step) {
        sum = vmlaq_n_s32(sum, input[frequency], matrix[frequency][output]);
    }
    sum
}

#[inline]
#[target_feature(enable = "neon")]
fn store_inverse<const N: usize>(
    dst: &mut [i32; MAX_TB],
    column: usize,
    output: &[int32x4_t; N],
    stage: InverseStage,
) {
    for (tile, rows) in output.as_chunks::<4>().0.iter().enumerate() {
        let rounded = rows.map(|value| match stage {
            // First pass rounds by 7 and clamps to signed 16 bits.
            InverseStage::First => vmovl_s16(vqrshrn_n_s32::<7>(value)),
            InverseStage::Final(shift) => round_shift(value, shift),
        });
        for (offset, values) in transpose4(rounded).into_iter().enumerate() {
            // SAFETY: column and tile each select four lanes within N.
            // Both block dimensions are at most 32.
            unsafe {
                vst1q_s32(
                    dst.as_mut_ptr().add((column + offset) * N + tile * 4),
                    values,
                )
            };
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn inverse_combine<const N: usize>(even: &[int32x4_t], odd: &[int32x4_t]) -> [int32x4_t; N] {
    let mut output = [vdupq_n_s32(0); N];
    for k in 0..N / 2 {
        output[k] = vaddq_s32(even[k], odd[k]);
        output[N - 1 - k] = vsubq_s32(even[k], odd[k]);
    }
    output
}

#[target_feature(enable = "neon")]
fn inverse_butterfly8(src: &[i32], dst: &mut [i32; MAX_TB], stage: InverseStage) {
    let matrix = &T8;
    for column in (0..8).step_by(4) {
        let input: [int32x4_t; 8] =
            core::array::from_fn(|k| unsafe { vld1q_s32(src.as_ptr().add(k * 8 + column)) });
        let odd: [int32x4_t; 4] = core::array::from_fn(|k| inverse_dot(&input, matrix, k, 1, 2));
        let eo: [int32x4_t; 2] = core::array::from_fn(|k| inverse_dot(&input, matrix, k, 2, 4));
        let ee: [int32x4_t; 2] = core::array::from_fn(|k| inverse_dot(&input, matrix, k, 0, 4));
        let even = inverse_combine::<4>(&ee, &eo);
        let output = inverse_combine::<8>(&even, &odd);
        store_inverse(dst, column, &output, stage);
    }
}

#[target_feature(enable = "neon")]
fn inverse_butterfly16(src: &[i32], dst: &mut [i32; MAX_TB], stage: InverseStage) {
    let matrix = &T16;
    for column in (0..16).step_by(4) {
        let input: [int32x4_t; 16] =
            core::array::from_fn(|k| unsafe { vld1q_s32(src.as_ptr().add(k * 16 + column)) });
        let odd: [int32x4_t; 8] = core::array::from_fn(|k| inverse_dot(&input, matrix, k, 1, 2));
        let eo: [int32x4_t; 4] = core::array::from_fn(|k| inverse_dot(&input, matrix, k, 2, 4));
        let eeo: [int32x4_t; 2] = core::array::from_fn(|k| inverse_dot(&input, matrix, k, 4, 8));
        let eee: [int32x4_t; 2] = core::array::from_fn(|k| inverse_dot(&input, matrix, k, 0, 8));
        let ee = inverse_combine::<4>(&eee, &eeo);
        let even = inverse_combine::<8>(&ee, &eo);
        let output = inverse_combine::<16>(&even, &odd);
        store_inverse(dst, column, &output, stage);
    }
}

#[target_feature(enable = "neon")]
fn inverse_butterfly32(src: &[i32], dst: &mut [i32; MAX_TB], stage: InverseStage) {
    let matrix = &T32;
    for column in (0..32).step_by(4) {
        let input: [int32x4_t; 32] =
            core::array::from_fn(|k| unsafe { vld1q_s32(src.as_ptr().add(k * 32 + column)) });
        // Four adjacent outputs reuse one matrix load per odd frequency.
        let odd: [[int32x4_t; 4]; 4] = core::array::from_fn(|group| {
            let mut sum = [vdupq_n_s32(0); 4];
            for freq in (1..32).step_by(2) {
                // SAFETY: freq < 32 and each group spans four of the first 16 columns.
                let coeff = unsafe { vld1q_s32(matrix[freq].as_ptr().add(group * 4)) };
                sum[0] = vmlaq_laneq_s32::<0>(sum[0], input[freq], coeff);
                sum[1] = vmlaq_laneq_s32::<1>(sum[1], input[freq], coeff);
                sum[2] = vmlaq_laneq_s32::<2>(sum[2], input[freq], coeff);
                sum[3] = vmlaq_laneq_s32::<3>(sum[3], input[freq], coeff);
            }
            sum
        });
        let odd = odd.as_flattened();
        let eo: [int32x4_t; 8] = core::array::from_fn(|k| inverse_dot(&input, matrix, k, 2, 4));
        let eeo: [int32x4_t; 4] = core::array::from_fn(|k| inverse_dot(&input, matrix, k, 4, 8));
        let eeeo: [int32x4_t; 2] = core::array::from_fn(|k| inverse_dot(&input, matrix, k, 8, 16));
        let eeee: [int32x4_t; 2] = core::array::from_fn(|k| inverse_dot(&input, matrix, k, 0, 16));
        let eee = inverse_combine::<4>(&eeee, &eeeo);
        let ee = inverse_combine::<8>(&eee, &eeo);
        let even = inverse_combine::<16>(&ee, &eo);
        let output = inverse_combine::<32>(&even, odd);
        store_inverse(dst, column, &output, stage);
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn load_forward<const N: usize>(src: &[i32], row: usize) -> [int32x4_t; N] {
    let mut x = [vdupq_n_s32(0); N];
    for (tile, columns) in x.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        // SAFETY: the entry point checks N*N samples. The final tile ends
        // at column N, and the last group starts at row N - 4.
        let rows = core::array::from_fn(|i| unsafe {
            vld1q_s32(src.as_ptr().add((row + i) * N + tile * 4))
        });
        *columns = transpose4(rows);
    }
    x
}

#[inline]
#[target_feature(enable = "neon")]
fn transpose4([r0, r1, r2, r3]: [int32x4_t; 4]) -> [int32x4_t; 4] {
    let t0 = vtrnq_s32(r0, r1);
    let t1 = vtrnq_s32(r2, r3);
    [
        vreinterpretq_s32_s64(vtrn1q_s64(
            vreinterpretq_s64_s32(t0.0),
            vreinterpretq_s64_s32(t1.0),
        )),
        vreinterpretq_s32_s64(vtrn1q_s64(
            vreinterpretq_s64_s32(t0.1),
            vreinterpretq_s64_s32(t1.1),
        )),
        vreinterpretq_s32_s64(vtrn2q_s64(
            vreinterpretq_s64_s32(t0.0),
            vreinterpretq_s64_s32(t1.0),
        )),
        vreinterpretq_s32_s64(vtrn2q_s64(
            vreinterpretq_s64_s32(t0.1),
            vreinterpretq_s64_s32(t1.1),
        )),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rdoq_preparation_matches_scalar() {
        let coeff = [
            -32760,
            32760,
            -171,
            0,
            32768,
            -65536,
            i32::MIN,
            i32::MAX,
            1,
            -2,
            500,
            16384,
        ];
        let multipliers = [
            26214, 14564, 16384, 26214, 26214, 26214, 26214, 26214, 419424, -1, 16384, 16384,
        ];
        let weights = coeff.map(|c| if c < 0 { 1.3 } else { 0.8 });
        for q_bits in [14, 21, 27, 31] {
            for quant in [None, Some(multipliers.as_slice())] {
                for weight in [None, Some(weights.as_slice())] {
                    let mut levels = [0; 12];
                    let mut uncoded = [0.0; 12];
                    let scale = 1.0 / 1024.0;
                    // SAFETY: this test only builds with NEON available.
                    unsafe {
                        prepare_rdoq_neon(
                            &coeff,
                            quant,
                            26214,
                            q_bits,
                            scale,
                            weight,
                            &mut levels,
                            &mut uncoded,
                        );
                    }
                    for pos in 0..coeff.len() {
                        let abs = i64::from(coeff[pos]).abs();
                        let q = quant.map_or(26214, |q| i64::from(q[pos]));
                        let round = 1i64 << (q_bits - 1);
                        let level = ((abs * q + round) >> q_bits).clamp(0, i16::MAX as i64);
                        let dist = (abs * abs) as f32 * scale * weight.map_or(1.0, |w| w[pos]);
                        assert_eq!(levels[pos], level as i16);
                        assert_eq!(uncoded[pos].to_bits(), dist.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn forward_transform_neon_matches_scalar() {
        compare(false);
        compare(true);
    }

    #[test]
    fn inverse_transform_neon_matches_scalar() {
        compare_inverse(false);
        compare_inverse(true);
    }

    fn compare(intra_luma: bool) {
        let mut residual = [0i32; MAX_TB];
        for (i, value) in residual.iter_mut().enumerate() {
            *value = ((i * 127 + i / 3 * 29 + 17) as i32 & 8191) - 4095;
        }
        for bit_depth in [8, 10, 12] {
            for n in [4, 8, 16, 32] {
                let mut expected = [0i32; MAX_TB];
                let mut expected_tmp = [0i32; MAX_TB];
                let mut actual = [0i32; MAX_TB];
                let mut actual_tmp = [0i32; MAX_TB];
                unsafe {
                    crate::hevc_transform::fwd_transform_scalar(
                        &residual,
                        n,
                        bit_depth,
                        &mut expected,
                        &mut expected_tmp,
                        intra_luma,
                    );
                    fwd_transform_neon(
                        &residual,
                        n,
                        bit_depth,
                        &mut actual,
                        &mut actual_tmp,
                        intra_luma,
                    );
                }
                assert_eq!(
                    &actual[..n * n],
                    &expected[..n * n],
                    "n={n}, depth={bit_depth}"
                );
            }
        }
    }

    fn compare_inverse(intra_luma: bool) {
        let mut coefficient = [0i32; MAX_TB];
        for (i, value) in coefficient.iter_mut().enumerate() {
            *value = ((i * 509 + i / 7 * 131 + 29) as i32 & 65535) - 32768;
        }
        for bit_depth in [8, 10, 12] {
            for n in [4, 8, 16, 32] {
                let mut expected = [0i32; MAX_TB];
                let mut expected_tmp = [0i32; MAX_TB];
                let mut actual = [0i32; MAX_TB];
                let mut actual_tmp = [0i32; MAX_TB];
                unsafe {
                    crate::hevc_transform::inv_transform_scalar(
                        &coefficient,
                        n,
                        bit_depth,
                        &mut expected,
                        &mut expected_tmp,
                        intra_luma,
                    );
                    inv_transform_neon(
                        &coefficient,
                        n,
                        bit_depth,
                        &mut actual,
                        &mut actual_tmp,
                        intra_luma,
                    );
                }
                assert_eq!(
                    &actual[..n * n],
                    &expected[..n * n],
                    "n={n}, depth={bit_depth}"
                );
            }
        }
    }
}
