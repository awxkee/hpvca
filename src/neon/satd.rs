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

use core::arch::aarch64::*;

#[target_feature(enable = "neon")]
pub(crate) unsafe fn satd_neon(orig: &[u16], pred: &[u16], n: usize) -> u32 {
    match n {
        4 => satd_n::<4>(orig, pred),
        8 => satd_n::<8>(orig, pred),
        16 => satd_n::<16>(orig, pred),
        32 => satd_n::<32>(orig, pred),
        _ => panic!("unsupported SATD block size {n}"),
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn difference(orig: &[u16; 8], pred: &[u16; 8]) -> int16x8_t {
    // SAFETY: both arrays hold one full vector.
    unsafe {
        vreinterpretq_s16_u16(vsubq_u16(
            vld1q_u16(orig.as_ptr()),
            vld1q_u16(pred.as_ptr()),
        ))
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn satd_n<const N: usize>(orig: &[u16], pred: &[u16]) -> u32 {
    let orig = &orig[..N * N];
    let pred = &pred[..N * N];
    debug_assert!(orig.iter().all(|&sample| sample <= 4095));
    debug_assert!(pred.iter().all(|&sample| sample <= 4095));
    let orig = orig.as_chunks::<8>().0;
    let pred = pred.as_chunks::<8>().0;

    if N == 4 {
        // Pack rows 0/1 and 2/3 together for the first vertical stage.
        let top = difference(&orig[0], &pred[0]);
        let bottom = difference(&orig[1], &pred[1]);
        let sum = vreinterpretq_s64_s16(vaddq_s16(top, bottom));
        let diff = vreinterpretq_s64_s16(vsubq_s16(top, bottom));
        let even = vreinterpretq_s16_s64(vzip1q_s64(sum, diff));
        let odd = vreinterpretq_s16_s64(vzip2q_s64(sum, diff));
        return vaddlvq_u16(finish_satd(even, odd));
    }

    let stride = N / 8;
    let mut total = vdupq_n_u32(0);
    for (o, p) in orig
        .chunks_exact(4 * stride)
        .zip(pred.chunks_exact(4 * stride))
    {
        for i in 0..stride {
            // Transform two independent 4×4 tiles in the low and high halves.
            let r0 = difference(&o[i], &p[i]);
            let r1 = difference(&o[i + stride], &p[i + stride]);
            let r2 = difference(&o[i + 2 * stride], &p[i + 2 * stride]);
            let r3 = difference(&o[i + 3 * stride], &p[i + 3 * stride]);
            let sum = finish_satd(vaddq_s16(r0, r2), vaddq_s16(r1, r3));
            let diff = finish_satd(vsubq_s16(r0, r2), vsubq_s16(r1, r3));
            // Each lane is at most 2 × 32760, so widen after the addition.
            total = vpadalq_u16(total, vaddq_u16(sum, diff));
        }
    }
    vaddvq_u32(total)
}

#[inline]
#[target_feature(enable = "neon")]
fn finish_satd(even: int16x8_t, odd: int16x8_t) -> uint16x8_t {
    // Finish the vertical Hadamard, then align columns (0, 1) with (2, 3)
    // for the first horizontal butterfly. Its outputs still fit in i16
    // for 12-bit samples (8 × 4095 = 32760).
    let sum = vreinterpretq_s32_s16(vaddq_s16(even, odd));
    let diff = vreinterpretq_s32_s16(vsubq_s16(even, odd));
    let left = vreinterpretq_s16_s32(vtrn1q_s32(sum, diff));
    let right = vreinterpretq_s16_s32(vtrn2q_s32(sum, diff));
    let add = vabsq_s16(vaddq_s16(left, right));
    let sub = vabdq_s16(left, right);

    // Fold the final butterfly and SATD normalization together. Each pair
    // contributes (|a + b| + |a - b|) / 2 = max(|a|, |b|) exactly.
    vreinterpretq_u16_s16(vpmaxq_s16(add, sub))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn satd_neon_maximum_lane_sum() {
        // The even columns maximize the vertical sum and the odd columns
        // maximize the difference. One lane reaches 65520 before widening.
        for n in [4, 8, 16, 32] {
            let orig: [u16; 1024] =
                std::array::from_fn(|i| if i / n % 4 < 2 || i % 2 == 0 { 4095 } else { 0 });
            let pred = orig.map(|v| 4095 - v);
            let scalar = crate::cost::satd_scalar(&orig, &pred, n);
            assert_eq!(unsafe { satd_neon(&orig, &pred, n) }, scalar);
            assert_eq!(unsafe { satd_neon(&pred, &orig, n) }, scalar);
        }
    }

    #[test]
    fn satd_neon_matches_scalar() {
        let mut orig = [0u16; 1024];
        let mut pred = [0u16; 1024];
        for seed in 0..32u32 {
            let mut state = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
            let mask = [4095, 255, 1023][seed as usize % 3];
            for (index, (orig, pred)) in orig.iter_mut().zip(&mut pred).enumerate() {
                state = state.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
                *orig = if seed == 0 {
                    4095
                } else {
                    ((state >> 16) & mask) as u16
                };
                state ^= (index as u32).wrapping_mul(277_803_737);
                *pred = if seed == 0 {
                    0
                } else {
                    ((state >> 12) & mask) as u16
                };
            }
            for n in [4, 8, 16, 32] {
                let scalar = crate::cost::satd_scalar(&orig[..n * n], &pred[..n * n], n);
                let simd = unsafe { satd_neon(&orig[..n * n], &pred[..n * n], n) };
                assert_eq!(simd, scalar, "SATD mismatch for seed={seed}, {n}x{n}");
            }
        }
    }
}
