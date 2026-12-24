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

use core::arch::x86_64::*;

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn satd_avx2(orig: &[u16], pred: &[u16], n: usize) -> u32 {
    match n {
        4 => satd_n::<4>(orig, pred),
        8 => satd_n::<8>(orig, pred),
        16 => satd_n::<16>(orig, pred),
        32 => satd_n::<32>(orig, pred),
        _ => panic!("unsupported SATD block size {n}"),
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn satd_n<const N: usize>(orig: &[u16], pred: &[u16]) -> u32 {
    let orig = &orig[..N * N];
    let pred = &pred[..N * N];
    debug_assert!(orig.iter().all(|&v| v <= 4095));
    debug_assert!(pred.iter().all(|&v| v <= 4095));
    if N == 4 {
        // The entire tile fits in two 128-bit vectors, two rows in each.
        // SAFETY: both slices have 16 samples, at offsets 0 and 8.
        let load = |i| unsafe {
            _mm_sub_epi16(
                _mm_loadu_si128(orig.as_ptr().add(i).cast()),
                _mm_loadu_si128(pred.as_ptr().add(i).cast()),
            )
        };
        let top = load(0);
        let bottom = load(8);
        let sum = _mm_add_epi16(top, bottom);
        let diff = _mm_sub_epi16(top, bottom);
        let even = _mm_unpacklo_epi16(sum, diff);
        let odd = _mm_unpackhi_epi16(sum, diff);
        let sum = _mm_add_epi16(even, odd);
        let diff = _mm_sub_epi16(even, odd);
        let left = _mm_unpacklo_epi16(sum, diff);
        let right = _mm_unpackhi_epi16(sum, diff);
        let add = _mm_abs_epi16(_mm_add_epi16(left, right));
        let sub = _mm_abs_epi16(_mm_sub_epi16(left, right));
        let max = _mm_max_epi16(_mm_unpacklo_epi64(add, sub), _mm_unpackhi_epi64(add, sub));
        return sum_lanes(_mm_madd_epi16(max, _mm_set1_epi16(1)));
    }

    // Process four tiles at once. For 8x8, pack two bands into the low
    // and high halves. Wider blocks load four adjacent tiles directly.
    let mut total = _mm256_setzero_si256();
    let band = if N == 8 { 8 } else { 4 };
    for y in (0..N).step_by(band) {
        for x in (0..N).step_by(16) {
            let load = |src: &[u16], row: usize| {
                // SAFETY: for N == 8, rows y+row and y+row+4 have eight
                // samples each. Otherwise x+16 <= N and y+row < N.
                unsafe {
                    let p = src.as_ptr().add((y + row) * N + x);
                    if N == 8 {
                        _mm256_loadu2_m128i(p.add(4 * N).cast(), p.cast())
                    } else {
                        _mm256_loadu_si256(p.cast())
                    }
                }
            };
            let row = |i| _mm256_sub_epi16(load(orig, i), load(pred, i));
            let [a, b, c, d] = [row(0), row(1), row(2), row(3)];
            let ac = _mm256_add_epi16(a, c);
            let bd = _mm256_add_epi16(b, d);
            let ac_diff = _mm256_sub_epi16(a, c);
            let bd_diff = _mm256_sub_epi16(b, d);
            total = _mm256_add_epi32(
                total,
                finish_tiles(
                    _mm256_unpacklo_epi16(ac, ac_diff),
                    _mm256_unpacklo_epi16(bd, bd_diff),
                ),
            );
            total = _mm256_add_epi32(
                total,
                finish_tiles(
                    _mm256_unpackhi_epi16(ac, ac_diff),
                    _mm256_unpackhi_epi16(bd, bd_diff),
                ),
            );
        }
    }
    sum_lanes(_mm_add_epi32(
        _mm256_castsi256_si128(total),
        _mm256_extracti128_si256::<1>(total),
    ))
}

// Complete the vertical Hadamard while transposing. Each 128-bit half
// holds an independent 4x4 tile. The first horizontal stage is bounded by
// 8 * 4095 = 32760, so both its signed results and magnitudes fit in i16.
#[inline]
#[target_feature(enable = "avx2")]
fn finish_tiles(even: __m256i, odd: __m256i) -> __m256i {
    let sum = _mm256_add_epi16(even, odd);
    let diff = _mm256_sub_epi16(even, odd);
    let left = _mm256_unpacklo_epi16(sum, diff);
    let right = _mm256_unpackhi_epi16(sum, diff);
    let add = _mm256_abs_epi16(_mm256_add_epi16(left, right));
    let sub = _mm256_abs_epi16(_mm256_sub_epi16(left, right));
    // Fold normalization into the final butterfly, avoiding a 16-bit
    // overflow. (|a + b| + |a - b|) / 2 = max(|a|, |b|) exactly.
    let max = _mm256_max_epi16(
        _mm256_unpacklo_epi64(add, sub),
        _mm256_unpackhi_epi64(add, sub),
    );
    _mm256_madd_epi16(max, _mm256_set1_epi16(1))
}

#[inline]
#[target_feature(enable = "avx2")]
fn sum_lanes(v: __m128i) -> u32 {
    let pairs = _mm_add_epi32(v, _mm_srli_si128::<8>(v));
    _mm_cvtsi128_si32(_mm_add_epi32(pairs, _mm_srli_si128::<4>(pairs))) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn satd_avx2_maximum_intermediate() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for n in [4, 8, 16, 32] {
            // One column reaches 32760. Its paired contribution must be
            // widened before summing with the next two-column result.
            let orig: [u16; 1024] =
                std::array::from_fn(|i| if i / n % 4 < 2 || i % 2 == 0 { 4095 } else { 0 });
            let pred = orig.map(|v| 4095 - v);
            let scalar = crate::cost::satd_scalar(&orig, &pred, n);
            assert_eq!(unsafe { satd_avx2(&orig, &pred, n) }, scalar);
            assert_eq!(unsafe { satd_avx2(&pred, &orig, n) }, scalar);
        }
    }

    #[test]
    fn satd_avx2_matches_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut orig = [0u16; 1024];
        let mut pred = [0u16; 1024];
        for seed in 0..32u32 {
            let mask = [4095, 255, 1023][seed as usize % 3];
            let mut state = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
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
                let simd = unsafe { satd_avx2(&orig[..n * n], &pred[..n * n], n) };
                assert_eq!(simd, scalar, "SATD mismatch for seed={seed}, {n}x{n}");
            }
        }
    }
}
