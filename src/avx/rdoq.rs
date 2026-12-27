/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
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

/// Occupied scan positions, odd parity and presence of a level above one.
#[inline]
pub(crate) fn sign_group_sse2(block: &[i16], stride: usize, bits: &[u16; 16]) -> (u16, bool, bool) {
    assert!(stride <= 32 && block.len() >= 3 * stride + 4);
    // SAFETY: SSE2 is baseline on x86-64. Each row load reads four checked
    // samples. The unaligned table loads each read eight of its 16 entries.
    unsafe {
        let row = |y| _mm_loadl_epi64(block.as_ptr().add(y * stride).cast());
        let lo = _mm_unpacklo_epi64(row(0), row(1));
        let hi = _mm_unpacklo_epi64(row(2), row(3));
        let occupied = |v, offset| {
            _mm_andnot_si128(
                _mm_cmpeq_epi16(v, _mm_setzero_si128()),
                _mm_loadu_si128(bits.as_ptr().add(offset).cast()),
            )
        };
        let mask = _mm_or_si128(occupied(lo, 0), occupied(hi, 8));
        let mask = _mm_or_si128(mask, _mm_srli_si128::<8>(mask));
        let mask = _mm_or_si128(mask, _mm_srli_si128::<4>(mask));
        let mask = _mm_or_si128(mask, _mm_srli_si128::<2>(mask));
        let odd = _mm_movemask_epi8(_mm_slli_epi16::<15>(_mm_xor_si128(lo, hi)));
        let large = _mm_or_si128(
            _mm_cmpgt_epi16(_mm_max_epi16(lo, hi), _mm_set1_epi16(1)),
            _mm_cmplt_epi16(_mm_min_epi16(lo, hi), _mm_set1_epi16(-1)),
        );
        (
            _mm_cvtsi128_si32(mask) as u16,
            odd.count_ones() & 1 != 0,
            _mm_movemask_epi8(large) != 0,
        )
    }
}

/// Prepare independent RDOQ terms in raster order. The RDOQ loop still
/// accumulates the floating-point costs in the original reverse scan order.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(crate) fn prepare_rdoq_avx2(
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
    assert!(len.is_multiple_of(8) && levels.len() >= len && uncoded.len() >= len);
    assert!(quant.is_none_or(|q| q.len() >= len) && weights.is_none_or(|w| w.len() >= len));
    let round = 1i64 << (q_bits - 1);
    let bias = _mm256_set1_epi32(round as i32);
    let flat = _mm256_set1_epi32(flat_quant as i32);
    let shift = _mm_cvtsi32_si128(q_bits as i32);
    let high = _mm256_set1_epi32(!0x7fff);
    let factor = _mm256_set1_ps(scale);
    // SAFETY: every load and store accesses eight elements of a checked slice.
    unsafe {
        for i in (0..len).step_by(8) {
            let magnitude = _mm256_abs_epi32(_mm256_loadu_si256(coeff.as_ptr().add(i).cast()));
            let q = quant.map_or(flat, |qs| _mm256_loadu_si256(qs.as_ptr().add(i).cast()));
            // A 15-bit magnitude and multiplier keep both the integer square
            // and the biased product in signed 32 bits. Widen exceptional
            // lanes before multiplication, including abs(i32::MIN).
            if q_bits > 30 || _mm256_testz_si256(_mm256_or_si256(magnitude, q), high) == 0 {
                for j in i..i + 8 {
                    let c = i64::from(coeff[j]).abs();
                    let q = quant.map_or(i64::from(flat_quant), |qs| i64::from(qs[j]));
                    levels[j] = ((c * q + round) >> q_bits).clamp(0, i16::MAX as i64) as i16;
                    uncoded[j] = (c * c) as f32 * scale * weights.map_or(1.0, |w| w[j]);
                }
                continue;
            }
            let biased = _mm256_add_epi32(_mm256_mullo_epi32(magnitude, q), bias);
            let rounded = _mm256_srl_epi32(biased, shift);
            let packed = _mm_packs_epi32(
                _mm256_castsi256_si128(rounded),
                _mm256_extracti128_si256::<1>(rounded),
            );
            _mm_storeu_si128(levels.as_mut_ptr().add(i).cast(), packed);
            let square = _mm256_mullo_epi32(magnitude, magnitude);
            let dist = _mm256_mul_ps(_mm256_cvtepi32_ps(square), factor);
            let cost = weights.map_or(dist, |w| {
                _mm256_mul_ps(dist, _mm256_loadu_ps(w.as_ptr().add(i)))
            });
            _mm256_storeu_ps(uncoded.as_mut_ptr().add(i), cost);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_magnitudes_and_uncoded_costs_match_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        // Distinct values across the 128-bit lane boundary, followed by
        // exceptional coefficients and scaling-list multipliers.
        let coeff = [
            -32767,
            32766,
            170,
            -171,
            0,
            2,
            -550,
            8191,
            i32::MIN,
            i32::MAX,
            -32768,
            32768,
            1,
            -2,
            500,
            16384,
        ];
        let quant = [
            26214, 14564, 16384, 26214, 16384, 14564, 20560, 18396, 26214, 14564, 16384, 26214,
            419424, 419424, 16384, 16384,
        ];
        let weights = coeff.map(|c| if c < 0 { 1.3 } else { 0.8 });
        for q_bits in [12, 21, 27, 31] {
            for qs in [None, Some(quant.as_slice())] {
                for w in [None, Some(weights.as_slice())] {
                    let mut levels = [-1; 18];
                    let mut uncoded = [-1.0; 18];
                    let scale = 1.0 / 1024.0;
                    // SAFETY: AVX2 was detected above.
                    unsafe {
                        prepare_rdoq_avx2(
                            &coeff,
                            qs,
                            26214,
                            q_bits,
                            scale,
                            w,
                            &mut levels[1..],
                            &mut uncoded[1..],
                        );
                    }
                    for (i, &c) in coeff.iter().enumerate() {
                        let abs = i64::from(c).abs();
                        let q = qs.map_or(26214, |q| i64::from(q[i]));
                        let round = 1i64 << (q_bits - 1);
                        let level = ((abs * q + round) >> q_bits).min(32767);
                        let cost = (abs * abs) as f32 * scale * w.map_or(1.0, |w| w[i]);
                        assert_eq!(levels[i + 1], level as i16);
                        assert_eq!(uncoded[i + 1].to_bits(), cost.to_bits());
                    }
                    assert_eq!([levels[0], levels[17]], [-1; 2]);
                    assert_eq!([uncoded[0], uncoded[17]], [-1.0; 2]);
                }
            }
        }
    }
}
