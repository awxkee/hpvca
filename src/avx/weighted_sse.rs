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

use crate::cost::{DCT4, DISTORTION_WEIGHTS};
use core::arch::x86_64::*;

#[target_feature(enable = "avx2,fma")]
pub(crate) fn weighted_sse_avx2_fma(h: usize, w: usize, err: impl Fn(usize, usize) -> i32) -> f32 {
    if w == 4 {
        // A single tile across, including the tall 4:2:2 chroma case.
        // Zero the high half without evaluating any out-of-block errors.
        let row =
            |r, _, _| _mm256_setr_epi32(err(r, 0), err(r, 1), err(r, 2), err(r, 3), 0, 0, 0, 0);
        return match h {
            4 => weighted_sse_impl(4, 4, row),
            8 => weighted_sse_impl(8, 4, row),
            _ => weighted_sse_impl(h, 4, row),
        };
    }
    weighted_sse_impl(h, w, |r, c0, columns| {
        let row = std::array::from_fn::<_, 8, _>(|j| {
            if j < 4 || columns == 8 {
                err(r, c0 + j)
            } else {
                0
            }
        });
        // SAFETY: the row has exactly eight i32 elements.
        unsafe { _mm256_loadu_si256(row.as_ptr().cast()) }
    })
}

/// Contiguous samples can be loaded and widened a row at a time.
/// Keep the very same DCT, lane assignment and accumulation order.
#[target_feature(enable = "avx2,fma")]
pub(crate) fn block_sse_avx2_fma(orig: &[u16], rec: &[u16], n: usize) -> f32 {
    if n == 4 {
        let orig = &orig[..16];
        let rec = &rec[..16];
        return weighted_sse_impl(4, 4, |r, _, _| {
            let load = |src: &[u16]| {
                // SAFETY: four rows of four samples. The upper lanes
                // read as zeros, as for the last tile of a narrow region.
                let v = unsafe { _mm_loadl_epi64(src.as_ptr().add(4 * r).cast()) };
                _mm256_cvtepu16_epi32(v)
            };
            _mm256_sub_epi32(load(orig), load(rec))
        });
    }
    plane_sse_avx2_fma(orig, rec, n, n)
}

/// Full-width loads for the larger blocks, including split CUs whose
/// reconstruction is read back from the strided picture.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) fn plane_sse_avx2_fma(orig: &[u16], rec: &[u16], stride: usize, n: usize) -> f32 {
    assert!(matches!(n, 8 | 16 | 32 | 64));
    assert!(orig.len() >= n * n);
    assert!(rec.len() >= n && stride.saturating_mul(n - 1) <= rec.len() - n);
    weighted_sse_impl(n, n, |r, c, _| {
        let load = |src: &[u16], pitch: usize| {
            // SAFETY: both final rows have at least n samples and c + 8 <= n.
            let v = unsafe { _mm_loadu_si128(src.as_ptr().add(r * pitch + c).cast()) };
            _mm256_cvtepu16_epi32(v)
        };
        _mm256_sub_epi32(load(orig, n), load(rec, stride))
    })
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn weighted_sse_impl(h: usize, w: usize, errors: impl Fn(usize, usize, usize) -> __m256i) -> f32 {
    debug_assert!(h.is_multiple_of(4) && w.is_multiple_of(4));
    let basis: [__m256; 4] = std::array::from_fn(|j| {
        let column = std::array::from_fn::<_, 8, _>(|k| DCT4[k % 4][j]);
        unsafe { _mm256_loadu_ps(column.as_ptr()) }
    });
    let weights: [__m256; 4] = std::array::from_fn(|k| {
        let row = unsafe { _mm_loadu_ps(DISTORTION_WEIGHTS[k].as_ptr()) };
        _mm256_broadcast_ps(&row)
    });

    let mut total = [_mm256_setzero_ps(); 4];
    for r0 in (0..h).step_by(4) {
        // Each 128-bit half processes an independent 4×4 tile. The
        // final tile of widths 4, 12, ... uses only the low half.
        for c0 in (0..w).step_by(8) {
            let columns = (w - c0).min(8);
            let rows: [__m256; 4] =
                std::array::from_fn(|i| _mm256_cvtepi32_ps(errors(r0 + i, c0, columns)));
            for k in 0..4 {
                let mut t = _mm256_mul_ps(rows[0], _mm256_set1_ps(DCT4[k][0]));
                for (i, row) in rows.iter().enumerate().skip(1) {
                    t = _mm256_fmadd_ps(*row, _mm256_set1_ps(DCT4[k][i]), t);
                }
                let mut c = _mm256_mul_ps(basis[0], _mm256_shuffle_ps::<0x00>(t, t));
                c = _mm256_fmadd_ps(basis[1], _mm256_shuffle_ps::<0x55>(t, t), c);
                c = _mm256_fmadd_ps(basis[2], _mm256_shuffle_ps::<0xaa>(t, t), c);
                c = _mm256_fmadd_ps(basis[3], _mm256_shuffle_ps::<0xff>(t, t), c);
                total[k] = _mm256_fmadd_ps(_mm256_mul_ps(weights[k], c), c, total[k]);
            }
        }
    }
    let sum = _mm256_add_ps(
        _mm256_add_ps(total[0], total[1]),
        _mm256_add_ps(total[2], total[3]),
    );
    let sum = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps::<1>(sum));
    let shuf = _mm_movehdup_ps(sum);
    let pairs = _mm_add_ps(sum, shuf);
    let high = _mm_movehl_ps(shuf, pairs);
    _mm_cvtss_f32(_mm_add_ss(pairs, high))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_column_distortion_matches_zero_padded_avx2_bits() {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
            return;
        }
        let rows = core::array::from_fn::<_, 16, _>(|r| {
            core::array::from_fn::<_, 4, _>(|c| ((19 * r + 71 * c) % 257) as i32 - 128)
        });
        for h in [4, 8, 16] {
            // SAFETY: both features were checked above.
            let (narrow, padded) = unsafe {
                (
                    weighted_sse_avx2_fma(h, 4, |r, c| rows[r][c]),
                    weighted_sse_avx2_fma(h, 8, |r, c| if c < 4 { rows[r][c] } else { 0 }),
                )
            };
            assert_eq!(narrow.to_bits(), padded.to_bits());
        }
    }

    #[test]
    fn contiguous_distortion_matches_generic_avx2_bits() {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
            return;
        }
        for n in [4, 8, 16, 32, 64] {
            // Offset both slices and leave no extra samples after the last row.
            let mut orig = vec![0u16; n * n + 1];
            let mut rec = vec![0u16; n * n + 3];
            let orig = &mut orig[1..];
            let rec = &mut rec[3..];
            for max in [255, 1023, 4095, u16::MAX] {
                for i in 0..n * n {
                    orig[i] = (i * 2039 + 17) as u16 & max;
                    rec[i] = (i * 1487 + 59) as u16 & max;
                }
                // SAFETY: both features were checked above.
                let (expected, actual) = unsafe {
                    let reference = weighted_sse_avx2_fma(n, n, |r, c| {
                        i32::from(orig[r * n + c]) - i32::from(rec[r * n + c])
                    });
                    (reference, block_sse_avx2_fma(orig, rec, n))
                };
                assert_eq!(expected.to_bits(), actual.to_bits(), "{n}x{n}, max {max}");
                if n >= 8 {
                    let stride = n + 5;
                    let mut plane = vec![0; stride * (n - 1) + n];
                    for (src, dst) in rec.chunks_exact(n).zip(plane.chunks_mut(stride)) {
                        dst[..n].copy_from_slice(src);
                    }
                    // SAFETY: both features were checked above.
                    let strided = unsafe { plane_sse_avx2_fma(orig, &plane, stride, n) };
                    assert_eq!(expected.to_bits(), strided.to_bits(), "stride {stride}");
                }
            }
        }
    }
}
