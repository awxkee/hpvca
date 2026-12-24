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
use core::arch::x86_64::*;

#[target_feature(enable = "avx2")]
pub(crate) fn fwd_transform_avx2(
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

#[target_feature(enable = "avx2")]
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

    // Each pass transposes on load, restoring raster order after two passes.
    if N == 4 {
        let first = forward_pass4(load4(res), shift1, intra_luma);
        let output = forward_pass4(first, shift2, intra_luma);
        store4(out, output);
    } else {
        forward_butterfly8(res, tmp, matrix, shift1);
        forward_butterfly8(tmp, out, matrix, shift2);
    }
}

#[target_feature(enable = "avx2")]
pub(crate) fn inv_transform_avx2(
    coeff: &[i32],
    n: usize,
    bit_depth: u8,
    out: &mut [i32; MAX_TB],
    tmp: &mut [i32; MAX_TB],
    intra_luma: bool,
) {
    assert!(matches!(n, 4 | 8 | 16 | 32));
    assert!(coeff.len() >= n * n);
    debug_assert!(coeff[..n * n].iter().all(|&v| i16::try_from(v).is_ok()));
    let shift = 20 - bit_depth as i32;
    match n {
        4 => {
            let first = inverse_pass4(load4(coeff), 7, true, intra_luma);
            let output = inverse_pass4(first, shift, false, intra_luma);
            store4(out, output);
        }
        8 => inverse_block(coeff, out, tmp, &T8, shift),
        16 => inverse_block(coeff, out, tmp, &T16, shift),
        32 => inverse_block(coeff, out, tmp, &T32, shift),
        _ => unreachable!(),
    }
}

#[target_feature(enable = "avx2")]
fn inverse_block<const N: usize>(
    coeff: &[i32],
    out: &mut [i32; MAX_TB],
    tmp: &mut [i32; MAX_TB],
    matrix: &[[i32; N]; N],
    shift: i32,
) {
    // The inverse transforms columns first, transposing on store.
    inverse_pass(coeff, tmp, matrix, 7, true);
    inverse_pass(tmp, out, matrix, shift, false);
}

#[inline]
#[target_feature(enable = "avx2")]
fn round_shift4(value: __m128i, shift: i32) -> __m128i {
    if shift > 0 {
        _mm_sra_epi32(
            _mm_add_epi32(value, _mm_set1_epi32(1 << (shift - 1))),
            _mm_cvtsi32_si128(shift),
        )
    } else {
        value
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn round_shift8(value: __m256i, shift: i32) -> __m256i {
    if shift > 0 {
        _mm256_sra_epi32(
            _mm256_add_epi32(value, _mm256_set1_epi32(1 << (shift - 1))),
            _mm_cvtsi32_si128(shift),
        )
    } else {
        value
    }
}

#[target_feature(enable = "avx2")]
fn forward_pass4(src: [__m128i; 4], shift: i32, intra_luma: bool) -> [__m128i; 4] {
    let x = transpose4(src);
    let mut output = [_mm_setzero_si128(); 4];
    if intra_luma {
        let c0 = _mm_add_epi32(x[0], x[3]);
        let c1 = _mm_add_epi32(x[1], x[3]);
        let c2 = _mm_sub_epi32(x[0], x[1]);
        let c3 = _mm_mullo_epi32(x[2], _mm_set1_epi32(74));
        output[0] = _mm_add_epi32(
            _mm_add_epi32(
                _mm_mullo_epi32(c0, _mm_set1_epi32(29)),
                _mm_mullo_epi32(c1, _mm_set1_epi32(55)),
            ),
            c3,
        );
        output[1] = _mm_mullo_epi32(
            _mm_sub_epi32(_mm_add_epi32(x[0], x[1]), x[3]),
            _mm_set1_epi32(74),
        );
        output[2] = _mm_sub_epi32(
            _mm_add_epi32(
                _mm_mullo_epi32(c2, _mm_set1_epi32(29)),
                _mm_mullo_epi32(c0, _mm_set1_epi32(55)),
            ),
            c3,
        );
        output[3] = _mm_add_epi32(
            _mm_sub_epi32(
                _mm_mullo_epi32(c2, _mm_set1_epi32(55)),
                _mm_mullo_epi32(c1, _mm_set1_epi32(29)),
            ),
            c3,
        );
    } else {
        let even = [_mm_add_epi32(x[0], x[3]), _mm_add_epi32(x[1], x[2])];
        let odd = [_mm_sub_epi32(x[0], x[3]), _mm_sub_epi32(x[1], x[2])];
        for k in [0usize, 2] {
            for j in 0..2 {
                output[k] = _mm_add_epi32(
                    output[k],
                    _mm_mullo_epi32(even[j], _mm_set1_epi32(T4[k][j])),
                );
            }
        }
        for k in [1usize, 3] {
            for j in 0..2 {
                output[k] =
                    _mm_add_epi32(output[k], _mm_mullo_epi32(odd[j], _mm_set1_epi32(T4[k][j])));
            }
        }
    }
    output.map(|x| round_shift4(x, shift))
}

#[target_feature(enable = "avx2")]
fn forward_butterfly8<const N: usize>(
    src: &[i32],
    dst: &mut [i32; MAX_TB],
    matrix: &[[i32; N]; N],
    shift: i32,
) {
    let mut e = [_mm256_setzero_si256(); 16];
    let mut o = [_mm256_setzero_si256(); 16];
    let mut ee = [_mm256_setzero_si256(); 8];
    let mut eo = [_mm256_setzero_si256(); 8];
    let mut eee = [_mm256_setzero_si256(); 4];
    let mut eeo = [_mm256_setzero_si256(); 4];
    let mut eeee = [_mm256_setzero_si256(); 2];
    let mut eeeo = [_mm256_setzero_si256(); 2];

    for row in (0..N).step_by(8) {
        let mut x = [_mm256_setzero_si256(); N];
        for (tile, columns) in x.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            // SAFETY: each tile covers eight rows and eight columns within
            // the complete N by N block checked at the entry point.
            let rows = core::array::from_fn(|i| unsafe {
                _mm256_loadu_si256(src.as_ptr().add((row + i) * N + tile * 8).cast())
            });
            *columns = transpose8(rows);
        }
        for k in 0..N / 2 {
            e[k] = _mm256_add_epi32(x[k], x[N - 1 - k]);
            o[k] = _mm256_sub_epi32(x[k], x[N - 1 - k]);
        }
        for k in 0..N / 4 {
            ee[k] = _mm256_add_epi32(e[k], e[N / 2 - 1 - k]);
            eo[k] = _mm256_sub_epi32(e[k], e[N / 2 - 1 - k]);
        }
        if N >= 16 {
            for k in 0..N / 8 {
                eee[k] = _mm256_add_epi32(ee[k], ee[N / 4 - 1 - k]);
                eeo[k] = _mm256_sub_epi32(ee[k], ee[N / 4 - 1 - k]);
            }
        }
        if N == 32 {
            for k in 0..2 {
                eeee[k] = _mm256_add_epi32(eee[k], eee[3 - k]);
                eeeo[k] = _mm256_sub_epi32(eee[k], eee[3 - k]);
            }
        }
        let mut output = [_mm256_setzero_si256(); N];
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
        for (k, value) in output.into_iter().enumerate() {
            // SAFETY: one eight-column group within row k.
            unsafe {
                _mm256_storeu_si256(
                    dst.as_mut_ptr().add(k * N + row).cast(),
                    round_shift8(value, shift),
                )
            };
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn accumulate_frequencies<const N: usize>(
    output: &mut [__m256i; N],
    values: &[__m256i],
    matrix: &[[i32; N]; N],
    first: usize,
    step: usize,
    terms: usize,
) {
    for k in (first..N).step_by(step) {
        let mut sum = _mm256_setzero_si256();
        for j in 0..terms {
            sum = _mm256_add_epi32(
                sum,
                _mm256_mullo_epi32(values[j], _mm256_set1_epi32(matrix[k][j])),
            );
        }
        output[k] = sum;
    }
}

#[target_feature(enable = "avx2")]
fn inverse_pass4(x: [__m128i; 4], shift: i32, clip: bool, intra_luma: bool) -> [__m128i; 4] {
    let output = if intra_luma {
        let c0 = _mm_add_epi32(x[0], x[2]);
        let c1 = _mm_add_epi32(x[2], x[3]);
        let c2 = _mm_sub_epi32(x[0], x[3]);
        let c3 = _mm_mullo_epi32(x[1], _mm_set1_epi32(74));
        [
            _mm_add_epi32(
                _mm_add_epi32(
                    _mm_mullo_epi32(c0, _mm_set1_epi32(29)),
                    _mm_mullo_epi32(c1, _mm_set1_epi32(55)),
                ),
                c3,
            ),
            _mm_sub_epi32(
                _mm_add_epi32(_mm_mullo_epi32(c2, _mm_set1_epi32(55)), c3),
                _mm_mullo_epi32(c1, _mm_set1_epi32(29)),
            ),
            _mm_mullo_epi32(
                _mm_add_epi32(_mm_sub_epi32(x[0], x[2]), x[3]),
                _mm_set1_epi32(74),
            ),
            _mm_sub_epi32(
                _mm_add_epi32(
                    _mm_mullo_epi32(c0, _mm_set1_epi32(55)),
                    _mm_mullo_epi32(c2, _mm_set1_epi32(29)),
                ),
                c3,
            ),
        ]
    } else {
        let even: [__m128i; 2] = core::array::from_fn(|k| {
            _mm_add_epi32(
                _mm_mullo_epi32(x[0], _mm_set1_epi32(T4[0][k])),
                _mm_mullo_epi32(x[2], _mm_set1_epi32(T4[2][k])),
            )
        });
        let odd: [__m128i; 2] = core::array::from_fn(|k| {
            _mm_add_epi32(
                _mm_mullo_epi32(x[1], _mm_set1_epi32(T4[1][k])),
                _mm_mullo_epi32(x[3], _mm_set1_epi32(T4[3][k])),
            )
        });
        [
            _mm_add_epi32(even[0], odd[0]),
            _mm_add_epi32(even[1], odd[1]),
            _mm_sub_epi32(even[1], odd[1]),
            _mm_sub_epi32(even[0], odd[0]),
        ]
    };
    transpose4(output.map(|value| {
        let result = round_shift4(value, shift);
        if clip {
            _mm_min_epi32(
                _mm_max_epi32(result, _mm_set1_epi32(-32768)),
                _mm_set1_epi32(32767),
            )
        } else {
            result
        }
    }))
}

#[inline]
const fn pack_pair(a: i32, b: i32) -> i32 {
    (a & 0xffff) | (b << 16)
}

#[target_feature(enable = "avx2")]
fn inverse_pass<const N: usize>(
    src: &[i32],
    dst: &mut [i32; MAX_TB],
    matrix: &[[i32; N]; N],
    shift: i32,
    clip: bool,
) {
    for col in (0..N).step_by(8) {
        // SAFETY: each load is eight adjacent columns inside an N-sample row.
        let x: [__m256i; N] = core::array::from_fn(|k| unsafe {
            _mm256_loadu_si256(src.as_ptr().add(k * N + col).cast())
        });
        let eo = inverse_dot::<N, 2>(&x, matrix, N / 4, N / 2);
        let ee = inverse_dot::<N, 2>(&x, matrix, 0, N / 2);
        let even4 = inverse_combine::<4>(&ee, &eo);
        let odd8 = inverse_dot::<N, 4>(&x, matrix, N / 8, N / 4);
        let even8 = inverse_combine::<8>(&even4, &odd8);
        if N == 8 {
            store_inverse(dst, col, &even8, shift, clip);
            continue;
        }
        let odd16 = inverse_dot::<N, 8>(&x, matrix, N / 16, N / 8);
        let even16 = inverse_combine::<16>(&even8, &odd16);
        if N == 16 {
            store_inverse(dst, col, &even16, shift, clip);
            continue;
        }
        let odd32 = inverse_dot::<N, 16>(&x, matrix, 1, 2);
        let full = inverse_combine::<32>(&even16, &odd32);
        store_inverse(dst, col, &full, shift, clip);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn inverse_dot<const N: usize, const M: usize>(
    x: &[__m256i; N],
    matrix: &[[i32; N]; N],
    first: usize,
    step: usize,
) -> [__m256i; M] {
    let mut result = [_mm256_setzero_si256(); M];
    // For the short 8-point butterfly, separate products are cheaper
    // than interleaving the rows and broadcasting pairs of coefficients.
    if N == 8 {
        for j in 0..M {
            let k = first + j * step;
            for i in 0..M {
                result[i] = _mm256_add_epi32(
                    result[i],
                    _mm256_mullo_epi32(x[k], _mm256_set1_epi32(matrix[k][i])),
                );
            }
        }
        return result;
    }
    // On larger blocks use VPMADDWD to multiply two frequencies at a
    // time. The dequantized input and the clipped intermediate are both
    // signed 16-bit. Each lane accumulates its dot product in 32 bits.
    let interleave = _mm256_setr_epi8(
        0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12,
        13, 6, 7, 14, 15,
    );
    if M == 16 {
        debug_assert_eq!((N, first, step), (32, 1, 2));
        // Only the 32-point odd part is large enough to keep a loop.
        // Arrange its weights as prepacked pairs, one row per output.
        static ODD32: [[i32; 8]; 16] = {
            let mut table = [[0; 8]; 16];
            let mut i = 0;
            while i < 16 {
                let mut j = 0;
                while j < 8 {
                    table[i][j] = pack_pair(T32[4 * j + 1][i], T32[4 * j + 3][i]);
                    j += 1;
                }
                i += 1;
            }
            table
        };
        let pairs: [__m256i; 8] = core::array::from_fn(|j| {
            _mm256_shuffle_epi8(_mm256_packs_epi32(x[4 * j + 1], x[4 * j + 3]), interleave)
        });
        for (acc, row) in result.iter_mut().zip(&ODD32) {
            let mut sum = _mm256_setzero_si256();
            for j in 0..8 {
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs[j], _mm256_set1_epi32(row[j])));
            }
            *acc = sum;
        }
        return result;
    }
    for j in (0..M).step_by(2) {
        let k = first + j * step;
        let pairs = _mm256_shuffle_epi8(_mm256_packs_epi32(x[k], x[k + step]), interleave);
        for (i, acc) in result.iter_mut().enumerate() {
            let weight = _mm256_set1_epi32(pack_pair(matrix[k][i], matrix[k + step][i]));
            *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(pairs, weight));
        }
    }
    result
}

#[inline]
#[target_feature(enable = "avx2")]
fn inverse_combine<const N: usize>(even: &[__m256i], odd: &[__m256i]) -> [__m256i; N] {
    let mut out = [_mm256_setzero_si256(); N];
    for k in 0..N / 2 {
        out[k] = _mm256_add_epi32(even[k], odd[k]);
        out[N - k - 1] = _mm256_sub_epi32(even[k], odd[k]);
    }
    out
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_inverse<const N: usize>(
    dst: &mut [i32; MAX_TB],
    col: usize,
    output: &[__m256i; N],
    shift: i32,
    clip: bool,
) {
    for (tile, rows) in output.as_chunks::<8>().0.iter().enumerate() {
        let rows = rows.map(|v| {
            let rounded = round_shift8(v, shift);
            // For N > 8 the second-pass packs perform the clip.
            if clip && N == 8 {
                _mm256_min_epi32(
                    _mm256_max_epi32(rounded, _mm256_set1_epi32(-32768)),
                    _mm256_set1_epi32(32767),
                )
            } else {
                rounded
            }
        });
        for (i, value) in transpose8(rows).into_iter().enumerate() {
            // SAFETY: col and tile each select eight lanes within N.
            unsafe {
                _mm256_storeu_si256(dst.as_mut_ptr().add((col + i) * N + tile * 8).cast(), value)
            };
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load4(src: &[i32]) -> [__m128i; 4] {
    // SAFETY: the entry point checked all 16 samples.
    core::array::from_fn(|k| unsafe { _mm_loadu_si128(src.as_ptr().add(k * 4).cast()) })
}

#[inline]
#[target_feature(enable = "avx2")]
fn store4(dst: &mut [i32; MAX_TB], x: [__m128i; 4]) {
    for (i, row) in x.into_iter().enumerate() {
        // SAFETY: the first 16 samples are within the output block.
        unsafe { _mm_storeu_si128(dst.as_mut_ptr().add(i * 4).cast(), row) };
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn transpose4([a, b, c, d]: [__m128i; 4]) -> [__m128i; 4] {
    let ab0 = _mm_unpacklo_epi32(a, b);
    let ab1 = _mm_unpackhi_epi32(a, b);
    let cd0 = _mm_unpacklo_epi32(c, d);
    let cd1 = _mm_unpackhi_epi32(c, d);
    [
        _mm_unpacklo_epi64(ab0, cd0),
        _mm_unpackhi_epi64(ab0, cd0),
        _mm_unpacklo_epi64(ab1, cd1),
        _mm_unpackhi_epi64(ab1, cd1),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn transpose8(x: [__m256i; 8]) -> [__m256i; 8] {
    // Interleave 32-bit pairs, then 64-bit pairs inside each half. The
    // final 128-bit shuffle brings together the first and last four rows.
    let mut t = [_mm256_setzero_si256(); 8];
    let mut u = [_mm256_setzero_si256(); 8];
    for i in [0, 2, 4, 6] {
        t[i] = _mm256_unpacklo_epi32(x[i], x[i + 1]);
        t[i + 1] = _mm256_unpackhi_epi32(x[i], x[i + 1]);
    }
    for i in [0, 4] {
        u[i] = _mm256_unpacklo_epi64(t[i], t[i + 2]);
        u[i + 1] = _mm256_unpackhi_epi64(t[i], t[i + 2]);
        u[i + 2] = _mm256_unpacklo_epi64(t[i + 1], t[i + 3]);
        u[i + 3] = _mm256_unpackhi_epi64(t[i + 1], t[i + 3]);
    }
    let mut cols = [_mm256_setzero_si256(); 8];
    for i in 0..4 {
        cols[i] = _mm256_permute2x128_si256::<0x20>(u[i], u[i + 4]);
        cols[i + 4] = _mm256_permute2x128_si256::<0x31>(u[i], u[i + 4]);
    }
    cols
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_transform_avx2_matches_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        compare(false);
        compare(true);
    }

    #[test]
    fn inverse_transform_avx2_matches_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        compare_inverse(false);
        compare_inverse(true);
    }

    #[test]
    fn inverse_packed_rows_clip_between_passes() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for n in [16, 32] {
            let mut coefficients = [0; MAX_TB];
            // The first two columns exceed opposite ends of the signed
            // 16-bit range after the first pass. Vary the remaining columns
            // to check the pairing and transposition of the clipped rows.
            for (i, c) in coefficients[..n * n].iter_mut().enumerate() {
                let (row, col) = (i / n, i % n);
                *c = match col {
                    0 => 32767,
                    1 => -32768,
                    _ if row & col == 0 => 32767,
                    _ if row & col == 1 => -32768,
                    _ => 0,
                };
            }
            for depth in [8, 10, 12] {
                check_inverse(&coefficients[..n * n], n, depth, false);
            }
        }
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
                    fwd_transform_avx2(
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
                check_inverse(&coefficient[..n * n], n, bit_depth, intra_luma);
            }
        }
    }

    fn check_inverse(coefficient: &[i32], n: usize, bit_depth: u8, intra_luma: bool) {
        let mut expected = [i32::MAX; MAX_TB];
        let mut actual = [i32::MAX; MAX_TB];
        let mut tmp = [0i32; MAX_TB];
        crate::hevc_transform::inv_transform_scalar(
            coefficient,
            n,
            bit_depth,
            &mut expected,
            &mut tmp,
            intra_luma,
        );
        // SAFETY: both callers check AVX2 support and pass exactly n*n coefficients.
        unsafe {
            inv_transform_avx2(coefficient, n, bit_depth, &mut actual, &mut tmp, intra_luma);
        }
        assert_eq!(actual, expected, "n={n}, depth={bit_depth}");
    }
}
