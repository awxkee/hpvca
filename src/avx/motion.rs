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
//! AVX2 and SSE4.1 kernels for inter prediction: fractional-sample interpolation and
//! the sum of absolute differences. They compute exactly what the scalar
//! code in [`crate::motion`] does; the tests there hold them to it.

use crate::motion::{MID_OFFSET, Rounding, Weight};
use core::arch::x86_64::*;

/// `Σ taps[i] · base[i · step ..][lane]` for eight lanes: one FIR output
/// group, horizontal with `step` 1 or vertical with `step` the row stride.
/// Samples are at most 12 bits and intermediates fit 16, so both are read as
/// `i16`; taps are taken in pairs through `pmaddwd`. `N` is even.
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn dot<const N: usize>(
    base: *const i16,
    step: usize,
    taps: &[i16; N],
) -> (__m128i, __m128i) {
    let mut lo = _mm_setzero_si128();
    let mut hi = _mm_setzero_si128();
    for i in (0..N).step_by(2) {
        // SAFETY: the caller guarantees eight readable samples at every tap.
        let (a, b) = unsafe {
            (
                _mm_loadu_si128(base.add(i * step).cast()),
                _mm_loadu_si128(base.add((i + 1) * step).cast()),
            )
        };
        let pair = _mm_set1_epi32((i32::from(taps[i + 1]) << 16) | i32::from(taps[i] as u16));
        lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(a, b), pair));
        hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(a, b), pair));
    }
    (lo, hi)
}

/// The rounding that turns filter sums into samples (weighted) or into the
/// intermediates of bi-prediction.
struct Finish {
    intermediate: bool,
    /// Right shift bringing a filter sum to the 14-bit intermediate.
    pre: __m128i,
    weight: __m128i,
    round: __m128i,
    /// `log2_denom + 14 − bit_depth`.
    post: __m128i,
    offset: __m128i,
    max: __m128i,
}

impl Finish {
    #[inline]
    #[target_feature(enable = "sse4.1")]
    fn new(pre_shift: u32, bit_depth: u8, rounding: Rounding) -> Self {
        let (weight, intermediate) = match rounding {
            Rounding::Samples(weight) => (weight, false),
            Rounding::Intermediate => (Weight::UNIT, true),
        };
        let log2_wd = weight.log2_denom + 14 - u32::from(bit_depth);
        Finish {
            intermediate,
            pre: _mm_cvtsi32_si128(pre_shift as i32),
            weight: _mm_set1_epi32(weight.w),
            round: _mm_set1_epi32(1 << (log2_wd - 1)),
            post: _mm_cvtsi32_si128(log2_wd as i32),
            offset: _mm_set1_epi32(weight.offset),
            max: _mm_set1_epi32((1 << bit_depth) - 1),
        }
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    fn half(&self, sum: __m128i) -> __m128i {
        let v = _mm_sra_epi32(sum, self.pre);
        let v = _mm_add_epi32(_mm_mullo_epi32(v, self.weight), self.round);
        let v = _mm_add_epi32(_mm_sra_epi32(v, self.post), self.offset);
        _mm_min_epi32(_mm_max_epi32(v, _mm_setzero_si128()), self.max)
    }

    /// Finish eight sums and store the first `lanes` (8 or 4) at `dst`.
    #[inline]
    #[target_feature(enable = "sse4.1")]
    unsafe fn store(&self, sums: (__m128i, __m128i), dst: *mut u16, lanes: usize) {
        let packed = if self.intermediate {
            // `i16` bit patterns; the values fit, so the pack never saturates.
            let offset = _mm_set1_epi32(MID_OFFSET);
            _mm_packs_epi32(
                _mm_sub_epi32(_mm_sra_epi32(sums.0, self.pre), offset),
                _mm_sub_epi32(_mm_sra_epi32(sums.1, self.pre), offset),
            )
        } else {
            _mm_packus_epi32(self.half(sums.0), self.half(sums.1))
        };
        // SAFETY: the caller guarantees `lanes` writable samples at `dst`.
        unsafe {
            if lanes >= 8 {
                _mm_storeu_si128(dst.cast(), packed);
            } else {
                _mm_storel_epi64(dst.cast(), packed);
            }
        }
    }
}

/// Filter the fetched `window` (row stride `ww`) into `out` (stride `w`):
/// the SIMD form of `motion::filter_scalar`, for at least one fractional
/// direction.
///
/// # Safety
///
/// SSE4.1 is available, `w` is a multiple of 4, `out` holds `w · h` samples,
/// and `window` holds the block with its filter margins at row stride `stride`,
/// plus four readable samples after the block if `w` is not a multiple of 8.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse4.1")]
pub(crate) fn interpolate_sse41<const N: usize>(
    window: &[u16],
    stride: usize,
    horizontal: Option<&[i32; N]>,
    vertical: Option<&[i32; N]>,
    w: usize,
    h: usize,
    bit_depth: u8,
    rounding: Rounding,
    out: &mut [u16],
    rows: &mut Vec<i16>,
) {
    debug_assert!(w.is_multiple_of(4) && out.len() >= w * h && N.is_multiple_of(2));
    let narrow = |f: &[i32; N]| -> [i16; N] { f.map(|tap| tap as i16) };
    let shift1 = u32::from(bit_depth) - 8;
    let win = window.as_ptr().cast::<i16>();
    let dst = out.as_mut_ptr();
    // SAFETY: every load stays within the window and its padding, every
    // store within `out` (partial at a row's 4-sample tail) or within `rows`
    // and its padding.
    unsafe {
        match (horizontal.map(narrow), vertical.map(narrow)) {
            (Some(fh), None) => {
                let finish = Finish::new(shift1, bit_depth, rounding);
                for r in 0..h {
                    for c in (0..w).step_by(8) {
                        let sums = dot(win.add(r * stride + c), 1, &fh);
                        finish.store(sums, dst.add(r * w + c), w - c);
                    }
                }
            }
            (None, Some(fv)) => {
                let finish = Finish::new(shift1, bit_depth, rounding);
                for r in 0..h {
                    for c in (0..w).step_by(8) {
                        let sums = dot(win.add(r * stride + c), stride, &fv);
                        finish.store(sums, dst.add(r * w + c), w - c);
                    }
                }
            }
            (Some(fh), Some(fv)) => {
                let wh = h + N - 1;
                // Horizontal pass into 16-bit rows. A row's 4-sample tail is
                // stored as eight; the spill is overwritten by the next row,
                // or lands in the padding.
                if rows.len() < w * wh + 8 {
                    rows.resize(w * wh + 8, 0);
                }
                let mid = rows.as_mut_ptr();
                let down = _mm_cvtsi32_si128(shift1 as i32);
                for r in 0..wh {
                    for c in (0..w).step_by(8) {
                        let (lo, hi) = dot(win.add(r * stride + c), 1, &fh);
                        let v = _mm_packs_epi32(_mm_sra_epi32(lo, down), _mm_sra_epi32(hi, down));
                        _mm_storeu_si128(mid.add(r * w + c).cast(), v);
                    }
                }
                let finish = Finish::new(6, bit_depth, rounding);
                for r in 0..h {
                    for c in (0..w).step_by(8) {
                        let sums = dot(mid.add(r * w + c).cast_const(), w, &fv);
                        finish.store(sums, dst.add(r * w + c), w - c);
                    }
                }
            }
            (None, None) => unreachable!("a whole-sample block is not filtered"),
        }
    }
}

/// The SIMD form of `motion::bi_average_scalar`.
///
/// # Safety
///
/// SSE4.1 is available, and `a`, `b` and `out` have the same length.
#[target_feature(enable = "sse4.1")]
pub(crate) fn bi_average_sse41(a: &[u16], b: &[u16], bit_depth: u8, out: &mut [u16]) {
    debug_assert!(a.len() == out.len() && b.len() == out.len());
    let shift = 15 - i32::from(bit_depth);
    let round = _mm_set1_epi32((1 << (shift - 1)) + 2 * MID_OFFSET);
    let down = _mm_cvtsi32_si128(shift);
    let max = _mm_set1_epi16(((1i32 << bit_depth) - 1) as i16);
    let whole = out.len() & !7;
    for c in (0..whole).step_by(8) {
        // SAFETY: `c + 8` is within all three runs.
        unsafe {
            let p = _mm_loadu_si128(a.as_ptr().add(c).cast());
            let q = _mm_loadu_si128(b.as_ptr().add(c).cast());
            let lo = _mm_add_epi32(_mm_cvtepi16_epi32(p), _mm_cvtepi16_epi32(q));
            let hi = _mm_add_epi32(
                _mm_cvtepi16_epi32(_mm_srli_si128(p, 8)),
                _mm_cvtepi16_epi32(_mm_srli_si128(q, 8)),
            );
            let v = _mm_packus_epi32(
                _mm_sra_epi32(_mm_add_epi32(lo, round), down),
                _mm_sra_epi32(_mm_add_epi32(hi, round), down),
            );
            _mm_storeu_si128(out.as_mut_ptr().add(c).cast(), _mm_min_epu16(v, max));
        }
    }
    crate::motion::bi_average_scalar(&a[whole..], &b[whole..], bit_depth, &mut out[whole..]);
}

/// Sum of absolute differences of two `w`×`h` blocks given as sample runs
/// with row strides `a_stride` and `b_stride`.
///
/// # Safety
///
/// SSE4.1 is available, `w` is a multiple of 8 and both runs hold `h` rows
/// of `w` samples at their stride.
#[target_feature(enable = "sse4.1")]
pub(crate) fn sad_sse41(
    a: &[u16],
    a_stride: usize,
    b: &[u16],
    b_stride: usize,
    w: usize,
    h: usize,
) -> u32 {
    debug_assert!(w.is_multiple_of(8) && h > 0);
    debug_assert!(a.len() >= (h - 1) * a_stride + w && b.len() >= (h - 1) * b_stride + w);
    let ones = _mm_set1_epi16(1);
    let mut acc = _mm_setzero_si128();
    for r in 0..h {
        // SAFETY: row `r` holds `w` samples in both runs (checked above), and
        // each load of 8 stays within them because 8 divides `w`.
        unsafe {
            let (pa, pb) = (a.as_ptr().add(r * a_stride), b.as_ptr().add(r * b_stride));
            for c in (0..w).step_by(8) {
                let va = _mm_loadu_si128(pa.add(c).cast());
                let vb = _mm_loadu_si128(pb.add(c).cast());
                // |a − b| of unsigned samples; at most 12 bits, so the
                // pairwise sums of `pmaddwd` cannot overflow.
                let d = _mm_or_si128(_mm_subs_epu16(va, vb), _mm_subs_epu16(vb, va));
                acc = _mm_add_epi32(acc, _mm_madd_epi16(d, ones));
            }
        }
    }
    let acc = _mm_add_epi32(acc, _mm_shuffle_epi32::<0b01_00_11_10>(acc));
    let acc = _mm_add_epi32(acc, _mm_shuffle_epi32::<0b00_00_00_01>(acc));
    _mm_cvtsi128_si32(acc) as u32
}

/// Filter full 16-sample groups. Each AVX lane splits into two four-sample
/// sums, so lane-local packing restores raster order with no permutation.
/// `None` leaves uncentred intermediates for the following vertical pass.
#[inline]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
unsafe fn filter_pass<const N: usize>(
    src: *const i16,
    stride: usize,
    step: usize,
    taps: &[i32; N],
    w: usize,
    h: usize,
    pre_shift: u32,
    bit_depth: u8,
    rounding: Option<Rounding>,
    dst: *mut i16,
) {
    let pre = _mm_cvtsi32_si128(pre_shift as i32);
    let weight = match rounding {
        Some(Rounding::Samples(weight)) => weight,
        _ => Weight::UNIT,
    };
    let log2_wd = weight.log2_denom + 14 - u32::from(bit_depth);
    let post = _mm_cvtsi32_si128(log2_wd as i32);
    let mul = _mm256_set1_epi32(weight.w);
    let offset = _mm256_set1_epi32(weight.offset);
    let round = _mm256_set1_epi32(1 << (log2_wd - 1));
    let max = _mm256_set1_epi16(((1 << bit_depth) - 1) as i16);
    let centre = _mm256_set1_epi32(if rounding.is_some() { MID_OFFSET } else { 0 });
    for r in 0..h {
        for c in (0..w).step_by(16) {
            let mut lo = _mm256_setzero_si256();
            let mut hi = _mm256_setzero_si256();
            // SAFETY: each tap covers 16 samples in the caller's window,
            // including the N - 1 extra columns or rows in the filter direction.
            let base = unsafe { src.add(r * stride + c) };
            for i in (0..N).step_by(2) {
                let pair = _mm256_set1_epi32((taps[i + 1] << 16) | i32::from(taps[i] as u16));
                let (a, b) = unsafe {
                    (
                        _mm256_loadu_si256(base.add(i * step).cast()),
                        _mm256_loadu_si256(base.add((i + 1) * step).cast()),
                    )
                };
                lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), pair));
                hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), pair));
            }
            let lo = _mm256_sra_epi32(lo, pre);
            let hi = _mm256_sra_epi32(hi, pre);
            let packed = if let Some(Rounding::Samples(_)) = rounding {
                let apply = |v| {
                    let v = _mm256_add_epi32(_mm256_mullo_epi32(v, mul), round);
                    _mm256_add_epi32(_mm256_sra_epi32(v, post), offset)
                };
                _mm256_min_epu16(_mm256_packus_epi32(apply(lo), apply(hi)), max)
            } else {
                _mm256_packs_epi32(_mm256_sub_epi32(lo, centre), _mm256_sub_epi32(hi, centre))
            };
            // SAFETY: 16 divides the output width and dst holds w * h samples.
            unsafe { _mm256_storeu_si256(dst.add(r * w + c).cast(), packed) };
        }
    }
}

/// AVX2 interpolation for complete 16-sample groups.
///
/// # Safety
///
/// AVX2 is available, `w` is a multiple of 16, `N` is 4 or 8, and `out`
/// holds `w * h` samples. The window at row stride `stride` covers the
/// block and `N - 1` extra samples in each filtered direction.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn interpolate_avx2<const N: usize>(
    window: &[u16],
    stride: usize,
    horizontal: Option<&[i32; N]>,
    vertical: Option<&[i32; N]>,
    w: usize,
    h: usize,
    bit_depth: u8,
    rounding: Rounding,
    out: &mut [u16],
    rows: &mut Vec<i16>,
) {
    debug_assert!(w.is_multiple_of(16) && out.len() >= w * h && N.is_multiple_of(2));
    let shift = u32::from(bit_depth) - 8;
    let win = window.as_ptr().cast::<i16>();
    let dst = out.as_mut_ptr().cast::<i16>();
    // SAFETY: dispatch verifies the filter margins and output size. In
    // the two-pass case, rows holds all h + N - 1 horizontal results.
    unsafe {
        let (src, stride, step, taps, pre) = match (horizontal, vertical) {
            (Some(fh), None) => (win, stride, 1, fh, shift),
            (None, Some(fv)) => (win, stride, stride, fv, shift),
            (Some(fh), Some(fv)) => {
                let wh = h + N - 1;
                if rows.len() < w * wh {
                    rows.resize(w * wh, 0);
                }
                filter_pass(
                    win,
                    stride,
                    1,
                    fh,
                    w,
                    wh,
                    shift,
                    bit_depth,
                    None,
                    rows.as_mut_ptr(),
                );
                (rows.as_ptr(), w, w, fv, 6)
            }
            (None, None) => unreachable!("a whole-sample block is not filtered"),
        };
        filter_pass(
            src,
            stride,
            step,
            taps,
            w,
            h,
            pre,
            bit_depth,
            Some(rounding),
            dst,
        );
    }
}

/// Bi-prediction from signed 14-bit intermediates. The output clamp permits
/// signed saturation both before and after adding the rounding bias. Negative
/// overflow stays negative after bias, and `32767 >> shift` is the maximum sample.
///
/// # Safety
///
/// AVX2 is available and the three slices have the same length.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn bi_average_avx2(a: &[u16], b: &[u16], bit_depth: u8, out: &mut [u16]) {
    debug_assert!(a.len() == out.len() && b.len() == out.len());
    let shift = 15 - i32::from(bit_depth);
    let bias = _mm256_set1_epi16(((1 << (shift - 1)) + 2 * MID_OFFSET) as i16);
    let down = _mm_cvtsi32_si128(shift);
    let whole = out.len() & !15;
    for c in (0..whole).step_by(16) {
        // SAFETY: the three runs have the same length and c + 16 <= whole.
        unsafe {
            let p = _mm256_loadu_si256(a.as_ptr().add(c).cast());
            let q = _mm256_loadu_si256(b.as_ptr().add(c).cast());
            let biased = _mm256_adds_epi16(_mm256_adds_epi16(p, q), bias);
            let v = _mm256_srl_epi16(_mm256_max_epi16(biased, _mm256_setzero_si256()), down);
            _mm256_storeu_si256(out.as_mut_ptr().add(c).cast(), v);
        }
    }
    crate::motion::bi_average_scalar(&a[whole..], &b[whole..], bit_depth, &mut out[whole..]);
}

/// Strided SAD of 8–12 bit samples.
///
/// # Safety
///
/// AVX2 is available, `w` is a multiple of 16 and both runs hold `h` rows
/// of `w` samples at their respective strides.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sad_avx2(
    a: &[u16],
    a_stride: usize,
    b: &[u16],
    b_stride: usize,
    w: usize,
    h: usize,
) -> u32 {
    debug_assert!(w.is_multiple_of(16) && h > 0);
    debug_assert!(a.len() >= (h - 1) * a_stride + w && b.len() >= (h - 1) * b_stride + w);
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    for r in 0..h {
        for c in (0..w).step_by(16) {
            // SAFETY: both runs hold h rows of w samples. The difference
            // fits a signed word and the pairwise sums accumulate in i32.
            unsafe {
                let va = _mm256_loadu_si256(a.as_ptr().add(r * a_stride + c).cast());
                let vb = _mm256_loadu_si256(b.as_ptr().add(r * b_stride + c).cast());
                let d = _mm256_abs_epi16(_mm256_sub_epi16(va, vb));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(d, ones));
            }
        }
    }
    let acc = _mm_add_epi32(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256::<1>(acc),
    );
    let acc = _mm_add_epi32(acc, _mm_shuffle_epi32::<0b01_00_11_10>(acc));
    let acc = _mm_add_epi32(acc, _mm_shuffle_epi32::<0b00_00_00_01>(acc));
    _mm_cvtsi128_si32(acc) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bi_average_matches_every_signed_intermediate_sum() {
        // Include signed overflow in both directions and a partial last vector.
        let (a, b): (Vec<_>, Vec<_>) = (-65536i32..=65534)
            .map(|sum| ((sum >> 1) as u16, ((sum + 1) >> 1) as u16))
            .unzip();
        let mut expected = vec![0; a.len()];
        let mut got = vec![0; a.len()];
        for depth in [8, 10, 12] {
            crate::motion::bi_average_scalar(&a, &b, depth, &mut expected);
            if std::is_x86_feature_detected!("sse4.1") {
                // SAFETY: SSE4.1 is present, and all slices have equal length.
                unsafe { bi_average_sse41(&a, &b, depth, &mut got) };
                assert_eq!(got, expected);
            }
            if std::is_x86_feature_detected!("avx2") {
                got.fill(u16::MAX);
                // SAFETY: AVX2 is present, and all slices have equal length.
                unsafe { bi_average_avx2(&a, &b, depth, &mut got) };
                assert_eq!(got, expected);
            }
        }
    }
}
