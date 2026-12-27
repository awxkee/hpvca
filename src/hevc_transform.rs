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

//! Spec-faithful HEVC integer transform, quantization, and dequantization.

use crate::cabac::residual::{
    SigCoeffContexts, last_sig_context, last_sig_group, level_context_set, sig_coeff_contexts,
};
use crate::cabac::{ContextSet, MAX_PERSISTENT_RICE};
use crate::scaling::ScalingTable;
use std::sync::OnceLock;

/// 4×4 HEVC transform matrix.
pub(crate) static T4: [[i32; 4]; 4] = [
    [64, 64, 64, 64],
    [83, 36, -36, -83],
    [64, -64, -64, 64],
    [36, -83, 83, -36],
];

/// HEVC 4×4 intra-luma integer DST matrix (spec Table 8-7). The transform is
/// normative for 4×4 luma TUs in intra CUs; chroma and larger luma TUs keep DCT.
pub(crate) static DST4: [[i32; 4]; 4] = [
    [29, 55, 74, 84],
    [74, 74, 0, -74],
    [84, -29, -74, 55],
    [55, -84, 74, -29],
];

/// 8×8 HEVC transform matrix.
pub(crate) static T8: [[i32; 8]; 8] = [
    [64, 64, 64, 64, 64, 64, 64, 64],
    [89, 75, 50, 18, -18, -50, -75, -89],
    [83, 36, -36, -83, -83, -36, 36, 83],
    [75, -18, -89, -50, 50, 89, 18, -75],
    [64, -64, -64, 64, 64, -64, -64, 64],
    [50, -89, 18, 75, -75, -18, 89, -50],
    [36, -83, 83, -36, -36, 83, -83, 36],
    [18, -50, 75, -89, 89, -75, 50, -18],
];

/// 16×16 HEVC transform matrix (spec Table 8-6).
#[rustfmt::skip]
pub(crate) static T16: [[i32; 16]; 16] = [
    [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64],
    [90, 87, 80, 70, 57, 43, 25, 9, -9, -25, -43, -57, -70, -80, -87, -90],
    [89, 75, 50, 18, -18, -50, -75, -89, -89, -75, -50, -18, 18, 50, 75, 89],
    [87, 57, 9, -43, -80, -90, -70, -25, 25, 70, 90, 80, 43, -9, -57, -87],
    [83, 36, -36, -83, -83, -36, 36, 83, 83, 36, -36, -83, -83, -36, 36, 83],
    [80, 9, -70, -87, -25, 57, 90, 43, -43, -90, -57, 25, 87, 70, -9, -80],
    [75, -18, -89, -50, 50, 89, 18, -75, -75, 18, 89, 50, -50, -89, -18, 75],
    [70, -43, -87, 9, 90, 25, -80, -57, 57, 80, -25, -90, -9, 87, 43, -70],
    [64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64],
    [57, -80, -25, 90, -9, -87, 43, 70, -70, -43, 87, 9, -90, 25, 80, -57],
    [50, -89, 18, 75, -75, -18, 89, -50, -50, 89, -18, -75, 75, 18, -89, 50],
    [43, -90, 57, 25, -87, 70, 9, -80, 80, -9, -70, 87, -25, -57, 90, -43],
    [36, -83, 83, -36, -36, 83, -83, 36, 36, -83, 83, -36, -36, 83, -83, 36],
    [25, -70, 90, -80, 43, 9, -57, 87, -87, 57, -9, -43, 80, -90, 70, -25],
    [18, -50, 75, -89, 89, -75, 50, -18, -18, 50, -75, 89, -89, 75, -50, 18],
    [9, -25, 43, -57, 70, -80, 87, -90, 90, -87, 80, -70, 57, -43, 25, -9],
];

#[rustfmt::skip]
pub(crate) static T32: [[i32; 32]; 32] = [
    [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64],
    [90, 90, 88, 85, 82, 78, 73, 67, 61, 54, 46, 38, 31, 22, 13, 4, -4, -13, -22, -31, -38, -46, -54, -61, -67, -73, -78, -82, -85, -88, -90, -90],
    [90, 87, 80, 70, 57, 43, 25, 9, -9, -25, -43, -57, -70, -80, -87, -90, -90, -87, -80, -70, -57, -43, -25, -9, 9, 25, 43, 57, 70, 80, 87, 90],
    [90, 82, 67, 46, 22, -4, -31, -54, -73, -85, -90, -88, -78, -61, -38, -13, 13, 38, 61, 78, 88, 90, 85, 73, 54, 31, 4, -22, -46, -67, -82, -90],
    [89, 75, 50, 18, -18, -50, -75, -89, -89, -75, -50, -18, 18, 50, 75, 89, 89, 75, 50, 18, -18, -50, -75, -89, -89, -75, -50, -18, 18, 50, 75, 89],
    [88, 67, 31, -13, -54, -82, -90, -78, -46, -4, 38, 73, 90, 85, 61, 22, -22, -61, -85, -90, -73, -38, 4, 46, 78, 90, 82, 54, 13, -31, -67, -88],
    [87, 57, 9, -43, -80, -90, -70, -25, 25, 70, 90, 80, 43, -9, -57, -87, -87, -57, -9, 43, 80, 90, 70, 25, -25, -70, -90, -80, -43, 9, 57, 87],
    [85, 46, -13, -67, -90, -73, -22, 38, 82, 88, 54, -4, -61, -90, -78, -31, 31, 78, 90, 61, 4, -54, -88, -82, -38, 22, 73, 90, 67, 13, -46, -85],
    [83, 36, -36, -83, -83, -36, 36, 83, 83, 36, -36, -83, -83, -36, 36, 83, 83, 36, -36, -83, -83, -36, 36, 83, 83, 36, -36, -83, -83, -36, 36, 83],
    [82, 22, -54, -90, -61, 13, 78, 85, 31, -46, -90, -67, 4, 73, 88, 38, -38, -88, -73, -4, 67, 90, 46, -31, -85, -78, -13, 61, 90, 54, -22, -82],
    [80, 9, -70, -87, -25, 57, 90, 43, -43, -90, -57, 25, 87, 70, -9, -80, -80, -9, 70, 87, 25, -57, -90, -43, 43, 90, 57, -25, -87, -70, 9, 80],
    [78, -4, -82, -73, 13, 85, 67, -22, -88, -61, 31, 90, 54, -38, -90, -46, 46, 90, 38, -54, -90, -31, 61, 88, 22, -67, -85, -13, 73, 82, 4, -78],
    [75, -18, -89, -50, 50, 89, 18, -75, -75, 18, 89, 50, -50, -89, -18, 75, 75, -18, -89, -50, 50, 89, 18, -75, -75, 18, 89, 50, -50, -89, -18, 75],
    [73, -31, -90, -22, 78, 67, -38, -90, -13, 82, 61, -46, -88, -4, 85, 54, -54, -85, 4, 88, 46, -61, -82, 13, 90, 38, -67, -78, 22, 90, 31, -73],
    [70, -43, -87, 9, 90, 25, -80, -57, 57, 80, -25, -90, -9, 87, 43, -70, -70, 43, 87, -9, -90, -25, 80, 57, -57, -80, 25, 90, 9, -87, -43, 70],
    [67, -54, -78, 38, 85, -22, -90, 4, 90, 13, -88, -31, 82, 46, -73, -61, 61, 73, -46, -82, 31, 88, -13, -90, -4, 90, 22, -85, -38, 78, 54, -67],
    [64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64],
    [61, -73, -46, 82, 31, -88, -13, 90, -4, -90, 22, 85, -38, -78, 54, 67, -67, -54, 78, 38, -85, -22, 90, 4, -90, 13, 88, -31, -82, 46, 73, -61],
    [57, -80, -25, 90, -9, -87, 43, 70, -70, -43, 87, 9, -90, 25, 80, -57, -57, 80, 25, -90, 9, 87, -43, -70, 70, 43, -87, -9, 90, -25, -80, 57],
    [54, -85, -4, 88, -46, -61, 82, 13, -90, 38, 67, -78, -22, 90, -31, -73, 73, 31, -90, 22, 78, -67, -38, 90, -13, -82, 61, 46, -88, 4, 85, -54],
    [50, -89, 18, 75, -75, -18, 89, -50, -50, 89, -18, -75, 75, 18, -89, 50, 50, -89, 18, 75, -75, -18, 89, -50, -50, 89, -18, -75, 75, 18, -89, 50],
    [46, -90, 38, 54, -90, 31, 61, -88, 22, 67, -85, 13, 73, -82, 4, 78, -78, -4, 82, -73, -13, 85, -67, -22, 88, -61, -31, 90, -54, -38, 90, -46],
    [43, -90, 57, 25, -87, 70, 9, -80, 80, -9, -70, 87, -25, -57, 90, -43, -43, 90, -57, -25, 87, -70, -9, 80, -80, 9, 70, -87, 25, 57, -90, 43],
    [38, -88, 73, -4, -67, 90, -46, -31, 85, -78, 13, 61, -90, 54, 22, -82, 82, -22, -54, 90, -61, -13, 78, -85, 31, 46, -90, 67, 4, -73, 88, -38],
    [36, -83, 83, -36, -36, 83, -83, 36, 36, -83, 83, -36, -36, 83, -83, 36, 36, -83, 83, -36, -36, 83, -83, 36, 36, -83, 83, -36, -36, 83, -83, 36],
    [31, -78, 90, -61, 4, 54, -88, 82, -38, -22, 73, -90, 67, -13, -46, 85, -85, 46, 13, -67, 90, -73, 22, 38, -82, 88, -54, -4, 61, -90, 78, -31],
    [25, -70, 90, -80, 43, 9, -57, 87, -87, 57, -9, -43, 80, -90, 70, -25, -25, 70, -90, 80, -43, -9, 57, -87, 87, -57, 9, 43, -80, 90, -70, 25],
    [22, -61, 85, -90, 73, -38, -4, 46, -78, 90, -82, 54, -13, -31, 67, -88, 88, -67, 31, 13, -54, 82, -90, 78, -46, 4, 38, -73, 90, -85, 61, -22],
    [18, -50, 75, -89, 89, -75, 50, -18, -18, 50, -75, 89, -89, 75, -50, 18, 18, -50, 75, -89, 89, -75, 50, -18, -18, 50, -75, 89, -89, 75, -50, 18],
    [13, -38, 61, -78, 88, -90, 85, -73, 54, -31, 4, 22, -46, 67, -82, 90, -90, 82, -67, 46, -22, -4, 31, -54, 73, -85, 90, -88, 78, -61, 38, -13],
    [9, -25, 43, -57, 70, -80, 87, -90, 90, -87, 80, -70, 57, -43, 25, -9, -9, 25, -43, 57, -70, 80, -87, 90, -90, 87, -80, 70, -57, 43, -25, 9],
    [4, -13, 22, -31, 38, -46, 54, -61, 67, -73, 78, -82, 85, -88, 90, -90, 90, -90, 88, -85, 82, -78, 73, -67, 61, -54, 46, -38, 31, -22, 13, -4],
];

pub(crate) static QUANT_SCALE: [i64; 6] = [26214, 23302, 20560, 18396, 16384, 14564];

/// Largest supported transform: 32×32 → 1024 coefficients per fixed buffer.
pub(crate) const MAX_TB: usize = 1024;
pub(crate) static DEQUANT_SCALE: [i64; 6] = [40, 45, 51, 57, 64, 72];

/// Persistent work area for winner-only RDOQ. The HM-style pass jointly
/// selects coefficient levels, coefficient-group significance, CBF and the last
/// position; no second magnitude replay is needed.
pub(crate) struct RdoqScratch {
    /// Whether the perceptual distortion weights apply (see `RDOQ_WEIGHTS`).
    /// Cleared while ranking mode candidates, whose RD comparison measures
    /// plain pixel SSE; only the committed coefficients are weighted.
    pub(crate) perceptual: bool,
    /// Whether the sign-data-hiding parity repair is RD-priced
    /// (`rd_sign_hiding_repair`) instead of error-only (`Speed::rd_sign_hiding`).
    pub(crate) rd_sign_hiding: bool,
    cost_coeff: [f32; MAX_TB],
    // Uncoded distortion in raster order, also used by SIMD preparation.
    cost_coeff0: [f32; MAX_TB],
    cost_sig: [f32; MAX_TB],
    cost_group_sig: [f32; 64],
}

/// Per-coefficient weights on RDOQ's distortion term, one table per TB
/// transform (DST4, DCT4/8/16/32).
///
/// The table is the diagonal of the decision distortion expressed in the TB
/// basis, `diag(Bᵀ Q B)`, where `Q` is the 4×4-tile weighted DCT of
/// [`crate::cost::weighted_sse`] and `B` the orthonormal inverse transform. A
/// coefficient whose distortion is made cheaper is more readily rounded down
/// or zeroed, so high-frequency AC trades ringing for slight blur, which
/// perceptual metrics strongly prefer, while DC-like error stays dear. In
/// 8/16/32 TBs the low-frequency coefficients look like tile DC and weigh
/// 1.3–1.8; the 4×4 luma DST gets its own table.
///
/// Measured against the previous three-level weights (DC 1.8, HF 0.4 from
/// `row + col >= 0.7·n`, 1.0 elsewhere; 8 images, q40–92, piecewise-linear
/// BD): ssimulacra2 −0.93% / CVVDP −1.09% Fast, −1.01% / −0.98% Slow. The same
/// tile pattern with RDOQ's old HF 0.4 instead of the decision weights' 0.2 is
/// about null (−0.55% / −0.16% Fast). H also has substantial off-diagonal
/// terms (≈ 0.3–0.4 of its Frobenius norm outside DCT4), which this ignores.
static RDOQ_WEIGHTS: OnceLock<[Vec<f32>; 5]> = OnceLock::new();

fn rdoq_weight_tables() -> &'static [Vec<f32>; 5] {
    RDOQ_WEIGHTS.get_or_init(|| {
        let w = crate::cost::DISTORTION_WEIGHTS;
        let t4 = crate::cost::DCT4;
        let basis = |n: usize, dst: bool| -> Vec<Vec<f64>> {
            (0..n)
                .map(|k| {
                    let v: Vec<f64> = (0..n)
                        .map(|i| {
                            let (i, k, nf) = (i as f64, k as f64, n as f64);
                            if dst {
                                (std::f64::consts::PI * (2.0 * i + 1.0) * (k + 1.0) / 9.0).sin()
                            } else {
                                (std::f64::consts::PI * (2.0 * i + 1.0) * k / (2.0 * nf)).cos()
                            }
                        })
                        .collect();
                    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                    v.into_iter().map(|x| x / norm).collect()
                })
                .collect()
        };
        let table = |n: usize, dst: bool| -> Vec<f32> {
            let b = basis(n, dst);
            // e[k][tile][f]: energy of basis k's tile `tile` at 4-point frequency f.
            let e: Vec<Vec<[f64; 4]>> = b
                .iter()
                .map(|v| {
                    (0..n / 4)
                        .map(|t| {
                            let mut out = [0.0; 4];
                            for (f, o) in out.iter_mut().enumerate() {
                                let c: f64 = (0..4).map(|i| t4[f][i] as f64 * v[4 * t + i]).sum();
                                *o = c * c;
                            }
                            out
                        })
                        .collect()
                })
                .collect();
            let mut out = vec![0f32; n * n];
            for r in 0..n {
                for c in 0..n {
                    let mut d = 0.0;
                    for er in &e[r] {
                        for ec in &e[c] {
                            for k in 0..4 {
                                for l in 0..4 {
                                    d += w[k][l] as f64 * er[k] * ec[l];
                                }
                            }
                        }
                    }
                    out[r * n + c] = d as f32;
                }
            }
            out
        };
        [
            table(4, true),
            table(4, false),
            table(8, false),
            table(16, false),
            table(32, false),
        ]
    })
}

/// The RDOQ distortion weights of this TB, or `None` for plain SSE.
fn rdoq_weights_for(n: usize, is_luma: bool, perceptual: bool) -> Option<&'static [f32]> {
    if !perceptual {
        return None;
    }
    let t = rdoq_weight_tables();
    // Intra-only encoder: every 4×4 luma TB (outside transform skip, which
    // runs plain RDOQ) uses the DST.
    Some(match n {
        4 if is_luma => &t[0],
        4 => &t[1],
        8 => &t[2],
        16 => &t[3],
        _ => &t[4],
    })
}

impl RdoqScratch {
    pub(crate) fn new() -> Self {
        Self {
            perceptual: true,
            rd_sign_hiding: false,
            cost_coeff: [0.0; MAX_TB],
            cost_coeff0: [0.0; MAX_TB],
            cost_sig: [0.0; MAX_TB],
            cost_group_sig: [0.0; 64],
        }
    }
}

pub(crate) type FwdTransformFn =
    unsafe fn(&[i32], usize, u8, &mut [i32; MAX_TB], &mut [i32; MAX_TB], bool);

static FWD_TRANSFORM: OnceLock<FwdTransformFn> = OnceLock::new();

pub(crate) type InvTransformFn =
    unsafe fn(&[i32], usize, u8, &mut [i32; MAX_TB], &mut [i32; MAX_TB], bool);

static INV_TRANSFORM: OnceLock<InvTransformFn> = OnceLock::new();

pub(crate) type DequantizeFn = unsafe fn(&[i16], usize, u8, u8, &mut [i32; MAX_TB]);

static DEQUANTIZE: OnceLock<DequantizeFn> = OnceLock::new();

#[inline]
pub(crate) fn resolve_fwd_transform() -> FwdTransformFn {
    *FWD_TRANSFORM.get_or_init(|| {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            crate::neon::fwd_transform_neon as FwdTransformFn
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let mut f = fwd_transform_scalar as FwdTransformFn;
            if std::is_x86_feature_detected!("avx2") {
                f = crate::avx::fwd_transform_avx2 as FwdTransformFn;
            }
            f
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", feature = "neon"),
            all(target_arch = "x86_64", feature = "avx")
        )))]
        {
            fwd_transform_scalar as FwdTransformFn
        }
    })
}

#[inline]
pub(crate) fn resolve_inv_transform() -> InvTransformFn {
    *INV_TRANSFORM.get_or_init(|| {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            crate::neon::inv_transform_neon as InvTransformFn
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let mut f = inv_transform_scalar as InvTransformFn;
            if std::is_x86_feature_detected!("avx2") {
                f = crate::avx::inv_transform_avx2 as InvTransformFn;
            }
            f
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", feature = "neon"),
            all(target_arch = "x86_64", feature = "avx")
        )))]
        {
            inv_transform_scalar as InvTransformFn
        }
    })
}

#[inline]
pub(crate) fn resolve_dequantize() -> DequantizeFn {
    *DEQUANTIZE.get_or_init(|| {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            crate::neon::dequantize_neon as DequantizeFn
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let mut f = dequantize_into as DequantizeFn;
            if std::is_x86_feature_detected!("avx2") {
                f = crate::avx::dequantize_avx2 as DequantizeFn;
            }
            f
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", feature = "neon"),
            all(target_arch = "x86_64", feature = "avx")
        )))]
        {
            dequantize_into as DequantizeFn
        }
    })
}

#[inline]
pub(crate) fn run_fwd_transform(
    f: FwdTransformFn,
    res: &[i32],
    n: usize,
    bit_depth: u8,
    out: &mut [i32],
    tmp: &mut [i32],
    intra_luma: bool,
) {
    let out = out
        .try_into()
        .expect("transform output buffer has MAX_TB elements");
    let tmp = tmp
        .try_into()
        .expect("transform temporary buffer has MAX_TB elements");
    // SAFETY: resolvers only return implementations with this slice-based
    // contract; each implementation validates the transform size and buffers.
    unsafe { f(res, n, bit_depth, out, tmp, intra_luma) }
}

#[inline]
pub(crate) fn run_inv_transform(
    f: InvTransformFn,
    coeff: &[i32],
    n: usize,
    bit_depth: u8,
    out: &mut [i32],
    tmp: &mut [i32],
    intra_luma: bool,
) {
    let out = out
        .try_into()
        .expect("transform output buffer has MAX_TB elements");
    let tmp = tmp
        .try_into()
        .expect("transform temporary buffer has MAX_TB elements");
    // SAFETY: resolvers only return implementations with this slice-based
    // contract; each implementation validates the transform size and buffers.
    unsafe { f(coeff, n, bit_depth, out, tmp, intra_luma) }
}

#[inline]
pub(crate) fn run_dequantize(
    f: DequantizeFn,
    level: &[i16],
    n: usize,
    qp: u8,
    bit_depth: u8,
    scaling: Option<&[i32]>,
    out: &mut [i32],
) {
    let out = out
        .try_into()
        .expect("dequantization output buffer has MAX_TB elements");
    if let Some(m) = scaling {
        // SAFETY: as above; `m` holds one factor per coefficient.
        unsafe { resolve_scaled_dequantize()(level, n, qp, bit_depth, m, out) }
        return;
    }
    // SAFETY: resolvers only return implementations with this slice-based
    // contract; callers provide one complete supported transform block.
    unsafe { f(level, n, qp, bit_depth, out) }
}

pub(crate) type ScaledDequantizeFn = unsafe fn(&[i16], usize, u8, u8, &[i32], &mut [i32; MAX_TB]);
static SCALED_DEQUANTIZE: OnceLock<ScaledDequantizeFn> = OnceLock::new();

#[inline]
fn resolve_scaled_dequantize() -> ScaledDequantizeFn {
    *SCALED_DEQUANTIZE.get_or_init(|| {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            crate::neon::dequantize_scaled_neon as ScaledDequantizeFn
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            let mut f = dequantize_scaled_safe as ScaledDequantizeFn;
            if std::is_x86_feature_detected!("avx2") {
                f = crate::avx::dequantize_scaled_avx2 as ScaledDequantizeFn;
            }
            f
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", feature = "neon"),
            all(target_arch = "x86_64", feature = "avx")
        )))]
        {
            dequantize_scaled_safe as ScaledDequantizeFn
        }
    })
}

/// [`dequantize_scaled_into`] behind the `unsafe fn` pointer contract.
#[cfg_attr(all(target_arch = "aarch64", feature = "neon"), allow(dead_code))]
unsafe fn dequantize_scaled_safe(
    level: &[i16],
    n: usize,
    qp: u8,
    bit_depth: u8,
    m: &[i32],
    out: &mut [i32; MAX_TB],
) {
    dequantize_scaled_into(level, n, qp, bit_depth, m, out);
}

/// [`dequantize_into`] with a scaling list: `m[pos]` replaces the flat 16
/// (spec 8.6.4.2, `scaling_list_enabled_flag = 1`).
pub(crate) fn dequantize_scaled_into(
    level: &[i16],
    n: usize,
    qp: u8,
    bit_depth: u8,
    m: &[i32],
    out: &mut [i32; MAX_TB],
) {
    let log2n = n.trailing_zeros() as i64;
    let bd = bit_depth as i64;
    let bd_shift = bd + log2n - 5;
    let add = 1i64 << (bd_shift - 1);
    let factor = DEQUANT_SCALE[(qp % 6) as usize] << ((qp as i64) / 6);
    for ((dst, &level), &m) in out[..n * n]
        .iter_mut()
        .zip(&level[..n * n])
        .zip(&m[..n * n])
    {
        *dst = ((level as i64 * m as i64 * factor + add) >> bd_shift).clamp(-32768, 32767) as i32;
    }
}

#[inline]
#[cfg_attr(
    any(
        all(target_arch = "aarch64", feature = "neon"),
        all(target_arch = "x86_64", feature = "avx")
    ),
    allow(dead_code)
)]
pub(crate) fn fwd_transform_scalar(
    res: &[i32],
    n: usize,
    bit_depth: u8,
    out: &mut [i32; MAX_TB],
    tmp: &mut [i32; MAX_TB],
    intra_luma: bool,
) {
    if intra_luma {
        fwd_transform_intra_luma_into(res, n, bit_depth, out, tmp);
    } else {
        fwd_transform_into(res, n, bit_depth, out, tmp);
    }
}

#[inline]
#[cfg_attr(
    any(
        all(target_arch = "aarch64", feature = "neon"),
        all(target_arch = "x86_64", feature = "avx")
    ),
    allow(dead_code)
)]
pub(crate) fn inv_transform_scalar(
    coeff: &[i32],
    n: usize,
    bit_depth: u8,
    out: &mut [i32; MAX_TB],
    tmp: &mut [i32; MAX_TB],
    intra_luma: bool,
) {
    if intra_luma {
        inv_transform_intra_luma_into(coeff, n, bit_depth, out, tmp);
    } else {
        inv_transform_into(coeff, n, bit_depth, out, tmp);
    }
}

/// Forward integer transform of an N×N residual block (N = 4, 8, 16, or 32)
/// into caller-owned storage. `tmp` is reusable transpose/intermediate scratch;
/// only the first `n*n` entries of either buffer are touched.
#[inline]
pub(crate) fn fwd_transform_into(
    res: &[i32],
    n: usize,
    bit_depth: u8,
    out: &mut [i32; MAX_TB],
    tmp: &mut [i32; MAX_TB],
) {
    match n {
        4 => fwd_transform_n::<4>(res, &T4, bit_depth, out, tmp),
        8 => fwd_transform_n::<8>(res, &T8, bit_depth, out, tmp),
        16 => fwd_transform_n::<16>(res, &T16, bit_depth, out, tmp),
        32 => fwd_transform_32(res, bit_depth, out, tmp),
        _ => panic!("unsupported transform size {n}"),
    }
}

/// Forward transform for intra luma. HEVC substitutes the integer DST for the
/// 4×4 case and uses the regular integer DCT for every larger transform size.
#[inline]
pub(crate) fn fwd_transform_intra_luma_into(
    res: &[i32],
    n: usize,
    bit_depth: u8,
    out: &mut [i32; MAX_TB],
    tmp: &mut [i32; MAX_TB],
) {
    if n == 4 {
        fwd_transform_n::<4>(res, &DST4, bit_depth, out, tmp);
    } else {
        fwd_transform_into(res, n, bit_depth, out, tmp);
    }
}

#[inline]
fn fwd_transform_n<const N: usize>(
    res: &[i32],
    t: &[[i32; N]; N],
    bit_depth: u8,
    out: &mut [i32; MAX_TB],
    tmp: &mut [i32; MAX_TB],
) {
    let log2n = N.trailing_zeros() as i32;
    let bd = bit_depth as i32;
    let shift1 = log2n + bd - 9;
    let add1 = if shift1 > 0 { 1i32 << (shift1 - 1) } else { 0 };
    // i32 throughout: products (|coeff|≤90 · |residual|≤4095) and the ≤N-term
    // sums stay well inside i32 for every supported bit depth.
    // pass 1 (rows of res): tmp[j*N+i] = (Σ_k T[i][k]·res[j*N+k]) >> shift1
    for (j, res_row) in res.as_chunks::<N>().0.iter().enumerate().take(N) {
        for (i, trow) in t.iter().enumerate() {
            let mut s = 0i32;
            for k in 0..N {
                s += trow[k] * res_row[k];
            }
            tmp[j * N + i] = if shift1 > 0 { (s + add1) >> shift1 } else { s };
        }
    }
    // pass 2 (columns): coeff[i*N+j] = (Σ_k T[i][k]·tmp[k*N+j]) >> shift2
    let shift2 = log2n + 6;
    let add2 = 1i32 << (shift2 - 1);
    let mut colv = [0i32; N];
    for j in 0..N {
        for (k, cv) in colv.iter_mut().enumerate() {
            *cv = tmp[k * N + j];
        }
        for (i, trow) in t.iter().enumerate() {
            let mut s = 0i32;
            for k in 0..N {
                s += trow[k] * colv[k];
            }
            out[i * N + j] = (s + add2) >> shift2;
        }
    }
}

#[inline(always)]
fn round_shift_i32(value: i32, shift: i32) -> i32 {
    if shift > 0 {
        (value + (1i32 << (shift - 1))) >> shift
    } else {
        value
    }
}

/// HM-style partial-butterfly 32-point forward transform. A dense matrix
/// multiply needs 1024 multiplies per vector; symmetry reduces this to 344.
#[inline]
fn fwd_transform_1d_32(src: &[i32], dst: &mut [i32], shift: i32) {
    debug_assert!(src.len() >= 32 && dst.len() >= 32);
    let mut e = [0i32; 16];
    let mut o = [0i32; 16];
    for k in 0..16 {
        e[k] = src[k] + src[31 - k];
        o[k] = src[k] - src[31 - k];
    }

    let mut ee = [0i32; 8];
    let mut eo = [0i32; 8];
    for k in 0..8 {
        ee[k] = e[k] + e[15 - k];
        eo[k] = e[k] - e[15 - k];
    }

    let mut eee = [0i32; 4];
    let mut eeo = [0i32; 4];
    for k in 0..4 {
        eee[k] = ee[k] + ee[7 - k];
        eeo[k] = ee[k] - ee[7 - k];
    }

    let mut eeee = [0i32; 2];
    let mut eeeo = [0i32; 2];
    for k in 0..2 {
        eeee[k] = eee[k] + eee[3 - k];
        eeeo[k] = eee[k] - eee[3 - k];
    }

    for k in [0usize, 16] {
        let sum = T32[k][0] * eeee[0] + T32[k][1] * eeee[1];
        dst[k] = round_shift_i32(sum, shift);
    }
    for k in [8usize, 24] {
        let sum = T32[k][0] * eeeo[0] + T32[k][1] * eeeo[1];
        dst[k] = round_shift_i32(sum, shift);
    }
    for k in (4..32).step_by(8) {
        let mut sum = 0i32;
        for j in 0..4 {
            sum += T32[k][j] * eeo[j];
        }
        dst[k] = round_shift_i32(sum, shift);
    }
    for k in (2..32).step_by(4) {
        let mut sum = 0i32;
        for j in 0..8 {
            sum += T32[k][j] * eo[j];
        }
        dst[k] = round_shift_i32(sum, shift);
    }
    for k in (1..32).step_by(2) {
        let mut sum = 0i32;
        for j in 0..16 {
            sum += T32[k][j] * o[j];
        }
        dst[k] = round_shift_i32(sum, shift);
    }
}

#[inline]
fn fwd_transform_32(res: &[i32], bit_depth: u8, out: &mut [i32; MAX_TB], tmp: &mut [i32; MAX_TB]) {
    debug_assert!(res.len() >= 32 * 32);
    let shift1 = bit_depth as i32 - 4;
    let shift2 = 11;

    for row in 0..32 {
        let src = &res[row * 32..row * 32 + 32];
        let dst = &mut tmp[row * 32..row * 32 + 32];
        fwd_transform_1d_32(src, dst, shift1);
    }

    let mut col = [0i32; 32];
    let mut transformed = [0i32; 32];
    for c in 0..32 {
        for r in 0..32 {
            col[r] = tmp[r * 32 + c];
        }
        fwd_transform_1d_32(&col, &mut transformed, shift2);
        for r in 0..32 {
            out[r * 32 + c] = transformed[r];
        }
    }
}

/// Starting Rice parameter of a coefficient group under persistent Rice
/// adaptation (RExt §9.3.3.11). The statistic is banked by component and by
/// whether the block is transformed; RDOQ never sees transquant-bypass blocks,
/// so transform skip alone selects the "non-transformed" bank — the same index
/// `encode_residual` updates when the levels are coded.
#[inline]
fn persistent_rice_seed(ctx: &ContextSet, is_luma: bool, transform_skip: bool) -> u32 {
    u32::from(ctx.stat_coeff[usize::from(!is_luma) * 2 + usize::from(transform_skip)] / 4)
}

#[inline]
fn coeff_remaining_bits(value: u32, rice: u32) -> f32 {
    crate::cabac::residual::coeff_remaining_bin_count(value, rice) as f32
}

/// Frozen CABAC costs for the last significant coordinate on each axis.
/// Positions in one prefix group have the same number of suffix bins.
struct LastSigBits {
    x: [f32; 10],
    y: [f32; 10],
}

impl LastSigBits {
    #[inline]
    fn new(ctx: &ContextSet, log2_size: u32, scan_idx: u8, is_luma: bool) -> Self {
        let (offset, shift) = last_sig_context(log2_size, is_luma);
        let max_group = last_sig_group((1usize << log2_size) - 1) as usize;
        // Vertical scans signal the row using the x context and vice versa.
        let (x_models, y_models) = if scan_idx == 2 {
            (&ctx.last_sig_coeff_y_prefix, &ctx.last_sig_coeff_x_prefix)
        } else {
            (&ctx.last_sig_coeff_x_prefix, &ctx.last_sig_coeff_y_prefix)
        };
        let mut x = [0.0; 10];
        let mut y = [0.0; 10];
        let (mut xp, mut yp) = (0.0, 0.0);
        // Each successive group extends the same unary prefix by one
        // bin. Keep each axis's additions in bitstream order.
        for group in 0..max_group {
            let ci = (offset + (group >> shift)).min(x_models.len() - 1);
            let xm = x_models[ci];
            let ym = y_models[ci];
            let suffix = (group.saturating_sub(2) / 2) as f32;
            x[group] = xp + xm.estimated_bits(0) + suffix;
            y[group] = yp + ym.estimated_bits(0) + suffix;
            xp += xm.estimated_bits(1);
            yp += ym.estimated_bits(1);
        }
        // The longest prefix has no terminating zero.
        let suffix = ((max_group - 2) / 2) as f32;
        x[max_group] = xp + suffix;
        y[max_group] = yp + suffix;
        Self { x, y }
    }

    #[inline]
    fn bits(&self, col: usize, row: usize) -> f32 {
        self.x[last_sig_group(col) as usize] + self.y[last_sig_group(row) as usize]
    }
}

#[derive(Clone, Copy)]
struct RdoqDistortion {
    factor: i64,
    add: i64,
    shift: u32,
    scale: f32,
}

impl RdoqDistortion {
    #[inline]
    fn new(n: usize, qp: u8, bit_depth: u8) -> Self {
        let log2n = n.trailing_zeros() as i32;
        let shift = (bit_depth as i32 + log2n - 5) as u32;
        let exponent = 2 * (bit_depth as i32 + log2n - 15);
        let scale = if exponent >= 0 {
            (1u32 << exponent as u32) as f32
        } else {
            1.0 / (1u32 << (-exponent) as u32) as f32
        };
        Self {
            factor: DEQUANT_SCALE[(qp % 6) as usize] * (1i64 << (qp / 6)),
            add: 1i64 << (shift - 1),
            shift,
            scale,
        }
    }

    /// Squared reconstruction error of coding `level` for a coefficient of
    /// magnitude `coeff_abs`, `m` its scaling-list factor (16 when flat).
    #[inline]
    fn coefficient_cost(self, coeff_abs: i64, level: u32, m: i64) -> f32 {
        let dequant = ((level as i64 * self.factor * m + self.add) >> self.shift).clamp(0, 32767);
        let error = coeff_abs - dequant;
        (error * error) as f32 * self.scale
    }
}

pub(crate) struct RdoqTb<'a> {
    pub coeff: &'a [i32],
    pub n: usize,
    pub qp: u8,
    pub bit_depth: u8,
    pub scan: &'a [(usize, usize)],
    pub scan_idx: u8,
    pub lambda: f32,
    /// The picture's scaling list for this TB size and component, `None`
    /// when flat.
    pub scaling: Option<&'a ScalingTable>,
    /// Whether the TB is transform-skipped: with RExt
    /// `transform_skip_context_enabled_flag` its sig_coeff_flags are priced
    /// on the dedicated single context.
    pub transform_skip: bool,
}

/// Per-coefficient quantizer multiplier and scaling factor of a TB: the flat
/// `(QUANT_SCALE[qp % 6], 16)` or the scaling list's own.
#[derive(Clone, Copy)]
struct CoeffScale<'a> {
    q_scale: i64,
    table: Option<(&'a [i32], &'a [i32])>,
}

impl<'a> CoeffScale<'a> {
    #[inline]
    fn new(qp: u8, scaling: Option<&'a ScalingTable>) -> Self {
        let rem = (qp % 6) as usize;
        Self {
            q_scale: QUANT_SCALE[rem],
            table: scaling.map(|s| (&s.qc[rem][..], &s.m[..])),
        }
    }

    /// Forward quantizer multiplier (`QUANT_SCALE` scaled by `16 / m`).
    #[inline]
    fn qs(self, pos: usize) -> i64 {
        self.table
            .map_or(self.q_scale, |(qc, _)| i64::from(qc[pos]))
    }

    /// Dequantizer scaling factor `m`.
    #[inline]
    fn m(self, pos: usize) -> i64 {
        self.table.map_or(16, |(_, m)| i64::from(m[pos]))
    }
}

fn rdoq_lambda_scale() -> f32 {
    1.0
}

fn rdoq_disabled() -> bool {
    false
}

/// Two-bit CABAC context from coded groups in raster order. Shifting the
/// current group to bit zero leaves zeroes below the bottom row, even for
/// the 8×8 grid. The right edge still needs a check to prevent row wrap.
#[inline]
fn coded_group_neighbors(flags: u64, grid: usize, column: usize, side: usize) -> u8 {
    let neighbors = flags >> grid;
    let right = (column + 1 < side) & (neighbors & 2 != 0);
    let below = neighbors & (1 << side) != 0;
    u8::from(right) | (u8::from(below) << 1)
}

/// Rate-distortion optimized quantization for a committed luma or chroma mode.
fn rdoq_with_sign_hiding_into(
    tb: &RdoqTb<'_>,
    is_luma: bool,
    cbf_depth: usize,
    ctx: &ContextSet,
    levels: &mut [i16; MAX_TB],
    scratch: &mut RdoqScratch,
    check_only: bool,
) -> bool {
    // A 4×4 TB has exactly one coefficient group. Specializing just this
    // common case removes the multi-group bookkeeping and fixes the scan
    // and last-position table sizes without duplicating the search logic.
    if tb.n == 4 {
        rdoq_block::<true>(tb, is_luma, cbf_depth, ctx, levels, scratch, check_only)
    } else {
        rdoq_block::<false>(tb, is_luma, cbf_depth, ctx, levels, scratch, check_only)
    }
}

fn rdoq_block<const FOUR: bool>(
    tb: &RdoqTb<'_>,
    is_luma: bool,
    cbf_depth: usize,
    ctx: &ContextSet,
    levels: &mut [i16; MAX_TB],
    scratch: &mut RdoqScratch,
    check_only: bool,
) -> bool {
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    let batched = std::is_x86_feature_detected!("avx2");
    #[cfg(not(all(target_arch = "x86_64", feature = "avx")))]
    let batched = cfg!(all(target_arch = "aarch64", feature = "neon"));
    if rdoq_disabled() {
        quantize_impl_into(
            tb.coeff,
            tb.n,
            tb.qp,
            tb.bit_depth,
            Some(tb.scan_idx),
            tb.scaling,
            levels,
        );
        return levels[..tb.n * tb.n].iter().any(|&level| level != 0);
    }
    let RdoqTb {
        coeff,
        n,
        qp,
        bit_depth,
        scan,
        scan_idx,
        lambda,
        scaling,
        transform_skip,
    } = *tb;
    debug_assert!(!FOUR || n == 4);
    let n = if FOUR { 4 } else { n };
    let lambda = lambda * rdoq_lambda_scale();
    let weights = rdoq_weights_for(n, is_luma, scratch.perceptual);
    let single_sig_ctx = ctx.transform_skip_context && (transform_skip || ctx.transquant_bypass);
    const GROUP_SIZE: usize = 16;

    let num_coeffs = n * n;
    debug_assert_eq!(scan.len(), num_coeffs);
    debug_assert!(matches!(n, 4 | 8 | 16 | 32));
    let log2_size = n.trailing_zeros();
    let sb_side = n / 4;
    let sb_scan = crate::dct::sb_scan_for(log2_size, scan_idx);

    let q_bits = 14 + qp as i64 / 6 + (15 - bit_depth as i64 - log2_size as i64);
    let cs = CoeffScale::new(qp, scaling);
    let round = 1i64 << (q_bits - 1);
    // The reverse scan returns a zero block when none of the rounded
    // magnitudes can seed its last coefficient. Test in raster order so
    // blocks with a nonzero low-frequency coefficient exit this check early.
    let block = &coeff[..num_coeffs];
    let all_zero = if let Some((qc, _)) = cs.table {
        block
            .iter()
            .zip(&qc[..num_coeffs])
            .all(|(&c, &q)| i64::from(c.unsigned_abs()) * i64::from(q) < round)
    } else {
        let max_zero = u32::try_from((round - 1) / cs.q_scale).unwrap_or(u32::MAX);
        let (groups, _) = block.as_chunks::<GROUP_SIZE>();
        groups
            .iter()
            .all(|group| group.iter().map(|c| c.unsigned_abs()).max().unwrap_or(0) <= max_zero)
    };
    if all_zero {
        if !check_only {
            levels[..num_coeffs].fill(0);
        }
        return false;
    }
    debug_assert_eq!(scan, crate::dct::coeff_scan(log2_size, scan_idx));
    let positions = crate::dct::coeff_scan_offsets(log2_size, scan_idx);
    let sig_contexts = sig_coeff_contexts(log2_size, scan_idx, is_luma, single_sig_ctx);
    let distortion = RdoqDistortion::new(n, qp, bit_depth);

    let rd_sign_hiding = scratch.rd_sign_hiding;
    let RdoqScratch {
        perceptual: _,
        rd_sign_hiding: _,
        cost_coeff,
        cost_coeff0,
        cost_sig,
        cost_group_sig,
    } = scratch;
    #[cfg(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(target_arch = "x86_64", feature = "avx")
    ))]
    if batched {
        #[cfg(target_arch = "x86_64")]
        use crate::avx::prepare_rdoq_avx2 as prepare;
        #[cfg(target_arch = "aarch64")]
        use crate::neon::prepare_rdoq_neon as prepare;
        // Reuse the output buffer for the initial rounded magnitudes. The
        // coefficient scan replaces each entry with the chosen magnitude.
        // SAFETY: AArch64 provides NEON and the x86 path checks AVX2 above.
        // Both kernels check the lengths before processing a block.
        unsafe {
            prepare(
                block,
                cs.table.map(|(quant, _)| quant),
                cs.q_scale as u32,
                q_bits as u32,
                distortion.scale,
                weights,
                levels,
                cost_coeff0,
            );
        }
    }
    // Above the last rounded nonzero, only uncoded distortion and zero
    // levels are needed. Preserve its reverse-order sum for both costs.
    let mut block_uncoded_cost = 0.0;
    let uncoded_distortion =
        |coeff_abs: i64, weight: f32| (coeff_abs * coeff_abs) as f32 * distortion.scale * weight;
    let initial_last = positions
        .iter()
        .enumerate()
        .rfind(|&(_, &pos)| {
            let pos = pos as usize;
            if batched {
                if levels[pos] != 0 {
                    return true;
                }
                block_uncoded_cost += cost_coeff0[pos];
            } else {
                let coeff_abs = i64::from(coeff[pos].unsigned_abs());
                if coeff_abs * cs.qs(pos) >= round {
                    return true;
                }
                levels[pos] = 0;
                block_uncoded_cost +=
                    uncoded_distortion(coeff_abs, weights.map_or(1.0, |w| w[pos]));
            }
            false
        })
        .expect("the zero-block check found a rounded nonzero")
        .0;
    let mut base_cost = block_uncoded_cost;
    let last_group = if FOUR { 0 } else { initial_last / GROUP_SIZE };

    // Persistent Rice adaptation seeds each coefficient group from the
    // running statistic instead of 0, read from the same bank the emitter
    // uses (see [`persistent_rice_seed`]). The statistic itself is not
    // updated here: RDOQ prices a single candidate block, and the real
    // update happens when the chosen levels are coded.
    let rice = if ctx.persistent_rice {
        persistent_rice_seed(ctx, is_luma, transform_skip)
    } else {
        0
    };

    // One bit per 4×4 group in raster order, at most 8×8 groups.
    // Each group is visited once, so a discarded group stays clear.
    let mut group_flags = 0u64;
    let mut carry_c1 = 1i32;

    for group in (0..=last_group).rev() {
        // The last/non-coded group has no coded_sub_block_flag contribution.
        // Set this entry lazily rather than clearing the complete array.
        cost_group_sig[group] = 0.0;
        let group_start = group * GROUP_SIZE;
        let (sbx, sby) = sb_scan[group];
        let group_grid = sbx + sby * sb_side;
        let prev_csbf = coded_group_neighbors(group_flags, group_grid, sbx, sb_side);

        let ctx_set = level_context_set(group, is_luma, carry_c1 == 0);
        let mut rate = GroupRate::empty(rice);
        let mut group_sig_cost = 0.0;
        let mut group_coded_level_and_dist = 0.0;
        let mut group_uncoded_dist = 0.0;

        let sig_indices = sig_contexts.group(group, prev_csbf);
        let group_positions = &positions[group_start..group_start + GROUP_SIZE];
        let active = (initial_last + 1 - group_start).min(GROUP_SIZE);
        for k in (0..active).rev() {
            let scan_pos = group_start + k;
            let pos = usize::from(group_positions[k]);
            let (max_abs, dist0) = if batched {
                (levels[pos] as u32, cost_coeff0[pos])
            } else {
                let coeff_abs = i64::from(coeff[pos]).abs();
                let scaled = coeff_abs * cs.qs(pos);
                (
                    ((scaled + round) >> q_bits).clamp(0, i16::MAX as i64) as u32,
                    uncoded_distortion(coeff_abs, weights.map_or(1.0, |w| w[pos])),
                )
            };
            block_uncoded_cost += dist0;
            let is_last = scan_pos == initial_last;
            let sig_ctx = ctx.sig_coeff_flag[sig_indices[k] as usize];
            // The last position has an implicit significance flag.
            let sig_lambda = if is_last { 0.0 } else { lambda };
            let sig0 = sig_lambda * sig_ctx.estimated_bits(0);
            if max_abs == 0 {
                // Batched preparation already wrote the zero level.
                if !batched {
                    levels[pos] = 0;
                }
                cost_sig[scan_pos] = sig0;
                base_cost += dist0 + sig0;
                group_sig_cost += sig0;
                continue;
            }
            let coeff_abs = i64::from(coeff[pos]).abs();
            let dist_weight = weights.map_or(1.0, |w| w[pos]);
            let sig1 = sig_lambda * sig_ctx.estimated_bits(1);
            let m = cs.m(pos);
            let coded = |abs_level: u32| {
                let dist = distortion.coefficient_cost(coeff_abs, abs_level, m) * dist_weight;
                let rate = rate.level_bits(abs_level, ctx_set, ctx);
                dist + sig1 + lambda * rate
            };
            // Zero wins ties with max, then max wins ties with max - 1.
            let cost_zero = dist0 + sig0;
            if max_abs == 1 {
                // A unit level cannot reset c1 or increase the Rice parameter.
                // Select its cost and advance the counters together, without
                // branching on the result of the RD comparison.
                let cost_one = coded(1);
                let keep = is_last | (cost_one < cost_zero);
                let level = i16::from(keep);
                levels[pos] = if coeff[pos] < 0 { -level } else { level };
                // The last-position search reads these only for kept levels.
                cost_coeff[scan_pos] = cost_one;
                if !batched {
                    cost_coeff0[pos] = dist0;
                }
                let sig = if keep { sig1 } else { sig0 };
                cost_sig[scan_pos] = sig;
                base_cost += if keep { cost_one } else { cost_zero };
                group_sig_cost += sig;
                group_coded_level_and_dist += if keep { cost_one - sig1 } else { 0.0 };
                group_uncoded_dist += if keep { dist0 } else { 0.0 };
                rate.advance_unit(keep);
                continue;
            }
            let (best_level, best_cost) = {
                let cost_max = coded(max_abs);
                let cost_min = coded(max_abs - 1);
                let (level, cost) = if is_last | (max_abs >= 3) | (cost_max < cost_zero) {
                    (max_abs, cost_max)
                } else {
                    (0, cost_zero)
                };
                if cost_min < cost {
                    (max_abs - 1, cost_min)
                } else {
                    (level, cost)
                }
            };
            let best_sig = if best_level == 0 { sig0 } else { sig1 };

            // Subsequent cleanup only reads magnitudes. Store the sign now
            // while the coefficient is hot instead of walking the scan again.
            let level = best_level as i16;
            levels[pos] = if coeff[pos] < 0 { -level } else { level };
            cost_sig[scan_pos] = best_sig;
            base_cost += best_cost;
            group_sig_cost += best_sig;

            if best_level > 0 {
                // Last-position cleanup only reads these for nonzero levels.
                cost_coeff[scan_pos] = best_cost;
                if !batched {
                    cost_coeff0[pos] = dist0;
                }
                group_coded_level_and_dist += best_cost - best_sig;
                group_uncoded_dist += dist0;

                rate.advance(best_level, ctx.persistent_rice);
            }
        }
        carry_c1 = rate.c1;
        // c1_idx counts all chosen nonzeros, even after the eighth flag.
        let group_has_nonzero = rate.c1_idx != 0;

        if group == last_group {
            group_flags |= 1 << group_grid;
            continue;
        }
        if group == 0 {
            group_flags |= u64::from(group_has_nonzero) << group_grid;
            continue;
        }

        let cg_ctx = if is_luma {
            (prev_csbf != 0) as usize
        } else {
            2 + (prev_csbf != 0) as usize
        };
        let csbf0 = lambda * ctx.coded_sub_block_flag[cg_ctx].estimated_bits(0);
        let csbf1 = lambda * ctx.coded_sub_block_flag[cg_ctx].estimated_bits(1);
        if !group_has_nonzero {
            base_cost += csbf0 - group_sig_cost;
            cost_group_sig[group] = csbf0;
            continue;
        }

        // With an explicitly coded non-zero CG, coefficient zero is inferred
        // significant when no higher position in the group is significant.
        if rate.c1_idx == 1 && levels[group_positions[0] as usize] != 0 {
            base_cost -= cost_sig[group_start];
            group_sig_cost -= cost_sig[group_start];
            cost_sig[group_start] = 0.0;
        }
        let coded_group_cost = base_cost + csbf1;
        let zero_group_cost =
            base_cost + csbf0 + group_uncoded_dist - group_coded_level_and_dist - group_sig_cost;
        if zero_group_cost < coded_group_cost {
            base_cost = zero_group_cost;
            cost_group_sig[group] = csbf0;
            for &pos in group_positions {
                levels[pos as usize] = 0;
            }
        } else {
            base_cost = coded_group_cost;
            cost_group_sig[group] = csbf1;
            group_flags |= 1 << group_grid;
        }
    }

    // Compare the non-zero TU against CBF=0, then move the last-significant
    // position down through trailing unit levels. HM stops once it reaches a
    // level greater than one because discarding it is rarely profitable.
    let cbf = if is_luma {
        ctx.cbf_luma[if cbf_depth == 0 { 1 } else { 0 }]
    } else {
        ctx.cbf_chroma[cbf_depth.min(4)]
    };
    let mut best_cost = block_uncoded_cost + lambda * cbf.estimated_bits(0);
    base_cost += lambda * cbf.estimated_bits(1);
    let p = FrozenTbCost {
        positions,
        last_bits: LastSigBits::new(ctx, log2_size, scan_idx, is_luma),
        is_luma,
        weights,
        sig_contexts,
    };
    let mut best_last_p1 = 0usize;
    let mut stop = false;
    for group in (0..=last_group).rev() {
        base_cost -= cost_group_sig[group];
        let (sbx, sby) = sb_scan[group];
        let group_grid = sbx + sby * sb_side;
        if group_flags & (1 << group_grid) == 0 {
            continue;
        }
        let group_start = group * GROUP_SIZE;
        let group_end = (group_start + GROUP_SIZE).min(initial_last + 1);
        for (k, &pos) in positions[group_start..group_end].iter().enumerate().rev() {
            let scan_pos = group_start + k;
            let pos = pos as usize;
            let level = levels[pos].unsigned_abs() as u32;
            if level != 0 {
                let (row, col) = (pos >> log2_size, pos & (n - 1));
                let total = base_cost + lambda * p.last_bits.bits(col, row) - cost_sig[scan_pos];
                if total < best_cost {
                    best_cost = total;
                    best_last_p1 = scan_pos + 1;
                }
                if level > 1 {
                    stop = true;
                    break;
                }
                base_cost += cost_coeff0[pos] - cost_coeff[scan_pos];
            } else {
                base_cost -= cost_sig[scan_pos];
            }
        }
        if stop {
            break;
        }
    }

    if check_only {
        // Sign hiding can only adjust a group with at least two nonzero
        // levels, so it cannot change whether the block has a residual.
        return best_last_p1 != 0;
    }
    if best_last_p1 == 0 {
        levels[..num_coeffs].fill(0);
        return false;
    }

    // Everything above the first candidate last position is zero already.
    for &pos in &positions[best_last_p1..=initial_last] {
        levels[pos as usize] = 0;
    }

    // No coefficient group can reach the four-position span for sign hiding.
    if best_last_p1 <= 4 {
        return true;
    }
    if !rd_sign_hiding || !rd_sign_hiding_repair(tb, levels, ctx, &p, best_last_p1 - 1) {
        // Later groups are empty. The HDQ repair checks the span in each
        // group, so it also handles a single remaining unit level directly.
        let active = &positions[..best_last_p1.next_multiple_of(GROUP_SIZE)];
        sign_bit_hiding_hdq(
            levels, coeff, n, scan_idx, active, qp, bit_depth, scaling, false,
        );
    }
    true
}

/// Inter RDOQ reports the coded-block flag. A skip probe only needs that flag.
pub(crate) fn rdoq_inter(
    tb: &RdoqTb<'_>,
    is_luma: bool,
    ctx: &ContextSet,
    levels: &mut [i16],
    scratch: &mut RdoqScratch,
    check_only: bool,
) -> bool {
    let levels = levels.try_into().expect("RDOQ buffer has MAX_TB elements");
    rdoq_with_sign_hiding_into(tb, is_luma, 0, ctx, levels, scratch, check_only)
}

/// Winner-only RDOQ for a committed luma mode.
pub(crate) fn rdoq_luma_with_sign_hiding_into(
    tb: &RdoqTb<'_>,
    ctx: &ContextSet,
    levels: &mut [i16],
    scratch: &mut RdoqScratch,
) {
    let levels = levels.try_into().expect("RDOQ buffer has MAX_TB elements");
    rdoq_with_sign_hiding_into(tb, true, 0, ctx, levels, scratch, false);
}

/// Winner-only RDOQ for a committed chroma mode. Chroma uses its own
/// significant-coefficient, coefficient-group, greater1/greater2 and CBF
/// contexts while sharing the same HM-style significance, level, CG, CBF and
/// last-position optimization as luma.
pub(crate) fn rdoq_chroma_with_sign_hiding_into(
    tb: &RdoqTb<'_>,
    ctx: &ContextSet,
    levels: &mut [i16],
    scratch: &mut RdoqScratch,
) {
    let levels = levels.try_into().expect("RDOQ buffer has MAX_TB elements");
    rdoq_with_sign_hiding_into(tb, false, 0, ctx, levels, scratch, false);
}

/// Depth-aware luma RDOQ used by child TUs in the transform quadtree.
pub(crate) fn rdoq_luma_at_depth_with_sign_hiding_into(
    tb: &RdoqTb<'_>,
    trafo_depth: usize,
    ctx: &ContextSet,
    levels: &mut [i16],
    scratch: &mut RdoqScratch,
) {
    let levels = levels.try_into().expect("RDOQ buffer has MAX_TB elements");
    rdoq_with_sign_hiding_into(tb, true, trafo_depth, ctx, levels, scratch, false);
}

/// Depth-aware chroma RDOQ used by child TUs in the transform quadtree.
pub(crate) fn rdoq_chroma_at_depth_with_sign_hiding_into(
    tb: &RdoqTb<'_>,
    trafo_depth: usize,
    ctx: &ContextSet,
    levels: &mut [i16],
    scratch: &mut RdoqScratch,
) {
    let levels = levels.try_into().expect("RDOQ buffer has MAX_TB elements");
    rdoq_with_sign_hiding_into(tb, false, trafo_depth, ctx, levels, scratch, false);
}

/// Forward quantization followed by HEVC sign-data hiding.
///
/// `scan_idx` selects the TU's sub-block-major coefficient scan. The level
/// adjustment is the distortion-only `signBitHidingHDQ` method used by HM: for
/// each eligible 4×4 coefficient group, change the cheapest magnitude by one so
/// the parity of the absolute-level sum carries the first significant sign.
#[inline]
pub(crate) fn quantize_with_sign_hiding_into(
    coeff: &[i32],
    n: usize,
    qp: u8,
    bit_depth: u8,
    scan_idx: u8,
    scaling: Option<&ScalingTable>,
    out: &mut [i16],
) {
    let out = out
        .try_into()
        .expect("quantization output buffer has MAX_TB elements");
    quantize_impl_into(coeff, n, qp, bit_depth, Some(scan_idx), scaling, out);
}

fn quantize_impl_into(
    coeff: &[i32],
    n: usize,
    qp: u8,
    bit_depth: u8,
    sign_hiding_scan: Option<u8>,
    scaling: Option<&ScalingTable>,
    out: &mut [i16; MAX_TB],
) {
    let log2n = n.trailing_zeros() as i64;
    let bd = bit_depth as i64;
    let q_bits = 14 + (qp as i64) / 6 + (15 - bd - log2n);
    let cs = CoeffScale::new(qp, scaling);
    let offset = 171i64 << (q_bits - 9); // intra
    // An arithmetic shift rounds down. For negative products use
    // ceil((product - offset) / 2^q) = (product + 2^q - 1 - offset) >> q.
    // This keeps the signed multiply and lets both loops vectorize.
    let negative_offset = (1i64 << q_bits) - 1 - offset;
    let quantize = |c: i32, q: i64| {
        let bias = if c < 0 { negative_offset } else { offset };
        let signed = (i64::from(c) * q + bias) >> q_bits;
        signed.clamp(i16::MIN as i64, i16::MAX as i64) as i16
    };
    let len = n * n;
    let pairs = out[..len].iter_mut().zip(&coeff[..len]);
    // The sum is bounded by MAX_TB * 32768.
    let mut abs_sum = 0u32;
    if let Some((qc, _)) = cs.table {
        for ((dst, &c), &q) in pairs.zip(&qc[..len]) {
            *dst = quantize(c, i64::from(q));
            abs_sum += u32::from(dst.unsigned_abs());
        }
    } else {
        for (dst, &c) in pairs {
            *dst = quantize(c, cs.q_scale);
            abs_sum += u32::from(dst.unsigned_abs());
        }
    }

    // HM avoids testing the degenerate one-coefficient, unit-level TU.
    if abs_sum >= 2
        && let Some(scan_idx) = sign_hiding_scan
    {
        let scan = crate::dct::coeff_scan_offsets(n.trailing_zeros(), scan_idx);
        sign_bit_hiding_hdq(out, coeff, n, scan_idx, scan, qp, bit_depth, scaling, true);
    }
}

/// One bit per occupied position in the group's scan order, the parity of
/// the level sum, and whether any magnitude clears the greater1 carry.
#[inline]
fn sign_group(levels: &[i16; MAX_TB], n: usize, group: &[u16], scan_idx: u8) -> (u16, bool, bool) {
    #[cfg(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(target_arch = "x86_64", feature = "avx")
    ))]
    {
        #[cfg(target_arch = "x86_64")]
        use crate::avx::sign_group_sse2 as summarize;
        #[cfg(target_arch = "aarch64")]
        use crate::neon::sign_group_neon as summarize;

        // All scans start at the upper left of a 4×4 group. Assign each raster
        // lane its scan bit so the SIMD paths can load four contiguous rows.
        static BITS: [[u16; 16]; 3] = {
            let mut bits = [[0; 16]; 3];
            let mut k = 0;
            while k < 16 {
                let (r, c) = crate::dct::DIAG_SCAN_4X4[k];
                bits[0][r * 4 + c] = 1 << k;
                bits[1][k] = 1 << k;
                bits[2][(k % 4) * 4 + k / 4] = 1 << k;
                k += 1;
            }
            bits
        };
        let block = &levels[usize::from(group[0])..];
        let bits = &BITS[usize::from(scan_idx)];
        summarize(block, n, bits)
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(target_arch = "x86_64", feature = "avx")
    )))]
    {
        debug_assert!(scan_idx < 3 && n >= 4);
        let mut mask = 0;
        let mut parity = 0;
        let mut large = false;
        for (k, &pos) in group.iter().enumerate() {
            let level = levels[usize::from(pos)];
            mask |= u16::from(level != 0) << k;
            parity ^= level;
            large |= level.unsigned_abs() > 1;
        }
        (mask, parity & 1 != 0, large)
    }
}

#[allow(clippy::too_many_arguments)]
fn sign_bit_hiding_hdq(
    levels: &mut [i16; MAX_TB],
    coeff: &[i32],
    n: usize,
    scan_idx: u8,
    scan: &[u16],
    qp: u8,
    bit_depth: u8,
    scaling: Option<&ScalingTable>,
    use_rounded_magnitude: bool,
) {
    const GROUP_SIZE: usize = 16;
    const SBH_THRESHOLD: usize = 4;
    const SIMD_GROUPS: bool = cfg!(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(target_arch = "x86_64", feature = "avx")
    ));

    let num_coeffs = n * n;
    debug_assert_eq!(num_coeffs % GROUP_SIZE, 0);
    debug_assert!(coeff.len() >= num_coeffs);
    debug_assert!(scan.len() <= num_coeffs && scan.len().is_multiple_of(GROUP_SIZE));
    let log2n = n.trailing_zeros() as i64;
    let q_bits = 14 + qp as i64 / 6 + (15 - bit_depth as i64 - log2n);
    let q_bits_8 = q_bits - 8;
    let cs = CoeffScale::new(qp, scaling);
    let quant_offset = 171i64 << (q_bits - 9);

    let mut found_last_group = false;
    for group in scan.as_chunks::<GROUP_SIZE>().0.iter().rev() {
        let row_major = |i: usize| usize::from(group[i]);
        let is_last_group = !found_last_group;
        let (first_nz, last_nz, sign_bit) = if SIMD_GROUPS {
            let (mask, odd, _) = sign_group(levels, n, group, scan_idx);
            if mask == 0 {
                continue;
            }
            found_last_group = true;
            let (first, last) = group_span(mask);
            let negative = levels[row_major(first)] < 0;
            if (last - first < SBH_THRESHOLD) | (negative == odd) {
                continue;
            }
            (first, last, negative)
        } else {
            // With scalar loads, check parity before looking for the last
            // coefficient. Most groups don't need a repair.
            let mut occupied = [0i16; 4];
            let mut parity = [0i16; 4];
            for k in 0..4 {
                let start = row_major(0) + k * n;
                let row = &levels[start..start + 4];
                for j in 0..4 {
                    occupied[j] |= row[j];
                    parity[j] ^= row[j];
                }
            }
            if occupied == [0; 4] {
                continue;
            }
            found_last_group = true;
            let nonzero = |&i: &usize| levels[row_major(i)] != 0;
            let first = (0..GROUP_SIZE).find(nonzero).unwrap();
            let negative = levels[row_major(first)] < 0;
            let sum = parity[0] ^ parity[1] ^ parity[2] ^ parity[3];
            if negative == (sum & 1 != 0) {
                continue;
            }
            let last = (0..GROUP_SIZE).rfind(nonzero).unwrap();
            if last - first < SBH_THRESHOLD {
                continue;
            }
            (first, last, negative)
        };
        let search_top = if is_last_group {
            last_nz
        } else {
            GROUP_SIZE - 1
        };
        let mut best_error = -1;
        let mut best_pos = 0;
        let mut best_delta = 0;

        let mut consider = |i: usize| {
            let pos = row_major(i);
            let level = levels[pos];
            let scaled = i64::from(coeff[pos].unsigned_abs()) * cs.qs(pos);
            let delta = if use_rounded_magnitude {
                // Subtracting the rounded multiple of 2^q leaves the low
                // bits of the biased product minus the bias, even at clipping.
                (((scaled + quant_offset) & ((1 << q_bits) - 1)) - quant_offset) >> q_bits_8
            } else {
                // The reconstruction term is a multiple of 2^q_bits.
                (scaled >> q_bits_8) - (i64::from(level.unsigned_abs()) << 8)
            };

            // The preferred adjustment costs -|delta|. A zero level
            // always has nonnegative delta, including in the dead zone.
            // Keep the reverse scan and strict comparison for ties.
            let error = delta.abs();
            let removes_first = (i == first_nz) & (level.unsigned_abs() == 1) & (delta <= 0);
            let changes_sign = (i < first_nz) & ((coeff[pos] < 0) != sign_bit);
            if (error > best_error) & !removes_first & !changes_sign {
                best_error = error;
                best_pos = pos;
                best_delta = delta;
            }
        };
        // Above the first nonzero neither sign restriction can apply.
        // Keep the reverse visit order across the two ranges for ties.
        for i in (first_nz + 1..=search_top).rev() {
            consider(i);
        }
        for i in (0..=first_nz).rev() {
            consider(i);
        }
        debug_assert!(best_error >= 0);
        let pos = best_pos;
        let best_change = if (levels[pos] == 0 || best_delta > 0)
            && levels[pos] != i16::MAX
            && levels[pos] != i16::MIN
        {
            1
        } else {
            -1
        };
        let adjusted = if coeff[pos] >= 0 {
            levels[pos] as i32 + best_change
        } else {
            levels[pos] as i32 - best_change
        };
        levels[pos] = adjusted.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }
}

/// Dequantisation: level → transform coefficient (spec 8.6.3).
#[inline]
#[cfg_attr(
    any(
        all(target_arch = "aarch64", feature = "neon"),
        all(target_arch = "x86_64", feature = "avx")
    ),
    allow(dead_code)
)]
pub(crate) fn dequantize_into(
    level: &[i16],
    n: usize,
    qp: u8,
    bit_depth: u8,
    out: &mut [i32; MAX_TB],
) {
    let log2n = n.trailing_zeros() as i64;
    let bd = bit_depth as i64;
    let bd_shift = bd + log2n - 5;
    let add = 1i64 << (bd_shift - 1);
    let scale = DEQUANT_SCALE[(qp % 6) as usize];
    let per = 1i64 << ((qp as i64) / 6);
    let factor = scale * per * 16;
    for (dst, &level) in out[..n * n].iter_mut().zip(&level[..n * n]) {
        *dst = ((level as i64 * factor + add) >> bd_shift).clamp(-32768, 32767) as i32;
    }
}

/// Transform skip, forward direction: scale the residual onto the same
/// fixed-point range as the transform output (`res << (15 − bitDepth −
/// log2 n)`), so quantization and RDOQ apply unchanged.
pub(crate) fn transform_skip_fwd_into(res: &[i32], n: usize, bit_depth: u8, out: &mut [i32]) {
    let shift = 15 - u32::from(bit_depth) - n.trailing_zeros();
    for (dst, &r) in out[..n * n].iter_mut().zip(&res[..n * n]) {
        *dst = r << shift;
    }
}

/// Transform skip, inverse direction (§8.6.4.2 with `extended_precision`
/// off): `r = d << (5 + log2 n)`, then the normal `bdShift = 20 − bitDepth`
/// rounding of the second inverse-transform stage.
pub(crate) fn transform_skip_inv_into(coeff: &[i32], n: usize, bit_depth: u8, out: &mut [i32]) {
    let ts_shift = 5 + n.trailing_zeros();
    let bd_shift = 20 - u32::from(bit_depth);
    let add = 1i32 << (bd_shift - 1);
    for (dst, &c) in out[..n * n].iter_mut().zip(&coeff[..n * n]) {
        *dst = ((c << ts_shift) + add) >> bd_shift;
    }
}

/// Closed-loop quantization of a transform-skipped intra TB under implicit
/// RDPCM (RExt §8.6.8 applied to lossy transform skip): along each
/// prediction line (`vertical` = mode 26, else mode 10) the decoder adds the
/// reconstructed residual of the previous sample, so every sample is quantized
/// against its reconstructed predecessor, exactly as HM's
/// `applyForwardRDPCM` does (`transformSkipQuantOneSample` with the
/// half-rounding offset, then `invTrSkipDeQuantOneSample`). `rotate` is
/// `transform_skip_rotation_enabled_flag`: coefficient position
/// `n² − 1 − p` carries sample `p` (§8.6.4.2), which also selects the scaling
/// list entry. Writes the raster coefficient levels to `levels` and the
/// reconstructed raster residual to `inverse`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rdpcm_transform_skip_quantize_into(
    residual: &[i32],
    n: usize,
    qp: u8,
    bit_depth: u8,
    scaling: Option<&ScalingTable>,
    vertical: bool,
    rotate: bool,
    levels: &mut [i16; MAX_TB],
    inverse: &mut [i32; MAX_TB],
) {
    let len = n * n;
    debug_assert!(residual.len() >= len);
    let log2n = n.trailing_zeros() as i64;
    let bd = i64::from(bit_depth);
    let fwd_shift = 15 - bd - log2n;
    let q_bits = 14 + i64::from(qp) / 6 + fwd_shift;
    let cs = CoeffScale::new(qp, scaling);
    let half = 1i64 << (q_bits - 1);
    let dq_shift = bd + log2n - 5;
    let dq_add = 1i64 << (dq_shift - 1);
    let dq_factor = DEQUANT_SCALE[(qp % 6) as usize] << (i64::from(qp) / 6);
    let ts_shift = 5 + log2n;
    let bd_shift = 20 - bd;
    let bd_add = 1i64 << (bd_shift - 1);
    for line in 0..n {
        let mut accumulator = 0i64;
        for step in 0..n {
            let pos = if vertical {
                step * n + line
            } else {
                line * n + step
            };
            let coeff_pos = if rotate { len - 1 - pos } else { pos };
            let delta = i64::from(residual[pos]) - accumulator;
            let scaled = (delta.abs() << fwd_shift) * cs.qs(coeff_pos);
            let magnitude = ((scaled + half) >> q_bits).min(i64::from(i16::MAX));
            let level = if delta < 0 { -magnitude } else { magnitude };
            levels[coeff_pos] = level as i16;
            let dequant =
                ((level * cs.m(coeff_pos) * dq_factor + dq_add) >> dq_shift).clamp(-32768, 32767);
            let reconstructed = ((dequant << ts_shift) + bd_add) >> bd_shift;
            accumulator += reconstructed;
            inverse[pos] = accumulator as i32;
        }
    }
}

/// Inverse integer transform (spec 8.6.4.2) into reusable output/intermediate
/// buffers. Only the first `n*n` entries are touched.
#[inline]
pub(crate) fn inv_transform_into(
    coeff: &[i32],
    n: usize,
    bit_depth: u8,
    out: &mut [i32; MAX_TB],
    tmp: &mut [i32; MAX_TB],
) {
    match n {
        4 => inv_transform_n::<4>(coeff, &T4, bit_depth, out, tmp),
        8 => inv_transform_n::<8>(coeff, &T8, bit_depth, out, tmp),
        16 => inv_transform_n::<16>(coeff, &T16, bit_depth, out, tmp),
        32 => inv_transform_32(coeff, bit_depth, out, tmp),
        _ => panic!("unsupported transform size {n}"),
    }
}

/// Inverse transform paired with [`fwd_transform_intra_luma_into`].
#[inline]
pub(crate) fn inv_transform_intra_luma_into(
    coeff: &[i32],
    n: usize,
    bit_depth: u8,
    out: &mut [i32; MAX_TB],
    tmp: &mut [i32; MAX_TB],
) {
    if n == 4 {
        inv_transform_n::<4>(coeff, &DST4, bit_depth, out, tmp);
    } else {
        inv_transform_into(coeff, n, bit_depth, out, tmp);
    }
}

#[inline]
fn inv_transform_n<const N: usize>(
    coeff: &[i32],
    t: &[[i32; N]; N],
    bit_depth: u8,
    out: &mut [i32; MAX_TB],
    tmp: &mut [i32; MAX_TB],
) {
    let bd = bit_depth as i32;
    let shift1 = 7i32;
    let add1 = 1i32 << (shift1 - 1);
    let shift2 = 20 - bd;
    let add2 = 1i32 << (shift2 - 1);

    // i32 accumulation is exact (dequant clamps to ±32768); basis rows are read
    // contiguously and zero coefficients are skipped — residual blocks are
    // mostly zero, so the skip removes the bulk of the work.
    let mut acc = [0i32; N];

    // Stage 1 (columns): tmp[m*N+c] = clip( Σ_k T[k][m]·coeff[k*N+c] ) >> 7
    for c in 0..N {
        acc[..N].fill(0);
        for k in 0..N {
            let ck = coeff[k * N + c];
            if ck == 0 {
                continue;
            }
            let trow = &t[k];
            for m in 0..N {
                acc[m] += trow[m] * ck;
            }
        }
        for m in 0..N {
            tmp[m * N + c] = ((acc[m] + add1) >> shift1).clamp(-32768, 32767);
        }
    }

    // Stage 2 (rows): out[r*N+m] = ( Σ_k T[k][m]·tmp[r*N+k] ) >> (20-bd)
    for r in 0..N {
        acc[..N].fill(0);
        let rowv = &tmp[r * N..r * N + N];
        for k in 0..N {
            let rk = rowv[k];
            if rk == 0 {
                continue;
            }
            let trow = &t[k];
            for m in 0..N {
                acc[m] += trow[m] * rk;
            }
        }
        for m in 0..N {
            out[r * N + m] = (acc[m] + add2) >> shift2;
        }
    }
}

/// HM-style partial-butterfly inverse. For very sparse vectors, the existing
/// zero-skipping matrix path is cheaper, so retain it below eleven non-zeros.
#[inline]
fn inv_transform_1d_32(src: &[i32], dst: &mut [i32], shift: i32, output_min: i32, output_max: i32) {
    debug_assert!(src.len() >= 32 && dst.len() >= 32);
    let nonzero = src[..32].iter().filter(|&&value| value != 0).count();
    if nonzero <= 10 {
        for m in 0..32 {
            let mut sum = 0i32;
            for k in 0..32 {
                let value = src[k];
                if value != 0 {
                    sum += T32[k][m] * value;
                }
            }
            dst[m] = round_shift_i32(sum, shift).clamp(output_min, output_max);
        }
        return;
    }

    let mut o = [0i32; 16];
    for k in 0..16 {
        let mut sum = 0i32;
        for j in (1..32).step_by(2) {
            sum += T32[j][k] * src[j];
        }
        o[k] = sum;
    }

    let mut eo = [0i32; 8];
    for k in 0..8 {
        let mut sum = 0i32;
        for j in (2..32).step_by(4) {
            sum += T32[j][k] * src[j];
        }
        eo[k] = sum;
    }

    let mut eeo = [0i32; 4];
    for k in 0..4 {
        let mut sum = 0i32;
        for j in (4..32).step_by(8) {
            sum += T32[j][k] * src[j];
        }
        eeo[k] = sum;
    }

    let mut eeeo = [0i32; 2];
    let mut eeee = [0i32; 2];
    for k in 0..2 {
        eeeo[k] = T32[8][k] * src[8] + T32[24][k] * src[24];
        eeee[k] = T32[0][k] * src[0] + T32[16][k] * src[16];
    }

    let mut eee = [0i32; 4];
    for k in 0..2 {
        eee[k] = eeee[k] + eeeo[k];
        eee[k + 2] = eeee[1 - k] - eeeo[1 - k];
    }

    let mut ee = [0i32; 8];
    for k in 0..4 {
        ee[k] = eee[k] + eeo[k];
        ee[k + 4] = eee[3 - k] - eeo[3 - k];
    }

    let mut e = [0i32; 16];
    for k in 0..8 {
        e[k] = ee[k] + eo[k];
        e[k + 8] = ee[7 - k] - eo[7 - k];
    }

    for k in 0..16 {
        dst[k] = round_shift_i32(e[k] + o[k], shift).clamp(output_min, output_max);
        dst[k + 16] = round_shift_i32(e[15 - k] - o[15 - k], shift).clamp(output_min, output_max);
    }
}

#[inline]
fn inv_transform_32(
    coeff: &[i32],
    bit_depth: u8,
    out: &mut [i32; MAX_TB],
    tmp: &mut [i32; MAX_TB],
) {
    debug_assert!(coeff.len() >= 32 * 32);
    let shift1 = 7;
    let shift2 = 20 - bit_depth as i32;
    let mut col = [0i32; 32];
    let mut transformed = [0i32; 32];

    for c in 0..32 {
        for r in 0..32 {
            col[r] = coeff[r * 32 + c];
        }
        inv_transform_1d_32(&col, &mut transformed, shift1, -32768, 32767);
        for r in 0..32 {
            tmp[r * 32 + c] = transformed[r];
        }
    }

    for r in 0..32 {
        let src = &tmp[r * 32..r * 32 + 32];
        let dst = &mut out[r * 32..r * 32 + 32];
        inv_transform_1d_32(src, dst, shift2, i32::MIN, i32::MAX);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rdpcm_transform_skip_quantizer_reconstructs_closed_loop() {
        // A horizontal ramp under horizontal RDPCM: every delta is the same,
        // so the decoder's accumulation must land within one quantization
        // step of the original at every sample, with no drift along the line.
        let mut residual = [0i32; MAX_TB];
        for row in 0..4 {
            for col in 0..4 {
                residual[row * 4 + col] = 5 * col as i32 + row as i32 - 3;
            }
        }
        for rotate in [false, true] {
            let mut levels = [0i16; MAX_TB];
            let mut inverse = [0i32; MAX_TB];
            rdpcm_transform_skip_quantize_into(
                &residual,
                4,
                20,
                8,
                None,
                false,
                rotate,
                &mut levels,
                &mut inverse,
            );
            // Decoder model: un-rotate, dequantize, transform-skip scale, then
            // accumulate left to right.
            let mut recon = [0i32; 16];
            for (pos, r) in recon.iter_mut().enumerate() {
                let coeff_pos = if rotate { 15 - pos } else { pos };
                let d = i64::from(levels[coeff_pos]) * 16 * (DEQUANT_SCALE[20 % 6] << 3);
                let d = (d + (1 << 4)) >> 5; // bdShift = 8 + 2 − 5
                *r = (((d << 7) + (1 << 11)) >> 12) as i32;
            }
            for row in 0..4 {
                for col in 1..4 {
                    recon[row * 4 + col] += recon[row * 4 + col - 1];
                }
            }
            assert_eq!(&recon[..], &inverse[..16]);
            let step = 1 << (20 / 6); // QP 20: step ≈ 2^(QP/6) · 1.26
            for pos in 0..16 {
                assert!(
                    (recon[pos] - residual[pos]).abs() <= step,
                    "pos {pos}: {} vs {}",
                    recon[pos],
                    residual[pos]
                );
            }
        }
    }

    #[test]
    fn transform_skip_scaling_round_trips() {
        // Without quantization, skip's forward scaling and the normative
        // inverse must cancel exactly at every supported depth.
        for bit_depth in [8u8, 10, 12] {
            let max = (1i32 << bit_depth) - 1;
            let res: Vec<i32> = (0..16).map(|i| (i * 37 % (2 * max + 1)) - max).collect();
            let mut coeff = [0i32; 16];
            let mut back = [0i32; 16];
            transform_skip_fwd_into(&res, 4, bit_depth, &mut coeff);
            transform_skip_inv_into(&coeff, 4, bit_depth, &mut back);
            assert_eq!(&back[..], &res[..], "bit depth {bit_depth}");
        }
    }

    /// HEVC basis rows are *approximately* orthonormal: they're integer
    /// approximations, so norms cluster tightly around the ideal N·64² and
    /// off-diagonal correlations are small (tens–low hundreds), not zero. A
    /// structurally wrong row (e.g. permuted magnitudes) produces an
    /// off-diagonal dot orders of magnitude larger, which this catches.
    fn check_orthogonal<const N: usize>(t: &[[i32; N]; N]) {
        let ideal = (N as i64) * 64 * 64;
        for (i, row) in t.iter().enumerate() {
            let ni: i64 = row.iter().map(|&v| (v as i64) * (v as i64)).sum();
            assert!(
                (ni - ideal).abs() <= ideal / 500,
                "row {i} norm {ni} too far from ideal {ideal}"
            );
            for j in (i + 1)..N {
                let dot: i64 = (0..N).map(|k| (t[i][k] as i64) * (t[j][k] as i64)).sum();
                assert!(
                    dot.abs() < ideal / 50,
                    "rows {i},{j} insufficiently orthogonal: dot={dot} (limit {})",
                    ideal / 50
                );
            }
        }
    }

    #[test]
    fn t16_is_orthogonal() {
        check_orthogonal(&T16);
        check_orthogonal(&T8);
        check_orthogonal(&T4);
    }

    /// A flat (constant) residual must transform to a DC-only coefficient block:
    /// every AC coefficient is exactly zero. Strong structural check of the
    /// matrix + row/column pass layout for each N.
    fn flat_is_dc_only(n: usize) {
        let c = 100i32;
        let res = vec![c; n * n];
        let coeff = fwd_transform(&res, n, 8);
        assert_ne!(coeff[0], 0, "N={n}: DC should be non-zero");
        for (i, &v) in coeff[..n * n].iter().enumerate().skip(1) {
            assert_eq!(v, 0, "N={n}: AC coeff {i} should be zero, got {v}");
        }
    }

    #[test]
    fn flat_residual_dc_only() {
        flat_is_dc_only(4);
        flat_is_dc_only(8);
        flat_is_dc_only(16);
        flat_is_dc_only(32);
    }

    /// Forward quantization: coeff → level. Returns a fixed 1024-entry buffer.
    fn quantize(coeff: &[i32], n: usize, qp: u8, bit_depth: u8) -> [i16; MAX_TB] {
        let mut out = [0i16; MAX_TB];
        quantize_impl_into(coeff, n, qp, bit_depth, None, None, &mut out);
        out
    }

    /// Compatibility wrapper for tests and non-hot callers.
    pub(crate) fn fwd_transform(res: &[i32], n: usize, bit_depth: u8) -> [i32; MAX_TB] {
        let mut out = [0i32; MAX_TB];
        let mut tmp = [0i32; MAX_TB];
        fwd_transform_into(res, n, bit_depth, &mut out, &mut tmp);
        out
    }

    /// Full pipeline residual → fwd → quant → dequant → inv reconstructs the
    /// residual within the quantization error. At low QP the error is small;
    /// a gross T16/scan/buffer bug would blow this far past tolerance.
    fn roundtrip_bounded(n: usize, qp: u8, max_mean_abs: f32) {
        // Smooth ramp + a mid-frequency component — exercises many coefficients.
        let mut res = vec![0i32; n * n];
        for r in 0..n {
            for col in 0..n {
                let v = 8 * (r as i32 + col as i32) + 20 * (((r + col) % 4) as i32) - 60;
                res[r * n + col] = v;
            }
        }
        let coeff = fwd_transform(&res, n, 8);
        let level = quantize(&coeff[..n * n], n, qp, 8);
        let dq = dequantize(&level[..n * n], n, qp, 8);
        let rec = inv_transform(&dq[..n * n], n, 8);
        let mean_abs: f32 = (0..n * n)
            .map(|i| (res[i] - rec[i]).unsigned_abs() as f32)
            .sum::<f32>()
            / (n * n) as f32;
        assert!(
            mean_abs <= max_mean_abs,
            "N={n} qp={qp}: mean|err|={mean_abs:.3} exceeds {max_mean_abs}"
        );
    }

    pub(crate) fn dequantize(level: &[i16], n: usize, qp: u8, bit_depth: u8) -> [i32; MAX_TB] {
        let mut out = [0i32; MAX_TB];
        dequantize_into(level, n, qp, bit_depth, &mut out);
        out
    }

    pub(crate) fn inv_transform(coeff: &[i32], n: usize, bit_depth: u8) -> [i32; MAX_TB] {
        let mut out = [0i32; MAX_TB];
        let mut tmp = [0i32; MAX_TB];
        inv_transform_into(coeff, n, bit_depth, &mut out, &mut tmp);
        out
    }

    #[test]
    fn pipeline_roundtrip_low_qp() {
        // Low QP → tight reconstruction for every supported transform size.
        for &n in &[4usize, 8, 16, 32] {
            roundtrip_bounded(n, 4, 3.0);
        }
    }

    #[test]
    fn pipeline_roundtrip_scales_with_qp() {
        // Error grows with QP but stays bounded across all transform sizes.
        for &n in &[4usize, 8, 16, 32] {
            roundtrip_bounded(n, 22, 12.0);
        }
    }

    /// The 16×16 sub-block-major scan must be a permutation of all 256 positions.
    #[test]
    fn zigzag16_is_permutation() {
        let mut seen = [false; 256];
        for &(r, c) in crate::dct::ZIGZAG_16X16.iter() {
            assert!(r < 16 && c < 16);
            let idx = r * 16 + c;
            assert!(!seen[idx], "duplicate scan position ({r},{c})");
            seen[idx] = true;
        }
        assert!(seen.iter().all(|&b| b), "scan does not cover all positions");
    }

    #[test]
    fn t32_partial_butterfly_matches_matrix_transform() {
        let mut residual = [0i32; MAX_TB];
        for (i, value) in residual.iter_mut().enumerate() {
            let mixed = (i as i32 * 73 + (i / 32) as i32 * 19) & 511;
            *value = mixed - 256;
        }

        let mut expected = [0i32; MAX_TB];
        let mut tmp = [0i32; MAX_TB];
        fwd_transform_n::<32>(&residual, &T32, 8, &mut expected, &mut tmp);
        let actual = fwd_transform(&residual, 32, 8);
        assert_eq!(actual, expected);
    }

    #[test]
    fn t32_partial_butterfly_matches_sparse_inverse() {
        let mut coeff = [0i32; MAX_TB];
        for (i, c) in coeff.iter_mut().enumerate() {
            if i % 7 != 0 {
                *c = ((i as i32 * 41 + 17) & 1023) - 512;
            }
        }

        let mut expected = [0i32; MAX_TB];
        let mut tmp = [0i32; MAX_TB];
        inv_transform_n::<32>(&coeff, &T32, 10, &mut expected, &mut tmp);
        let actual = inv_transform(&coeff, 32, 10);
        assert_eq!(actual, expected);

        // Exercise the sparse matrix fallback as well as the dense butterfly.
        coeff.fill(0);
        for (index, value) in [(0usize, 1200), (32, -900), (97, 700), (511, -300)] {
            coeff[index] = value;
        }
        inv_transform_n::<32>(&coeff, &T32, 8, &mut expected, &mut tmp);
        let actual = inv_transform(&coeff, 32, 8);
        assert_eq!(actual, expected);
    }

    pub(crate) fn quantize_with_sign_hiding(
        coeff: &[i32],
        n: usize,
        qp: u8,
        bit_depth: u8,
        scan_idx: u8,
    ) -> [i16; MAX_TB] {
        let mut out = [0i16; MAX_TB];
        quantize_with_sign_hiding_into(coeff, n, qp, bit_depth, scan_idx, None, &mut out);
        out
    }

    #[test]
    fn signed_quantizer_matches_magnitude_rounding() {
        let lists = crate::scaling::lists_for_qp(20).unwrap();
        let mut coeff = [0i32; MAX_TB];
        let mut levels = [0i16; MAX_TB];
        for n in [4usize, 8, 16, 32] {
            for table in [None, lists.table(n, true)] {
                for (qp, depth) in [(0, 8), (4, 12), (23, 10), (51, 8), (75, 12)] {
                    let scale = CoeffScale::new(qp, table);
                    let shift = 29 + u32::from(qp / 6) - u32::from(depth) - n.trailing_zeros();
                    let bias = 171i64 << (shift - 9);
                    for (i, c) in coeff[..n * n].iter_mut().enumerate() {
                        let threshold = ((1i64 << shift) - bias - 1) / scale.qs(i) + 1;
                        *c = match i % 8 {
                            0 => i32::MIN,
                            1 => i32::MAX,
                            2 => 0,
                            3 => -(threshold as i32),
                            4 => 1 - threshold as i32,
                            5 => threshold as i32 - 1,
                            6 => threshold as i32,
                            _ => (i as i32 * 991 % 65536) - 32768,
                        };
                    }
                    quantize_impl_into(&coeff, n, qp, depth, None, table, &mut levels);
                    for (i, &c) in coeff[..n * n].iter().enumerate() {
                        let mag = (i64::from(c).abs() * scale.qs(i) + bias) >> shift;
                        let signed = mag * i64::from(c.signum());
                        assert_eq!(levels[i], signed.clamp(-32768, 32767) as i16);
                    }
                }
            }
        }
    }

    #[test]
    fn post_rdoq_sign_hiding_matches_direct_quantizer() {
        // For unclipped levels, the low bits of the biased product must
        // give the same repair as subtracting the stored magnitude.
        for log2 in 2..=5 {
            let n = 1 << log2;
            for idx in 0..=if log2 == 5 { 0 } else { 2 } {
                let mut coeff = [0i32; MAX_TB];
                for (i, &(r, c)) in crate::dct::coeff_scan(log2, idx).iter().enumerate() {
                    if i / 16 % 3 != 2 {
                        let magnitude = 80 + (i as i32 * 37) % 900;
                        coeff[r * n + c] = if i % 3 == 0 { -magnitude } else { magnitude };
                    }
                }
                let scan = crate::dct::coeff_scan_offsets(log2, idx);
                for (qp, depth) in [(4, 8), (22, 8), (31, 10), (42, 12)] {
                    let direct = quantize_with_sign_hiding(&coeff, n, qp, depth, idx);
                    let mut split = quantize(&coeff, n, qp, depth);
                    sign_bit_hiding_hdq(&mut split, &coeff, n, idx, scan, qp, depth, None, false);
                    assert_eq!(split, direct);
                }
            }
        }
    }

    #[test]
    fn remaining_level_rate_matches_the_rice_code_length() {
        for rice in 0..=MAX_PERSISTENT_RICE {
            for value in 0..=32768 {
                let expected = if value < (4 << rice) {
                    (value >> rice) + 1 + rice
                } else {
                    let mut prefix = 4;
                    while value >= (((1 << (prefix - 2)) + 2) << rice) {
                        prefix += 1;
                    }
                    prefix + 1 + (prefix - 3 + rice)
                };
                assert_eq!(coeff_remaining_bits(value, rice), expected as f32);
            }
        }
    }

    #[test]
    fn coded_group_neighbors_match_the_raster_grid() {
        for side in [1, 2, 4, 8] {
            for set in 0..side * side {
                for grid in 0..side * side {
                    let x = grid % side;
                    let y = grid / side;
                    let right = x + 1 < side && set == grid + 1;
                    let below = y + 1 < side && set == grid + side;
                    assert_eq!(
                        coded_group_neighbors(1 << set, grid, x, side),
                        u8::from(right) | (u8::from(below) << 1),
                    );
                }
            }
        }
    }

    #[test]
    fn unit_decision_matches_general_rate_update() {
        for c1 in 0..=3 {
            for c1_idx in 0..16 {
                for keep in [false, true] {
                    let mut rate = GroupRate {
                        c1,
                        c1_idx,
                        ..GroupRate::empty(3)
                    };
                    let mut expected = rate;
                    if keep {
                        expected.advance(1, true);
                    }
                    rate.advance_unit(keep);
                    assert_eq!(rate.c1, expected.c1);
                    assert_eq!(rate.c1_idx, expected.c1_idx);
                    assert_eq!(rate.rice, expected.rice);
                }
            }
        }
    }

    #[test]
    fn rdoq_zero_block_stays_zero() {
        let coeff = [0i32; MAX_TB];
        let scan = crate::dct::coeff_scan(3, 0);
        let ctx = ContextSet::init_islice(26);
        let levels = rdoq_luma_with_sign_hiding(
            &coeff,
            8,
            26,
            8,
            scan,
            0,
            0.57 * 2f32.powf((26.0 - 12.0) / 3.0),
            &ctx,
        );
        assert!(levels[..64].iter().all(|&level| level == 0));
    }

    #[test]
    fn rdoq_zero_precheck_clears_the_block_below_the_rounding_threshold() {
        let qp = 36;
        let ctx = ContextSet::init_islice(qp);
        let mut scratch = RdoqScratch::new();
        for n in [4usize, 8, 16, 32] {
            let len = n * n;
            let log2n = n.trailing_zeros();
            let scaled = ScalingTable {
                m: vec![17; len].into_boxed_slice(),
                qc: QUANT_SCALE.map(|scale| vec![(scale * 16 / 17) as i32; len].into_boxed_slice()),
            };
            for bit_depth in [8, 10, 12] {
                let q_bits =
                    14 + i64::from(qp / 6) + (15 - i64::from(bit_depth) - i64::from(log2n));
                for scaling in [None, Some(&scaled)] {
                    let q_scale = scaling.map_or(QUANT_SCALE[0], |s| i64::from(s.qc[0][0]));
                    let max_zero = (((1i64 << (q_bits - 1)) - 1) / q_scale) as i32;
                    for (last, want) in [(-max_zero, 0), (-(max_zero + 1), -1)] {
                        let mut coeff = vec![0; len];
                        coeff[len - 1] = last;
                        let tb = RdoqTb {
                            coeff: &coeff,
                            n,
                            qp,
                            bit_depth,
                            scan: crate::dct::coeff_scan(log2n, 0),
                            scan_idx: 0,
                            lambda: 0.0,
                            scaling,
                            transform_skip: false,
                        };
                        let mut levels = [1i16; MAX_TB];
                        rdoq_luma_with_sign_hiding_into(&tb, &ctx, &mut levels, &mut scratch);
                        assert!(levels[..len - 1].iter().all(|&level| level == 0));
                        assert_eq!(
                            levels[len - 1],
                            want,
                            "{n}x{n}, {bit_depth}-bit, last {last}"
                        );
                        assert!(levels[len..].iter().all(|&level| level == 1));
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rdoq_luma_with_sign_hiding(
        coeff: &[i32],
        n: usize,
        qp: u8,
        bit_depth: u8,
        scan: &[(usize, usize)],
        scan_idx: u8,
        lambda: f32,
        ctx: &ContextSet,
    ) -> [i16; MAX_TB] {
        let mut levels = [0i16; MAX_TB];
        let mut scratch = RdoqScratch::new();
        let tb = RdoqTb {
            coeff,
            n,
            qp,
            bit_depth,
            scan,
            scan_idx,
            lambda,
            scaling: None,
            transform_skip: false,
        };
        rdoq_luma_with_sign_hiding_into(&tb, ctx, &mut levels, &mut scratch);
        levels
    }

    #[test]
    fn chroma_rdoq_supports_4x4_and_chroma_contexts() {
        let scan = crate::dct::coeff_scan(2, 0);
        let mut coeff = [0i32; MAX_TB];
        for (i, &(row, col)) in scan.iter().enumerate() {
            let magnitude = 240 + i as i32 * 41;
            coeff[row * 4 + col] = if i % 4 == 0 { -magnitude } else { magnitude };
        }
        let ctx = ContextSet::init_islice(22);
        let mut levels = [0i16; MAX_TB];
        let mut scratch = RdoqScratch::new();
        let tb = RdoqTb {
            coeff: &coeff,
            n: 4,
            qp: 22,
            bit_depth: 8,
            scan,
            scan_idx: 0,
            lambda: 0.57 * 2f32.powf((22.0 - 12.0) / 3.0),
            scaling: None,
            transform_skip: false,
        };
        rdoq_chroma_with_sign_hiding_into(&tb, &ctx, &mut levels, &mut scratch);
        assert!(levels[..16].iter().any(|&level| level != 0));
        for (&level, &source) in levels[..16].iter().zip(&coeff[..16]) {
            assert!(level == 0 || level.signum() as i32 == source.signum());
        }
    }

    #[test]
    fn rdoq_output_obeys_sign_hiding_parity() {
        let scan = crate::dct::coeff_scan(3, 0);
        let mut coeff = [0i32; MAX_TB];
        for (i, &(row, col)) in scan.iter().enumerate().take(24) {
            let magnitude = 600 + i as i32 * 53;
            coeff[row * 8 + col] = if i % 5 == 0 { -magnitude } else { magnitude };
        }
        let ctx = ContextSet::init_islice(4);
        let levels = rdoq_luma_with_sign_hiding(&coeff, 8, 4, 8, scan, 0, 0.001, &ctx);

        for group in scan.as_chunks::<16>().0 {
            let first = group
                .iter()
                .position(|&(row, col)| levels[row * 8 + col] != 0);
            let last = group
                .iter()
                .rposition(|&(row, col)| levels[row * 8 + col] != 0);
            let (Some(first), Some(last)) = (first, last) else {
                continue;
            };
            if last - first < 4 {
                continue;
            }
            let sum: u32 = group[first..=last]
                .iter()
                .map(|&(row, col)| levels[row * 8 + col].unsigned_abs() as u32)
                .sum();
            let (row, col) = group[first];
            assert_eq!((sum & 1) as i32, (levels[row * 8 + col] < 0) as i32);
        }
    }

    #[test]
    fn cached_last_position_costs_match_frozen_bin_sums() {
        let mut ctx = ContextSet::init_islice(23);
        // Distinct x and y costs make a vertical scan swap observable.
        for model in &mut ctx.last_sig_coeff_y_prefix {
            model.update(1);
            model.update(1);
        }
        for log2 in 2..=5 {
            let n = 1usize << log2;
            for luma in [false, true] {
                let (offset, shift) = last_sig_context(log2, luma);
                let axis = |v: usize, models: &[crate::cabac::engine::CtxModel]| {
                    let group = last_sig_group(v);
                    let mut bits = 0.0;
                    for i in 0..last_sig_group(n - 1) {
                        let ci = (offset + (i as usize >> shift)).min(models.len() - 1);
                        bits += models[ci].estimated_bits(u8::from(i < group));
                        if i == group {
                            break;
                        }
                    }
                    if group > 3 {
                        bits += ((group - 2) / 2) as f32;
                    }
                    bits
                };
                for idx in 0..=if log2 == 5 { 0 } else { 2 } {
                    let costs = LastSigBits::new(&ctx, log2, idx, luma);
                    for &(row, col) in crate::dct::coeff_scan(log2, idx) {
                        let (x, y) = if idx == 2 { (row, col) } else { (col, row) };
                        let bits = axis(x, &ctx.last_sig_coeff_x_prefix)
                            + axis(y, &ctx.last_sig_coeff_y_prefix);
                        assert_eq!(costs.bits(col, row).to_bits(), bits.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn rd_repair_checks_the_new_first_sign_when_the_span_changes() {
        let scan = crate::dct::coeff_scan(2, 0);
        let pos = |k: usize| scan[k].0 * 4 + scan[k].1;
        let ctx = ContextSet::init_islice(4);
        let p = FrozenTbCost {
            positions: crate::dct::coeff_scan_offsets(2, 0),
            last_bits: LastSigBits::new(&ctx, 2, 0, true),
            is_luma: true,
            weights: None,
            sig_contexts: sig_coeff_contexts(2, 0, true, false),
        };
        // The even sum disagrees with the negative first level. Inserting
        // a positive level at 0 would minimize distortion but hide the wrong
        // sign. Removing 2 is legal if the next sign agrees or the remaining
        // span is too short to hide a sign. Otherwise insert at 1.
        for (next, sign, remove) in [(4, 1, false), (4, -1, true), (8, 1, true)] {
            let mut levels = [0i16; MAX_TB];
            levels[pos(2)] = -1;
            levels[pos(next)] = sign;
            levels[pos(10)] = 2;
            let mut coeff = levels.map(|level| i32::from(level) * 32);
            coeff[pos(0)] = 128;
            coeff[pos(1)] = -15;
            coeff[pos(2)] = -1;
            let tb = RdoqTb {
                coeff: &coeff,
                n: 4,
                qp: 4,
                bit_depth: 8,
                scan,
                scan_idx: 0,
                lambda: 0.0,
                scaling: None,
                transform_skip: false,
            };
            let mut expected = levels;
            if remove {
                expected[pos(2)] = 0;
            } else {
                expected[pos(1)] = -1;
            }
            assert!(rd_sign_hiding_repair(&tb, &mut levels, &ctx, &p, 10));
            assert_eq!(levels, expected);
        }
    }

    #[test]
    fn inter_skip_probe_matches_the_coded_block_flag() {
        let ctx = ContextSet::init_islice(24);
        let mut scratch = RdoqScratch::new();
        let mut levels = [1i16; MAX_TB];
        let mut coeff = [0i32; 64];
        for (pos, value) in [(0, 950), (3, -650), (4, 1200), (29, -340)] {
            coeff[pos] = value;
        }
        for (lambda, expected) in [(0.0, true), (1.0e8, false)] {
            let tb = RdoqTb {
                coeff: &coeff,
                n: 8,
                qp: 24,
                bit_depth: 8,
                scan: crate::dct::coeff_scan(3, 0),
                scan_idx: 0,
                lambda,
                scaling: None,
                transform_skip: false,
            };
            for is_luma in [false, true] {
                let probe = rdoq_inter(&tb, is_luma, &ctx, &mut levels, &mut scratch, true);
                let coded = rdoq_inter(&tb, is_luma, &ctx, &mut levels, &mut scratch, false);
                assert_eq!(probe, expected);
                assert_eq!(coded, levels[..64].iter().any(|&level| level != 0));
                assert_eq!(probe, coded);
            }
        }
    }

    #[test]
    fn sign_group_matches_scan_for_every_lane() {
        let mut levels = [0i16; MAX_TB];
        for log2 in 2..=5 {
            let n = 1 << log2;
            for scan_idx in 0..=if n == 32 { 0 } else { 2 } {
                let scan = crate::dct::coeff_scan_offsets(log2, scan_idx);
                for group in scan.chunks_exact(16) {
                    for (k, &pos) in group.iter().enumerate() {
                        for v in [1, -1, 2, -3, i16::MIN, i16::MAX] {
                            levels[usize::from(pos)] = v;
                            assert_eq!(
                                sign_group(&levels, n, group, scan_idx),
                                (1 << k, v & 1 != 0, v.unsigned_abs() > 1)
                            );
                        }
                        levels[usize::from(pos)] = 0;
                    }
                    for &pos in group {
                        levels[usize::from(pos)] = -1;
                    }
                    assert_eq!(
                        sign_group(&levels, n, group, scan_idx),
                        (u16::MAX, false, false)
                    );
                    for &pos in group {
                        levels[usize::from(pos)] = 0;
                    }
                }
            }
        }
    }

    #[test]
    fn sign_edit_matches_partition_on_proxy_and_full_cost_ties() {
        for len in 1..=32 {
            for period in [1, 3, 7, 32] {
                let edits: Vec<SignEdit> = (0..len)
                    .map(|i| {
                        let proxy = ((i * 13 + 3) % period) as f32 - 2.0;
                        (proxy, (i / 2) as u8, if i % 2 == 0 { 1 } else { -1 })
                    })
                    .collect();
                let mut reference = edits.clone();
                if len > SBH_RD_TOP_M {
                    reference.select_nth_unstable_by(SBH_RD_TOP_M - 1, |a, b| a.0.total_cmp(&b.0));
                }
                for full_period in [1, 2, 5, 32] {
                    let cost = |k: usize, new: i16| (2 * k + usize::from(new < 0)) % full_period;
                    let expected = reference
                        .iter()
                        .take(SBH_RD_TOP_M)
                        .min_by_key(|&&(_, k, new)| cost(usize::from(k), new))
                        .map(|&(_, k, new)| (usize::from(k), new));
                    let actual = best_sign_edit(&mut edits.clone(), |k, new| {
                        (cost(k, new) as f32, (k, new))
                    });
                    assert_eq!(
                        actual, expected,
                        "len={len}, period={period}, full={full_period}"
                    );
                }
            }
        }
    }

    #[test]
    fn sign_hiding_keeps_the_highest_legal_scan_position_on_ties() {
        // QP 4 at 8 bits has a step of 32 for a 4x4 block. The first
        // level is negative and the sum is even, so a repair is required.
        for scan_idx in 0..=2 {
            let scan = crate::dct::coeff_scan(2, scan_idx);
            let pos = |i: usize| scan[i].0 * 4 + scan[i].1;
            let mut levels = [0i16; MAX_TB];
            let mut coeff = [0i32; MAX_TB];
            // Both of these would have a larger error than the tied entries.
            // Neither changing the hidden sign nor removing it is legal.
            coeff[pos(0)] = 20;
            coeff[pos(2)] = -16;
            levels[pos(2)] = -1;
            coeff[pos(5)] = -8;
            coeff[pos(7)] = 40;
            levels[pos(7)] = 1;
            // No candidate beyond the last significant position is legal.
            coeff[pos(8)] = 21;
            let mut expected = levels;
            expected[pos(7)] = 2;
            sign_bit_hiding_hdq(
                &mut levels,
                &coeff,
                4,
                scan_idx,
                crate::dct::coeff_scan_offsets(2, scan_idx),
                4,
                8,
                None,
                false,
            );
            assert_eq!(levels, expected);
        }
    }

    #[test]
    fn sign_hiding_fixes_group_parity() {
        let scan = crate::dct::coeff_scan(2, 0);
        let mut levels = [0i16; MAX_TB];
        let mut coeff = [0i32; MAX_TB];

        let (r0, c0) = scan[0];
        let (r4, c4) = scan[4];
        let p0 = r0 * 4 + c0;
        let p4 = r4 * 4 + c4;
        levels[p0] = -1;
        levels[p4] = 3;
        coeff[p0] = -100;
        coeff[p4] = 300;

        sign_bit_hiding_hdq(
            &mut levels,
            &coeff,
            4,
            0,
            crate::dct::coeff_scan_offsets(2, 0),
            22,
            8,
            None,
            false,
        );

        assert_ne!(levels[p0], 0);
        let parity: u32 = scan[..16]
            .iter()
            .map(|&(row, col)| levels[row * 4 + col].unsigned_abs() as u32)
            .sum();
        assert_eq!((parity & 1) as i32, (levels[p0] < 0) as i32);
    }

    #[test]
    fn sign_hiding_uses_each_coefficient_group_independently() {
        let scan = crate::dct::coeff_scan(3, 0);
        let mut levels = [0i16; MAX_TB];
        let mut coeff = [0i32; MAX_TB];

        for group in 0..4 {
            let first = group * 16;
            let last = first + 4;
            let (r0, c0) = scan[first];
            let (r4, c4) = scan[last];
            let p0 = r0 * 8 + c0;
            let p4 = r4 * 8 + c4;
            levels[p0] = -1;
            levels[p4] = 3;
            coeff[p0] = -100;
            coeff[p4] = 300;
        }

        sign_bit_hiding_hdq(
            &mut levels,
            &coeff,
            8,
            0,
            crate::dct::coeff_scan_offsets(3, 0),
            22,
            8,
            None,
            false,
        );

        for group in 0..4 {
            let start = group * 16;
            let group_scan = &scan[start..start + 16];
            let first = (0..16)
                .find(|&i| {
                    let (r, c) = group_scan[i];
                    levels[r * 8 + c] != 0
                })
                .unwrap();
            let last = (0..16)
                .rev()
                .find(|&i| {
                    let (r, c) = group_scan[i];
                    levels[r * 8 + c] != 0
                })
                .unwrap();
            assert!(last - first >= 4, "group {group}");
            let sum: u32 = (first..=last)
                .map(|i| {
                    let (r, c) = group_scan[i];
                    levels[r * 8 + c].unsigned_abs() as u32
                })
                .sum();
            let (r, c) = group_scan[first];
            assert_eq!(
                (sum & 1) as i32,
                (levels[r * 8 + c] < 0) as i32,
                "group {group}"
            );
        }
    }

    #[test]
    fn intra_luma_4x4_uses_dst_not_dct() {
        let residual = [
            31, 12, -7, -19, 24, 8, -11, -27, 15, 2, -13, -22, 5, -3, -9, -16,
        ];
        let mut dct = [0i32; MAX_TB];
        let mut dst = [0i32; MAX_TB];
        let mut tmp = [0i32; MAX_TB];
        fwd_transform_into(&residual, 4, 8, &mut dct, &mut tmp);
        fwd_transform_intra_luma_into(&residual, 4, 8, &mut dst, &mut tmp);
        assert_ne!(&dct[..16], &dst[..16]);

        let mut reconstructed = [0i32; MAX_TB];
        inv_transform_intra_luma_into(&dst, 4, 8, &mut reconstructed, &mut tmp);
        assert!(
            reconstructed[..16]
                .iter()
                .zip(residual)
                .all(|(&a, b)| (a - b).abs() <= 1)
        );
    }
}

/// Statistics of a plainly quantized TB, for ranking intra mode candidates
/// before the exact CABAC rate estimate. See [`quantized_tb_stats`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct QuantizedTbStats {
    /// Quantization error, in pixel-domain SSE units.
    pub(crate) distortion: f32,
    pub(crate) nonzero: u32,
    /// Σ log2(1 + |level|) over the significant coefficients.
    pub(crate) log_levels: f32,
    /// Scan position of the last significant coefficient.
    pub(crate) last: usize,
}

/// Dead-zone quantize `coeff` (no sign hiding, no output) and measure what
/// the rate proxy and distortion of that TB need, in one scan-order pass.
///
/// The distortion is computed in the transform domain: HEVC's core transforms
/// are orthogonal up to a gain of 2^(15 − bitDepth − log2N) (and a ~1.4%
/// row-norm excess of the integer matrices), so the coefficient error maps to
/// pixel SSE without the inverse transform.
pub(crate) fn quantized_tb_stats(
    coeff: &[i32],
    n: usize,
    qp: u8,
    bit_depth: u8,
    scan_idx: u8,
    scaling: Option<&ScalingTable>,
) -> QuantizedTbStats {
    static LOG2_1P: [f32; 16] = [
        0.0,
        1.0,
        1.584_963,
        2.0,
        2.321_928,
        2.584_963,
        2.807_355,
        3.0,
        3.169_925,
        core::f32::consts::LOG2_10,
        3.459_432,
        3.584_963,
        3.700_44,
        3.807_355,
        3.906_891,
        4.0,
    ];
    let log2n = n.trailing_zeros() as i64;
    let q_bits = 14 + (qp as i64) / 6 + (15 - bit_depth as i64 - log2n);
    let cs = CoeffScale::new(qp, scaling);
    let offset = 171i64 << (q_bits - 9); // intra, as quantize_impl_into
    let first_nonzero = (1i64 << q_bits) - offset;
    let inv_scale = 1.0f32 / cs.q_scale as f32;
    let mut stats = QuantizedTbStats::default();
    let mut coeff_sse = 0.0f32;
    let positions = crate::dct::coeff_scan_offsets(n.trailing_zeros(), scan_idx);
    for (index, &pos) in positions.iter().enumerate() {
        let pos = usize::from(pos);
        let qs = cs.qs(pos);
        let scaled = (coeff[pos] as i64).abs() * qs;
        let level = (scaled + offset) >> q_bits;
        let inv_scale = if cs.table.is_some() {
            1.0 / qs as f32
        } else {
            inv_scale
        };
        let error = (scaled - (level << q_bits)) as f32 * inv_scale;
        coeff_sse += error * error;
        // Test the dead-zone threshold independently of the rounded level.
        stats.nonzero += u32::from(scaled >= first_nonzero);
        if scaled >= first_nonzero {
            stats.last = index;
        }
        // Zero contributes exactly 0.0. Include it in the lookup to avoid
        // branching on significance for each coefficient.
        stats.log_levels += if let Some(&bits) = LOG2_1P.get(level as usize) {
            bits
        } else {
            (1.0 + level as f32).log2()
        };
    }
    let gain_log2 = 15 - bit_depth as i32 - log2n as i32;
    stats.distortion = coeff_sse * 1.028 * (-2.0 * gain_log2 as f32).exp2();
    stats
}

struct FrozenTbCost {
    positions: &'static [u16],
    last_bits: LastSigBits,
    sig_contexts: &'static SigCoeffContexts,
    is_luma: bool,
    /// RDOQ distortion weights (`rdoq_weights_for`); `None` is plain SSE.
    weights: Option<&'static [f32]>,
}

/// First and last nonzero scan positions inside a coded coefficient group.
#[inline]
fn group_span(mask: u16) -> (usize, usize) {
    debug_assert_ne!(mask, 0);
    (
        mask.trailing_zeros() as usize,
        15 - mask.leading_zeros() as usize,
    )
}

#[derive(Clone, Copy)]
struct GroupRate {
    bits: f32,
    c1: i32,
    c1_idx: u32,
    rice: u32,
}

impl GroupRate {
    const C1_FLAGS: u32 = 8;

    #[inline]
    fn empty(rice: u32) -> Self {
        Self {
            bits: 0.0,
            c1: 1,
            c1_idx: 0,
            rice,
        }
    }

    fn new(
        tb: &RdoqTb<'_>,
        ctx: &ContextSet,
        is_luma: bool,
        group: usize,
        last_group: usize,
        prev_csbf: u8,
        nonzero: bool,
    ) -> Self {
        let mut bits = 0.0;
        if group != last_group && group != 0 {
            let cg_ctx = 2 * usize::from(!is_luma) + usize::from(prev_csbf != 0);
            bits += ctx.coded_sub_block_flag[cg_ctx].estimated_bits(u8::from(nonzero));
        }
        let rice = if ctx.persistent_rice {
            persistent_rice_seed(ctx, is_luma, tb.transform_skip)
        } else {
            0
        };
        Self {
            bits,
            ..Self::empty(rice)
        }
    }

    #[inline]
    fn level_bits(self, abs_level: u32, ctx_set: usize, ctx: &ContextSet) -> f32 {
        let Self {
            c1, c1_idx, rice, ..
        } = self;
        debug_assert!(abs_level > 0);
        // These levels code only a sign plus their Rice remainder.
        if c1_idx >= Self::C1_FLAGS {
            return 1.0 + coeff_remaining_bits(abs_level - 1, rice);
        }
        let greater1 = ctx.coeff_abs_level_greater1[ctx_set * 4 + c1 as usize];
        if abs_level == 1 {
            return 1.0 + greater1.estimated_bits(0);
        }
        // The first level above one clears c1 for the rest of the group.
        let has_greater2 = c1 != 0;
        let base_level = 2 + u32::from(has_greater2);
        let has_remainder = abs_level >= base_level;
        let mut bits = 1.0; // sign bypass bin
        if has_remainder {
            bits += coeff_remaining_bits(abs_level - base_level, rice);
        }
        bits += greater1.estimated_bits(1);
        if has_greater2 {
            bits += ctx.coeff_abs_level_greater2[ctx_set].estimated_bits(u8::from(has_remainder));
        }
        bits
    }

    /// A rejected unit costs no level bins and leaves the state unchanged.
    #[inline]
    fn advance_unit(&mut self, keep: bool) {
        self.c1_idx += u32::from(keep);
        self.c1 += i32::from(keep & (1..3).contains(&self.c1));
    }

    #[inline]
    fn advance(&mut self, level: u32, persistent_rice: bool) {
        if level > 1 {
            // The adaptation threshold is at least the largest base level (3).
            if level > (3 << self.rice) {
                self.rice = (self.rice + 1).min(if persistent_rice {
                    MAX_PERSISTENT_RICE
                } else {
                    4
                });
            }
            self.c1 = 0;
        } else if (1..3).contains(&self.c1) {
            self.c1 += 1;
        }
        self.c1_idx += 1;
    }
}

/// Rate of one coded-or-not coefficient group under the frozen context model:
/// coded_sub_block_flag (where coded), significance flags, level bins and one
/// sign bit per non-zero level, minus the hidden sign if the group is
/// eligible. Returns the greater1 context carry for the next group.
#[allow(clippy::too_many_arguments)]
fn price_group(
    tb: &RdoqTb<'_>,
    levels: &[i16; MAX_TB],
    ctx: &ContextSet,
    p: &FrozenTbCost,
    group: usize,
    last_group: usize,
    last: usize,
    prev_csbf: u8,
    carry_c1_in: i32,
    nonzero: u16,
) -> (f32, i32) {
    const GROUP_SIZE: usize = 16;
    let is_luma = p.is_luma;
    let sig_indices = p.sig_contexts.group(group, prev_csbf);
    let group_start = group * GROUP_SIZE;
    let mut rate = GroupRate::new(tb, ctx, is_luma, group, last_group, prev_csbf, nonzero != 0);
    let ctx_set = level_context_set(group, is_luma, carry_c1_in == 0);
    if nonzero == 0 {
        return (rate.bits, rate.c1);
    }
    let infer_pos0 = group != last_group && group != 0 && nonzero == 1;

    let top = (last - group_start).min(GROUP_SIZE - 1);
    for k in (0..=top).rev() {
        let scan_pos = group_start + k;
        let pos = p.positions[scan_pos] as usize;
        let level = levels[pos].unsigned_abs() as u32;
        let is_last = scan_pos == last;
        if !is_last && !(k == 0 && infer_pos0) {
            let sig_ctx = sig_indices[k] as usize;
            rate.bits += ctx.sig_coeff_flag[sig_ctx].estimated_bits(u8::from(level != 0));
        }
        if level == 0 {
            continue;
        }
        rate.bits += rate.level_bits(level, ctx_set, ctx);
        rate.advance(level, ctx.persistent_rice);
    }
    let (first, last) = group_span(nonzero);
    if last - first >= 4 {
        rate.bits -= 1.0;
    }
    (rate.bits, rate.c1)
}

/// Candidates fully priced per group after proxy ranking. Measured (8 images,
/// Fast 4:2:0, ssimulacra2 BD-rate vs the HDQ repair): exhaustive −0.81%,
/// 8 −0.75%, 4 −0.83%, all within noise, so 4 it is.
const SBH_RD_TOP_M: usize = 4;

type SignEdit = (f32, u8, i16);

/// Keep the four smallest proxy costs without partitioning the entire list.
/// The low bits identify the edit. Use the original selection order if a
/// tie crosses the cutoff, since that determines which edits are priced.
#[inline]
fn sign_shortlist(edits: &[SignEdit]) -> Option<[SignEdit; SBH_RD_TOP_M]> {
    if edits.len() <= SBH_RD_TOP_M {
        return None;
    }
    let mut keys = [u64::MAX; SBH_RD_TOP_M];
    let mut next = u64::MAX;
    for (i, &(cost, _, _)) in edits.iter().enumerate() {
        // Map f32::total_cmp order to an unsigned key, including signed zero.
        let bits = cost.to_bits();
        let order = if cost.is_sign_negative() {
            !bits
        } else {
            bits ^ (1 << 31)
        };
        let mut key = (u64::from(order) << 32) | i as u64;
        keys = keys.map(|old| {
            let lower = key.min(old);
            key = key.max(old);
            lower
        });
        next = next.min(key);
    }
    if keys[SBH_RD_TOP_M - 1] >> 32 == next >> 32 {
        return None;
    }
    Some(keys.map(|key| edits[key as u32 as usize]))
}

/// Full costs can tie even if proxy costs are distinct. In that case
/// reproduce the partition's visit order so the same first minimum wins.
#[inline]
fn best_sign_edit<T>(
    edits: &mut [SignEdit],
    mut price: impl FnMut(usize, i16) -> (f32, T),
) -> Option<T> {
    let mut choose = |list: &[SignEdit]| {
        let mut best_cost = f32::MAX;
        let mut best = None;
        let mut tied = false;
        for &(_, k, new) in list {
            let (cost, edit) = price(usize::from(k), new);
            if cost < best_cost {
                best_cost = cost;
                best = Some(edit);
                tied = false;
            } else if cost == best_cost {
                tied = true;
            }
        }
        (best, tied)
    };
    if let Some(list) = sign_shortlist(edits)
        && let (winner, false) = choose(&list)
    {
        return winner;
    }
    if edits.len() > SBH_RD_TOP_M {
        edits.select_nth_unstable_by(SBH_RD_TOP_M - 1, |a, b| a.0.total_cmp(&b.0));
    }
    choose(&edits[..edits.len().min(SBH_RD_TOP_M)]).0
}

/// Rate-distortion aware sign-data-hiding repair.
///
/// For every coefficient group whose parity disagrees with the sign to hide,
/// try each single ±1 level change in the group — including changes that zero
/// the first or last coefficient, move the hidden sign to another coefficient,
/// or shrink the group below the eligibility span — and keep the legal change
/// with the lowest cost under the frozen context model. Only this group and
/// the next lower group (through the greater1 context carry) and the last
/// position can change cost, so those are the only parts repriced.
/// Returns whether every group already satisfies sign hiding after repair.
fn rd_sign_hiding_repair(
    tb: &RdoqTb<'_>,
    levels: &mut [i16; MAX_TB],
    ctx: &ContextSet,
    p: &FrozenTbCost,
    mut last: usize,
) -> bool {
    const GROUP_SIZE: usize = 16;
    let RdoqTb {
        coeff,
        n,
        scan,
        scan_idx,
        ..
    } = *tb;
    let lambda = tb.lambda * rdoq_lambda_scale();
    let log2_size = n.trailing_zeros();
    let cs = CoeffScale::new(tb.qp, tb.scaling);
    let idx = |sp: usize| p.positions[sp] as usize;
    let last_group = last / GROUP_SIZE;
    let sb_side = n / 4;
    let groups = &crate::dct::sb_scan_for(log2_size, scan_idx)[..=last_group];
    let mut coded = 0u64;
    let mut nonzero = [0u16; 64];
    // At most 64 groups. Repairing one can change the rate of its
    // neighbour, but cannot affect whether that neighbour needs repair.
    let mut mismatches = 0u64;
    let mut carry_in = [1i32; 64];
    let mut prev_csbf = [0u8; 64];
    let mut carry = 1i32;
    for (group, &(sbx, sby)) in groups.iter().enumerate().rev() {
        carry_in[group] = carry;
        let gs = group * GROUP_SIZE;
        let (mask, odd, large) = sign_group(levels, n, &p.positions[gs..gs + GROUP_SIZE], scan_idx);
        nonzero[group] = mask;
        if mask != 0 {
            let (first, last) = group_span(mask);
            if last - first >= 4 && (levels[idx(gs + first)] < 0) != odd {
                mismatches |= 1 << group;
            }
        }
        // All scan orders visit right and lower neighbours first in reverse.
        let grid = sbx + sby * sb_side;
        prev_csbf[group] = coded_group_neighbors(coded, grid, sbx, sb_side);
        coded |= u64::from(mask != 0) << grid;
        // A level above one sets c1 to zero for the rest of the group.
        carry = i32::from(!large);
    }

    let last_rate = |sp| {
        let (row, col) = scan[sp];
        p.last_bits.bits(col, row)
    };

    let mut repaired_all = true;
    while mismatches != 0 {
        let group = 63 - mismatches.leading_zeros() as usize;
        mismatches ^= 1 << group;
        let gs = group * GROUP_SIZE;
        let mask = nonzero[group];
        let (first_k, last_k) = group_span(mask);
        // The next lower group's cost depends on this group only through
        // whether the greater1 carry is zero. Only a candidate that flips the
        // carry class pays the difference, priced lazily once per group.
        let lower_coded = group > 0 && nonzero[group - 1] != 0;
        let base_carry_zero = group > 0 && carry_in[group - 1] == 0;
        let mut lower_delta: Option<f32> = None;
        let mut lower_bits_delta = |levels: &[i16; MAX_TB], carry_out: i32| -> f32 {
            if !lower_coded || (carry_out == 0) == base_carry_zero {
                return 0.0;
            }
            *lower_delta.get_or_insert_with(|| {
                let price = |carry: i32| {
                    price_group(
                        tb,
                        levels,
                        ctx,
                        p,
                        group - 1,
                        last_group,
                        last,
                        prev_csbf[group - 1],
                        carry,
                        nonzero[group - 1],
                    )
                    .0
                };
                let (new_carry, old_carry) = if base_carry_zero { (1, 0) } else { (0, 1) };
                price(new_carry) - price(old_carry)
            })
        };
        let search_top = if group == last_group {
            last_k
        } else {
            GROUP_SIZE - 1
        };
        let mut sig_bits = [[0f32; 2]; GROUP_SIZE];
        let sig_indices = p.sig_contexts.group(group, prev_csbf[group]);
        let distortion = RdoqDistortion::new(n, tb.qp, tb.bit_depth);
        // Cache each edit's distortion separately from the ranking tuple
        // so the shortlist can reuse it without changing tie ordering.
        let mut edited_dist = [[0.0; 2]; GROUP_SIZE];
        let mut dist_k = [0f32; GROUP_SIZE];
        let mut lv = [0i16; GROUP_SIZE];
        let ctx_set = level_context_set(group, p.is_luma, carry_in[group] == 0);
        let mut rate = GroupRate::new(
            tb,
            ctx,
            p.is_luma,
            group,
            last_group,
            prev_csbf[group],
            true,
        );
        // Save the two additions separately. Folding them into one would
        // round the fractional rate at a different point.
        let mut original_bins = [[0f32; 2]; GROUP_SIZE];
        let mut rate_in = [rate; GROUP_SIZE];
        let mut cands: [SignEdit; 2 * GROUP_SIZE] = [(0.0, 0, 0); 2 * GROUP_SIZE];
        let mut start = cands.len();
        let negative = levels[idx(gs + first_k)] < 0;
        // Price ±1 edits with the rate state already available at k.
        // Fill backwards so selection still sees increasing scan order
        // with +1 before -1, including when proxy costs tie.
        for k in (0..GROUP_SIZE).rev() {
            let pos = idx(gs + k);
            let old = levels[pos];
            lv[k] = old;
            let magnitude = old.unsigned_abs() as u32;
            let w = p.weights.map_or(1.0, |w| w[pos]);
            let c = coeff[pos];
            let m = cs.m(pos);
            let dist = |level: u32| distortion.coefficient_cost(i64::from(c).abs(), level, m) * w;
            dist_k[k] = dist(magnitude);
            if k > search_top {
                continue;
            }
            let sig = ctx.sig_coeff_flag[sig_indices[k] as usize];
            let flags = [sig.estimated_bits(0), sig.estimated_bits(1)];
            sig_bits[k] = flags;
            rate_in[k] = rate;
            // The span is at least four, so position zero isn't inferred.
            let coded_sig = gs + k != last;
            let sig0 = if coded_sig { flags[0] } else { 0.0 };
            let sig1 = if coded_sig { flags[1] } else { 0.0 };
            let old_sig = if old == 0 { sig0 } else { sig1 };
            let old_bits = if old == 0 {
                0.0
            } else {
                rate.level_bits(magnitude, ctx_set, ctx)
            };
            let mut add = |new: i16| {
                let level = u32::from(new.unsigned_abs());
                let new_bits = if new == 0 {
                    sig0
                } else {
                    sig1 + rate.level_bits(level, ctx_set, ctx)
                };
                let changed = dist(level);
                edited_dist[k][usize::from(level > magnitude)] = changed;
                let dd = changed - dist_k[k];
                let dr = new_bits - (old_sig + old_bits);
                start -= 1;
                cands[start] = (dd + lambda * dr, k as u8, new);
            };
            // Every ±1 edit flips parity. Only moving the first nonzero
            // can change the sign that must agree with that parity.
            if old == 0 {
                if k >= first_k || (c < 0) == negative {
                    add(if c < 0 { -1 } else { 1 });
                }
            } else {
                let sign = old.signum();
                let can_remove_first = || {
                    let (f, l) = group_span(mask & !(1 << k));
                    l - f < 4 || (lv[f] < 0) == negative
                };
                if k != first_k || magnitude != 1 || can_remove_first() {
                    add(old - sign);
                }
                if magnitude < i16::MAX as u32 {
                    add(old + sign);
                }
            }
            original_bins[k] = [old_sig, old_bits];
            rate.bits += old_sig;
            if old != 0 {
                rate.bits += old_bits;
                rate.advance(magnitude, ctx.persistent_rice);
            }
        }
        let mut prefix_dist = [0f32; GROUP_SIZE + 1];
        for k in 0..GROUP_SIZE {
            prefix_dist[k + 1] = prefix_dist[k] + dist_k[k];
        }
        let cands = &mut cands[start..];
        // An edit reuses the unchanged high positions. The lower positions
        // already live in scan order, and only the first or final replayed
        // position can have an inferred significance flag.
        let original = rate;
        let replay_rate = |k: usize, new: i16, last_rel: usize, candidate_mask: u16| {
            let mut rate = rate_in[k];
            let add_level = |r: &mut GroupRate, level: u32| {
                r.bits += r.level_bits(level, ctx_set, ctx);
                r.advance(level, ctx.persistent_rice);
            };
            let top = last_rel.min(k);
            let infer_pos0 = group != last_group && group != 0 && candidate_mask == 1;
            let level = u32::from(if top == k { new } else { lv[top] }.unsigned_abs());
            if top != last_rel && !(top == 0 && infer_pos0) {
                rate.bits += sig_bits[top][usize::from(level != 0)];
            }
            if level != 0 {
                add_level(&mut rate, level);
            }
            // Below the edit, a matching c1 and Rice state gives the
            // original level costs if the first eight flags also line up.
            // A single edit changes the nonzero count by at most one.
            // With fewer than eight originally, both counts fit. Once both
            // have reached eight, neither codes any more greater1 flags.
            let base = rate_in[top.saturating_sub(1)];
            let same_flags = (base.c1_idx == rate.c1_idx)
                | (original.c1_idx < GroupRate::C1_FLAGS)
                | (base.c1_idx.min(rate.c1_idx) >= GroupRate::C1_FLAGS);
            if (top != 0)
                & !infer_pos0
                & (rate.c1 == base.c1)
                & (rate.rice == base.rice)
                & same_flags
            {
                for &[sig, bits] in original_bins[..top].iter().rev() {
                    rate.bits += sig;
                    rate.bits += bits;
                }
                rate.c1 = original.c1;
            } else {
                let first_coded = usize::from(infer_pos0 && top != 0);
                for (&level, sig) in lv[first_coded..top]
                    .iter()
                    .zip(&sig_bits[first_coded..top])
                    .rev()
                {
                    if level == 0 {
                        rate.bits += sig[0];
                    } else {
                        rate.bits += sig[1];
                        add_level(&mut rate, u32::from(level.unsigned_abs()));
                    }
                }
                if first_coded != 0 {
                    add_level(&mut rate, u32::from(lv[0].unsigned_abs()));
                }
            }
            let (first, last) = group_span(candidate_mask);
            if last - first >= 4 {
                rate.bits -= 1.0;
            }
            (rate.bits, rate.c1)
        };

        // Full pricing of the shortlisted candidates under the group model.
        let best = best_sign_edit(cands, |k, new| {
            let pos = idx(gs + k);
            let candidate_mask = (mask & !(1 << k)) | (u16::from(new != 0) << k);
            let new_last = if group == last_group {
                gs + group_span(candidate_mask).1
            } else {
                last
            };
            let (bits_g, carry_out) = replay_rate(k, new, new_last - gs, candidate_mask);
            let mut bits = bits_g + last_rate(new_last);
            bits += lower_bits_delta(levels, carry_out);
            let changed = edited_dist[k][usize::from(new.unsigned_abs() > lv[k].unsigned_abs())];
            // Use the cached terms in the original floating-point addition
            // order, substituting only the changed coefficient's distortion.
            let dist = dist_k[k + 1..]
                .iter()
                .fold(prefix_dist[k] + changed, |sum, &term| sum + term);
            let cost = dist + lambda * bits;
            (cost, (pos, new, new_last, carry_out))
        });
        if let Some((pos, new, new_last, carry_out)) = best {
            levels[pos] = new;
            last = new_last;
            if group > 0 {
                carry_in[group - 1] = carry_out;
            }
        } else {
            repaired_all = false;
        }
    }
    repaired_all
}
