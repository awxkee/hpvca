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
use super::{
    contexts::ContextSet,
    engine::{CabacContextUpdater, CabacEstimator, CabacWriter},
};

/// Encode cbf_luma (trafo_depth 0 or 1).
/// ffmpeg: GET_CABAC(elem_offset[CBF_LUMA] + !trafo_depth)
/// cbf_luma[0] = trafo_depth != 0, cbf_luma[1] = trafo_depth == 0 (i.e. root TU).
/// Root TUs use slot 1; child TUs at any nonzero depth use slot 0.
pub(crate) fn encode_cbf_luma<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    flag: bool,
    trafo_depth: usize,
) {
    let idx = if trafo_depth == 0 { 1 } else { 0 };
    enc.encode_bin(flag as u8, &mut ctx.cbf_luma[idx]);
}

/// Encode cbf_cb or cbf_cr at given trafo_depth (0..4).
/// ffmpeg: GET_CABAC(elem_offset[CBF_CB_CR] + trafo_depth)
pub(crate) fn encode_cbf_chroma<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    flag: bool,
    trafo_depth: usize,
) {
    let idx = trafo_depth.min(4);
    enc.encode_bin(flag as u8, &mut ctx.cbf_chroma[idx]);
}

/// Encode `cross_comp_pred(x0, y0, c)` (RExt §7.3.8.12): `res_scale` is
/// ResScaleVal ∈ {0, ±1, ±2, ±4, ±8} for Cb (`c = 0`) or Cr (`c = 1`).
/// `log2_res_scale_abs_plus1` is context-coded truncated unary with cMax 4
/// (ctxInc = 4·c + binIdx), then `res_scale_sign_flag` (ctxInc = c) when
/// the scale is nonzero.
pub(crate) fn encode_cross_comp_pred<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    c: usize,
    res_scale: i8,
) {
    debug_assert!(c < 2);
    debug_assert!(matches!(res_scale.unsigned_abs(), 0 | 1 | 2 | 4 | 8));
    let magnitude = res_scale.unsigned_abs();
    let log2_abs_plus1 = if magnitude == 0 {
        0
    } else {
        magnitude.trailing_zeros() as usize + 1
    };
    for bin in 0..log2_abs_plus1 {
        enc.encode_bin(1, &mut ctx.log2_res_scale_abs_plus1[4 * c + bin]);
    }
    if log2_abs_plus1 < 4 {
        enc.encode_bin(0, &mut ctx.log2_res_scale_abs_plus1[4 * c + log2_abs_plus1]);
    }
    if magnitude != 0 {
        enc.encode_bin(u8::from(res_scale < 0), &mut ctx.res_scale_sign_flag[c]);
    }
}

/// Encode a coefficient block using HEVC CABAC residual_coding() syntax.
///
/// `coeffs`  — coefficients in HEVC sub-block-major diagonal scan order
///             (16/64/256/1024 for 4/8/16/32); `coeffs[sb*16 + k]` is scan position
///             `k` within sub-block `sb`.
/// `log2_ts` — log2 of the TU size (2..=5 for 4×4 through 32×32)
/// `is_luma` — selects luma vs chroma contexts
/// `sign_data_hiding` — omit the inferred first-significant sign in eligible CGs
pub(crate) fn encode_residual<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    coeffs: &[i16],
    log2_ts: u32,
    is_luma: bool,
    scan_idx: u8,
    sign_data_hiding: bool,
) {
    write_residual(
        enc,
        ctx,
        coeffs,
        log2_ts,
        is_luma,
        scan_idx,
        sign_data_hiding,
        false,
    );
}

/// Estimate residual syntax with fractional CABAC bits while applying the same
/// context transitions as real coding. The caller supplies a trial-local context
/// clone; the arithmetic coder and its output buffer are never touched.
pub(crate) fn estimate_residual_bits(
    ctx: &mut ContextSet,
    coeffs: &[i16],
    log2_ts: u32,
    is_luma: bool,
    scan_idx: u8,
    sign_data_hiding: bool,
) -> f32 {
    let mut est = CabacEstimator::default();
    write_residual(
        &mut est,
        ctx,
        coeffs,
        log2_ts,
        is_luma,
        scan_idx,
        sign_data_hiding,
        false,
    );
    est.bits()
}

/// [`encode_residual`] for a TB that may be transform-skipped (4×4 only).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_residual_ts<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    coeffs: &[i16],
    log2_ts: u32,
    is_luma: bool,
    scan_idx: u8,
    sign_data_hiding: bool,
    transform_skip: bool,
) {
    write_residual(
        enc,
        ctx,
        coeffs,
        log2_ts,
        is_luma,
        scan_idx,
        sign_data_hiding,
        transform_skip,
    );
}

/// [`estimate_residual_bits`] for a TB that may be transform-skipped.
pub(crate) fn estimate_residual_bits_ts(
    ctx: &mut ContextSet,
    coeffs: &[i16],
    log2_ts: u32,
    is_luma: bool,
    scan_idx: u8,
    sign_data_hiding: bool,
    transform_skip: bool,
) -> f32 {
    let mut est = CabacEstimator::default();
    write_residual(
        &mut est,
        ctx,
        coeffs,
        log2_ts,
        is_luma,
        scan_idx,
        sign_data_hiding,
        transform_skip,
    );
    est.bits()
}

/// [`advance_residual_contexts`] for a TB that may be transform-skipped.
pub(crate) fn advance_residual_contexts_ts(
    ctx: &mut ContextSet,
    coeffs: &[i16],
    log2_ts: u32,
    is_luma: bool,
    scan_idx: u8,
    sign_data_hiding: bool,
    transform_skip: bool,
) {
    let mut updater = CabacContextUpdater;
    write_residual(
        &mut updater,
        ctx,
        coeffs,
        log2_ts,
        is_luma,
        scan_idx,
        sign_data_hiding,
        transform_skip,
    );
}

/// Apply residual-coding context transitions without arithmetic coding or
/// fractional-bit accumulation. Useful when later syntax needs the exact
/// post-residual contexts but the residual's rate is candidate-independent.
pub(crate) fn advance_residual_contexts(
    ctx: &mut ContextSet,
    coeffs: &[i16],
    log2_ts: u32,
    is_luma: bool,
    scan_idx: u8,
    sign_data_hiding: bool,
) {
    let mut updater = CabacContextUpdater;
    write_residual(
        &mut updater,
        ctx,
        coeffs,
        log2_ts,
        is_luma,
        scan_idx,
        sign_data_hiding,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
fn write_residual<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    coeffs: &[i16],
    log2_ts: u32,
    is_luma: bool,
    scan_idx: u8,
    sign_data_hiding: bool,
    transform_skip: bool,
) {
    // A 4×4 block has exactly one coefficient group. Keep the size
    // constant for this common trial so the group grid and neighbor
    // bookkeeping compile away. Larger transforms share the general path.
    let mut write = |log2| {
        write_residual_block(
            enc,
            ctx,
            coeffs,
            log2,
            is_luma,
            scan_idx,
            sign_data_hiding,
            transform_skip,
        );
    };
    if W::COUNT_BYPASS_ONLY && log2_ts == 2 {
        write(2);
    } else {
        write(log2_ts);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn write_residual_block<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    coeffs: &[i16],
    log2_ts: u32,
    is_luma: bool,
    scan_idx: u8,
    sign_data_hiding: bool,
    transform_skip: bool,
) {
    let n_coeffs = (1usize << log2_ts) * (1usize << log2_ts);
    debug_assert!(coeffs.len() >= n_coeffs);

    // Mode-dependent scan (diagonal/horizontal/vertical). `coeffs` is already in
    // this scan order; `scan[p]` maps a scan position back to (row, col).
    let scan = crate::dct::coeff_scan(log2_ts, scan_idx);

    // Skip whole zero groups before locating the last coefficient.
    let (groups, _) = coeffs[..n_coeffs].as_chunks::<16>();
    let Some(last_sb) = groups.iter().rposition(|group| *group != [0; 16]) else {
        return; // CBF=0 handled by caller
    };
    let last = groups[last_sb].iter().rposition(|&v| v != 0).unwrap();
    let last_scan_pos = last_sb * 16 + last;

    // transform_skip_flag (§7.3.8.11): present for every 4×4 TB once the PPS
    // enables the tool. `transform_skip_enabled` is only ever set for lossy
    // streams, so no transquant-bypass CU reaches this point with it on.
    let transform_skip = transform_skip && log2_ts == 2;
    // RExt `transform_skip_context_enabled_flag` (§9.3.4.2.5): every
    // sig_coeff_flag of a transform-skipped or transquant-bypass TB uses one
    // dedicated context.
    let single_sig_ctx = ctx.transform_skip_context && (transform_skip || ctx.transquant_bypass);
    let sig_contexts = sig_coeff_contexts(log2_ts, scan_idx, is_luma, single_sig_ctx);
    if ctx.transform_skip_enabled && log2_ts == 2 {
        enc.encode_bin(
            transform_skip as u8,
            &mut ctx.transform_skip_flag[usize::from(!is_luma)],
        );
    } else {
        debug_assert!(!transform_skip, "transform skip coded while disabled");
    }

    // (row, col) of the last significant coefficient in the TU.
    let (last_row, last_col) = scan[last_scan_pos];
    // For the vertical scan the last-position coordinates are transmitted swapped
    // (HEVC §7.3.8.11). encode_last_sig takes (x, y) = (col, row).
    if scan_idx == 2 {
        encode_last_sig(enc, ctx, last_row as u32, last_col as u32, log2_ts, is_luma);
    } else {
        encode_last_sig(enc, ctx, last_col as u32, last_row as u32, log2_ts, is_luma);
    }

    let tu_side = 1usize << log2_ts;
    let sb_side = (tu_side / 4).max(1);
    let num_sb = sb_side * sb_side;

    // Sub-block scan over the sb_side×sb_side grid (same scanIdx as coefficients).
    let sb_scan = crate::dct::sb_scan_for(log2_ts, scan_idx);

    // coded_sub_block_neighbors[idx] holds the 2-bit prev_csbf code for each
    // sub-block: bit0 (=1) means the sub-block to the RIGHT is coded, bit1 (=2)
    // means the sub-block BELOW is coded. Filled in as we walk (last → DC), exactly
    // as libde265/zune do. num_sb <= 64 (32×32 TU), so this stays on the stack.
    let mut csbf_storage = [0u8; 64];
    let csbf_neighbors = &mut csbf_storage[..num_sb];

    let mut prev_greater1 = false;
    for sb in (0..=last_sb).rev() {
        let group = &groups[sb];
        let (sbx, sby) = sb_scan[sb];
        let sb_grid = sbx + sby * sb_side;
        let prev_csbf = csbf_neighbors[sb_grid];

        // The DC and last groups are always coded. Only explicitly coded
        // groups can infer their DC coefficient from the other flags.
        let explicit = sb != 0 && sb != last_sb;
        if explicit {
            let coded = *group != [0; 16];
            let cg_ctx = 2 * usize::from(!is_luma) + usize::from(prev_csbf != 0);
            enc.encode_bin(coded as u8, &mut ctx.coded_sub_block_flag[cg_ctx]);
            if !coded {
                continue;
            }
        }
        if sbx > 0 {
            csbf_neighbors[sb_grid - 1] |= 1;
        }
        if sby > 0 {
            csbf_neighbors[sb_grid - sb_side] |= 2;
        }

        // Pack significant levels in reverse scan order as we emit their
        // flags. The last coefficient of the TU is known to be significant.
        let sig_ctx = sig_contexts.group(sb, prev_csbf);
        let mut levels = [0i16; 16];
        let mut len = 0;
        let mut mask = 0u16;
        let end = if sb == last_sb {
            levels[0] = group[last];
            len = 1;
            mask = 1;
            last
        } else {
            16
        };
        for k in (0..end).rev() {
            let level = group[k];
            let sig = u8::from(level != 0);
            if !(k == 0 && explicit && len == 0) {
                enc.encode_bin(sig, &mut ctx.sig_coeff_flag[sig_ctx[k] as usize]);
            }
            mask = (mask << 1) | u16::from(sig);
            // A zero leaves the slot available for the next coefficient.
            levels[len] = level;
            len += usize::from(sig);
        }
        if len != 0 {
            encode_coeff_levels(
                enc,
                ctx,
                &levels[..len],
                mask,
                sb,
                is_luma,
                sign_data_hiding,
                transform_skip,
                &mut prev_greater1,
            );
        }
    }
}

/// Last-position prefix model shared by residual coding and frozen RDOQ.
#[inline]
pub(crate) fn last_sig_context(log2_size: u32, is_luma: bool) -> (usize, usize) {
    if is_luma {
        let off = 3 * (log2_size - 2) + ((log2_size - 1) >> 2);
        let shift = (log2_size + 1) >> 2;
        (off as usize, shift as usize)
    } else {
        (15usize, (log2_size - 2) as usize)
    }
}

/// The prefix signals a group, then a fixed-length suffix selects the position.
#[inline]
pub(crate) fn last_sig_group(value: usize) -> u32 {
    static G_GROUP_IDX: [u32; 32] = [
        0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9,
        9, 9,
    ];
    G_GROUP_IDX[value]
}

/// Encode last_significant_coeff_x/y prefix using ffmpeg's exact formula.
///
/// For luma log2_size=3:  ctx_offset=3, ctx_shift=1
/// For chroma log2_size=2: ctx_offset=15, ctx_shift=0
/// For chroma log2_size=3: ctx_offset=15, ctx_shift=1
fn encode_last_sig<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    last_x: u32,
    last_y: u32,
    log2_size: u32,
    is_luma: bool,
) {
    let (ctx_offset, ctx_shift) = last_sig_context(log2_size, is_luma);
    static G_MIN_IN_GROUP: [u32; 10] = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24];

    let size = 1u32 << log2_size;
    let max_group = last_sig_group((size - 1) as usize);

    let encode_prefix = |enc: &mut W,
                         ctx_arr: &mut [super::engine::CtxModel],
                         v: u32,
                         ctx_offset: usize,
                         ctx_shift: usize| {
        let group = last_sig_group(v as usize);
        let n = ctx_arr.len();
        for i in 0..group {
            let ci = (ctx_offset + (i as usize >> ctx_shift)).min(n - 1);
            enc.encode_bin(1, &mut ctx_arr[ci]);
        }
        if group < max_group {
            let ci = (ctx_offset + (group as usize >> ctx_shift)).min(n - 1);
            enc.encode_bin(0, &mut ctx_arr[ci]);
        }
    };
    let encode_suffix = |enc: &mut W, v: u32| {
        let group = last_sig_group(v as usize);
        if group > 3 {
            let suffix = v - G_MIN_IN_GROUP[group as usize];
            let nbits = (group - 2) / 2;
            for i in (0..nbits).rev() {
                enc.encode_bypass(((suffix >> i) & 1) as u8);
            }
        }
    };

    // HEVC §7.3.8.11 order: x-prefix, y-prefix, then x-suffix, y-suffix.
    encode_prefix(
        enc,
        &mut ctx.last_sig_coeff_x_prefix,
        last_x,
        ctx_offset,
        ctx_shift,
    );
    encode_prefix(
        enc,
        &mut ctx.last_sig_coeff_y_prefix,
        last_y,
        ctx_offset,
        ctx_shift,
    );
    encode_suffix(enc, last_x);
    encode_suffix(enc, last_y);
}

/// The dedicated sig_coeff_flag context of transform-skipped / transquant-
/// bypass TBs when `transform_skip_context_enabled_flag` is set
/// (§9.3.4.2.5: sigCtx 42 for luma, 27 + 16 for chroma).
#[inline]
const fn single_sig_coeff_ctx(is_luma: bool) -> usize {
    if is_luma { 42 } else { 43 }
}

/// sig_coeff_flag context increment — faithful port of libde265/zune logic.
///
/// `xc,yc` are the coefficient's position within the whole TU. `prev_csbf` is the
/// 2-bit neighbor code for this coefficient's sub-block (bit0 = right sub-block
/// coded, bit1 = bottom sub-block coded). `scan_idx` is 0=diag, 1=horiz, 2=vert.
const fn sig_coeff_ctx(
    xc: usize,
    yc: usize,
    prev_csbf: u8,
    log2_ts: u32,
    scan_idx: u8,
    is_luma: bool,
) -> usize {
    static CTX_IDX_MAP_4X4: [u8; 16] = [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 99];
    let sb_width = 1usize << (log2_ts - 2); // sub-blocks per side (1, 2, 4, or 8)

    let mut sig_ctx: i32;
    if sb_width == 1 {
        // 4×4 block: indexed by raster position
        sig_ctx = CTX_IDX_MAP_4X4[(yc << 2) + xc] as i32;
    } else if xc + yc == 0 {
        // DC of larger block
        sig_ctx = 0;
    } else {
        let xp = xc & 3;
        let yp = yc & 3;
        let xs = xc >> 2;
        let ys = yc >> 2;
        sig_ctx = match prev_csbf {
            0 => {
                if xp + yp >= 3 {
                    0
                } else if xp + yp > 0 {
                    1
                } else {
                    2
                }
            }
            1 => {
                if yp == 0 {
                    2
                } else if yp == 1 {
                    1
                } else {
                    0
                }
            }
            2 => {
                if xp == 0 {
                    2
                } else if xp == 1 {
                    1
                } else {
                    0
                }
            }
            _ => 2,
        };
        if is_luma {
            if xs + ys > 0 {
                sig_ctx += 3;
            }
            if sb_width == 2 {
                // 8×8 luma: diag vs horiz/vert
                sig_ctx += if scan_idx == 0 { 9 } else { 15 };
            } else {
                sig_ctx += 21;
            }
        } else {
            if sb_width == 2 {
                sig_ctx += 9;
            } else {
                sig_ctx += 12;
            }
        }
    }

    if is_luma {
        sig_ctx as usize
    } else {
        27 + sig_ctx as usize
    }
}

/// Significance contexts in scan order, indexed by whether the group
/// contains DC and by the two coded-sub-block neighbor flags.
pub(crate) struct SigCoeffContexts([[[u8; 16]; 4]; 2]);

impl SigCoeffContexts {
    const fn new(log2_ts: u32, scan_idx: u8, is_luma: bool) -> Self {
        let mut table = [[[0; 16]; 4]; 2];
        let mut other = 0;
        while other < 2 {
            // Away from the DC group only x and y modulo 4 matter. One
            // group to its right represents all such groups.
            let x0 = if log2_ts == 2 { 0 } else { other * 4 };
            let mut prev = 0;
            while prev < 4 {
                let mut k = 0;
                while k < 16 {
                    let (row, col) = match scan_idx {
                        1 => (k / 4, k % 4),
                        2 => (k % 4, k / 4),
                        _ => crate::dct::DIAG_SCAN_4X4[k],
                    };
                    let ci = sig_coeff_ctx(x0 + col, row, prev as u8, log2_ts, scan_idx, is_luma);
                    // Preserve the clamp for the 4×4 bottom-right sentinel.
                    table[other][prev][k] = if ci > 43 { 43 } else { ci as u8 };
                    k += 1;
                }
                prev += 1;
            }
            other += 1;
        }
        Self(table)
    }

    #[inline]
    pub(crate) fn group(&self, group: usize, prev_csbf: u8) -> &[u8; 16] {
        &self.0[usize::from(group != 0)][prev_csbf as usize]
    }
}

/// Resolve once per transform block for both CABAC coding and RDOQ.
#[inline]
pub(crate) fn sig_coeff_contexts(
    log2_ts: u32,
    scan_idx: u8,
    is_luma: bool,
    single_sig_ctx: bool,
) -> &'static SigCoeffContexts {
    const fn scans(size: u32, luma: bool) -> [SigCoeffContexts; 3] {
        [
            SigCoeffContexts::new(size, 0, luma),
            SigCoeffContexts::new(size, 1, luma),
            SigCoeffContexts::new(size, 2, luma),
        ]
    }
    // 16×16 and 32×32 share all significance context rules.
    static TABLES: [[[SigCoeffContexts; 3]; 3]; 2] = [
        [scans(2, false), scans(3, false), scans(4, false)],
        [scans(2, true), scans(3, true), scans(4, true)],
    ];
    static SINGLE: [SigCoeffContexts; 2] = [
        SigCoeffContexts([[[single_sig_coeff_ctx(false) as u8; 16]; 4]; 2]),
        SigCoeffContexts([[[single_sig_coeff_ctx(true) as u8; 16]; 4]; 2]),
    ];
    if single_sig_ctx {
        &SINGLE[is_luma as usize]
    } else {
        &TABLES[is_luma as usize][(log2_ts - 2).min(2) as usize][scan_idx as usize]
    }
}

/// A span of at least four positions in a 16-coefficient group leaves
/// at most eleven zeros outside the first and last significant levels.
#[inline]
fn sign_is_hidden(mask: u16, enabled: bool) -> bool {
    enabled && mask.leading_zeros() + mask.trailing_zeros() <= 11
}

/// Context sets 0..3 are luma and 4..5 chroma. Within each pair the
/// previous group's final c1 == 0 selects the second set.
#[inline]
pub(crate) fn level_context_set(sb: usize, is_luma: bool, prev_greater1: bool) -> usize {
    let pair = if is_luma { 2 * usize::from(sb != 0) } else { 4 };
    pair + usize::from(prev_greater1)
}

/// Encode coeff_abs_level_greater1, greater2, sign flags, and remaining levels
/// for one sub-block. `levels` is in high→low scan order. Mirrors libde265/zune
/// (and HM) exactly, including the cross-sub-block context carry.
#[allow(clippy::too_many_arguments)]
fn encode_coeff_levels<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    levels: &[i16],
    mask: u16,
    sb: usize,
    is_luma: bool,
    sign_data_hiding: bool,
    transform_skip: bool,
    prev_greater1: &mut bool,
) {
    let ctx_set = level_context_set(sb, is_luma, *prev_greater1);
    let g1 = &mut ctx.coeff_abs_level_greater1.as_chunks_mut::<4>().0[ctx_set];

    // Before the first level > 1, c1 counts from 1 up to 3. It is zero
    // thereafter. Keep the flags to identify which levels need remainders.
    let mut greater1 = 0u32;
    for (c, &level) in levels.iter().take(8).enumerate() {
        let gr1 = u8::from(level.unsigned_abs() > 1);
        let c1 = if greater1 == 0 { (c + 1).min(3) } else { 0 };
        enc.encode_bin(gr1, &mut g1[c1]);
        greater1 |= u32::from(gr1) << c;
    }
    *prev_greater1 = greater1 != 0;

    // Only the first greater1 level has a greater2 flag. If it is exactly
    // two, this flag completes its magnitude and there is no remainder.
    let first_g1_one = greater1.trailing_zeros() as usize;
    if greater1 != 0 {
        let gr2 = levels[first_g1_one].unsigned_abs() > 2;
        enc.encode_bin(gr2 as u8, &mut ctx.coeff_abs_level_greater2[ctx_set]);
        if !gr2 {
            greater1 &= greater1 - 1;
        }
    }

    // Signs are bypass-coded in high→low scan order. With sign-data hiding,
    // the sign of the first significant coefficient in scan order (the final
    // entry here) is inferred from the coefficient-group absolute-sum parity.
    // HEVC hides it only when lastSigScanPos - firstSigScanPos >= 4.
    let signs = levels.len() - usize::from(sign_is_hidden(mask, sign_data_hiding));
    let mut bypass_bits = signs as u32;
    if !W::COUNT_BYPASS_ONLY {
        for &level in &levels[..signs] {
            enc.encode_bypass((level < 0) as u8);
        }
    }

    // coeff_abs_level_remaining for every coeff whose level isn't fully determined.
    //
    // Persistent Rice adaptation (RExt §9.3.3.11): instead of restarting the
    // Rice parameter at 0 in every coefficient group, each group starts from a
    // running per-picture statistic, the statistic is updated from the first
    // remaining level coded in the group, and the in-group adaptation is no
    // longer clamped to 4. `sign_data_hiding` is false exactly for
    // transquant-bypass CUs, which together with transform-skipped TBs form
    // the "non-transformed" half of the statistic index.
    let persistent = ctx.persistent_rice;
    let stat_index = usize::from(!is_luma) * 2 + usize::from(!sign_data_hiding || transform_skip);
    let mut rice: u32 = if persistent {
        u32::from(ctx.stat_coeff[stat_index] / 4)
    } else {
        0
    };
    let mut stat_pending = persistent;
    // From the ninth level onward there are no flags to code the magnitude.
    let mut pending = greater1 | (((1u32 << levels.len()) - 1) & !0xff);
    while pending != 0 {
        let c = pending.trailing_zeros() as usize;
        pending &= pending - 1;
        let base_level = 1 + u32::from(c < 8) + u32::from(c == first_g1_one);
        let total = u32::from(levels[c].unsigned_abs());
        let remaining = total - base_level;
        if W::COUNT_BYPASS_ONLY {
            bypass_bits += coeff_remaining_bin_count(remaining, rice);
        } else {
            encode_coeff_remaining(enc, remaining, rice);
        }
        if stat_pending {
            // Exactly once per coefficient group, from the *remaining* value
            // (not the full level) and against the statistic's own current
            // Rice parameter.
            let stat = &mut ctx.stat_coeff[stat_index];
            let initial = u32::from(*stat / 4);
            if remaining >= (3 << initial) {
                *stat = stat.saturating_add(1);
            } else if remaining * 2 < (1 << initial) && *stat > 0 {
                *stat -= 1;
            }
            stat_pending = false;
        }
        // Rice update: if (base_level + remaining) > 3<<rice, rice grows. The
        // clamp to 4 applies only without persistent adaptation.
        if total > (3 << rice) {
            rice = if persistent {
                (rice + 1).min(MAX_PERSISTENT_RICE)
            } else {
                (rice + 1).min(4)
            };
        }
    }
    if W::COUNT_BYPASS_ONLY {
        // Keep the original f32 addition sequence across exponent changes.
        for _ in 0..bypass_bits {
            enc.encode_bypass(0);
        }
    }
}

/// Ceiling for the Rice parameter under persistent adaptation. The spec (and
/// HM) leave it unbounded, so this must never bind: coefficient levels are
/// limited to 16 bits, so `total > 3 << rice` stops firing at rice 14 and the
/// statistic-seeded start cannot exceed 15. A lower ceiling desynchronises
/// CABAC — 12-bit lossless residuals reach 4095 > 3 << 10. 16 also keeps
/// `encode_coeff_remaining`'s shifts in range.
pub(crate) const MAX_PERSISTENT_RICE: u32 = 16;

/// Number of bypass bins in coeff_abs_level_remaining, including the
/// terminating zero. Each extension above the short Rice codes adds one
/// prefix bit and one suffix bit.
#[inline]
pub(crate) fn coeff_remaining_bin_count(value: u32, rice: u32) -> u32 {
    let quotient = value >> rice;
    if quotient < 4 {
        quotient + 1 + rice
    } else {
        4 + 2 * (quotient - 2).ilog2() + rice
    }
}

/// Bypass-coded coeff_abs_level_remaining using truncated Rice/Exp-Golomb.
fn encode_coeff_remaining<W: CabacWriter>(enc: &mut W, value: u32, rice_k: u32) {
    // Inverse of HEVC coeff_abs_level_remaining (§9.3.3.x): a unary prefix of
    // `prefix` ones terminated by a 0, then a fixed-length suffix.
    //   prefix <= 3:  value = (prefix << k) + suffix(k bits)
    //   prefix  > 3:  value = (((1 << (prefix-3)) + 2) << k) + suffix(prefix-3+k bits)
    if value < (4u32 << rice_k) {
        let prefix = value >> rice_k;
        for _ in 0..prefix {
            enc.encode_bypass(1);
        }
        enc.encode_bypass(0);
        for i in (0..rice_k).rev() {
            enc.encode_bypass(((value >> i) & 1) as u8);
        }
    } else {
        // The extension doubles its range with each additional prefix bit.
        let p = ((value >> rice_k) - 2).ilog2() + 3;
        for _ in 0..p {
            enc.encode_bypass(1);
        }
        enc.encode_bypass(0);
        let suffix_bits = p - 3 + rice_k;
        let codeword = value - (((1u32 << (p - 3)) + 2) << rice_k);
        for i in (0..suffix_bits).rev() {
            enc.encode_bypass(((codeword >> i) & 1) as u8);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cabac::{CabacEncoder, ContextSet};

    #[test]
    fn significance_tables_match_every_coefficient_context() {
        let max_ctx = ContextSet::init_islice(26).sig_coeff_flag.len() - 1;
        for log2_ts in 2..=5 {
            let max_scan = if log2_ts == 5 { 0 } else { 2 };
            for scan_idx in 0..=max_scan {
                let scan = crate::dct::coeff_scan(log2_ts, scan_idx);
                for luma in [false, true] {
                    let tables = sig_coeff_contexts(log2_ts, scan_idx, luma, false);
                    let single = sig_coeff_contexts(log2_ts, scan_idx, luma, true);
                    for prev in 0..4 {
                        for (i, &(row, col)) in scan.iter().enumerate() {
                            let expected = sig_coeff_ctx(col, row, prev, log2_ts, scan_idx, luma);
                            assert_eq!(
                                tables.group(i / 16, prev)[i % 16] as usize,
                                expected.min(max_ctx)
                            );
                            assert_eq!(
                                single.group(i / 16, prev)[i % 16] as usize,
                                single_sig_coeff_ctx(luma)
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cross_comp_pred_binarization() {
        // log2_res_scale_abs_plus1: truncated unary, cMax 4; then the sign.
        let cases: [(i8, &[u8]); 9] = [
            (0, &[0]),
            (1, &[1, 0, 0]),
            (-1, &[1, 0, 1]),
            (2, &[1, 1, 0, 0]),
            (-2, &[1, 1, 0, 1]),
            (4, &[1, 1, 1, 0, 0]),
            (-4, &[1, 1, 1, 0, 1]),
            (8, &[1, 1, 1, 1, 0]),
            (-8, &[1, 1, 1, 1, 1]),
        ];
        for (scale, bins) in cases {
            for c in 0..2 {
                let mut ctx = ContextSet::init_islice(30);
                let untouched = ctx.log2_res_scale_abs_plus1[4 * (1 - c)..4 * (1 - c) + 4]
                    .iter()
                    .map(|m| m.estimated_bits(0))
                    .collect::<Vec<_>>();
                let mut sink = crate::cabac::CabacTracer::default();
                encode_cross_comp_pred(&mut sink, &mut ctx, c, scale);
                let coded: Vec<u8> = sink.trace.iter().map(|&r| ((r >> 9) & 1) as u8).collect();
                assert_eq!(coded, bins, "scale {scale} c {c}");
                // Only component c's contexts are used.
                let after = ctx.log2_res_scale_abs_plus1[4 * (1 - c)..4 * (1 - c) + 4]
                    .iter()
                    .map(|m| m.estimated_bits(0))
                    .collect::<Vec<_>>();
                assert_eq!(after, untouched);
            }
        }
    }

    fn make_coeffs(vals: &[(usize, i16)], len: usize) -> Vec<i16> {
        let mut c = vec![0i16; len];
        for &(i, v) in vals {
            c[i] = v;
        }
        c
    }

    #[test]
    fn encode_single_dc_8x8() {
        let mut enc = CabacEncoder::new();
        let mut ctx = ContextSet::init_islice(26);
        let coeffs = make_coeffs(&[(0, 8)], 64);
        encode_residual(&mut enc, &mut ctx, &coeffs, 3, true, 0, false);
        enc.encode_terminate(1);
        let out = enc.finish();
        assert!(!out.is_empty());
    }

    #[test]
    fn encode_single_dc_4x4() {
        let mut enc = CabacEncoder::new();
        let mut ctx = ContextSet::init_islice(26);
        let coeffs = make_coeffs(&[(0, 5)], 16);
        encode_residual(&mut enc, &mut ctx, &coeffs, 2, false, 0, false);
        enc.encode_terminate(1);
        let out = enc.finish();
        assert!(!out.is_empty());
    }

    #[test]
    fn encode_multiple_coeffs() {
        let mut enc = CabacEncoder::new();
        let mut ctx = ContextSet::init_islice(26);
        let coeffs = make_coeffs(&[(0, 12), (1, -3), (2, 1), (8, 5)], 64);
        encode_residual(&mut enc, &mut ctx, &coeffs, 3, true, 0, false);
        enc.encode_terminate(1);
        let out = enc.finish();
        assert!(!out.is_empty());
    }

    #[test]
    fn luma_residuals_leave_chroma_estimates_unchanged() {
        // Chroma trials start from the CU's contexts, before the selected
        // luma tree is emitted. Exercise shared arrays and both Rice banks.
        let coeffs: [i16; 1024] = core::array::from_fn(|i| [0, -2, 1, 23][i % 4]);
        for bypass in [false, true] {
            let mut before = ContextSet::init_islice(26);
            before.persistent_rice = true;
            before.transquant_bypass = bypass;
            before.transform_skip_enabled = !bypass;
            before.transform_skip_context = true;
            let mut after = before.clone();
            for log2 in 2..=5 {
                let ts = !bypass && log2 == 2;
                advance_residual_contexts_ts(&mut after, &coeffs, log2, true, 0, !bypass, ts);
            }
            assert_eq!(&before.stat_coeff[2..], &after.stat_coeff[2..]);
            let chroma_trace = |mut ctx: ContextSet| {
                let mut sink = crate::cabac::CabacTracer::default();
                for log2 in 2..=5 {
                    let ts = !bypass && log2 == 2;
                    encode_residual_ts(&mut sink, &mut ctx, &coeffs, log2, false, 0, !bypass, ts);
                }
                sink.trace
            };
            assert_eq!(chroma_trace(before), chroma_trace(after));
        }
    }

    #[test]
    fn residual_group_inference_and_level_coding() {
        // In reverse order: a long Rice code, an empty group, an inferred
        // DC, then more levels than there are greater1 flags. Both widely
        // spaced groups have valid hidden signs.
        let mut coeffs = [0i16; 64];
        coeffs[..11].copy_from_slice(&[1, -12, 1, 2, 3, 4, 1, -2, 1, -1, 2]);
        coeffs[16] = -1;
        coeffs[51] = -1;
        coeffs[63] = 4094;
        let mut ctx = ContextSet::init_islice(26);
        ctx.persistent_rice = true;
        let rate = estimate_residual_bits(&mut ctx.clone(), &coeffs, 3, true, 0, true);
        let mut enc = CabacEncoder::new();
        encode_residual(&mut enc, &mut ctx, &coeffs, 3, true, 0, true);
        // Pin both the fractional sum used by RD and the arithmetic output.
        assert_eq!(rate.to_bits(), 1_122_066_461);
        assert_eq!(enc.coded_bits(), rate);
        enc.encode_terminate(1);
        assert_eq!(
            enc.finish(),
            [
                33, 183, 118, 219, 254, 183, 3, 203, 133, 35, 220, 81, 111, 217, 246, 128
            ]
        );
    }

    #[test]
    fn counted_bypass_bins_preserve_fractional_rounding() {
        // These 27 bypass bins cross three powers of two. Adding 27.0 to
        // the fractional cost in one operation would round one ULP higher.
        let coeffs = make_coeffs(&[(0, 4095)], 16);
        let mut ctx = ContextSet::init_islice(48);
        let rate = estimate_residual_bits(&mut ctx.clone(), &coeffs, 2, true, 0, true);
        let mut enc = CabacEncoder::new();
        encode_residual(&mut enc, &mut ctx, &coeffs, 2, true, 0, true);
        assert_eq!(rate.to_bits(), 1_107_870_972);
        assert_eq!(rate, enc.coded_bits());
    }

    #[test]
    fn encode_all_zero_does_nothing() {
        let mut enc = CabacEncoder::new();
        let mut ctx = ContextSet::init_islice(26);
        let coeffs = vec![0i16; 64];
        encode_residual(&mut enc, &mut ctx, &coeffs, 3, true, 0, false);
        enc.encode_terminate(1);
        let out = enc.finish();
        assert!(out.len() < 4); // only the terminate flush
    }

    #[test]
    fn fractional_residual_estimate_is_finite() {
        let coeffs = make_coeffs(&[(0, 12), (1, -3), (2, 1), (8, 5)], 64);
        let mut ctx = ContextSet::init_islice(26);
        let bits = estimate_residual_bits(&mut ctx, &coeffs, 3, true, 0, true);
        assert!(bits.is_finite() && bits > 0.0);
    }

    #[test]
    fn sign_hiding_threshold_is_four_scan_positions() {
        assert!(!sign_is_hidden(0b1001, true));
        assert!(sign_is_hidden(0b10001, true));
        assert!(sign_is_hidden(0x8810, true));
        assert!(!sign_is_hidden(0x8010, false));
    }
}
