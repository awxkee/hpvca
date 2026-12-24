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

use super::engine::CtxModel;

/// All context models for I-slice residual coding, keyed by ffmpeg's
/// init_values[0] (I-slice column).
#[derive(Clone)]
pub(crate) struct ContextSet {
    #[allow(unused)]
    pub(crate) qp: u8,

    // CU-level
    pub(crate) split_cu_flag: [CtxModel; 3],

    // split_transform_flag[trafoDepth]: 3 contexts (initValues: 153,138,138)
    #[allow(unused)]
    pub(crate) split_transform_flag: [CtxModel; 3],

    // CBF: cbf_luma[0..1], cbf_chroma[0..4]
    pub(crate) cbf_luma: [CtxModel; 2],
    pub(crate) cbf_chroma: [CtxModel; 5], // cb_trafoDepth0, cb_tD1, cr_tD0, cr_tD1, cr_tD2

    // last_sig_coeff_x/y prefix (18 contexts each)
    pub(crate) last_sig_coeff_x_prefix: [CtxModel; 18],
    pub(crate) last_sig_coeff_y_prefix: [CtxModel; 18],

    // sig_coeff_flag (44 contexts, luma+chroma merged)
    pub(crate) sig_coeff_flag: [CtxModel; 44],

    // coded_sub_block_flag (4 contexts: 2 luma + 2 chroma)
    pub(crate) coded_sub_block_flag: [CtxModel; 4],

    // coeff_abs_level_greater1 (24 contexts)
    pub(crate) coeff_abs_level_greater1: [CtxModel; 24],

    // coeff_abs_level_greater2 (6 contexts)
    pub(crate) coeff_abs_level_greater2: [CtxModel; 6],

    // SAO: sao_merge_left/up flag (1 ctx, shared) and sao_type_idx (1 ctx).
    // initType0: sao_merge=153, sao_type_idx=200.
    pub(crate) sao_merge_flag: CtxModel,
    pub(crate) sao_type_idx: CtxModel,

    // cu_qp_delta_abs (2 contexts), initType0 = {154, 154}. The first unary
    // bin uses context 0 and every subsequent prefix bin uses context 1.
    pub(crate) cu_qp_delta_abs: [CtxModel; 2],
    /// RExt `cu_chroma_qp_offset_flag` / `cu_chroma_qp_offset_idx` (one
    /// context each, initValue 154 in every init type).
    pub(crate) cu_chroma_qp_offset_flag: CtxModel,
    pub(crate) cu_chroma_qp_offset_idx: CtxModel,

    /// Persistent Rice adaptation (RExt): `StatCoeff[k]`, k = 0..3, indexed by
    /// (chroma ? 2 : 0) + (transform-skipped or transquant-bypass ? 1 : 0).
    /// Initialized to 0 at the start of every slice segment and, because it
    /// lives in the context set, carried through the WPP storage/sync process
    /// exactly as the spec requires (§9.3.2.3).
    pub(crate) stat_coeff: [u8; 4],
    /// Whether `persistent_rice_adaptation_enabled_flag` is set in the SPS.
    pub(crate) persistent_rice: bool,

    /// transform_skip_flag (luma ctx 0, chroma ctx 1); initValue 139 in every
    /// init type (HEVC Table 9-27).
    pub(crate) transform_skip_flag: [CtxModel; 2],
    /// Whether the PPS sets `transform_skip_enabled_flag`. When set, every 4×4
    /// TB of a non-bypass CU carries a transform_skip_flag (§7.3.8.11).
    pub(crate) transform_skip_enabled: bool,
    /// Whether the SPS sets `transform_skip_context_enabled_flag` (RExt
    /// §9.3.4.2.5): transform-skipped and transquant-bypass TBs code every
    /// sig_coeff_flag with one dedicated context (luma 42, chroma 43) instead
    /// of the position-dependent ones.
    pub(crate) transform_skip_context: bool,
    /// An inter CU's transform tree starts with `split_transform_flag`
    /// (`max_transform_hierarchy_depth_inter` 1).
    pub(crate) inter_transform_flag: bool,
    /// Whether every CU of the picture is transquant-bypass (lossless), the
    /// other half of the single-context condition above.
    pub(crate) transquant_bypass: bool,

    /// Cross-component prediction (RExt): `log2_res_scale_abs_plus1`
    /// (ctxInc = 4·c + binIdx) and `res_scale_sign_flag` (ctxInc = c), c = 0
    /// for Cb and 1 for Cr; initValue 154 in every init type.
    pub(crate) log2_res_scale_abs_plus1: [CtxModel; 8],
    pub(crate) res_scale_sign_flag: [CtxModel; 2],
    /// Whether the PPS sets `cross_component_prediction_enabled_flag`. When
    /// set, every transform unit with a coded luma residual whose CU uses the
    /// DM chroma mode carries `cross_comp_pred()` for Cb and for Cr.
    pub(crate) cross_component: bool,

    // cu_transquant_bypass_flag (1 ctx). initValue 154 for all init types
    // (HEVC Table 9-43). Used only when the PPS enables transquant bypass
    // (lossless coding).
    pub(crate) cu_transquant_bypass_flag: CtxModel,

    /// part_mode (4 contexts). Intra CUs at the minimum CB size code their
    /// PART_2Nx2N/PART_NxN bin with context 0, and inter CUs share that same
    /// state — in a P slice both syntax elements really do use one variable, so
    /// it lives here rather than in [`IntraModeContexts`].
    pub(crate) part_mode: [CtxModel; 4],

    pub(crate) cu_skip_flag: [CtxModel; 3],
    /// Whether the CU to the left of / above the one being coded is a
    /// skipped CU. Not a context variable: the CU coder refreshes it before
    /// each CU of a video P picture, and it stays `false` everywhere else.
    pub(crate) skip_neighbors: [bool; 2],
    pub(crate) pred_mode_flag: CtxModel,
    pub(crate) merge_flag: CtxModel,
    /// merge_idx and ref_idx exist so the context set matches the decoder's
    /// P-slice state exactly. This encoder codes MaxNumMergeCand = 1 and a
    /// single active reference, so neither syntax element is ever present.
    #[allow(dead_code)]
    pub(crate) merge_idx: CtxModel,
    #[allow(dead_code)]
    pub(crate) ref_idx: [CtxModel; 2],
    /// abs_mvd_greater0_flag (ctx 0) and abs_mvd_greater1_flag (ctx 1).
    pub(crate) abs_mvd_greater01: [CtxModel; 2],
    pub(crate) mvp_flag: CtxModel,
    /// inter_pred_idc: contexts 0–3 by coding quadtree depth (PRED_BI or
    /// not), context 4 for the list of a uni-directional unit.
    pub(crate) inter_pred_idc: [CtxModel; 5],
    pub(crate) rqt_root_cbf: CtxModel,

    /// Palette-mode contexts (SCC). Present in every context set so the WPP
    /// storage/sync process carries them exactly like the rest (§9.3.2.3).
    pub(crate) palette: PaletteContexts,
}

impl ContextSet {
    /// I-slice context initialization. `persistent_rice` mirrors the SPS
    /// `persistent_rice_adaptation_enabled_flag`.
    pub(crate) fn init_islice_ext(qp: u8, persistent_rice: bool) -> Self {
        let mut ctx = Self::init_islice(qp);
        ctx.persistent_rice = persistent_rice;
        ctx
    }

    pub(crate) fn init_islice(qp: u8) -> Self {
        fn c(iv: u8, qp: u8) -> CtxModel {
            CtxModel::init(iv, qp)
        }
        fn arr<const N: usize>(ivs: [u8; N], qp: u8) -> [CtxModel; N] {
            ivs.map(|iv| CtxModel::init(iv, qp))
        }

        // I-slice initValues (initType=0) — authoritative, from libde265 contextmodel.cc.
        Self {
            qp,
            // split_cu_flag initType0: {139,141,157}
            split_cu_flag: arr([139, 141, 157], qp),

            // split_transform_flag initType0 (×3): {153,138,138}
            split_transform_flag: arr([153, 138, 138], qp),

            // cbf_luma initType0 (×2): {111,141}
            cbf_luma: arr([111, 141], qp),

            // cbf_chroma initType0 (×4): {94,138,182,154}; 5th slot reuses last.
            cbf_chroma: arr([94, 138, 182, 154, 154], qp),

            // last_significant_coeff_x_prefix (18) — initType0
            last_sig_coeff_x_prefix: arr(
                [
                    110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108,
                    123, 63,
                ],
                qp,
            ),

            // last_significant_coeff_y_prefix (18) — initType0 (same table)
            last_sig_coeff_y_prefix: arr(
                [
                    110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108,
                    123, 63,
                ],
                qp,
            ),

            // significant_coeff_flag — initType0 row: 42 values + the two RExt
            // transform_skip_context contexts (luma 141, chroma 111)
            sig_coeff_flag: arr(
                [
                    111, 111, 125, 110, 110, 94, 124, 108, 124, 107, 125, 141, 179, 153, 125, 107,
                    125, 141, 179, 153, 125, 107, 125, 141, 179, 153, 125, 140, 139, 182, 182, 152,
                    136, 152, 136, 153, 136, 139, 111, 136, 139, 111, 141, 111,
                ],
                qp,
            ),

            // coded_sub_block_flag initType0 (×4): {91,171,134,141}
            coded_sub_block_flag: arr([91, 171, 134, 141], qp),

            // coeff_abs_level_greater1_flag (24) — initType0
            coeff_abs_level_greater1: arr(
                [
                    140, 92, 137, 138, 140, 152, 138, 139, 153, 74, 149, 92, 139, 107, 122, 152,
                    140, 179, 166, 182, 140, 227, 122, 197,
                ],
                qp,
            ),

            // coeff_abs_level_greater2_flag (6) — initType0: {138,153,136,167,152,152}
            coeff_abs_level_greater2: arr([138, 153, 136, 167, 152, 152], qp),

            // SAO initType0: sao_merge_flag=153, sao_type_idx=200 (libde265).
            sao_merge_flag: c(153, qp),
            sao_type_idx: c(200, qp),

            cu_qp_delta_abs: arr([154, 154], qp),
            cu_chroma_qp_offset_flag: c(154, qp),
            cu_chroma_qp_offset_idx: c(154, qp),

            // cu_transquant_bypass_flag initValue 154 (all init types).
            stat_coeff: [0; 4],
            persistent_rice: false,
            transform_skip_flag: arr([139, 139], qp),
            transform_skip_enabled: false,
            transform_skip_context: false,
            inter_transform_flag: false,
            transquant_bypass: false,
            log2_res_scale_abs_plus1: arr([154; 8], qp),
            res_scale_sign_flag: arr([154; 2], qp),
            cross_component: false,

            cu_transquant_bypass_flag: c(154, qp),

            part_mode: arr([184, 154, 139, 154], qp),
            cu_skip_flag: arr([197, 185, 201], qp),
            pred_mode_flag: c(149, qp),
            merge_flag: c(110, qp),
            merge_idx: c(122, qp),
            ref_idx: arr([153, 153], qp),
            abs_mvd_greater01: arr([140, 198], qp),
            mvp_flag: c(168, qp),
            inter_pred_idc: arr([95, 79, 63, 31, 31], qp),
            rqt_root_cbf: c(79, qp),

            palette: PaletteContexts::init(qp),
            skip_neighbors: [false; 2],
        }
    }

    /// P-slice context initialization (initType 1, §9.3.2.2). Screen-content
    /// streams code a P slice whose single reference is the current picture, so
    /// every context — including the ones only intra CUs use — switches to the
    /// P column of the initialization tables. Values from libde265
    /// `contextmodel.cc`, cross-checked against the sibling `hpvcd` decoder.
    /// The `cu_skip_flag` context of the CU being coded: its increment counts
    /// the skipped left and above neighbors (§9.3.4.2.2).
    #[inline]
    pub(crate) fn skip_ctx(&mut self) -> &mut CtxModel {
        let inc = usize::from(self.skip_neighbors[0]) + usize::from(self.skip_neighbors[1]);
        &mut self.cu_skip_flag[inc]
    }

    pub(crate) fn init_pslice_ext(qp: u8, persistent_rice: bool) -> Self {
        fn c(iv: u8, qp: u8) -> CtxModel {
            CtxModel::init(iv, qp)
        }
        fn arr<const N: usize>(ivs: [u8; N], qp: u8) -> [CtxModel; N] {
            ivs.map(|iv| CtxModel::init(iv, qp))
        }
        Self {
            qp,
            split_cu_flag: arr([107, 139, 126], qp),
            split_transform_flag: arr([124, 138, 94], qp),
            cbf_luma: arr([153, 111], qp),
            cbf_chroma: arr([149, 107, 167, 154, 154], qp),
            last_sig_coeff_x_prefix: arr(P_LAST_SIG_PREFIX, qp),
            last_sig_coeff_y_prefix: arr(P_LAST_SIG_PREFIX, qp),
            sig_coeff_flag: {
                let mut models = [CtxModel::init(0, qp); 44];
                for (slot, &iv) in models.iter_mut().zip(P_SIG_COEFF_FLAG.iter()) {
                    *slot = CtxModel::init(iv, qp);
                }
                // RExt transform_skip_context contexts, initType 1: 140, 140
                // (HM INIT_SIG_FLAG).
                models[42] = CtxModel::init(140, qp);
                models[43] = CtxModel::init(140, qp);
                models
            },
            coded_sub_block_flag: arr([121, 140, 61, 154], qp),
            coeff_abs_level_greater1: arr(P_COEFF_G1, qp),
            coeff_abs_level_greater2: arr([107, 167, 91, 122, 107, 167], qp),
            sao_merge_flag: c(153, qp),
            sao_type_idx: c(185, qp),
            cu_qp_delta_abs: arr([154, 154], qp),
            cu_chroma_qp_offset_flag: c(154, qp),
            cu_chroma_qp_offset_idx: c(154, qp),
            stat_coeff: [0; 4],
            persistent_rice,
            transform_skip_flag: arr([139, 139], qp),
            transform_skip_enabled: false,
            transform_skip_context: false,
            inter_transform_flag: false,
            transquant_bypass: false,
            log2_res_scale_abs_plus1: arr([154; 8], qp),
            res_scale_sign_flag: arr([154; 2], qp),
            cross_component: false,
            cu_transquant_bypass_flag: c(154, qp),

            part_mode: arr([154, 139, 154, 154], qp),
            cu_skip_flag: arr([197, 185, 201], qp),
            pred_mode_flag: c(149, qp),
            merge_flag: c(110, qp),
            merge_idx: c(122, qp),
            ref_idx: arr([153, 153], qp),
            abs_mvd_greater01: arr([140, 198], qp),
            mvp_flag: c(168, qp),
            inter_pred_idc: arr([95, 79, 63, 31, 31], qp),
            rqt_root_cbf: c(79, qp),

            palette: PaletteContexts::init(qp),
            skip_neighbors: [false; 2],
        }
    }
}

/// last_significant_coeff_x/y_prefix, initType 1.
static P_LAST_SIG_PREFIX: [u8; 18] = [
    125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
];

/// significant_coeff_flag, initType 1 (42 normative values).
static P_SIG_COEFF_FLAG: [u8; 42] = [
    155, 154, 139, 153, 139, 123, 123, 63, 153, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136,
    153, 154, 166, 183, 140, 136, 153, 154, 170, 153, 123, 123, 107, 121, 107, 121, 167, 151, 183,
    140, 151, 183, 140,
];

/// coeff_abs_level_greater1_flag, initType 1.
static P_COEFF_G1: [u8; 24] = [
    154, 196, 196, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 137, 169, 194, 166,
    167, 154, 167, 137, 182,
];

/// Palette-mode contexts (§9.3.4.2.1, Table 9-4 SCC). Every palette syntax
/// element uses initValue 154 across all init types.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PaletteContexts {
    /// `palette_run_type_flag`. The SAME context variable also codes
    /// `copy_above_indices_for_final_run_flag` — one probability state.
    pub(crate) run_type_flag: CtxModel,
    /// `palette_transpose_flag`.
    pub(crate) transpose_flag: CtxModel,
    /// `palette_run_prefix`: [0..2] keyed by the palette index for the first
    /// COPY_INDEX bin, [3..4] for later COPY_INDEX bins, [5..7] for COPY_ABOVE.
    pub(crate) run_prefix: [CtxModel; 8],
}

impl PaletteContexts {
    pub(crate) fn init(qp: u8) -> Self {
        Self {
            run_type_flag: CtxModel::init(154, qp),
            transpose_flag: CtxModel::init(154, qp),
            run_prefix: [CtxModel::init(154, qp); 8],
        }
    }
}

/// Intra-mode contexts (prev_intra_luma_pred_flag, intra_chroma_pred_mode).
/// I-slice (initType=0) init values from libde265:
///   part_mode = 184, prev_intra_luma_pred_flag = 184, intra_chroma_pred_mode = 63
#[derive(Clone)]
pub(crate) struct IntraModeContexts {
    pub(crate) prev_intra_luma_pred_flag: CtxModel,
    pub(crate) intra_chroma_pred_mode: CtxModel,
    /// `palette_mode_flag` (SCC, §9.3.4.2): a single context, initValue 154.
    pub(crate) palette_mode_flag: CtxModel,
}

impl IntraModeContexts {
    pub(crate) fn init_islice(qp: u8) -> Self {
        Self {
            prev_intra_luma_pred_flag: CtxModel::init(184, qp),
            intra_chroma_pred_mode: CtxModel::init(63, qp),
            palette_mode_flag: CtxModel::init(154, qp),
        }
    }

    /// P-slice (initType 1) intra-mode contexts.
    pub(crate) fn init_pslice(qp: u8) -> Self {
        Self {
            prev_intra_luma_pred_flag: CtxModel::init(154, qp),
            intra_chroma_pred_mode: CtxModel::init(152, qp),
            palette_mode_flag: CtxModel::init(154, qp),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intra_mode_contexts() {
        let ictx = IntraModeContexts::init_islice(26);
        assert!(ictx.prev_intra_luma_pred_flag.p_state_idx() < 64);
        assert!(ictx.intra_chroma_pred_mode.p_state_idx() < 64);
    }
}
