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

use crate::math::FastRound;
use crate::{
    aq::{activity_aq_enabled, activity_qp_offsets},
    cabac::{
        CabacEncoder, CabacEstimator, CabacTracer, CabacWriter, ContextSet, IntraModeContexts,
        advance_residual_contexts, advance_residual_contexts_ts, encode_cbf_chroma,
        encode_cbf_luma, encode_cross_comp_pred, encode_residual, encode_residual_ts,
        estimate_residual_bits, estimate_residual_bits_ts,
    },
    dct,
    error::EncodeError,
    intra,
    yuv::Yuv,
};

#[derive(Clone, Debug)]
pub(crate) struct Nalu {
    pub(crate) _nal_type: u8,
    pub(crate) data: Vec<u8>,
}

pub(crate) struct NaluStream {
    pub(crate) nalus: Vec<Nalu>,
}

impl NaluStream {
    /// Length-prefixed format for the HEIF mdat image item, containing ONLY the
    /// VCL slice NALUs (not VPS/SPS/PPS). Parameter sets live exclusively in the
    /// hvcC configuration box; libheif and Apple put only the coded slice in mdat.
    /// Including parameter sets here is what some strict decoders (VideoToolbox)
    /// reject. Emulation prevention is applied just like to_length_prefixed().
    pub(crate) fn to_length_prefixed_slices(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for nalu in &self.nalus {
            let nal_type = (nalu.data[0] >> 1) & 0x3f;
            // Skip VPS(32), SPS(33), PPS(34) — they belong only in hvcC.
            if matches!(nal_type, 32..=34) {
                continue;
            }
            let mut escaped: Vec<u8> = Vec::with_capacity(nalu.data.len() + 8);
            let mut prev = [0xffu8; 2];
            for &b in &nalu.data {
                if prev[0] == 0 && prev[1] == 0 && b <= 3 {
                    escaped.push(0x03);
                    prev = [prev[1], 0x03];
                }
                escaped.push(b);
                prev = [prev[1], b];
            }
            out.extend_from_slice(&(escaped.len() as u32).to_be_bytes());
            out.extend_from_slice(&escaped);
        }
        out
    }
}

pub(crate) struct BitWriter {
    buf: Vec<u8>,
    bit_pos: u32,
    cur_byte: u8,
}

impl BitWriter {
    pub(crate) fn new() -> Self {
        Self {
            buf: Vec::new(),
            bit_pos: 0,
            cur_byte: 0,
        }
    }

    pub(crate) fn write_bits(&mut self, v: u32, n: u32) {
        for i in (0..n).rev() {
            let bit = ((v >> i) & 1) as u8;
            self.cur_byte = (self.cur_byte << 1) | bit;
            self.bit_pos += 1;
            if self.bit_pos == 8 {
                self.buf.push(self.cur_byte);
                self.cur_byte = 0;
                self.bit_pos = 0;
            }
        }
    }

    pub(crate) fn write_bit(&mut self, v: bool) {
        self.write_bits(v as u32, 1);
    }

    /// Unsigned Exp-Golomb.
    pub(crate) fn write_ue(&mut self, mut v: u32) {
        v += 1;
        let bits = 32 - v.leading_zeros();
        self.write_bits(0, bits - 1);
        self.write_bits(v, bits);
    }

    /// Signed Exp-Golomb.
    pub(crate) fn write_se(&mut self, v: i32) {
        let u = if v > 0 {
            2 * v as u32 - 1
        } else {
            (-2 * v) as u32
        };
        self.write_ue(u);
    }

    pub(crate) fn rbsp_trailing_bits(&mut self) {
        self.write_bit(true);
        while self.bit_pos != 0 {
            self.write_bit(false);
        }
    }

    pub(crate) fn finish(mut self) -> Vec<u8> {
        if self.bit_pos > 0 {
            self.buf.push(self.cur_byte << (8 - self.bit_pos));
        }
        self.buf
    }
}

fn nalu_header(bw: &mut BitWriter, nal_type: u8) {
    bw.write_bit(false); // forbidden_zero_bit
    bw.write_bits(nal_type as u32, 6); // nal_unit_type
    bw.write_bits(0, 6); // nuh_layer_id = 0
    bw.write_bits(1, 3); // nuh_temporal_id_plus1 = 1
}

/// The coded picture size for a `width`×`height` image: the next multiple of
/// the minimum luma coding block (8, `log2_min_luma_coding_block_size = 3`).
/// CTBs on the right/bottom edge are partial; CU-quadtree nodes crossing the
/// picture edge are split implicitly and nodes beyond it are not coded
/// (§7.3.8.4), so the encoder never codes more than 7 rows/columns of
/// padding. The conformance window crops to the visible size.
pub(crate) const fn coded_dim(x: u32) -> u32 {
    (x + 7) & !7
}

/// Write the 88-bit decode_profile_tier_level() block (HEVC spec 7.3.3),
/// then general_level_idc (8 bits).
pub(crate) fn level_idc_for(w: u32, h: u32) -> u8 {
    let ps = (w as u64) * (h as u64);
    // (MaxLumaPs, level_idc)
    static TABLE: &[(u64, u8)] = &[
        (36864, 30),
        (122880, 60),
        (245760, 63),
        (552960, 90),
        (983040, 93),
        (2228224, 120),
        (8912896, 150),
        (35651584, 180),
    ];
    for &(maxps, lvl) in TABLE {
        if ps <= maxps {
            return lvl;
        }
    }
    186 // Level 6.2 — effectively unlimited for still images
}

#[inline]
fn uses_rext_profile(
    chroma: crate::fmt::ChromaFormat,
    bit_depth: crate::fmt::BitDepth,
    implicit_rdpcm: bool,
) -> bool {
    let is_420 = matches!(
        chroma,
        crate::fmt::ChromaFormat::Yuv420 | crate::fmt::ChromaFormat::Monochrome
    );
    implicit_rdpcm || !is_420 || bit_depth.bits() > 10
}

/// Whether `persistent_rice_adaptation_enabled_flag` is set for this stream.
///
/// The tool exists only in the Range Extensions, so it may be used exactly when
/// this encoder already advertises an RExt profile ([`uses_rext_profile`]):
/// lossless, non-4:2:0, or more than 10 bits. Main / Main10 / Main Still
/// Picture streams — the common 8-bit 4:2:0 case — must leave it off, since the
/// SPS range extension is not even present there.
#[inline]
pub(crate) fn persistent_rice_enabled(
    chroma: crate::fmt::ChromaFormat,
    bit_depth: crate::fmt::BitDepth,
    implicit_rdpcm: bool,
    requested: bool,
) -> bool {
    requested && uses_rext_profile(chroma, bit_depth, implicit_rdpcm)
}

/// Sequence-level signalling that differs between a still image and video.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SeqInfo {
    /// The stream holds more than one picture, some of them inter predicted:
    /// Main instead of Main Still Picture, and no intra-only constraint.
    pub(crate) video: bool,
    /// `general_level_idc`; `None` derives it from the picture size alone.
    pub(crate) level_idc: Option<u8>,
    /// `sps_max_dec_pic_buffering_minus1 + 1`.
    pub(crate) max_dec_pic_buffering: u8,
    /// `sps_max_num_reorder_pics`.
    pub(crate) max_num_reorder: u8,
    /// VUI timing as (`vui_num_units_in_tick`, `vui_time_scale`).
    pub(crate) timing: Option<(u32, u32)>,
}

impl SeqInfo {
    /// A single intra picture: what every still-image path signals.
    pub(crate) const STILL: SeqInfo = SeqInfo {
        video: false,
        level_idc: None,
        max_dec_pic_buffering: 1,
        max_num_reorder: 0,
        timing: None,
    };
}

/// `log2_max_pic_order_cnt_lsb`: slice headers carry POC modulo 256.
const LOG2_MAX_POC_LSB: u32 = 8;

#[cfg(test)]
fn write_profile_tier_level(
    bw: &mut BitWriter,
    level_idc: u8,
    chroma: crate::fmt::ChromaFormat,
    bit_depth: crate::fmt::BitDepth,
    implicit_rdpcm: bool,
    scc: bool,
    ibc: bool,
) {
    write_profile_tier_level_seq(
        bw,
        level_idc,
        chroma,
        bit_depth,
        implicit_rdpcm,
        scc,
        ibc,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
fn write_profile_tier_level_seq(
    bw: &mut BitWriter,
    level_idc: u8,
    chroma: crate::fmt::ChromaFormat,
    bit_depth: crate::fmt::BitDepth,
    implicit_rdpcm: bool,
    scc: bool,
    ibc: bool,
    video: bool,
) {
    // Select profile based on chroma and bit depth (matching Apple / x265 behavior):
    //   4:2:0 / mono 8-bit  → profile 3 (Main Still Picture), compat 0x70000000
    //   4:2:0 / mono 10-bit → profile 2 (Main10),            compat 0x20000000
    //   4:2:2 / 4:4:4 / 12-bit → profile 4 (RExt),          compat 0x08000000
    let is_420 = matches!(
        chroma,
        crate::fmt::ChromaFormat::Yuv420 | crate::fmt::ChromaFormat::Monochrome
    );
    let bits = bit_depth.bits();
    // Implicit residual DPCM is an HEVC Range Extensions tool. Lossless streams
    // use it for horizontal/vertical intra modes, so even 8/10-bit 4:2:0 must
    // advertise an RExt profile rather than Main/Main10/Main Still Picture.
    // Screen content coding (palette / intra block copy) lives in the
    // Screen-Extended profiles, profile_idc 9. Their constraint block has the
    // same layout as the RExt one, so only the identity changes.
    // Annex A's Main and Main 10 profiles require 4:2:0. Monochrome
    // video has its own profiles under the Range Extensions identifier.
    let is_rext = scc
        || uses_rext_profile(chroma, bit_depth, implicit_rdpcm)
        || (video && chroma.is_monochrome());

    let (profile_idc, compat): (u32, u32) = if scc {
        (9, 0x0040_0000) // Screen-Extended (profile_compatibility_flag[9])
    } else if is_rext {
        (4, 0x0800_0000) // RExt
    } else if bits <= 8 && video {
        (1, 0x6000_0000) // Main (compatible w/ Main + Main10)
    } else if bits <= 8 {
        (3, 0x7000_0000) // Main Still Picture (compatible w/ Main + Main10 + MSP)
    } else {
        (2, 0x2000_0000) // Main10
    };

    bw.write_bits(0, 2); // general_profile_space = 0
    bw.write_bit(false); // general_tier_flag = 0 (Main tier)
    bw.write_bits(profile_idc, 5); // general_profile_idc
    bw.write_bits(compat, 32); // general_profile_compatibility_flags

    // Source constraint flags — common to all profiles.
    // non_packed_constraint = 1 signals no frame-packing arrangement (correct for
    // all still images and matches Apple's encoder output).
    bw.write_bit(true); // general_progressive_source_flag    = 1
    bw.write_bit(false); // general_interlaced_source_flag     = 0
    bw.write_bit(true); // general_non_packed_constraint_flag = 1
    bw.write_bit(true); // general_frame_only_constraint_flag = 1

    if is_rext {
        // RExt extended constraint block (44 bits = 10 named flags + 34 zeros)
        let is_444 = matches!(chroma, crate::fmt::ChromaFormat::Yuv444);
        let is_mono = matches!(chroma, crate::fmt::ChromaFormat::Monochrome);
        // HM promotes any stream using the general RExt tool set (including
        // implicit RDPCM) to a 4:4:4 constraint profile, even when the coded
        // picture itself is 4:2:0/4:2:2. Narrower RExt profiles do not permit
        // this tool. Keep the actual bit-depth constraint, but deliberately do
        // not claim max-4:2:2/max-4:2:0/monochrome for lossless RDPCM streams.
        let constraint_444 = implicit_rdpcm || is_444;
        bw.write_bit(bits <= 12); // max_12bit_constraint_flag
        bw.write_bit(bits <= 10); // max_10bit_constraint_flag
        // The narrowest 4:2:2 video profile is Main 4:2:2 10, even
        // when the coded samples are eight bits.
        bw.write_bit(bits <= 8 && !(video && chroma == crate::fmt::ChromaFormat::Yuv422)); // max_8bit_constraint_flag
        bw.write_bit(!constraint_444 && (!is_444 || is_mono)); // max_422chroma_constraint_flag
        bw.write_bit(!constraint_444 && (is_420 || is_mono)); // max_420chroma_constraint_flag
        bw.write_bit(!constraint_444 && is_mono); // max_monochrome_constraint_flag
        // intra_constraint_flag asserts every slice is an I slice. IntraBC
        // codes a P slice whose only reference is the current picture, so the
        // constraint no longer holds.
        bw.write_bit(!ibc && !video); // intra_constraint_flag
        bw.write_bit(false); // one_picture_only_constraint_flag = 0
        bw.write_bit(true); // lower_bit_rate_constraint_flag = 1
        // Profile 4 reserves this bit. The 14-bit constraint applies to
        // high-throughput and screen-extended profiles.
        bw.write_bit(!video && bits <= 14);
        bw.write_bits(0, 32);
        bw.write_bits(0, 2); // 34 reserved zeros
    } else {
        // Non-RExt (Main / Main10 / Main Still Picture): 44 reserved zeros
        bw.write_bits(0, 32);
        bw.write_bits(0, 12);
    }

    bw.write_bits(level_idc as u32, 8);
}

pub(crate) fn build_vps(
    width: u32,
    height: u32,
    chroma: crate::fmt::ChromaFormat,
    bit_depth: crate::fmt::BitDepth,
    implicit_rdpcm: bool,
    scc: bool,
    ibc: bool,
) -> Nalu {
    build_vps_seq(
        width,
        height,
        chroma,
        bit_depth,
        implicit_rdpcm,
        scc,
        ibc,
        &SeqInfo::STILL,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_vps_seq(
    width: u32,
    height: u32,
    chroma: crate::fmt::ChromaFormat,
    bit_depth: crate::fmt::BitDepth,
    implicit_rdpcm: bool,
    scc: bool,
    ibc: bool,
    seq: &SeqInfo,
) -> Nalu {
    let coded_w = coded_dim(width);
    let coded_h = coded_dim(height);
    let level = seq
        .level_idc
        .unwrap_or_else(|| level_idc_for(coded_w, coded_h));
    let mut bw = BitWriter::new();
    nalu_header(&mut bw, 32);

    bw.write_bits(0, 4); // vps_video_parameter_set_id = 0
    bw.write_bit(true); // vps_base_layer_internal_flag
    bw.write_bit(true); // vps_base_layer_available_flag
    bw.write_bits(0, 6); // vps_max_layers_minus1 = 0  (1 layer)
    bw.write_bits(0, 3); // vps_max_sub_layers_minus1 = 0  (1 temporal layer)
    bw.write_bit(true); // vps_temporal_id_nesting_flag
    bw.write_bits(0xFFFF, 16); // vps_reserved_0xffff_16bits

    write_profile_tier_level_seq(
        &mut bw,
        level,
        chroma,
        bit_depth,
        implicit_rdpcm,
        scc,
        ibc,
        seq.video,
    );

    // vps_sub_layer_ordering_info_present_flag = false → only [0] entry
    bw.write_bit(false);
    // Both mirror the SPS; a still image is DPB 1 with no reordering.
    bw.write_ue(u32::from(seq.max_dec_pic_buffering) - 1); // vps_max_dec_pic_buffering_minus1[0]
    bw.write_ue(u32::from(seq.max_num_reorder)); // vps_max_num_reorder_pics[0]
    bw.write_ue(0); // vps_max_latency_increase_plus1[0] = 0

    bw.write_bits(0, 6); // vps_max_layer_id = 0
    // vps_num_layer_sets_minus1 = 0  (base layer set only)
    bw.write_ue(0);
    // layer_id_included_flag[i][j] loop: spec says i=0..nls_m1, j=0..max_layer_id
    // BUT ffmpeg's parser iterates i=1..num_layer_sets (skips i=0 as implicit).
    // With nls_m1=0 → num_layer_sets=1, ffmpeg loops i=1..1 → 0 iterations.
    // Writing the spec-correct flag[0][0] would be mis-parsed as the next field.
    // We match what every real encoder does: write NO flags for the base layer set.

    bw.write_bit(false); // vps_timing_info_present_flag
    bw.write_bit(false); // vps_extension_flag

    bw.rbsp_trailing_bits();
    Nalu {
        _nal_type: 32,
        data: bw.finish(),
    }
}

fn write_sps_range_extension(
    bw: &mut BitWriter,
    implicit_rdpcm: bool,
    persistent_rice: bool,
    ts_rotation: bool,
    ts_context: bool,
) {
    bw.write_bit(ts_rotation); // transform_skip_rotation_enabled_flag
    bw.write_bit(ts_context); // transform_skip_context_enabled_flag
    // In transquant-bypass intra TUs this is inferred for final horizontal
    // and vertical prediction modes; no CU/TU syntax element is required.
    bw.write_bit(implicit_rdpcm); // implicit_rdpcm_enabled_flag
    bw.write_bit(false); // explicit_rdpcm_enabled_flag
    bw.write_bit(false); // extended_precision_processing_flag
    bw.write_bit(false); // intra_smoothing_disabled_flag
    bw.write_bit(false); // high_precision_offsets_enabled_flag
    // Persistent Rice adaptation: coeff_abs_level_remaining keeps a running
    // per-picture Rice statistic instead of restarting each coefficient group
    // at 0. Range-Extensions only — see `persistent_rice_enabled`.
    bw.write_bit(persistent_rice); // persistent_rice_adaptation_enabled_flag
    bw.write_bit(false); // cabac_bypass_alignment_enabled_flag
}

/// `sps_scc_extension()` (§7.3.2.2.3). Only palette mode is signaled here; the
/// encoder writes no predictor initializers, so the predictor starts empty in
/// every slice segment.
fn write_sps_scc_extension(bw: &mut BitWriter, curr_pic_ref: bool) {
    bw.write_bit(curr_pic_ref); // sps_curr_pic_ref_enabled_flag
    bw.write_bit(true); // palette_mode_enabled_flag
    bw.write_ue(crate::palette::MAX_PALETTE_SIZE as u32); // palette_max_size
    bw.write_ue(crate::palette::DELTA_MAX_PREDICTOR_SIZE as u32); // delta_palette_max_predictor_size
    bw.write_bit(false); // sps_palette_predictor_initializers_present_flag
    bw.write_bits(0, 2); // motion_vector_resolution_control_idc = 0
    bw.write_bit(false); // intra_boundary_filtering_disabled_flag
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_sps(
    width: u32,
    height: u32,
    chroma: crate::fmt::ChromaFormat,
    bit_depth: crate::fmt::BitDepth,
    color: Option<&crate::color::Cicp>,
    scc: bool,
    ibc: bool,
    implicit_rdpcm: bool,
    persistent_rice: bool,
    tools: PictureTools,
) -> Nalu {
    build_sps_seq(
        width,
        height,
        chroma,
        bit_depth,
        color,
        scc,
        ibc,
        implicit_rdpcm,
        persistent_rice,
        tools,
        &SeqInfo::STILL,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_sps_seq(
    width: u32,
    height: u32,
    chroma: crate::fmt::ChromaFormat,
    bit_depth: crate::fmt::BitDepth,
    color: Option<&crate::color::Cicp>,
    scc: bool,
    ibc: bool,
    implicit_rdpcm: bool,
    persistent_rice: bool,
    tools: PictureTools,
    seq: &SeqInfo,
) -> Nalu {
    let scaling = tools.scaling;
    let mut bw = BitWriter::new();
    nalu_header(&mut bw, 33);

    bw.write_bits(0, 4); // sps_video_parameter_set_id = 0
    bw.write_bits(0, 3); // sps_max_sub_layers_minus1 = 0
    bw.write_bit(true); // sps_temporal_id_nesting_flag

    let sps_level = seq
        .level_idc
        .unwrap_or_else(|| level_idc_for(coded_dim(width), coded_dim(height)));
    write_profile_tier_level_seq(
        &mut bw,
        sps_level,
        chroma,
        bit_depth,
        implicit_rdpcm,
        scc,
        ibc,
        seq.video,
    );

    bw.write_ue(0); // sps_seq_parameter_set_id = 0

    bw.write_ue(chroma.idc()); // chroma_format_idc (1=4:2:0, 2=4:2:2, 3=4:4:4)
    // separate_color_plane_flag is present only when chroma_format_idc == 3. We use
    // packed 4:4:4 (the three components share one coding tree), so the flag is 0.
    if chroma.idc() == 3 {
        bw.write_bit(false); // separate_color_plane_flag = 0
    }

    // Picture dimensions = multiple of the minimum CB (see `coded_dim`); the
    // conformance window crops the remainder.
    let coded_w = coded_dim(width);
    let coded_h = coded_dim(height);
    bw.write_ue(coded_w);
    bw.write_ue(coded_h);

    // Conformance window crops the 64-multiple coded size to the visible size.
    // Offsets are in chroma units: SubWidthC (=2 for both 4:2:0/4:2:2) horizontally,
    // SubHeightC (=2 for 4:2:0, =1 for 4:2:2) vertically.
    let sub_w = chroma.sub_w() as u32;
    let sub_h = chroma.sub_h() as u32;
    let crop_right = (coded_w - width) / sub_w;
    let crop_bottom = (coded_h - height) / sub_h;
    let need_window = crop_right > 0 || crop_bottom > 0;
    bw.write_bit(need_window);
    if need_window {
        bw.write_ue(0); // conf_win_left_offset
        bw.write_ue(crop_right); // conf_win_right_offset
        bw.write_ue(0); // conf_win_top_offset
        bw.write_ue(crop_bottom); // conf_win_bottom_offset
    }

    bw.write_ue(bit_depth.minus8() as u32); // bit_depth_luma_minus8
    bw.write_ue(bit_depth.minus8() as u32); // bit_depth_chroma_minus8

    bw.write_ue(LOG2_MAX_POC_LSB - 4); // log2_max_pic_order_cnt_lsb_minus4 = 4 → max POC = 256

    // sps_sub_layer_ordering_info_present_flag = false
    bw.write_bit(false);
    bw.write_ue(u32::from(seq.max_dec_pic_buffering) - 1); // sps_max_dec_pic_buffering_minus1[0]: 0 → DPB 1 for a still (intra-only
    // still image; Apple's encoder also uses 0. VideoToolbox may reject
    // tiles with dpb > 0 in grid mode due to resource constraints).
    bw.write_ue(u32::from(seq.max_num_reorder)); // sps_max_num_reorder_pics[0]
    bw.write_ue(0); // sps_max_latency_increase_plus1[0]

    // Coding-tree unit (CTU) size hierarchy.
    // Apple VideoToolbox's hardware HEVC decoder requires CTB size 64 (the size
    // Apple's own encoder uses). 16 and 32 only decode via software fallback.
    // log2_min_luma_coding_block_size_minus3 = 0  → min CB = 8×8
    bw.write_ue(0);
    // log2_diff_max_min_luma_coding_block_size = 3 → max CB = CTB = 64×64
    bw.write_ue(3);
    // log2_min_luma_transform_block_size_minus2 = 0 → min TB = 4×4
    bw.write_ue(0);
    // log2_diff_max_min_luma_transform_block_size = 3 → max TB = 32×32 (matches x265).
    bw.write_ue(3);
    // HEVC §7.3.2.2.1 orders the transform-hierarchy depths inter-before-intra.
    // max_transform_hierarchy_depth_inter: 0 for stills (matches x265). A
    // video stream takes 1, which makes split_transform_flag explicit at the
    // root of an inter CU's transform tree: with 0 a CU of two prediction
    // units would have to split its transform, and one transform over both
    // is what this encoder codes.
    bw.write_ue(u32::from(tools.inter_transform_flag));
    // max_transform_hierarchy_depth_intra = 3 permits recursive 32→16→8→4
    // transform trees. Smaller CUs naturally stop at the 4×4 minimum TB size.
    bw.write_ue(3);

    bw.write_bit(scaling.is_some()); // scaling_list_enabled_flag
    if let Some(lists) = scaling {
        bw.write_bit(true); // sps_scaling_list_data_present_flag
        lists.write(&mut bw);
    }
    bw.write_bit(false); // amp_enabled_flag
    bw.write_bit(true); // sample_adaptive_offset_enabled_flag = 1 (matches x265 &
    // Kvazaar; Apple's decoder expects per-CTB SAO syntax in
    // the slice. We signal SAO "off" for every CTB, so the
    // reconstruction is identical, but the syntax is present.)
    bw.write_bit(false); // pcm_enabled_flag

    bw.write_ue(0); // num_short_term_ref_pic_sets = 0
    bw.write_bit(false); // long_term_ref_pics_present_flag
    bw.write_bit(true); // sps_temporal_mvp_enabled_flag = 1 (matches x265; no effect
    // on I-slice parsing but kept identical to x265's SPS)
    // Keep strong intra smoothing disabled: the encoder's 32×32 predictor uses
    // the normative regular [1 2 1] reference filter, so the decoder must do
    // the same. Enabling this flag without the strong-smoothing eligibility test
    // would make encoder and decoder predictions diverge.
    // Strong (bilinear) reference smoothing for 32×32 luma TBs over smooth
    // gradients (§8.4.4.2.3). The encoder applies the matching normative
    // filter in `intra::filter_luma_refs`.
    bw.write_bit(true); // strong_intra_smoothing_enabled_flag

    // VUI parameters: color info so decoders display correctly
    bw.write_bit(true); // vui_parameters_present_flag
    write_vui(&mut bw, color, seq.timing);

    // sps_extension: RExt profiles require sps_range_extension to be present
    // even when all flags within it are 0 (x265 always writes it for profile_idc=4).
    // Apple's decoder rejects 12-bit streams whose SPS lacks the range extension.
    let need_range_ext = uses_rext_profile(chroma, bit_depth, implicit_rdpcm)
        || (seq.video && chroma.is_monochrome());
    bw.write_bit(need_range_ext || scc); // sps_extension_present_flag
    if need_range_ext || scc {
        bw.write_bit(need_range_ext); // sps_range_extension_flag
        bw.write_bit(false); // sps_multilayer_extension_flag = 0
        bw.write_bit(false); // sps_3d_extension_flag = 0
        bw.write_bit(scc); // sps_scc_extension_flag
        bw.write_bits(0, 4); // sps_extension_4bits = 0
        if need_range_ext {
            write_sps_range_extension(
                &mut bw,
                implicit_rdpcm,
                persistent_rice_enabled(chroma, bit_depth, implicit_rdpcm, persistent_rice),
                tools.ts_rotation,
                tools.ts_context,
            );
        }
        if scc {
            write_sps_scc_extension(&mut bw, ibc);
        }
    }

    bw.rbsp_trailing_bits();
    Nalu {
        _nal_type: 33,
        data: bw.finish(),
    }
}

/// Write minimal VUI (Annex E §E.2.1). When a [`ColorEncoding`] is supplied its
/// primaries / transfer / matrix_coefficients and full-range flag are signaled
/// so the in-stream VUI matches the `colr`/nclx box (a fixed BT.709 matrix here
/// would silently contradict a non-709 `colr` such as YCgCo, making decoders
/// apply the wrong inverse matrix).
///
/// When `color` is `None` the colorimetry is left **unspecified**:
/// `color_description_present_flag = 0`. The `video_signal_type` is still
/// signaled with `video_full_range_flag` so the sample range is unambiguous —
/// the encoder always converts in full range, so that flag defaults to set.
fn write_vui(bw: &mut BitWriter, color: Option<&crate::color::Cicp>, timing: Option<(u32, u32)>) {
    bw.write_bit(false); // aspect_ratio_info_present_flag
    bw.write_bit(false); // overscan_info_present_flag

    // video_signal_type_present_flag = true
    bw.write_bit(true);
    bw.write_bits(5, 3); // video_format = 5 (unspecified)
    bw.write_bit(color.map(|c| c.full_range).unwrap_or(true)); // video_full_range_flag
    match color {
        Some(c) => {
            bw.write_bit(true); // color_description_present_flag
            bw.write_bits(c.primaries as u32, 8); // color_primaries
            bw.write_bits(c.transfer as u32, 8); // transfer_characteristics
            bw.write_bits(c.matrix as u32, 8); // matrix_coefficients (e.g. 8 = YCgCo)
        }
        None => {
            bw.write_bit(false); // color_description_present_flag = 0 (unspecified)
        }
    }

    bw.write_bit(false); // chroma_loc_info_present_flag
    bw.write_bit(false); // neutral_chroma_indication_flag
    bw.write_bit(false); // field_seq_flag
    bw.write_bit(false); // frame_field_info_present_flag
    bw.write_bit(false); // default_display_window_flag
    bw.write_bit(timing.is_some()); // vui_timing_info_present_flag
    if let Some((units_in_tick, time_scale)) = timing {
        bw.write_bits(units_in_tick >> 16, 16); // vui_num_units_in_tick (high half)
        bw.write_bits(units_in_tick & 0xFFFF, 16);
        bw.write_bits(time_scale >> 16, 16); // vui_time_scale (high half)
        bw.write_bits(time_scale & 0xFFFF, 16);
        bw.write_bit(false); // vui_poc_proportional_to_timing_flag
        bw.write_bit(false); // vui_hrd_parameters_present_flag
    }
    bw.write_bit(false); // bitstream_restriction_flag
}

#[cfg(test)]
pub(crate) fn build_pps(qp: u8, lossless: bool, wpp: bool) -> Nalu {
    build_pps_tiled(qp, lossless, wpp, 1, 1, 0, false, PictureTools::default())
}

/// PPS with an optional uniform tile grid. `tile_cols`/`tile_rows` == 1 means no
/// tiles (`tiles_enabled_flag = 0`), preserving the exact non-tiled bitstream.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_pps_tiled(
    qp: u8,
    lossless: bool,
    wpp: bool,
    tile_cols: usize,
    tile_rows: usize,
    cqo: i8,
    ibc: bool,
    tools: PictureTools,
) -> Nalu {
    let mut bw = BitWriter::new();
    nalu_header(&mut bw, 34);

    bw.write_ue(0); // pps_pic_parameter_set_id = 0
    bw.write_ue(0); // pps_seq_parameter_set_id = 0
    bw.write_bit(false); // dependent_slice_segments_enabled_flag
    bw.write_bit(false); // output_flag_present_flag
    bw.write_bits(0, 3); // num_extra_slice_header_bits
    // Sign-data hiding saves one bypass-coded sign in each eligible 4×4
    // coefficient group. It is disabled for transquant-bypass/lossless CUs.
    bw.write_bit(!lossless); // sign_data_hiding_enabled_flag
    bw.write_bit(tools.cabac_init_present); // cabac_init_present_flag
    bw.write_ue(0); // num_ref_idx_l0_default_active_minus1
    bw.write_ue(0); // num_ref_idx_l1_default_active_minus1
    bw.write_se(qp as i32 - 26); // init_qp_minus26: carry the full slice QP here
    bw.write_bit(false); // constrained_intra_pred_flag
    bw.write_bit(tools.transform_skip); // transform_skip_enabled_flag

    // Activity AQ uses one quantization group per 64x64 CTU.  A CTU-level QG
    // keeps the syntax and QP predictor cheap while still allowing the encoder
    // to move bits between flat and structurally busy regions.
    let aq = activity_aq_enabled(qp, lossless);
    bw.write_bit(aq); // cu_qp_delta_enabled_flag
    if aq {
        // Quantization groups are QG_SIZE×QG_SIZE: adaptive quantization steers
        // each group independently (one cu_qp_delta per group, §8.6.1
        // prediction). Log2MinCuQpDeltaSize = CtbLog2SizeY − this depth.
        bw.write_ue(6 - crate::aq::QG_LOG2); // diff_cu_qp_delta_depth
    }

    // pps_cb_qp_offset and pps_cr_qp_offset: ALWAYS present (HEVC spec §7.3.2.3)
    bw.write_se(i32::from(cqo)); // pps_cb_qp_offset
    bw.write_se(i32::from(cqo)); // pps_cr_qp_offset

    bw.write_bit(false); // pps_slice_chroma_qp_offsets_present_flag
    bw.write_bit(tools.weighted_pred); // weighted_pred_flag
    bw.write_bit(false); // weighted_bipred_flag
    // transquant_bypass_enabled_flag: when set, CUs may carry
    // cu_transquant_bypass_flag to skip transform+quantization (lossless coding).
    bw.write_bit(lossless); // transquant_bypass_enabled_flag
    let tiled = tile_cols > 1 || tile_rows > 1;
    bw.write_bit(tiled); // tiles_enabled_flag
    bw.write_bit(wpp); // entropy_coding_sync_enabled_flag (WPP)
    if tiled {
        // Uniform tile grid: the decoder derives per-column/row CTB spans itself,
        // so only the counts and the uniform flag are signaled (HEVC §7.3.2.3).
        bw.write_ue(tile_cols as u32 - 1); // num_tile_columns_minus1
        bw.write_ue(tile_rows as u32 - 1); // num_tile_rows_minus1
        bw.write_bit(true); // uniform_spacing_flag
        // Prediction and in-loop filtering never cross a tile edge (each tile is
        // coded as an independent sub-image), matching HEIC-grid seam behavior.
        bw.write_bit(false); // loop_filter_across_tiles_enabled_flag
    }
    // seq_loop_filter_across_slices_enabled_flag: ALWAYS present per HEVC spec and
    // ffmpeg decode_pps() unconditionally reads it after tiles/ecs flags.
    bw.write_bit(true); // pps_loop_filter_across_slices_enabled_flag = 1 (matches
    // x265). With a single slice it has no visible effect, but
    // x265 sets it and we keep the PPS identical.

    bw.write_bit(true); // deblocking_filter_control_present_flag
    bw.write_bit(false); // deblocking_filter_override_enabled_flag
    bw.write_bit(false); // pps_deblocking_filter_disabled_flag
    bw.write_se(0); // pps_beta_offset_div2
    bw.write_se(crate::deblock::TC_OFFSET_DIV2); // pps_tc_offset_div2
    bw.write_bit(false); // pps_scaling_list_data_present_flag
    bw.write_bit(false); // lists_modification_present_flag
    bw.write_ue(0); // log2_parallel_merge_level_minus2
    bw.write_bit(false); // slice_segment_header_extension_present_flag
    // pps_scc_extension carries pps_curr_pic_ref_enabled_flag, which is what
    // actually places the current picture in RefPicList0 for IntraBC.
    // pps_range_extension carries cross_component_prediction_enabled_flag.
    let range_ext = tools.cross_component || tools.chroma_qp_list;
    bw.write_bit(ibc || range_ext); // pps_extension_present_flag
    if ibc || range_ext {
        bw.write_bit(range_ext); // pps_range_extension_flag
        bw.write_bit(false); // pps_multilayer_extension_flag
        bw.write_bit(false); // pps_3d_extension_flag
        bw.write_bit(ibc); // pps_scc_extension_flag
        bw.write_bits(0, 4); // pps_extension_4bits
    }
    if range_ext {
        if tools.transform_skip {
            bw.write_ue(0); // log2_max_transform_skip_block_size_minus2: 4×4
        }
        bw.write_bit(tools.cross_component); // cross_component_prediction_enabled_flag
        bw.write_bit(tools.chroma_qp_list); // chroma_qp_offset_list_enabled_flag
        if tools.chroma_qp_list {
            // Chroma QP offset groups coincide with the AQ quantization groups.
            bw.write_ue(6 - crate::aq::QG_LOG2); // diff_cu_chroma_qp_offset_depth
            bw.write_ue(CHROMA_QP_OFFSET_LIST.len() as u32 - 1); // chroma_qp_offset_list_len_minus1
            for &offset in &CHROMA_QP_OFFSET_LIST {
                bw.write_se(i32::from(offset)); // cb_qp_offset_list[i]
                bw.write_se(i32::from(offset)); // cr_qp_offset_list[i]
            }
        }
        bw.write_ue(0); // log2_sao_offset_scale_luma
        bw.write_ue(0); // log2_sao_offset_scale_chroma
    }
    if ibc {
        bw.write_bit(true); // pps_curr_pic_ref_enabled_flag
        bw.write_bit(false); // residual_adaptive_color_transform_enabled_flag
        bw.write_bit(false); // pps_palette_predictor_initializers_present_flag
    }

    bw.rbsp_trailing_bits();
    Nalu {
        _nal_type: 34,
        data: bw.finish(),
    }
}

/// Encode a still image as a single HEVC IDR picture.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(crate) fn encode_intra(
    yuv: &Yuv,
    width: u32,
    height: u32,
    quality: u8,
    lossless: bool,
    color: Option<crate::color::Cicp>,
    sao: bool,
    effort: crate::Speed,
    scc: bool,
    implicit_rdpcm: bool,
    persistent_rice: bool,
) -> Result<NaluStream, EncodeError> {
    encode_intra_opts(
        yuv,
        width,
        height,
        quality,
        lossless,
        color,
        false,
        false,
        1,
        sao,
        effort,
        None,
        0,
        None,
        None,
        None,
        scc,
        implicit_rdpcm,
        persistent_rice,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_intra_opts(
    yuv: &Yuv,
    width: u32,
    height: u32,
    quality: u8,
    lossless: bool,
    color: Option<crate::color::Cicp>,
    wpp: bool,
    tiles: bool,
    threads: usize,
    sao: bool,
    effort: crate::Speed,
    // Per-QG AQ offsets in THIS picture's CTU coordinates, pre-computed from
    // the full image a grid cell belongs to. `None` = analyze locally. AQ is
    // relative (activity vs picture mean), so a grid cell normalizing against
    // itself mis-allocates rate across cells; the caller passes a slice of the
    // full-picture map instead.
    aq_override: Option<&[i8]>,
    // Slice-QP bias for a grid cell whose mean activity offset was rebased out
    // of the ±MAX_AQ_OFFSET per-QG clamp (see `cell_aq_slice`).
    qp_bias: i8,
    // Shared Cb/Cr QP offset: grid cells receive the full picture's value so
    // every cell treats chroma identically; `None` derives it from `yuv`.
    chroma_qp_offset: Option<i8>,
    // `transform_skip_enabled_flag`, likewise decided on the full picture for
    // grid cells: every tile decodes with tile 0's PPS, so a cell whose padding
    // looks screen-like must not flip it. `None` derives it from `yuv`.
    transform_skip: Option<bool>,
    // [`screen_like`] of the full picture, for the lossless RExt tool gating
    // (see [`rext_residual_tools`]); `None` derives it from `yuv`.
    screen: Option<bool>,
    // Screen-content coding tools (palette mode). Signals the SPS SCC extension
    // and lets every CU choose palette mode over intra prediction.
    scc: bool,
    // `implicit_rdpcm_enabled_flag`: a Range Extensions tool that differentially
    // codes lossless residuals for the pure horizontal/vertical intra modes.
    implicit_rdpcm: bool,
    // `persistent_rice_adaptation_enabled_flag`: a Range Extensions tool that
    // carries the coefficient Rice statistic across coefficient groups.
    persistent_rice: bool,
) -> Result<NaluStream, EncodeError> {
    // Transquant-bypass samples are not modified by in-loop filters. Disable
    // the slice-level tool as well so no redundant SAO syntax is emitted.
    let sao = sao && !lossless;
    // WPP needs at least two CTU columns to form a wavefront; otherwise fall back
    // to an ordinary single-substream slice.
    let ctus_x = (width as usize).div_ceil(64);
    let ctus_y = (height as usize).div_ceil(64);
    // `wpp` enables Wavefront Parallel Processing (`entropy_coding_sync`). `tiles`
    // additionally splits the picture into a modest grid of HEVC tiles, each
    // internally WPP'd — the two HEVC parallel tools combined (spec-legal, §7.4.3.3):
    // tiles give independent wavefronts (no cross-column ramp coupling, independent
    // CABAC) while WPP supplies the bulk of the parallelism per tile with no
    // prediction seam. Tile count near sqrt(threads) keeps tile seams small. NOTE:
    // the tiles+WPP combination is decoded correctly only by conformant decoders
    // (Apple/hpvcd/HM), not ffmpeg/libheif — callers gate it via `TilesWpp`. The
    // offsets counting emulation-prevention bytes (`epb_substream_lengths`) are what
    // make the many-substream stream decodable.
    let want_tiles = tiles && wpp && threads > 1;
    let tile_target = (threads as f64).sqrt().ceil() as usize;
    let (tile_cols, tile_rows) = if want_tiles {
        choose_tile_grid(ctus_x, ctus_y, tile_target)
    } else {
        (1, 1)
    };
    // WPP needs ≥2 CTU columns (tiles are kept ≥4 CTB wide by `choose_tile_grid`).
    let wpp = wpp && ctus_x >= 2;
    // IntraBC is the second half of the screen-content tool set. It needs the
    // picture coded as a P slice that references itself, which is a whole-stream
    // decision, so it is resolved here and threaded down as its own flag.
    let ibc = scc;
    // The tool only exists for transquant-bypass blocks, so it is meaningless
    // outside lossless coding.
    let implicit_rdpcm = implicit_rdpcm && lossless;
    let qp_val: u8 = quality_to_qp(quality);
    let cqo =
        chroma_qp_offset.unwrap_or_else(|| adaptive_chroma_qp_offset(yuv, yuv.chroma, lossless));
    let transform_skip =
        transform_skip.unwrap_or_else(|| transform_skip_for(yuv, qp_val, lossless));
    // Picture-wide like `transform_skip`: a grid cell must not classify its
    // own padding. Only lossless pictures consult it.
    let screen = screen.unwrap_or_else(|| lossless && screen_like(yuv));
    let (ts_context, ts_rotation, lossy_rdpcm) =
        rext_residual_tools(yuv.chroma, lossless, transform_skip, implicit_rdpcm, screen);
    let tools = PictureTools {
        transform_skip,
        cross_component: cross_component_enabled(yuv.chroma, lossless, scc, ibc),
        // Keyed on the PPS QP like transform skip: a grid cell's rebiased
        // slice QP must not change the shared SPS.
        scaling: if lossless {
            None
        } else {
            crate::scaling::lists_for_qp(qp_val)
        },
        transquant_bypass: lossless,
        ts_context,
        ts_rotation,
        lossy_rdpcm,
        chroma_qp_list: chroma_qp_list_enabled(yuv.chroma, lossless, scc, qp_val),
        weighted_pred: false,
        inter_transform_flag: false,
        cabac_init_present: false,
    };
    // The one SPS `implicit_rdpcm_enabled_flag` serves both the lossless tool
    // (`implicit_rdpcm`, which also disables the intra boundary filter of
    // bypass CUs) and its lossy transform-skip form; the profile and the
    // range-extension presence follow the SPS value.
    let sps_implicit_rdpcm = implicit_rdpcm || lossy_rdpcm;
    let vps = build_vps(
        width,
        height,
        yuv.chroma,
        yuv.bit_depth,
        sps_implicit_rdpcm,
        scc,
        ibc,
    );
    let sps = build_sps(
        width,
        height,
        yuv.chroma,
        yuv.bit_depth,
        color.as_ref(),
        scc,
        ibc,
        sps_implicit_rdpcm,
        persistent_rice,
        tools,
    );
    let pps = build_pps_tiled(qp_val, lossless, wpp, tile_cols, tile_rows, cqo, ibc, tools);
    // Context-local worker pool for this encode's tile/WPP fan-out. `threads-1`
    // background workers plus the calling thread give `threads`-way concurrency; the
    // pool (and its threads) is dropped when this function returns.
    let pool = crate::pool::ThreadPool::new(threads.saturating_sub(1));
    let idr = build_idr_slice(
        yuv,
        width,
        height,
        quality,
        lossless,
        ParallelPlan {
            wpp,
            threads,
            tile_cols,
            tile_rows,
            pool: &pool,
        },
        sao,
        effort,
        aq_override,
        qp_bias,
        cqo,
        scc,
        ibc,
        implicit_rdpcm,
        persistent_rice,
        tools,
        None,
        None,
        false,
    )?;
    Ok(NaluStream {
        nalus: vec![vps, sps, pps, idr],
    })
}

/// Initial context state for this slice segment. IntraBC codes the picture as a
/// P slice, which selects initType 1 for *every* context, not just the inter
/// ones (§9.3.2.2).
fn init_context_set(
    qp: u8,
    yuv: &Yuv,
    implicit_rdpcm: bool,
    requested_rice: bool,
    ibc: bool,
    tools: PictureTools,
) -> ContextSet {
    let persistent_rice =
        persistent_rice_enabled(yuv.chroma, yuv.bit_depth, implicit_rdpcm, requested_rice);
    let mut ctx = if ibc {
        ContextSet::init_pslice_ext(qp, persistent_rice)
    } else {
        ContextSet::init_islice_ext(qp, persistent_rice)
    };
    ctx.transform_skip_enabled = tools.transform_skip;
    ctx.transform_skip_context = tools.ts_context;
    ctx.transquant_bypass = tools.transquant_bypass;
    ctx.cross_component = tools.cross_component;
    ctx.inter_transform_flag = tools.inter_transform_flag;
    ctx
}

/// Cross-component prediction scales (ResScaleVal ∈ {±1, ±2, ±4, ±8},
/// predictor `(ResScaleVal · rY) >> 3`) that leave a chroma residual `chroma`
/// with less energy than no prediction, given the co-located reconstructed
/// luma residual `luma` (equal bit depths), written to `out` in ascending
/// order of remaining energy; returns how many there are (0 = no scale
/// beats ResScaleVal 0).
fn cross_component_scales(chroma: &[i32], luma: &[i32], out: &mut [i8; 8]) -> usize {
    let energy = |scale: i32| -> i64 {
        chroma
            .iter()
            .zip(luma)
            .map(|(&c, &y)| {
                let d = i64::from(c - ((scale * y) >> 3));
                d * d
            })
            .sum()
    };
    let zero = energy(0);
    let mut ranked = [(0i64, 0i8); 8];
    let mut n = 0;
    for scale in [1i8, 2, 4, 8, -1, -2, -4, -8] {
        let e = energy(i32::from(scale));
        if e < zero {
            ranked[n] = (e, scale);
            n += 1;
        }
    }
    // Stable: equal energies keep the probe order above, so the first entry
    // is exactly the old single minimum-energy scale.
    ranked[..n].sort_by_key(|&(e, _)| e);
    for (dst, &(_, scale)) in out.iter_mut().zip(&ranked[..n]) {
        *dst = scale;
    }
    n
}

/// How many of the ranked scales [`predict_cross_component`] prices through
/// its proxy. The minimum-energy scale is the RD choice almost always; also
/// trying the runner-up measured −0.23% ssimulacra2 / −0.19% ColorVideoVDP
/// BD-rate in Fast (−0.07 / −0.08 in Slow) on a 12-image 4:4:4 corpus at no
/// measurable time cost, while trying every scale was worse (−0.10 / −0.09):
/// the proxy cannot separate the remaining near-ties.
const CCP_RD_SCALES: usize = 2;

/// Working buffers and parameters for [`predict_cross_component`].
struct CcpTb<'a> {
    fwd: crate::hevc_transform::FwdTransformFn,
    n: usize,
    chroma_qp: u8,
    bit_depth: u8,
    scan_idx: u8,
    lambda: f32,
    component: usize,
    scaling: Option<&'a crate::scaling::ScalingTable>,
}

/// Cross-component prediction of one chroma TB: pick the scale for the
/// chroma residual `residual` from the co-located reconstructed luma
/// residual `luma`, and if it is nonzero subtract the prediction from
/// `residual` in place. The [`CCP_RD_SCALES`] lowest-energy scales are priced
/// by the quantized-TB proxy J (distortion + λ·(fitted rate + the scale's
/// syntax bits in `ctx`)) against no prediction, and the cheapest wins.
/// `tmp`, `coeff` and `transform_tmp` are scratch.
#[allow(clippy::too_many_arguments)]
fn predict_cross_component(
    tb: CcpTb<'_>,
    residual: &mut [i32],
    luma: &[i32],
    ctx: &ContextSet,
    tmp: &mut [i32],
    coeff: &mut [i32],
    transform_tmp: &mut [i32],
) -> i8 {
    let len = tb.n * tb.n;
    let mut ranked = [0i8; 8];
    let n_ranked = cross_component_scales(&residual[..len], &luma[..len], &mut ranked);
    if n_ranked == 0 {
        return 0;
    }
    let n_trials = CCP_RD_SCALES.min(n_ranked);
    let proxy_cost = |trial: i8, tmp: &mut [i32], coeff: &mut [i32], transform_tmp: &mut [i32]| {
        for ((dst, &r), &y) in tmp[..len]
            .iter_mut()
            .zip(&residual[..len])
            .zip(&luma[..len])
        {
            *dst = r - ((i32::from(trial) * y) >> 3);
        }
        crate::hevc_transform::run_fwd_transform(
            tb.fwd,
            &tmp[..len],
            tb.n,
            tb.bit_depth,
            coeff,
            transform_tmp,
            false,
        );
        let stats = crate::hevc_transform::quantized_tb_stats(
            coeff,
            tb.n,
            tb.chroma_qp,
            tb.bit_depth,
            tb.scan_idx,
            tb.scaling,
        );
        let mut est = CabacEstimator::default();
        let mut syntax_ctx = ctx.clone();
        encode_cross_comp_pred(&mut est, &mut syntax_ctx, tb.component, trial);
        stats.distortion + tb.lambda * (luma_rate_proxy(&stats, tb.n) + est.bits())
    };
    // No prediction first; a scale must beat it strictly, and a later scale
    // must beat an earlier one strictly, so ties keep the cheaper syntax.
    let mut best = (proxy_cost(0, tmp, coeff, transform_tmp), 0i8);
    for &trial in &ranked[..n_trials] {
        let cost = proxy_cost(trial, tmp, coeff, transform_tmp);
        if cost < best.0 {
            best = (cost, trial);
        }
    }
    let scale = best.1;
    if scale == 0 {
        return 0;
    }
    for (r, &y) in residual[..len].iter_mut().zip(&luma[..len]) {
        *r -= (i32::from(scale) * y) >> 3;
    }
    scale
}

/// Add a chroma TB's cross-component prediction back to its reconstructed
/// residual (the decoder's §8.6.6 residual modification).
fn add_cross_component(inverse: &mut [i32], luma: &[i32], scale: i8) {
    if scale == 0 {
        return;
    }
    for (r, &y) in inverse.iter_mut().zip(luma) {
        *r += (i32::from(scale) * y) >> 3;
    }
}

/// Picture-level coding tools, resolved once per picture: the PPS bits and
/// every residual coder of the picture must agree on them.
#[derive(Clone, Copy, Default)]
pub(crate) struct PictureTools {
    /// `transform_skip_enabled_flag` (see [`transform_skip_enabled`]).
    pub(crate) transform_skip: bool,
    /// `cross_component_prediction_enabled_flag` (see
    /// [`cross_component_enabled`]).
    pub(crate) cross_component: bool,
    /// The SPS scaling lists (`scaling_list_enabled_flag`), a function of the
    /// picture QP alone so every grid cell signals the same SPS; `None` = off.
    pub(crate) scaling: Option<&'static crate::scaling::ScalingLists>,
    /// Every CU is transquant-bypass (`transquant_bypass_enabled_flag`,
    /// lossless coding).
    pub(crate) transquant_bypass: bool,
    /// SPS `transform_skip_context_enabled_flag` (see [`rext_residual_tools`]).
    pub(crate) ts_context: bool,
    /// SPS `transform_skip_rotation_enabled_flag` (see [`rext_residual_tools`]).
    pub(crate) ts_rotation: bool,
    /// `implicit_rdpcm_enabled_flag` applied to lossy transform-skipped luma
    /// TBs (see [`rext_residual_tools`]).
    pub(crate) lossy_rdpcm: bool,
    /// PPS `chroma_qp_offset_list_enabled_flag` with [`CHROMA_QP_OFFSET_LIST`]
    /// (see [`chroma_qp_list_enabled`]): per-quantization-group Cb/Cr QP
    /// offsets chosen by [`crate::aq::chroma_qp_offsets`].
    pub(crate) chroma_qp_list: bool,
    /// `weighted_pred_flag`: every P slice carries a `pred_weight_table()`.
    pub(crate) weighted_pred: bool,
    /// `max_transform_hierarchy_depth_inter` is 1: an inter CU with a
    /// residual codes `split_transform_flag` (always 0) for its transform.
    pub(crate) inter_transform_flag: bool,
    /// `cabac_init_present_flag`, set for a stream with B pictures: their
    /// slices set `cabac_init_flag` and so share the P slices' context
    /// initialization (initType 1) instead of needing initType 2.
    pub(crate) cabac_init_present: bool,
}

/// The PPS `cb_qp_offset_list` / `cr_qp_offset_list` (equal for Cb and Cr);
/// `cu_chroma_qp_offset_idx` selects an entry, `cu_chroma_qp_offset_flag`
/// 0 means no offset.
pub(crate) const CHROMA_QP_OFFSET_LIST: [i8; 6] = [-3, -2, -1, 1, 2, 3];

/// `cu_chroma_qp_offset_flag`/`_idx` for a wanted offset: 0 = flag 0, else
/// 1 + list index.
#[inline]
fn chroma_qp_list_index(offset: i8) -> u8 {
    CHROMA_QP_OFFSET_LIST
        .iter()
        .position(|&o| o == offset)
        .map_or(0, |i| i as u8 + 1)
}

/// Whether the picture signals the RExt chroma QP offset list: a Main 4:4:4
/// family tool (Table A.5), usable with activity AQ (it shares the
/// quantization groups) outside lossless and screen-content coding (palette
/// escapes would carry the syntax too; not modeled).
fn chroma_qp_list_enabled(
    chroma: crate::fmt::ChromaFormat,
    lossless: bool,
    scc: bool,
    qp: u8,
) -> bool {
    matches!(chroma, crate::fmt::ChromaFormat::Yuv444)
        && !lossless
        && !scc
        && activity_aq_enabled(qp, lossless)
        && CHROMA_QP_LIST_RULE.is_some()
}

/// Rule for the chroma QP offset list, `Some((saturation, strength))`:
/// the luma-activity rule ([`crate::aq::chroma_qp_offsets`]) or, with
/// `saturation`, [`crate::aq::chroma_qp_offsets_saturation`]. `None` keeps the
/// list off (see [`chroma_qp_list_enabled`] for the measurements).
const CHROMA_QP_LIST_RULE: Option<(bool, f32)> = None;

/// The Range Extensions residual-coding tools of a picture:
/// `(transform_skip_context, transform_skip_rotation, lossy implicit RDPCM)`.
///
/// `screen` is [`screen_like`] of the whole picture (only consulted for
/// lossless pictures).
///
/// All three only exist in the Main 4:4:4 profile family (Table A.5), so they
/// are used where the stream already advertises it: 4:4:4, or the explicit
/// `implicit_rdpcm` opt-in (which switches the profile the same way). They
/// are no-ops without transform-skipped or transquant-bypass TBs, hence the
/// `transform_skip` / `lossless` gates.
///
/// Decoder support differs per tool, which decides the lossless gating:
/// - the single significance context is implemented for both skipped and
///   bypass TBs by HM, libde265, ffmpeg and hpvcd, so it is always on;
/// - the rotation of bypass TBs (§8.6.2) is applied by HM and libde265 but
///   skipped by ffmpeg, so for lossless pictures it rides the same
///   `implicit_rdpcm` opt-in that already gives up ffmpeg; lossy
///   transform-skip rotation decodes everywhere;
/// - implicit RDPCM on lossy transform skip never touches a bypass CU, so
///   the ffmpeg boundary-filter divergence of the lossless tool does not
///   apply and it is always on.
fn rext_residual_tools(
    chroma: crate::fmt::ChromaFormat,
    lossless: bool,
    transform_skip: bool,
    implicit_rdpcm: bool,
    screen: bool,
) -> (bool, bool, bool) {
    let main_444 = matches!(chroma, crate::fmt::ChromaFormat::Yuv444) || implicit_rdpcm;
    if !main_444 {
        return (false, false, false);
    }
    let ts_rotation = if lossless {
        implicit_rdpcm
    } else {
        transform_skip
    };
    // Lossless: the single context loses the position-dependent significance
    // priors that large bypass TBs of flat UI content with text rely on
    // (+0.75% on a 3446×1918 screenshot) while photographs gain 0.15–1.1%;
    // with the rotation on it measured neutral-to-positive on every picture.
    let ts_context = if lossless {
        ts_rotation || !screen
    } else {
        transform_skip
    };
    let lossy_rdpcm = !lossless && transform_skip;
    (ts_context, ts_rotation, lossy_rdpcm)
}

/// Whether a lossy transform-skipped luma TB of intra `mode` is coded with
/// implicit RDPCM, and in which direction: `Some(true)` is vertical (mode 26),
/// `Some(false)` horizontal (mode 10).
#[inline]
fn lossy_rdpcm_vertical(tools: PictureTools, mode: u8) -> Option<bool> {
    match (tools.lossy_rdpcm, mode) {
        (true, 10) => Some(false),
        (true, 26) => Some(true),
        _ => None,
    }
}

/// Whether the picture enables cross-component prediction (RExt §7.4.3.3.2):
/// only defined for ChromaArrayType 3. Lossy, non-screen-content 4:4:4 only —
/// the lossless, palette and IntraBC paths do not model it.
fn cross_component_enabled(
    chroma: crate::fmt::ChromaFormat,
    lossless: bool,
    scc: bool,
    ibc: bool,
) -> bool {
    matches!(chroma, crate::fmt::ChromaFormat::Yuv444) && !lossless && !scc && !ibc
}

/// Highest picture QP (PPS `init_qp`) at which 4×4 transform skip is enabled
/// (quality ≥ 75). On UI screenshots skip saves 2–7% bytes in the ss2 > 86
/// region; raising the ceiling to QP 26 / 34 trades ssimulacra2 (−0.4 more)
/// for ColorVideoVDP (+0.8 / +1.4 worse), so the two metrics only agree here.
const TRANSFORM_SKIP_MAX_QP: u8 = 20;

/// QP half of the `transform_skip_enabled_flag` decision, keyed on the PPS QP
/// (never a cell's rebiased slice QP or a CU's AQ-adjusted QP); the content
/// half is [`screen_like`]. Resolved once per picture, so the PPS bit and
/// every residual coder of the picture agree.
pub(crate) fn transform_skip_enabled(qp: u8, lossless: bool) -> bool {
    !lossless && qp <= TRANSFORM_SKIP_MAX_QP
}

/// The picture's `transform_skip_enabled_flag`: [`transform_skip_enabled`] at
/// the PPS QP and [`screen_like`] content.
fn transform_skip_for(yuv: &Yuv, qp: u8, lossless: bool) -> bool {
    transform_skip_enabled(qp, lossless) && screen_like(yuv)
}

/// Whether the picture looks like synthetic screen content, where 4×4
/// transform skip pays: most neighboring luma samples are exactly equal and a
/// large share of the textured 4×4 blocks hold at most four distinct values
/// (text, UI strokes, flat fills with hard edges). Natural images never get
/// close — camera noise makes both statistics tiny — and there the mandatory
/// per-4×4-TB flag plus skip's poor fit to smooth texture cost ~0.6%.
///
/// Measured on 8 screenshots + 38 photos: photos have at most 1.2% few-valued
/// blocks; UI screenshots 29–68% with ≥89% equal neighbors; game-texture
/// captures (many few-valued blocks but noisy, ≤33% equal neighbors) lose
/// slightly with skip and are excluded by the second test.
pub(crate) fn screen_like(yuv: &Yuv) -> bool {
    const MIN_FEW_VALUED: f32 = 0.10;
    const MIN_EQUAL_NEIGHBORS: f32 = 0.60;
    let w = yuv.width as usize;
    let h = yuv.height as usize;
    let y = &yuv.y;
    let flat_range = 8u16 << (yuv.bit_depth.bits() - 8);

    let mut equal = 0u64;
    let mut pairs = 0u64;
    for r in 0..h {
        let row = &y[r * w..r * w + w];
        for c in 1..w {
            equal += u64::from(row[c] == row[c - 1]);
        }
        pairs += w.saturating_sub(1) as u64;
        if r > 0 {
            let above = &y[(r - 1) * w..(r - 1) * w + w];
            equal += row.iter().zip(above).filter(|(a, b)| a == b).count() as u64;
            pairs += w as u64;
        }
    }

    // Most photos fail the neighbor test. Keep the same f32 comparison
    // and avoid sorting every 4×4 block when it already rules out a screen.
    if (equal as f32) < MIN_EQUAL_NEIGHBORS * pairs as f32 {
        return false;
    }
    let mut textured = 0u32;
    let mut few_valued = 0u32;
    for br in (0..h.saturating_sub(3)).step_by(4) {
        for bc in (0..w.saturating_sub(3)).step_by(4) {
            let mut values = [0u16; 16];
            for (i, v) in values.iter_mut().enumerate() {
                *v = y[(br + i / 4) * w + bc + i % 4];
            }
            values.sort_unstable();
            if values[15] - values[0] <= flat_range {
                continue;
            }
            textured += 1;
            let distinct = 1 + values.windows(2).filter(|p| p[0] != p[1]).count();
            few_valued += u32::from(distinct <= 4);
        }
    }
    textured > 0 && few_valued as f32 >= MIN_FEW_VALUED * textured as f32
}

fn init_intra_contexts(qp: u8, ibc: bool) -> IntraModeContexts {
    if ibc {
        IntraModeContexts::init_pslice(qp)
    } else {
        IntraModeContexts::init_islice(qp)
    }
}

/// A raw-pointer view over the shared WPP reconstruction and maps. Each task
/// writes its own CTU row and reads neighbors only after the progress markers
/// report their CTUs complete. The coding interfaces still take whole mutable
/// slices, so the references overlap even when the element accesses do not.
struct SyncSlice<T> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: the pointer is only accessed through the unsafe borrowing method.
unsafe impl<T: Send> Send for SyncSlice<T> {}
unsafe impl<T: Send> Sync for SyncSlice<T> {}

impl<T> SyncSlice<T> {
    fn new(s: &mut [T]) -> Self {
        Self {
            ptr: s.as_mut_ptr(),
            len: s.len(),
        }
    }
    /// SAFETY: the caller must uphold the mutable slice's lifetime and
    /// aliasing requirements.
    #[allow(clippy::mut_from_ref)]
    unsafe fn get(&self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

/// Wavefront-parallel WPP encode: one CABAC substream per CTU row, coded on a
/// pool of `threads` workers. A worker claims the next row, waits for the row
/// above to be two CTUs ahead (reconstruction references + the WPP context sync
/// point), then codes the row into its own substream. Returns the per-row
/// substream bytes in row order, plus each row's bin trace when `trace` is set.
#[allow(clippy::too_many_arguments)]
fn encode_wpp_parallel(
    yuv: &Yuv,
    rec: CtuRecState<'_>,
    strides: PlaneStrides,
    coding: SliceCoding,
    ctus_x: usize,
    ctus_y: usize,
    threads: usize,
    is_last_region: bool,
    pool: &crate::pool::ThreadPool,
    sao_params: Option<&[crate::sao::SaoCtu]>,
    aq_offsets: &[i8],
    chroma_qg: &[i8],
    sao_enabled: bool,
    trace: bool,
    rdoq_in_loop: bool,
    rd_sign_hiding: bool,
    implicit_rdpcm: bool,
    persistent_rice: bool,
    tools: PictureTools,
    ibc_hash: Option<&crate::ibc::HashTable>,
    inter: Option<InterRef<'_>>,
) -> (Vec<Vec<u8>>, Vec<Vec<u16>>) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    let CtuRecState {
        rec_y,
        rec_cb,
        rec_cr,
        mode_map,
        cu_depth,
        edge_v,
        edge_h,
        bv_map,
        qp_map,
        cu_stride,
        mode_stride,
    } = rec;
    let SliceCoding {
        qp,
        cqo,
        lambda,
        lossless,
        scc,
        ibc,
    } = coding;

    let progress: Vec<AtomicUsize> = (0..ctus_y).map(|_| AtomicUsize::new(0)).collect();
    // Context models saved after the 2nd CTU of each row, consumed by the next.
    // The palette predictor rides along: §9.3.2.3 stores and restores it at the
    // same WPP sync point as the context variables.
    let sync_ctx: Vec<
        OnceLock<(
            ContextSet,
            IntraModeContexts,
            crate::palette::PalettePredictor,
        )>,
    > = (0..ctus_y).map(|_| OnceLock::new()).collect();
    let palette_comps = if yuv.chroma.is_monochrome() { 1 } else { 3 };
    let substreams: Vec<Mutex<Vec<u8>>> = (0..ctus_y).map(|_| Mutex::new(Vec::new())).collect();
    let traces: Vec<Mutex<Vec<u16>>> = (0..ctus_y).map(|_| Mutex::new(Vec::new())).collect();
    let rec_y = SyncSlice::new(rec_y);
    let rec_cb = SyncSlice::new(rec_cb);
    let rec_cr = SyncSlice::new(rec_cr);
    let mode_map = SyncSlice::new(mode_map);
    let cu_depth = SyncSlice::new(cu_depth);
    let edge_v = SyncSlice::new(edge_v);
    let edge_h = SyncSlice::new(edge_h);
    let bv_map = SyncSlice::new(bv_map);
    let qp_map = SyncSlice::new(qp_map);

    // A row is a job: it codes CTUs while the row above is far enough ahead,
    // and when it is not, the row is parked and its thread goes on to other
    // work (another row, another picture) rather than waiting. Whoever
    // advances the row above queues it again.
    struct RowState {
        ctx: ContextSet,
        ictx: IntraModeContexts,
        palette_pred: crate::palette::PalettePredictor,
        cab: CabacEncoder,
        aq_predictor: u8,
    }
    struct ScheduledRows {
        active: usize,
        claimed: Vec<bool>,
    }
    // How long a row waits for the row above before it parks. Measured with
    // all threads on three clips: 0 / 20 / 100 / 500 / 3000 µs gave 1.71 /
    // 1.53 / 1.44 / 1.44 / 1.50 s on a 7-CTU-wide clip and 1.42 / 1.41 / 1.42
    // / 1.58 / 1.54 s on a 20-CTU-wide one, with CPU time rising throughout.
    const WPP_SPIN: std::time::Duration = std::time::Duration::from_micros(100);
    let parked: Vec<Mutex<Option<RowState>>> = (0..ctus_y).map(|_| Mutex::new(None)).collect();
    // Whether row `r` can code its next CTU: the CTU above-right must be
    // reconstructed first, which for the row's first CTU also means the row
    // above has passed its context sync point.
    let runnable = |r: usize| {
        let col = progress[r].load(Ordering::SeqCst);
        col < ctus_x && (r == 0 || progress[r - 1].load(Ordering::SeqCst) >= (col + 2).min(ctus_x))
    };
    // Take row `r` if it is parked and can go on. A row that parks and the
    // row above that advances both store first and check after, so one of
    // the two always sees the other and the row is never left behind.
    // No more rows run at once than the caller allows; a row that finds no
    // slot is picked up by whichever row gives its slot back.
    let limit = threads.min(pool.parallelism()).max(1);
    let mut claimed = vec![false; ctus_y];
    claimed[0] = true;
    let scheduled = Mutex::new(ScheduledRows { active: 1, claimed });
    let claim = |r: usize| {
        if r >= ctus_y || !runnable(r) {
            return false;
        }
        // Reserve the row and its execution slot together. A failed claim
        // must not fill a slot transiently and leave runnable rows parked
        // when the last worker scans for work.
        let mut scheduled = scheduled.lock().unwrap();
        if scheduled.active == limit || scheduled.claimed[r] {
            return false;
        }
        scheduled.active += 1;
        scheduled.claimed[r] = true;
        true
    };
    let run_row = |r: usize, wake: &dyn Fn(usize)| {
        // Each run leases one recycled work area. Only the per-CU working
        // set is needed — planes/maps arrive shared.
        let mut lease = crate::coder_scratch::lease();
        let scratch = &mut lease.cc;
        scratch.rdoq_in_loop = rdoq_in_loop;
        scratch.rdoq.rd_sign_hiding = rd_sign_hiding;
        scratch.intra_exact_candidates = inter.map_or(LUMA_EXACT_RD_CANDIDATES, |inter| {
            inter.shortcuts.intra_candidates
        });
        scratch.implicit_rdpcm = implicit_rdpcm;
        scratch.persistent_rice = persistent_rice;
        scratch.tools = tools;
        let resume = parked[r].lock().unwrap().take();
        let mut row = resume.unwrap_or_else(|| {
            // Seed the row's context from the row above's WPP sync point.
            let (ctx, ictx, palette_pred) = if r == 0 {
                let mut pred = crate::palette::PalettePredictor::default();
                pred.reset(palette_comps);
                (
                    init_context_set(qp, yuv, implicit_rdpcm, persistent_rice, ibc, tools),
                    init_intra_contexts(qp, ibc),
                    pred,
                )
            } else {
                sync_ctx[r - 1]
                    .get()
                    .expect("a row starts after the sync point of the row above")
                    .clone()
            };
            RowState {
                ctx,
                ictx,
                palette_pred,
                cab: CabacEncoder::with_trace(trace),
                // WPP resets qPY_PRED to SliceQpY at the first QG of every CTU row.
                aq_predictor: qp,
            }
        });
        scratch.palette_pred = std::mem::take(&mut row.palette_pred);
        loop {
            let col = progress[r].load(Ordering::SeqCst);
            if col == ctus_x {
                break;
            }
            let behind = || r > 0 && progress[r - 1].load(Ordering::SeqCst) < (col + 2).min(ctus_x);
            if behind() {
                // The row above is usually a fraction of a CTU away: parking
                // and being queued again costs more than a short wait.
                let waiting = std::time::Instant::now();
                while behind() && waiting.elapsed() < WPP_SPIN {
                    std::hint::spin_loop();
                }
            }
            if behind() {
                // Wavefront: park until the row above is further.
                row.palette_pred = std::mem::take(&mut scratch.palette_pred);
                *parked[r].lock().unwrap() = Some(row);
                {
                    let mut scheduled = scheduled.lock().unwrap();
                    scheduled.claimed[r] = false;
                    scheduled.active -= 1;
                }
                if !claim(r) {
                    for other in 0..ctus_y {
                        if claim(other) {
                            wake(other);
                        }
                    }
                    return;
                }
                row = parked[r].lock().unwrap().take().expect("parked above");
                scratch.palette_pred = std::mem::take(&mut row.palette_pred);
                continue;
            }
            // Only this row writes its CTB-row band, and the wait above
            // guarantees every cell it reads from earlier rows is ready.
            let resolved_qp = code_one_ctu(
                Entropy {
                    enc: &mut row.cab,
                    ctx: &mut row.ctx,
                    ictx: &mut row.ictx,
                },
                yuv,
                CtuRecState {
                    rec_y: unsafe { rec_y.get() },
                    rec_cb: unsafe { rec_cb.get() },
                    rec_cr: unsafe { rec_cr.get() },
                    mode_map: unsafe { mode_map.get() },
                    cu_depth: unsafe { cu_depth.get() },
                    edge_v: unsafe { edge_v.get() },
                    edge_h: unsafe { edge_h.get() },
                    bv_map: unsafe { bv_map.get() },
                    qp_map: unsafe { qp_map.get() },
                    cu_stride,
                    mode_stride,
                },
                &mut *scratch,
                strides,
                SliceCoding {
                    qp,
                    cqo,
                    lambda,
                    lossless,
                    scc,
                    ibc,
                },
                r,
                col,
                row.aq_predictor,
                aq_offsets,
                chroma_qg,
                sao_params,
                sao_enabled,
                ibc_hash,
                inter,
            );
            row.aq_predictor = resolved_qp;
            if col == 1 {
                let _ = sync_ctx[r].set((
                    row.ctx.clone(),
                    row.ictx.clone(),
                    scratch.palette_pred.clone(),
                ));
            }
            // end_of_slice_segment_flag: 1 only on the whole slice's final CTU
            // (last row of the last region).
            let is_last = is_last_region && r == ctus_y - 1 && col == ctus_x - 1;
            row.cab.encode_terminate(is_last as u8);
            progress[r].store(col + 1, Ordering::SeqCst);
            if claim(r + 1) {
                wake(r + 1);
            }
        }
        // Close the substream unless its last CTU already ended the slice.
        if !(is_last_region && r == ctus_y - 1) {
            row.cab.encode_terminate(1); // end_of_subset_one_bit
        }
        let (bytes, bins) = row.cab.finish_with_trace();
        *substreams[r].lock().unwrap() = bytes;
        *traces[r].lock().unwrap() = bins;
        scheduled.lock().unwrap().active -= 1;
        for other in 0..ctus_y {
            if claim(other) {
                wake(other);
            }
        }
    };

    /// Run row `r`, queueing each row it unblocks as a task of its own.
    fn drive_row<'scope, 'env, F>(
        run: &'scope F,
        scope: &'scope crate::pool::Scope<'scope, 'env>,
        r: usize,
    ) where
        F: Fn(usize, &dyn Fn(usize)) + Sync,
    {
        run(r, &|next| scope.spawn(move || drive_row(run, scope, next)));
    }
    // The wavefront runs on the caller's pool, the calling thread helping:
    // row 0 starts it and every row brings in the one below.
    let run_row = &run_row;
    pool.scoped(|scope| {
        scope.spawn(move || drive_row(run_row, scope, 0));
    });

    (
        substreams
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect(),
        traces
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect(),
    )
}

/// Code one 64×64 CTU into `cab`: the per-CTU SAO-disable flags, the forced root
/// split, and the four 32×32 quadtrees via RD search + commit. Shared by the
/// sequential and WPP encoders.
#[allow(clippy::too_many_arguments)]
fn code_one_ctu(
    ent: Entropy<'_, CabacEncoder>,
    yuv: &Yuv,
    rec: CtuRecState<'_>,
    scratch: &mut CompressionContext,
    strides: PlaneStrides,
    coding: SliceCoding,
    ctu_row: usize,
    ctu_col: usize,
    aq_predictor: u8,
    aq_offsets: &[i8],
    chroma_qg: &[i8],
    sao_params: Option<&[crate::sao::SaoCtu]>,
    sao_enabled: bool,
    ibc_hash: Option<&crate::ibc::HashTable>,
    inter: Option<InterRef<'_>>,
) -> u8 {
    let Entropy {
        enc: cab,
        ctx,
        ictx,
    } = ent;
    let CtuRecState {
        rec_y,
        rec_cb,
        rec_cr,
        mode_map,
        cu_depth,
        edge_v,
        edge_h,
        bv_map,
        qp_map,
        cu_stride,
        mode_stride,
    } = rec;
    let SliceCoding {
        qp,
        cqo,
        lambda,
        lossless,
        scc,
        ibc,
    } = coding;
    let lu_row0 = ctu_row * 64;
    let lu_col0 = ctu_col * 64;
    if inter.is_some() {
        // Decisions are per CTU: nothing of the previous one may be reused.
        scratch.decisions = [None; DECISION_SLOTS];
    }
    scratch.pred_weights = inter.and_then(|reference| reference.weights);
    let aq_enabled = activity_aq_enabled(qp, lossless);
    // Quantization groups are 32×32 (diff_cu_qp_delta_depth = 1): each CTU
    // quadrant gets its own AQ target, lambda and cu_qp_delta below. The tree
    // starts at the slice operating point; the quadrant loop overrides it.
    let chroma_qp_list = scratch.tools.chroma_qp_list && aq_enabled;
    let aq = AqCtuState {
        enabled: aq_enabled,
        predictor: aq_predictor,
        target: qp,
        coded: false,
        chroma: ChromaQpAdj {
            enabled: chroma_qp_list,
            idx: 0,
            coded: false,
        },
    };

    if sao_enabled {
        let sao_cols = strides.w.div_ceil(64);
        let sao = sao_params
            .and_then(|params| params.get(ctu_row * sao_cols + ctu_col))
            .copied()
            .unwrap_or_default();
        cab.mark(crate::cabac::bin_trace::SAO_BEGIN);
        crate::sao::encode_ctu(
            cab,
            ctx,
            &sao,
            ctu_col > 0,
            ctu_row > 0,
            yuv.bit_depth.bits(),
            !yuv.chroma.is_monochrome(),
        );
        cab.mark(crate::cabac::bin_trace::SAO_END);
    }

    let mut tree = CuTreeState {
        yuv,
        cqo,
        rec_y,
        rec_cb,
        rec_cr,
        strides,
        qp,
        lambda,
        mode_map,
        cu_depth,
        edge_v,
        edge_h,
        bv_map,
        qp_map,
        cu_stride,
        mode_stride,
        lossless,
        scc,
        ibc,
        ibc_hash,
        inter_ref: inter,
        aq,
        qg_offsets: std::array::from_fn(|z| {
            let ctu_index = ctu_row * strides.w.div_ceil(64) + ctu_col;
            aq_offsets
                .get(ctu_index * crate::aq::QGS_PER_CTU + z)
                .copied()
                .unwrap_or(0)
        }),
        chroma_qg: std::array::from_fn(|z| {
            let ctu_index = ctu_row * strides.w.div_ceil(64) + ctu_col;
            chroma_qg
                .get(ctu_index * crate::aq::QGS_PER_CTU + z)
                .copied()
                .unwrap_or(0)
        }),
        pic_cqo: cqo,
        slice_qp: qp,
        slice_lambda: lambda,
        prev_qp: aq_predictor,
        scratch,
    };
    // With depth-0 leaves possible, the root split_cu_flag context must derive
    // from real neighbor CU depths (a hardcoded neighbor-exists shortcut would
    // desync the moment any neighboring CTU is coded as a single 64×64 CU).
    let root_ctx = split_cu_context(tree.cu_depth, lu_row0, lu_col0, 0, tree.cu_stride);
    // A 64×64 CU spans every quantization group but resets IsCuQpDeltaCoded
    // only once (§7.3.8.4: the reset fires at every quadtree node whose size is
    // at least the QG size, so the 64 node is the group), i.e. it carries a
    // single cu_qp_delta. Give it — and both arms of the decision trial below —
    // the mean of its groups' offsets so the comparison is made at the
    // operating point the CU would actually be coded at.
    tree.start_qg(lu_row0, lu_col0, 64);
    if let Some(inter_ctx) = inter_ctx_at(inter, &*tree.bv_map, tree.mode_stride, lu_row0, lu_col0)
        && !lossless
        && node_fit(strides, lu_row0, lu_col0, 64) == NodeFit::Inside
        && !inter_ctx.search_despite_skip(lu_row0, lu_col0, 64)
    {
        // The whole CTU as one skipped 64×64 CU, when a merge candidate
        // predicts it so well that none of its four 32×32 quadrants would
        // keep a coefficient.
        let pics = inter_ctx.pics;
        let skip_neighbors = inter_ctx.skip_neighbors;
        let merge = inter_ctx.merge_candidates(strides, lu_row0, lu_col0, 64);
        let src = CuSrcPlanes {
            y: &yuv.y,
            cb: &yuv.cb,
            cr: &yuv.cr,
            src_yw: strides.src_yw,
        };
        let par = CuParams {
            qp: tree.qp,
            cqo: tree.cqo,
            chroma: yuv.chroma,
            bit_depth: yuv.bit_depth,
            lu: 32,
            lambda: tree.lambda,
            lossless,
            scc,
            ibc,
        };
        let mode_stride = tree.mode_stride;
        let mut skipped = None;
        for idx in 0..merge.len() {
            if merge[..idx].contains(&merge[idx]) {
                continue;
            }
            predict_inter(
                pics,
                lu_row0,
                lu_col0,
                64,
                merge[idx],
                strides,
                yuv.bit_depth.bits(),
                tree.scratch,
            );
            let residual_free =
                [(0usize, 0usize), (0, 1), (1, 0), (1, 1)]
                    .into_iter()
                    .all(|(dy, dx)| {
                        let geo =
                            cu_geometry(strides, mode_stride, lu_row0 + dy * 32, lu_col0 + dx * 32);
                        let (tbs, count) = inter_tbs(&geo, &par, strides, false);
                        !inter_quantize(
                            &src,
                            &geo,
                            &par,
                            strides,
                            ctx,
                            tree.scratch,
                            lu_row0,
                            lu_col0,
                            64,
                            true,
                            &tbs[..count],
                        )
                    });
            if residual_free {
                skipped = Some(idx);
                break;
            }
        }
        if let Some(idx) = skipped {
            // split_cu_flag = 0, cu_skip_flag = 1, merge_idx; the prediction
            // of that candidate is still in the scratch.
            ctx.skip_neighbors = skip_neighbors;
            cab.encode_bin(0, &mut ctx.split_cu_flag[root_ctx]);
            cab.encode_bin(1, ctx.skip_ctx());
            encode_merge_idx(cab, ctx, idx as u8);
            let geo = cu_geometry(strides, mode_stride, lu_row0, lu_col0);
            store_inter_prediction(
                &mut CuRecPlanes {
                    y: &mut *tree.rec_y,
                    cb: &mut *tree.rec_cb,
                    cr: &mut *tree.rec_cr,
                },
                &geo,
                64,
                strides,
                tree.scratch,
            );
            let entry = crate::motion::Motion {
                pu: merge[idx],
                skip: true,
                luma_cbf: false,
            }
            .pack();
            mark_inter_edges(
                tree.edge_v,
                tree.edge_h,
                tree.bv_map,
                mode_stride,
                lu_row0,
                lu_col0,
                64,
                CuMotion {
                    first: entry,
                    second: None,
                    cbf: None,
                },
            );
            // A non-intra neighbor contributes INTRA_DC to the MPM list.
            const DC: u8 = 1;
            for br in 0..16 {
                let base = (lu_row0 / 4 + br) * mode_stride + lu_col0 / 4;
                tree.mode_map[base..base + 16].fill(DC);
                tree.bv_map[base..base + 16].fill(entry);
            }
            fill_cu_depth(tree.cu_depth, lu_row0, lu_col0, 64, 0, tree.cu_stride);
            // A CU without cu_qp_delta takes the predicted QP, which for a
            // CU that opens its CTB is the previous CU's in decoding order.
            fill_cu_qp(tree.qp_map, mode_stride, lu_row0, lu_col0, 64, aq_predictor);
            return aq_predictor;
        }
    }
    if let Some((luma_mode, mpm)) = ctu_cu64_choice(&mut tree, lu_row0, lu_col0) {
        // Real rate trial: one 64×64 CU vs the four unsplit 32×32 CUs the flat
        // gate guarantees. Both trials write scratch reconstruction the commit
        // below overwrites; AQ state is restored after each trial.
        let saved_aq = tree.aq;
        let mut est = CabacEstimator::default();
        let mut trial_ctx = ctx.clone();
        let mut trial_ictx = ictx.clone();
        code_ctu_as_cu64(
            &mut est,
            &mut trial_ctx,
            &mut trial_ictx,
            &mut tree,
            lu_row0,
            lu_col0,
            luma_mode,
            mpm,
            false,
        );
        tree.aq = saved_aq;
        let sse_64 = cu_region_sse(&tree, lu_row0, lu_col0, 64);
        let cost_64 = sse_64 + tree.lambda * est.bits();
        // Four unsplit 32s: each pays its split_cu_flag(0) bin on top of the
        // leaf. The AQ state is shared across the four trials so the CTU's
        // single cu_qp_delta is charged once, exactly as a real coding would.
        let mut trial_aq = saved_aq;
        let mut cost_32 = 0.0f32;
        for (dy, dx) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)] {
            cost_32 += tree.lambda
                + cost_leaf_with_aq(
                    &mut tree,
                    lu_row0 + dy * 32,
                    lu_col0 + dx * 32,
                    32,
                    ctx,
                    ictx,
                    &mut trial_aq,
                );
        }
        // The four leaf trials each reconstructed their own quadrant, so the
        // region now holds the complete four-32 reconstruction.
        let sse_32 = cu_region_sse(&tree, lu_row0, lu_col0, 64);
        tree.aq = saved_aq;
        // Accept only decisive pure wins: clearly cheaper in rate (a full
        // margin beyond estimator noise) AND no distortion increase. Near-tie
        // acceptances measured net-negative: the estimator cannot see the
        // downstream context/MPM divergence a depth-0 CU causes, and
        // perceptual metrics punish shared-mode smoothing of gradients more
        // than SSE registers.
        if cost_64 + tree.lambda * cu64_margin() <= cost_32 && sse_64 <= sse_32 {
            cab.encode_bin(0, &mut ctx.split_cu_flag[root_ctx]);
            code_ctu_as_cu64(
                cab, ctx, ictx, &mut tree, lu_row0, lu_col0, luma_mode, mpm, true,
            );
            return tree.aq.resolved_qp();
        }
    }
    // A CTB crossing the picture edge splits implicitly (no flag).
    if node_fit(strides, lu_row0, lu_col0, 64) == NodeFit::Inside {
        cab.encode_bin(1, &mut ctx.split_cu_flag[root_ctx]);
    }
    // Quantization groups start at every quadtree node of at least QG_SIZE
    // (`CuTreeState::start_qg`, called by the 32×32 planner and committer).
    for (dy, dx) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)] {
        let row = lu_row0 + dy * 32;
        let col = lu_col0 + dx * 32;
        // Quadrants beyond the picture edge do not exist: no CU, no
        // quantization group, and qPY_PREV carries over the last coded one.
        if node_fit(strides, row, col, 32) == NodeFit::Outside {
            continue;
        }
        if memoized_search(&tree, row, col) {
            search_cu32(cab, ctx, ictx, &mut tree, row, col);
        } else {
            let plan = rdo_cu32_plan(&mut tree, row, col, ctx, ictx);
            commit_cu32_plan(cab, ctx, ictx, &mut tree, row, col, 1, plan);
        }
    }
    tree.prev_qp
}

/// A reconstructed picture at the coded size (planes are `coded_w × coded_h`,
/// chroma subsampled accordingly, empty for monochrome): exactly the samples
/// a decoder outputs before cropping.
#[derive(Default)]
#[cfg_attr(not(feature = "video"), allow(dead_code))]
pub(crate) struct ReconFrame {
    pub(crate) y: Vec<u16>,
    pub(crate) cb: Vec<u16>,
    pub(crate) cr: Vec<u16>,
    /// Motion of a P or B picture per 16×16 luma block in raster order
    /// ([`crate::motion::Motion`] entries); empty for an intra picture.
    pub(crate) motion: Vec<crate::ibc::FieldEntry>,
    /// Blocks per row of `motion`.
    pub(crate) motion_stride: usize,
    /// The picture's own [`RefPics::distance`].
    pub(crate) distance: [i32; 2],
}

impl ReconFrame {
    /// Take the finished picture out of the workspace it was coded in.
    /// `distance` is the picture's own [`RefPics::distance`] if it is a P
    /// or B picture of `width`×`height` coded luma samples: its motion is
    /// then kept for temporal prediction, as the decoder keeps it — the
    /// top-left 4×4 block's of every 16×16.
    fn capture(
        &mut self,
        ws: &mut crate::coder_scratch::CoderScratch,
        width: usize,
        height: usize,
        distance: Option<[i32; 2]>,
    ) {
        std::mem::swap(&mut self.y, &mut ws.rec_y);
        std::mem::swap(&mut self.cb, &mut ws.rec_cb);
        std::mem::swap(&mut self.cr, &mut ws.rec_cr);
        self.motion.clear();
        self.motion_stride = width.div_ceil(16);
        self.distance = distance.unwrap_or_default();
        if distance.is_some() {
            let stride = width / 4;
            for by in 0..height.div_ceil(16) {
                for bx in 0..self.motion_stride {
                    self.motion.push(ws.bv_map[by * 4 * stride + bx * 4]);
                }
            }
        }
    }
}

/// The pictures a P or B picture is predicted from: one per reference
/// picture list.
#[derive(Clone, Copy)]
pub(crate) struct RefPics<'a> {
    /// RefPicList0[0].
    pub(crate) l0: &'a ReconFrame,
    /// RefPicList1[0]: present in a B picture, and then a different picture
    /// from `l0`.
    pub(crate) l1: Option<&'a ReconFrame>,
    /// POC of the current picture minus the POC of each list's picture.
    pub(crate) distance: [i32; 2],
    /// `collocated_from_l0_flag`: which list's picture temporal motion
    /// vector prediction reads.
    pub(crate) col_from_l0: bool,
}

impl<'a> RefPics<'a> {
    fn b_slice(&self) -> bool {
        self.l1.is_some()
    }

    fn list(&self, list: usize) -> &'a ReconFrame {
        match (list, self.l1) {
            (1, Some(l1)) => l1,
            _ => self.l0,
        }
    }

    /// Reference picture lists a prediction unit may use.
    fn lists(&self) -> usize {
        1 + usize::from(self.b_slice())
    }

    /// Temporal motion vector prediction's view of a picture of
    /// `width`×`height` coded luma samples predicted from these.
    fn temporal(&self, width: usize, height: usize) -> crate::motion::Temporal<'a> {
        let col = self.list(usize::from(!self.col_from_l0));
        crate::motion::Temporal {
            field: &col.motion,
            stride: col.motion_stride,
            col_distance: col.distance,
            distance: self.distance,
            from_l0: self.col_from_l0,
            no_backward: !self.b_slice() || self.distance.iter().all(|&d| d > 0),
            width,
            height,
        }
    }
}

/// What a trailing (non-IDR) P or B picture adds to the slice header, and
/// the pictures it is predicted from.
#[cfg_attr(not(feature = "video"), allow(dead_code))]
pub(crate) struct InterPic<'a> {
    /// `nal_unit_type`: TRAIL_N (0) or TRAIL_R (1).
    pub(crate) nal_type: u8,
    /// Picture order count within the GOP.
    pub(crate) poc: u32,
    /// Reference picture set entries preceding this picture in output order,
    /// nearest first, as (POC, used by this picture).
    pub(crate) before: &'a [(u32, bool)],
    /// The same for entries following it in output order.
    pub(crate) after: &'a [(u32, bool)],
    /// The first "used" entry of `before` and, for a B picture, of `after`.
    pub(crate) pics: RefPics<'a>,
    /// Where intra prediction is worth trying, when a lookahead knows.
    pub(crate) intra_hint: Option<IntraHint<'a>>,
    /// Weighted prediction from the reference of a P picture, when the
    /// picture calls for it. B pictures are not weighted.
    pub(crate) weights: Option<PredWeights>,
    /// Where a lookahead found each block in each list's picture.
    pub(crate) motion_hint: [Option<MotionHint<'a>>; 2],
    /// Which trials the mode decision may leave out.
    pub(crate) shortcuts: Shortcuts,
}

/// [`Shortcuts::skip_search_from`] of the default preset. Measured on ten
/// clips at four qualities against never searching a residual-free CU:
/// with B pictures (depth 3, adaptive) −3.5% bitrate at equal VMAF, −1.7%
/// at equal PSNR, for 3% more time; P only −1.6% / −0.4% for about 10%.
/// The gain is on camera footage (−3 to −11%); searching every such CU
/// instead costs static and synthetic content 1–3% and up to 2.8× the
/// time, and in B pictures alone 24 / 64 / 96 gave −2.3 / −2.3 / −1.9%.
#[cfg_attr(not(feature = "video"), allow(dead_code))]
const SKIP_SEARCH_FROM: u8 = 64;

/// Trials the mode decision of an inter picture leaves out to save time.
#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "video"), allow(dead_code))]
pub(crate) struct Shortcuts {
    /// [`IntraHint`] score from which intra prediction is tried for a CU.
    pub(crate) intra_threshold: u8,
    /// The searched vector is only priced in full when its search cost is
    /// below this share of the best merge candidate's luma SAD; 0 prices it
    /// always.
    pub(crate) search_share: f32,
    /// Intra modes of a CU that get the exact reconstruction pass.
    pub(crate) intra_candidates: usize,
    /// Sign-data hiding repairs parity by quantization error alone.
    pub(crate) plain_sign_hiding: bool,
    /// [`IntraHint`] score from which a CU is searched although a merge
    /// candidate predicts it without residual; `None` never does.
    pub(crate) skip_search_from: Option<u8>,
    /// CUs of 16×16 and more are also tried as two prediction units
    /// (PART_2NxN and PART_Nx2N).
    pub(crate) two_units: bool,
    /// A CU's residual is also tried as four transform units.
    pub(crate) transform_split: bool,
}

#[cfg(feature = "video")]
impl Shortcuts {
    /// What [`VideoPreset::Fast`](crate::video::VideoPreset::Fast) leaves
    /// out. Measured on six clips at four qualities with B pictures of depth
    /// 3, one thread, against none: 0.73× the time for +1.7% bitrate at equal
    /// VMAF (+2.7% at equal PSNR). One at a time: the intra threshold 0.87×
    /// for +1.4%, the search share 0.95× for +0.5%, one intra candidate 0.97×
    /// for nothing, plain sign hiding 0.90× for −0.3% (+0.4% by PSNR). Going
    /// further loses on both counts: no intra for 32×32 CUs on top is 0.77×
    /// for +2.3%, and with threshold 255 and share 0.8 as well 0.80× for
    /// +4.9% — CUs that are refused a cheap coding go on to be split.
    pub(crate) const FAST: Shortcuts = Shortcuts {
        intra_threshold: 200,
        search_share: 0.9,
        intra_candidates: 1,
        plain_sign_hiding: true,
        skip_search_from: None,
        two_units: false,
        transform_split: false,
    };

    /// Every trial that has measured as worth its time.
    pub(crate) const NONE: Shortcuts = Shortcuts {
        intra_threshold: INTRA_HINT_THRESHOLD,
        search_share: 0.0,
        intra_candidates: LUMA_EXACT_RD_CANDIDATES,
        plain_sign_hiding: false,
        skip_search_from: Some(SKIP_SEARCH_FROM),
        two_units: true,
        transform_split: true,
    };
}

/// A lookahead's motion estimate per 16×16 luma block in raster order, in
/// quarter luma samples: a place for the motion search to start, which
/// matters when the reference is several pictures away and the neighbors'
/// vectors have not caught up with the motion yet.
#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "video"), allow(dead_code))]
pub(crate) struct MotionHint<'a> {
    pub(crate) vectors: &'a [(i16, i16)],
    /// Blocks per row.
    pub(crate) stride: usize,
}

impl MotionHint<'_> {
    /// The estimate for the block under the centre of the `size`×`size` CU
    /// at (`row`, `col`), if the hint covers it.
    fn at(&self, row: usize, col: usize, size: usize) -> Option<crate::motion::Mv> {
        let (by, bx) = ((row + size / 2) / 16, (col + size / 2) / 16);
        let limit = crate::motion::MV_LIMIT;
        (bx < self.stride)
            .then(|| self.vectors.get(by * self.stride + bx))
            .flatten()
            .map(|&(x, y)| (x.clamp(-limit, limit), y.clamp(-limit, limit)))
    }
}

/// [`IntraHint`] score from which intra prediction is tried for a CU. Measured
/// on four real clips against always trying it: 64 / 128 / 200 gave −0.2 /
/// −1.3 / −1.0% BD-rate (VMAF) for 25 / 28 / 35% less encode time; the gain
/// comes from moving content, while content that fades loses up to 3% at 200.
#[cfg(feature = "video")]
const INTRA_HINT_THRESHOLD: u8 = 96;

/// A lookahead's verdict, per 16×16 luma block in raster order, on how much
/// of the block the previous picture fails to predict: 0 (all of it is
/// predictable) to 255 (none of it is).
#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "video"), allow(dead_code))]
pub(crate) struct IntraHint<'a> {
    pub(crate) blocks: &'a [u8],
    /// Blocks per row. The picture's right and bottom margins may lie beyond
    /// the last block.
    pub(crate) stride: usize,
}

impl IntraHint<'_> {
    /// Whether any block under the `size`×`size` CU at (`row`, `col`) scores
    /// `threshold` or more, or is not covered by the hint.
    fn any_at_least(&self, row: usize, col: usize, size: usize, threshold: u8) -> bool {
        for by in row / 16..=(row + size - 1) / 16 {
            for bx in col / 16..=(col + size - 1) / 16 {
                let known = (bx < self.stride)
                    .then(|| self.blocks.get(by * self.stride + bx))
                    .flatten();
                if known.is_none_or(|&score| score >= threshold) {
                    return true;
                }
            }
        }
        false
    }
}

/// Explicit weighted prediction from the reference picture, for a picture
/// that differs from it by a brightness change (a fade, a flash): luma is
/// predicted as `weight · sample + offset`, chroma with the same weight about
/// mid-gray.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PredWeights {
    /// The weight minus one, in units of `2^-LOG2_DENOM`; −128..=127.
    pub(crate) delta_weight: i8,
    /// Luma offset in 8-bit sample units; −128..=127.
    pub(crate) luma_offset: i8,
}

impl PredWeights {
    /// `luma_log2_weight_denom`; chroma uses the same.
    pub(crate) const LOG2_DENOM: u8 = 6;

    fn weight(self) -> i32 {
        (1 << Self::LOG2_DENOM) + i32::from(self.delta_weight)
    }

    /// The luma weight at `bit_depth` (offsets scale with the sample range).
    fn luma(self, bit_depth: u8) -> crate::motion::Weight {
        crate::motion::Weight {
            w: self.weight(),
            log2_denom: u32::from(Self::LOG2_DENOM),
            offset: i32::from(self.luma_offset) << (bit_depth - 8),
        }
    }

    /// The chroma weight: `delta_chroma_offset_l0` is 0, so the offset is
    /// what §7.4.7.3 derives from the weight alone.
    fn chroma(self, bit_depth: u8) -> crate::motion::Weight {
        let offset = (128 - ((128 * self.weight()) >> Self::LOG2_DENOM)).clamp(-128, 127);
        crate::motion::Weight {
            w: self.weight(),
            log2_denom: u32::from(Self::LOG2_DENOM),
            offset: offset << (bit_depth - 8),
        }
    }
}

/// A lookahead's QP adjustment per 16×16 luma block in raster order, added to
/// the picture's own adaptive quantization.
#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "video"), allow(dead_code))]
pub(crate) struct QpHint<'a> {
    pub(crate) deltas: &'a [i8],
    /// Blocks per row.
    pub(crate) stride: usize,
}

/// The reference pictures of a video P or B picture, with what is known
/// about how well they predict the current one.
#[derive(Clone, Copy)]
pub(crate) struct InterRef<'a> {
    pics: RefPics<'a>,
    intra_hint: Option<IntraHint<'a>>,
    weights: Option<PredWeights>,
    motion_hint: [Option<MotionHint<'a>>; 2],
    shortcuts: Shortcuts,
}

/// Deblocking edges of an inter CU with motion field entry `entry`: one
/// transform unit, so only its own boundary is an edge. Anything left inside
/// by an earlier trial of the same area is cleared.
#[allow(clippy::too_many_arguments)]
fn mark_inter_edges(
    edge_v: &mut [u8],
    edge_h: &mut [u8],
    bv_map: &[crate::ibc::FieldEntry],
    stride: usize,
    row: usize,
    col: usize,
    size: usize,
    motion: CuMotion,
) {
    let (gy0, gx0, side) = (row / 4, col / 4, size / 4);
    // The entry of the CU's own 4×4 block (gy, gx).
    let own = |gy: usize, gx: usize| {
        let entry = match motion.second {
            Some((part, entry)) => {
                let (r, c, ..) = part.unit(row, col, size, 1);
                if gy * 4 >= r && gx * 4 >= c {
                    entry
                } else {
                    motion.first
                }
            }
            None => motion.first,
        };
        match motion.cbf {
            Some(cbf) => {
                let quadrant =
                    2 * usize::from(gy - gy0 >= side / 2) + usize::from(gx - gx0 >= side / 2);
                (entry & !1) | i64::from(cbf[quadrant])
            }
            None => entry,
        }
    };
    for gy in gy0..gy0 + side {
        edge_v[gy * stride + gx0..gy * stride + gx0 + side].fill(0);
        edge_h[gy * stride + gx0..gy * stride + gx0 + side].fill(0);
    }
    if col != 0 {
        for gy in gy0..gy0 + side {
            edge_v[gy * stride + gx0] =
                crate::motion::boundary_strength(own(gy, gx0), bv_map[gy * stride + gx0 - 1]);
        }
    }
    if row != 0 {
        for gx in gx0..gx0 + side {
            edge_h[gy0 * stride + gx] =
                crate::motion::boundary_strength(own(gy0, gx), bv_map[(gy0 - 1) * stride + gx]);
        }
    }
    // The edge between two prediction units, where it lies on the 8×8
    // deblocking grid. One transform spans both, so it is no transform
    // edge: only the motion on its two sides gives it a strength, never the
    // coefficients (the flag is bit 0 of an entry).
    let apart = |a: crate::ibc::FieldEntry, b: crate::ibc::FieldEntry| {
        crate::motion::boundary_strength(a & !1, b & !1)
    };
    if motion.cbf.is_some() {
        // Four transform units: both centre lines are transform edges, at
        // full strength rules, where they lie on the 8×8 grid.
        if size >= 16 {
            let half = side / 2;
            for gy in gy0..gy0 + side {
                edge_v[gy * stride + gx0 + half] =
                    crate::motion::boundary_strength(own(gy, gx0 + half), own(gy, gx0 + half - 1));
            }
            for gx in gx0..gx0 + side {
                edge_h[(gy0 + half) * stride + gx] =
                    crate::motion::boundary_strength(own(gy0 + half, gx), own(gy0 + half - 1, gx));
            }
        }
    } else if let Some((part, second)) = motion.second
        && size >= 16
    {
        let strength = apart(second, motion.first);
        let half = side / 2;
        match part {
            PartMode::Vertical => {
                for gy in gy0..gy0 + side {
                    edge_v[gy * stride + gx0 + half] = strength;
                }
            }
            PartMode::Horizontal => {
                edge_h[(gy0 + half) * stride + gx0..(gy0 + half) * stride + gx0 + side]
                    .fill(strength);
            }
            PartMode::Whole => {}
        }
    }
}

/// What an inter CU is predicted from: the reference pictures and the motion
/// field (`bv_map` holds [`crate::motion::Motion`] entries in a video P or B
/// picture) its merge and AMVP candidates are read from.
#[derive(Clone, Copy)]
struct InterCtx<'a> {
    pics: RefPics<'a>,
    intra_hint: Option<IntraHint<'a>>,
    motion_hint: [Option<MotionHint<'a>>; 2],
    shortcuts: Shortcuts,
    bv_map: &'a [crate::ibc::FieldEntry],
    mode_stride: usize,
    /// Whether the CU to the left / above is a skipped CU (`cu_skip_flag`'s
    /// context increment).
    skip_neighbors: [bool; 2],
}

/// [`InterCtx`] for the CU at (`row`, `col`) of a video P or B picture;
/// `None` in any other picture.
fn inter_ctx_at<'a>(
    reference: Option<InterRef<'a>>,
    bv_map: &'a [crate::ibc::FieldEntry],
    mode_stride: usize,
    row: usize,
    col: usize,
) -> Option<InterCtx<'a>> {
    let skipped = |r: usize, c: usize| {
        crate::motion::Motion::unpack(bv_map[(r / 4) * mode_stride + c / 4]).is_some_and(|m| m.skip)
    };
    reference.map(|reference| InterCtx {
        pics: reference.pics,
        intra_hint: reference.intra_hint,
        motion_hint: reference.motion_hint,
        shortcuts: reference.shortcuts,
        bv_map,
        mode_stride,
        skip_neighbors: [
            col > 0 && skipped(row, col - 1),
            row > 0 && skipped(row - 1, col),
        ],
    })
}

impl InterCtx<'_> {
    /// Whether a CU whose merge candidate leaves no residual is searched
    /// all the same: where the lookahead found a block under it that the
    /// references predict poorly. No residual only says that the error is
    /// below what the quantizer keeps, which at a P or B picture's QP is a
    /// lot; a searched vector there buys real quality for a few bits.
    fn search_despite_skip(&self, row: usize, col: usize, size: usize) -> bool {
        self.shortcuts.skip_search_from.is_some_and(|score| {
            self.intra_hint
                .is_some_and(|hint| hint.any_at_least(row, col, size, score))
        })
    }

    /// The motion of the inter block covering luma sample (`x`, `y`), as seen
    /// from the CU at (`row`, `col`): `None` when that block is intra, outside
    /// the picture, or not yet decoded (§6.4.2).
    fn neighbor(
        &self,
        strides: PlaneStrides,
        row: usize,
        col: usize,
        x: i32,
        y: i32,
    ) -> Option<crate::motion::PuMotion> {
        if x < 0 || y < 0 {
            return None;
        }
        let (x, y) = (x as usize, y as usize);
        if y >= strides.h || !is_block_decoded(y, x, row, col, 64, strides.w) {
            return None;
        }
        crate::motion::Motion::unpack(self.bv_map[(y / 4) * self.mode_stride + x / 4]).map(|m| m.pu)
    }

    /// Merge candidates of the `size`×`size` CU at (`row`, `col`).
    fn merge_candidates(
        &self,
        strides: PlaneStrides,
        row: usize,
        col: usize,
        size: usize,
    ) -> [crate::motion::PuMotion; crate::motion::MAX_MERGE_CAND] {
        crate::motion::merge_candidates(
            col,
            row,
            size,
            self.pics.b_slice(),
            &|x, y| self.neighbor(strides, row, col, x, y),
            Some(&self.pics.temporal(strides.w, strides.h)),
        )
    }

    /// The motion a prediction unit sees at luma sample (`x`, `y`): that of
    /// the CU's first unit `first` (its row, column, width, height and
    /// motion) inside it, a neighbor's as for the CU otherwise.
    fn unit_neighbor(
        &self,
        strides: PlaneStrides,
        row: usize,
        col: usize,
        first: Option<((usize, usize, usize, usize), crate::motion::PuMotion)>,
        x: i32,
        y: i32,
    ) -> Option<crate::motion::PuMotion> {
        if let Some(((r, c, w, h), pu)) = first
            && x >= c as i32
            && x < (c + w) as i32
            && y >= r as i32
            && y < (r + h) as i32
        {
            return Some(pu);
        }
        self.neighbor(strides, row, col, x, y)
    }

    /// Merge candidates of the prediction unit `unit` (row, column, width,
    /// height) of the CU at (`row`, `col`); `first` and `no_merge` for the
    /// CU's second unit.
    fn merge_candidates_unit(
        &self,
        strides: PlaneStrides,
        row: usize,
        col: usize,
        unit: (usize, usize, usize, usize),
        first: Option<((usize, usize, usize, usize), crate::motion::PuMotion)>,
        no_merge: Option<crate::motion::NoMerge>,
    ) -> [crate::motion::PuMotion; crate::motion::MAX_MERGE_CAND] {
        let (r, c, w, h) = unit;
        crate::motion::merge_candidates_pu(
            c,
            r,
            w,
            h,
            no_merge,
            self.pics.b_slice(),
            &|x, y| self.unit_neighbor(strides, row, col, first, x, y),
            Some(&self.pics.temporal(strides.w, strides.h)),
        )
    }

    /// AMVP predictors for list `list` of that prediction unit.
    fn amvp_predictors_unit(
        &self,
        strides: PlaneStrides,
        row: usize,
        col: usize,
        unit: (usize, usize, usize, usize),
        first: Option<((usize, usize, usize, usize), crate::motion::PuMotion)>,
        list: usize,
    ) -> [crate::motion::Mv; 2] {
        let (r, c, w, h) = unit;
        crate::motion::amvp_predictors_pu(
            c,
            r,
            w,
            h,
            list,
            self.pics.distance,
            &|x, y| self.unit_neighbor(strides, row, col, first, x, y),
            Some(&self.pics.temporal(strides.w, strides.h)),
        )
    }

    /// AMVP predictors for list `list` of the `size`×`size` CU at (`row`,
    /// `col`).
    fn amvp_predictors(
        &self,
        strides: PlaneStrides,
        row: usize,
        col: usize,
        size: usize,
        list: usize,
    ) -> [crate::motion::Mv; 2] {
        crate::motion::amvp_predictors(
            col,
            row,
            size,
            list,
            self.pics.distance,
            &|x, y| self.neighbor(strides, row, col, x, y),
            Some(&self.pics.temporal(strides.w, strides.h)),
        )
    }
}

/// Maximum number of inter transform blocks: four per component.
const INTER_TBS: usize = 12;

/// One transform block of an inter CU: its component (0 luma, 1 Cb, 2 Cr),
/// position in that component's plane, and size.
#[derive(Clone, Copy, Default)]
struct InterTb {
    comp: usize,
    row: usize,
    col: usize,
    n: usize,
    offset: usize,
}

impl InterTb {
    fn samples(&self) -> std::ops::Range<usize> {
        self.offset..self.offset + self.n * self.n
    }
}

/// The transform blocks of the inter CU at `geo`, grouped by component.
/// Pack their samples in the same order in both scratch buffers.
fn inter_tbs(
    geo: &CuGeometry,
    par: &CuParams,
    strides: PlaneStrides,
    split: bool,
) -> ([InterTb; INTER_TBS], usize) {
    let mut tbs = [InterTb::default(); INTER_TBS];
    let mut count = 0;
    let mut offset = 0;
    let mut push = |comp, row, col, n| {
        tbs[count] = InterTb {
            comp,
            row,
            col,
            n,
            offset,
        };
        count += 1;
        offset += n * n;
    };
    if split {
        // Four luma blocks in z-order; then, in 4:2:0, Cb's and Cr's: one
        // per luma block, or for an 8×8 CU, whose chroma cannot split, the
        // one 4×4 block each.
        let half = par.lu / 2;
        const QUADRANTS: [(usize, usize); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];
        for (dy, dx) in QUADRANTS {
            push(0, geo.lu_row + dy * half, geo.lu_col + dx * half, half);
        }
        if par.chroma.is_monochrome() {
            return (tbs, count);
        }
        debug_assert!(strides.sub_w == 2 && strides.sub_h == 2);
        if par.lu == 8 {
            for comp in 1..=2 {
                push(comp, geo.ch_row, geo.ch_col, 4);
            }
            return (tbs, count);
        }
        let quarter = par.lu / 4;
        for comp in 1..=2 {
            for (dy, dx) in QUADRANTS {
                push(
                    comp,
                    geo.ch_row + dy * quarter,
                    geo.ch_col + dx * quarter,
                    quarter,
                );
            }
        }
        return (tbs, count);
    }
    push(0, geo.lu_row, geo.lu_col, par.lu);
    if !par.chroma.is_monochrome() {
        let n = par.lu / strides.sub_w;
        let stacked = (par.lu / strides.sub_h) / n;
        for comp in 1..=2 {
            for t in 0..stacked {
                push(comp, geo.ch_row + t * n, geo.ch_col, n);
            }
        }
    }
    (tbs, count)
}

/// Motion-compensated prediction of the `size`×`size` block at luma position
/// (`row`, `col`) with motion `pu`, into `scratch.inter_pred_*` (luma stride
/// `size`, chroma stride `size / sub_w`): from one picture, weighted when
/// the picture is, or the average of two.
#[allow(clippy::too_many_arguments)]
fn predict_inter(
    pics: RefPics<'_>,
    row: usize,
    col: usize,
    size: usize,
    pu: crate::motion::PuMotion,
    strides: PlaneStrides,
    bit_depth: u8,
    scratch: &mut CompressionContext,
) {
    predict_inter_planes(pics, row, col, size, pu, strides, bit_depth, scratch, true);
}

/// [`predict_inter`], or with `chroma` off its luma part alone.
#[allow(clippy::too_many_arguments)]
fn predict_inter_planes(
    pics: RefPics<'_>,
    row: usize,
    col: usize,
    size: usize,
    pu: crate::motion::PuMotion,
    strides: PlaneStrides,
    bit_depth: u8,
    scratch: &mut CompressionContext,
    chroma: bool,
) {
    predict_inter_rect(
        pics, row, col, size, size, pu, strides, bit_depth, scratch, chroma,
    );
}

/// The prediction of a CU of one or two prediction units, assembled in
/// `scratch.inter_pred_*` as [`predict_inter`] leaves that of one.
#[allow(clippy::too_many_arguments)]
fn predict_inter_units(
    pics: RefPics<'_>,
    row: usize,
    col: usize,
    size: usize,
    part: PartMode,
    units: [crate::motion::PuMotion; 2],
    strides: PlaneStrides,
    bit_depth: u8,
    scratch: &mut CompressionContext,
) {
    if part == PartMode::Whole {
        predict_inter(pics, row, col, size, units[0], strides, bit_depth, scratch);
        return;
    }
    let mono = pics.l0.cb.is_empty();
    let (cw, ch) = (size / strides.sub_w, size / strides.sub_h);
    scratch.unit_pred_y.resize(size * size, 0);
    if !mono {
        scratch.unit_pred_cb.resize(cw * ch, 0);
        scratch.unit_pred_cr.resize(cw * ch, 0);
    }
    for (index, &pu) in units.iter().enumerate() {
        let (r, c, w, h) = part.unit(row, col, size, index);
        predict_inter_rect(pics, r, c, w, h, pu, strides, bit_depth, scratch, true);
        for (line, from) in scratch.inter_pred_y[..w * h].chunks_exact(w).enumerate() {
            let at = (r - row + line) * size + (c - col);
            scratch.unit_pred_y[at..at + w].copy_from_slice(from);
        }
        if mono {
            continue;
        }
        let (uw, uh) = (w / strides.sub_w, h / strides.sub_h);
        let (ur, uc) = ((r - row) / strides.sub_h, (c - col) / strides.sub_w);
        for (line, from) in scratch.inter_pred_cb[..uw * uh]
            .chunks_exact(uw)
            .enumerate()
        {
            let at = (ur + line) * cw + uc;
            scratch.unit_pred_cb[at..at + uw].copy_from_slice(from);
        }
        for (line, from) in scratch.inter_pred_cr[..uw * uh]
            .chunks_exact(uw)
            .enumerate()
        {
            let at = (ur + line) * cw + uc;
            scratch.unit_pred_cr[at..at + uw].copy_from_slice(from);
        }
    }
    std::mem::swap(&mut scratch.unit_pred_y, &mut scratch.inter_pred_y);
    if !mono {
        std::mem::swap(&mut scratch.unit_pred_cb, &mut scratch.inter_pred_cb);
        std::mem::swap(&mut scratch.unit_pred_cr, &mut scratch.inter_pred_cr);
    }
}

/// [`predict_inter`] for a `w`×`h` block, or with `chroma` off its luma part
/// alone; the prediction is left in rows of `w` (chroma: of its own width).
#[allow(clippy::too_many_arguments)]
fn predict_inter_rect(
    pics: RefPics<'_>,
    row: usize,
    col: usize,
    w: usize,
    h: usize,
    pu: crate::motion::PuMotion,
    strides: PlaneStrides,
    bit_depth: u8,
    scratch: &mut CompressionContext,
    chroma: bool,
) {
    use crate::motion::{RefPlane, Rounding, Weight};
    // Explicit weights belong to list 0 of a P picture.
    let (luma_weight, chroma_weight) = scratch
        .pred_weights
        .filter(|_| !pics.b_slice())
        .map_or((Weight::UNIT, Weight::UNIT), |w| {
            (w.luma(bit_depth), w.chroma(bit_depth))
        });
    let bi = pu.is_bi();
    let (cw, ch) = (w / strides.sub_w, h / strides.sub_h);
    let mono = !chroma || pics.l0.cb.is_empty();
    let luma = w * h;
    let chroma = if mono { 0 } else { cw * ch };
    scratch.inter_pred_y.resize(luma, 0);
    if !mono {
        scratch.inter_pred_cb.resize(chroma, 0);
        scratch.inter_pred_cr.resize(chroma, 0);
    }
    if bi {
        let needed = luma + 2 * chroma;
        for mid in &mut scratch.inter_mid {
            if mid.len() < needed {
                mid.resize(needed, 0);
            }
        }
    }
    for list in 0..2 {
        if !pu.pred[list] {
            continue;
        }
        let reference = pics.list(list);
        let mv = pu.mv[list];
        // A bi-predicted block keeps each list's intermediate, luma then Cb
        // then Cr, to be averaged below.
        let (luma_out, luma_rounding, chroma_rounding) = if bi {
            (
                &mut scratch.inter_mid[list][..luma],
                Rounding::Intermediate,
                Rounding::Intermediate,
            )
        } else {
            (
                &mut scratch.inter_pred_y[..],
                Rounding::Samples(luma_weight),
                Rounding::Samples(chroma_weight),
            )
        };
        crate::motion::predict_luma_rect(
            RefPlane {
                data: &reference.y,
                width: strides.w,
                height: strides.h,
            },
            col,
            row,
            mv,
            w,
            h,
            bit_depth,
            luma_rounding,
            luma_out,
            &mut scratch.interp,
        );
        if mono {
            continue;
        }
        for (c, plane) in [&reference.cb, &reference.cr].into_iter().enumerate() {
            let out = if bi {
                let at = luma + c * chroma;
                &mut scratch.inter_mid[list][at..at + chroma]
            } else if c == 0 {
                &mut scratch.inter_pred_cb[..]
            } else {
                &mut scratch.inter_pred_cr[..]
            };
            crate::motion::predict_chroma(
                RefPlane {
                    data: plane,
                    width: strides.cw,
                    height: plane.len() / strides.cw,
                },
                col / strides.sub_w,
                row / strides.sub_h,
                mv,
                cw,
                ch,
                strides.sub_w,
                strides.sub_h,
                bit_depth,
                chroma_rounding,
                out,
                &mut scratch.interp,
            );
        }
    }
    if !bi {
        return;
    }
    let [mid0, mid1] = &scratch.inter_mid;
    crate::motion::bi_average(
        &mid0[..luma],
        &mid1[..luma],
        bit_depth,
        &mut scratch.inter_pred_y[..luma],
    );
    if mono {
        return;
    }
    crate::motion::bi_average(
        &mid0[luma..luma + chroma],
        &mid1[luma..luma + chroma],
        bit_depth,
        &mut scratch.inter_pred_cb[..chroma],
    );
    crate::motion::bi_average(
        &mid0[luma + chroma..luma + 2 * chroma],
        &mid1[luma + chroma..luma + 2 * chroma],
        bit_depth,
        &mut scratch.inter_pred_cr[..chroma],
    );
}

/// Leave the source of transform block `tb` in `s.orig`, its prediction (from
/// the `pred_size` block [`predict_inter`] predicted at (`pred_row`,
/// `pred_col`)) in `s.pred`, and the transform of their difference in
/// `s.coeff`. Returns false for an exact prediction, where the transform is
/// unnecessary.
#[allow(clippy::too_many_arguments)]
fn inter_tb_coeffs(
    s: &mut CompressionContext,
    src: &CuSrcPlanes<'_>,
    geo: &CuGeometry,
    strides: PlaneStrides,
    tb: &InterTb,
    pred_row: usize,
    pred_col: usize,
    pred_size: usize,
    bit_depth: crate::fmt::BitDepth,
) -> bool {
    let n = tb.n;
    let len = n * n;
    let (plane, plane_w, plane_h) = match tb.comp {
        0 => (src.y, src.src_yw, geo.src_yh),
        1 => (src.cb, geo.src_cw, geo.src_ch),
        _ => (src.cr, geo.src_cw, geo.src_ch),
    };
    extract_block_dyn_into(plane, plane_w, plane_h, tb.row, tb.col, n, &mut s.orig);
    let (pred, pred_stride, off_row, off_col) = match tb.comp {
        0 => (
            &s.inter_pred_y,
            pred_size,
            tb.row - pred_row,
            tb.col - pred_col,
        ),
        c => (
            if c == 1 {
                &s.inter_pred_cb
            } else {
                &s.inter_pred_cr
            },
            pred_size / strides.sub_w,
            tb.row - pred_row / strides.sub_h,
            tb.col - pred_col / strides.sub_w,
        ),
    };
    let start = off_row * pred_stride + off_col;
    if pred_stride == n {
        s.pred[..len].copy_from_slice(&pred[start..start + len]);
    } else {
        for (r, dst) in s.pred[..len].chunks_exact_mut(n).enumerate() {
            let at = start + r * pred_stride;
            dst.copy_from_slice(&pred[at..at + n]);
        }
    }
    if s.orig[..len] == s.pred[..len] {
        return false;
    }
    intra::compute_residual_i32_into(&s.orig[..len], &s.pred[..len], n, &mut s.residual);
    // Inter residuals always take the DCT (the DST is for intra 4×4 luma)
    // and the diagonal scan.
    crate::hevc_transform::run_fwd_transform(
        s.fwd_transform,
        &s.residual[..len],
        n,
        bit_depth.bits(),
        &mut s.coeff,
        &mut s.transform_tmp,
        false,
    );
    true
}

/// Transform and quantize the residual of every transform block of the CU at
/// `geo` against the prediction [`predict_inter`] left in the scratch for
/// the `pred_size` block at (`pred_row`, `pred_col`) — the CU itself, or the
/// 64×64 CTU it is a quadrant of. Leaves each block's levels (in scan order)
/// in `scratch.inter_zz`, its reconstruction in `scratch.inter_rec` and
/// whether it has coefficients in `scratch.inter_nz`; returns whether any
/// block has. When `check_only` is set, stop at the first nonzero block and
/// skip building reconstruction and scan-order levels.
#[allow(clippy::too_many_arguments)]
fn inter_quantize(
    src: &CuSrcPlanes<'_>,
    geo: &CuGeometry,
    par: &CuParams,
    strides: PlaneStrides,
    ctx: &ContextSet,
    scratch: &mut CompressionContext,
    pred_row: usize,
    pred_col: usize,
    pred_size: usize,
    check_only: bool,
    tbs: &[InterTb],
) -> bool {
    let s = scratch;
    if !check_only {
        let len = tbs.last().expect("at least one luma block").samples().end;
        if len > s.inter_rec.len() {
            s.inter_zz.resize(len, 0);
            s.inter_rec.resize(len, 0);
        }
    }
    let bit_depth = par.bit_depth;
    let luma_qp = par.qp + bit_depth.qp_bd_offset();
    let chroma_qp = chroma_qp_for(par.qp, par.chroma, par.cqo) + bit_depth.qp_bd_offset();
    let chroma_lambda = par.lambda * chroma_lambda_scale(par.qp, par.chroma, par.cqo);
    let mut any = false;
    for (i, tb) in tbs.iter().enumerate() {
        let n = tb.n;
        let len = n * n;
        let is_luma = tb.comp == 0;
        if !inter_tb_coeffs(
            s, src, geo, strides, tb, pred_row, pred_col, pred_size, bit_depth,
        ) {
            if !check_only {
                s.inter_nz[i] = false;
                s.inter_rec[tb.samples()].copy_from_slice(&s.pred[..len]);
            }
            continue;
        }
        let scan = dct::coeff_scan(n.trailing_zeros(), 0);
        let (qp, lambda) = if is_luma {
            (luma_qp, par.lambda)
        } else {
            (chroma_qp, chroma_lambda)
        };
        let scaling = s.tools.scaling.and_then(|lists| lists.table(n, is_luma));
        let rdoq_tb = crate::hevc_transform::RdoqTb {
            coeff: &s.coeff,
            n,
            qp,
            bit_depth: bit_depth.bits(),
            scan,
            scan_idx: 0,
            lambda,
            scaling,
            transform_skip: false,
        };
        let nonzero = crate::hevc_transform::rdoq_inter(
            &rdoq_tb,
            is_luma,
            ctx,
            &mut s.levels,
            &mut s.rdoq,
            check_only,
        );
        if check_only {
            if nonzero {
                return true;
            }
            continue;
        }
        s.inter_nz[i] = nonzero;
        any |= nonzero;
        let rec = &mut s.inter_rec[tb.samples()];
        if !nonzero {
            rec.copy_from_slice(&s.pred[..len]);
            continue;
        }
        let zz = &mut s.inter_zz[tb.samples()];
        let offsets = dct::coeff_scan_offsets(n.trailing_zeros(), 0);
        for (dst, &pos) in zz.iter_mut().zip(offsets) {
            *dst = s.levels[usize::from(pos)];
        }
        crate::hevc_transform::run_dequantize(
            s.dequantize,
            &s.levels,
            n,
            qp,
            bit_depth.bits(),
            s.tools.scaling.and_then(|lists| lists.factor(n, is_luma)),
            &mut s.dequant,
        );
        crate::hevc_transform::run_inv_transform(
            s.inv_transform,
            &s.dequant,
            n,
            bit_depth.bits(),
            &mut s.inverse,
            &mut s.transform_tmp,
            false,
        );
        intra::reconstruct_into(
            &s.pred[..len],
            &s.inverse[..len],
            n,
            bit_depth.max_val(),
            rec,
        );
    }
    any
}

/// Copy the `size`×`size` prediction [`predict_inter`] left in the scratch
/// for the block at `geo` into the reconstruction planes.
fn store_inter_prediction(
    rec: &mut CuRecPlanes<'_>,
    geo: &CuGeometry,
    size: usize,
    strides: PlaneStrides,
    scratch: &CompressionContext,
) {
    for (r, line) in scratch.inter_pred_y[..size * size]
        .chunks_exact(size)
        .enumerate()
    {
        let at = (geo.lu_row + r) * geo.yw_stride + geo.lu_col;
        rec.y[at..at + size].copy_from_slice(line);
    }
    if rec.cb.is_empty() {
        return;
    }
    let (cw, ch) = (size / strides.sub_w, size / strides.sub_h);
    for r in 0..ch {
        let at = (geo.ch_row + r) * geo.cw_stride + geo.ch_col;
        rec.cb[at..at + cw].copy_from_slice(&scratch.inter_pred_cb[r * cw..(r + 1) * cw]);
        rec.cr[at..at + cw].copy_from_slice(&scratch.inter_pred_cr[r * cw..(r + 1) * cw]);
    }
}

/// Copy the reconstruction [`inter_quantize`] left in the scratch for the
/// transform blocks `tbs` into the reconstruction planes.
fn store_inter_recon(
    rec: &mut CuRecPlanes<'_>,
    geo: &CuGeometry,
    tbs: &[InterTb],
    scratch: &CompressionContext,
) {
    for tb in tbs {
        let (plane, stride) = match tb.comp {
            0 => (&mut *rec.y, geo.yw_stride),
            1 => (&mut *rec.cb, geo.cw_stride),
            _ => (&mut *rec.cr, geo.cw_stride),
        };
        for (r, samples) in scratch.inter_rec[tb.samples()]
            .chunks_exact(tb.n)
            .enumerate()
        {
            let at = (tb.row + r) * stride + tb.col;
            plane[at..at + tb.n].copy_from_slice(samples);
        }
    }
}

/// How an inter CU is signalled.
#[derive(Clone, Copy, PartialEq, Eq)]
enum InterKind {
    /// `cu_skip_flag`: a merge with no residual.
    Skip,
    /// `merge_flag` with a residual.
    Merge,
    /// An explicit vector: `mvd_coding()` against an AMVP predictor.
    Amvp,
}

/// How an inter CU divides into prediction units (`part_mode`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PartMode {
    /// PART_2Nx2N: one unit.
    Whole,
    /// PART_2NxN: an upper and a lower half.
    Horizontal,
    /// PART_Nx2N: a left and a right half.
    Vertical,
}

impl PartMode {
    /// Luma position (row, column) and size (width, height) of prediction
    /// unit `index` of the `size`×`size` CU at (`row`, `col`).
    fn unit(
        self,
        row: usize,
        col: usize,
        size: usize,
        index: usize,
    ) -> (usize, usize, usize, usize) {
        let half = size / 2;
        match self {
            PartMode::Whole => (row, col, size, size),
            PartMode::Horizontal => (row + index * half, col, size, half),
            PartMode::Vertical => (row, col + index * half, half, size),
        }
    }

    /// The neighbor the second unit may not merge with.
    fn no_merge(self) -> Option<crate::motion::NoMerge> {
        match self {
            PartMode::Whole => None,
            PartMode::Horizontal => Some(crate::motion::NoMerge::Above),
            PartMode::Vertical => Some(crate::motion::NoMerge::Left),
        }
    }
}

/// The second prediction unit of a CU that has two.
#[derive(Clone, Copy)]
struct PuPart {
    /// `merge_flag`.
    merge: bool,
    pu: crate::motion::PuMotion,
    idx: u8,
    mvp: [u8; 2],
    mvd: [(i32, i32); 2],
}

impl PuPart {
    const NONE: PuPart = PuPart {
        merge: true,
        pu: crate::motion::PuMotion {
            pred: [true, false],
            mv: [(0, 0); 2],
        },
        idx: 0,
        mvp: [0; 2],
        mvd: [(0, 0); 2],
    };
}

/// The motion field entries of a coded inter CU.
#[derive(Clone, Copy)]
struct CuMotion {
    /// The whole CU's, or its first prediction unit's.
    first: crate::ibc::FieldEntry,
    /// The second unit's, with how the CU divides.
    second: Option<(PartMode, crate::ibc::FieldEntry)>,
    /// With four transform units: whether each (in z-order) has luma
    /// coefficients, which then stands in place of the entries' own flag.
    cbf: Option<[bool; 4]>,
}

impl CuMotion {
    /// Write the entries over the `size`×`size` CU at (`row`, `col`).
    fn write(
        &self,
        bv_map: &mut [crate::ibc::FieldEntry],
        stride: usize,
        row: usize,
        col: usize,
        size: usize,
    ) {
        for br in 0..size / 4 {
            let base = (row / 4 + br) * stride + col / 4;
            bv_map[base..base + size / 4].fill(self.first);
        }
        if let Some((part, entry)) = self.second {
            let (r, c, w, h) = part.unit(row, col, size, 1);
            for br in 0..h / 4 {
                let base = (r / 4 + br) * stride + c / 4;
                bv_map[base..base + w / 4].fill(entry);
            }
        }
        if let Some(cbf) = self.cbf {
            let half = size / 8;
            for (quadrant, flag) in cbf.into_iter().enumerate() {
                let (qr, qc) = (
                    row / 4 + (quadrant / 2) * half,
                    col / 4 + (quadrant % 2) * half,
                );
                for br in 0..half {
                    for entry in &mut bv_map[(qr + br) * stride + qc..][..half] {
                        *entry = (*entry & !1) | i64::from(flag);
                    }
                }
            }
        }
    }
}

/// A decided inter CU.
#[derive(Clone, Copy)]
struct InterChoice {
    /// How the CU, or with two prediction units the first of them, is
    /// signalled; never [`InterKind::Skip`] with two.
    kind: InterKind,
    pu: crate::motion::PuMotion,
    /// `merge_idx` ([`InterKind::Skip`] and [`InterKind::Merge`]).
    idx: u8,
    /// `mvp_lX_flag` of each list the CU uses ([`InterKind::Amvp`] only).
    mvp: [u8; 2],
    /// Vector difference against that predictor.
    mvd: [(i32, i32); 2],
    part: PartMode,
    /// The second prediction unit, unless `part` is [`PartMode::Whole`].
    second: PuPart,
    /// `split_transform_flag`: the residual is coded as four transform
    /// units instead of one.
    tu_split: bool,
}

impl InterChoice {
    fn merged(kind: InterKind, pu: crate::motion::PuMotion, idx: u8) -> Self {
        InterChoice {
            kind,
            pu,
            idx,
            mvp: [0; 2],
            mvd: [(0, 0); 2],
            part: PartMode::Whole,
            second: PuPart::NONE,
            tu_split: false,
        }
    }

    /// The prediction units in coding order.
    fn units(&self) -> ([PuPart; 2], usize) {
        let first = PuPart {
            merge: self.kind != InterKind::Amvp,
            pu: self.pu,
            idx: self.idx,
            mvp: self.mvp,
            mvd: self.mvd,
        };
        (
            [first, self.second],
            if self.part == PartMode::Whole { 1 } else { 2 },
        )
    }
}

/// `merge_idx` (§9.3.3): truncated unary with cMax MaxNumMergeCand − 1, the
/// first bin context coded and the rest bypass.
fn encode_merge_idx<W: CabacWriter>(enc: &mut W, ctx: &mut ContextSet, idx: u8) {
    let c_max = crate::motion::MAX_MERGE_CAND as u8 - 1;
    if c_max == 0 {
        return;
    }
    enc.encode_bin(u8::from(idx > 0), &mut ctx.merge_idx);
    for k in 1..c_max {
        if idx < k {
            break;
        }
        enc.encode_bypass(u8::from(idx > k));
    }
}

/// `coding_unit()` of an inter CU (§7.3.8.5), PART_2Nx2N. `nz` / `zz` are
/// [`inter_quantize`]'s results and `any` whether any block has coefficients.
///
/// A merge CU with a residual does not send `rqt_root_cbf` (it is inferred 1;
/// the CU would be skipped otherwise), an AMVP CU does. The transform depth
/// is 0, so the tree is one transform unit.
#[allow(clippy::too_many_arguments)]
fn write_inter_syntax<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    aq: &mut AqCtuState,
    choice: &InterChoice,
    b_slice: bool,
    tbs: &[InterTb],
    nz: &[bool; INTER_TBS],
    zz: &[i16],
    any: bool,
) {
    if choice.kind == InterKind::Skip {
        enc.encode_bin(1, ctx.skip_ctx()); // cu_skip_flag
        encode_merge_idx(enc, ctx, choice.idx);
        return;
    }
    enc.encode_bin(0, ctx.skip_ctx()); // cu_skip_flag
    enc.encode_bin(0, &mut ctx.pred_mode_flag); // MODE_INTER
    // part_mode without asymmetric partitions: 1, 01 or 00.
    match choice.part {
        PartMode::Whole => enc.encode_bin(1, &mut ctx.part_mode[0]),
        PartMode::Horizontal => {
            enc.encode_bin(0, &mut ctx.part_mode[0]);
            enc.encode_bin(1, &mut ctx.part_mode[1]);
        }
        PartMode::Vertical => {
            enc.encode_bin(0, &mut ctx.part_mode[0]);
            enc.encode_bin(0, &mut ctx.part_mode[1]);
        }
    }
    let cu_size = tbs[0].n << usize::from(choice.tu_split);
    let depth = 6 - cu_size.trailing_zeros() as usize;
    let (units, count) = choice.units();
    for unit in &units[..count] {
        if unit.merge {
            enc.encode_bin(1, &mut ctx.merge_flag);
            encode_merge_idx(enc, ctx, unit.idx);
            continue;
        }
        enc.encode_bin(0, &mut ctx.merge_flag);
        if b_slice {
            // inter_pred_idc (§9.3.3.7) of a prediction unit larger than
            // 8×4: PRED_BI or not, with the CU's quadtree depth as context,
            // then which list.
            let bi = unit.pu.is_bi();
            enc.encode_bin(u8::from(bi), &mut ctx.inter_pred_idc[depth]);
            if !bi {
                enc.encode_bin(u8::from(unit.pu.pred[1]), &mut ctx.inter_pred_idc[4]);
            }
        }
        // One active reference per list: no ref_idx_lX. mvd_l1_zero_flag is
        // 0, so list 1 of a bi-predicted unit codes its difference too.
        for list in 0..2 {
            if unit.pu.pred[list] {
                encode_mvd(enc, ctx, unit.mvd[list]);
                enc.encode_bin(unit.mvp[list], &mut ctx.mvp_flag);
            }
        }
    }
    // rqt_root_cbf: absent, and 1, only for a single merged unit.
    if choice.part == PartMode::Whole && choice.kind == InterKind::Merge {
        debug_assert!(any, "a merge CU without residual is a skipped CU");
    } else {
        enc.encode_bin(u8::from(any), &mut ctx.rqt_root_cbf);
        if !any {
            return;
        }
    }
    // transform_tree() at depth 0: split_transform_flag where the stream
    // makes it explicit, cbf_cb (both halves in 4:2:2), then cbf_cr.
    if ctx.inter_transform_flag {
        enc.encode_bin(
            u8::from(choice.tu_split),
            &mut ctx.split_transform_flag[split_transform_context(cu_size)],
        );
    }
    let residual = |enc: &mut W, ctx: &mut ContextSet, i: usize| {
        let tb = &tbs[i];
        encode_residual(
            enc,
            ctx,
            &zz[tb.samples()],
            tb.n.trailing_zeros(),
            tb.comp == 0,
            0,
            true,
        );
    };
    if choice.tu_split {
        // Four transform units (4:2:0 or monochrome). Each has its own
        // chroma blocks, flagged again at depth 1 under a set depth-0 flag —
        // except in an 8×8 CU, whose 4×4 chroma blocks stay whole: they
        // answer to the depth-0 flags and follow the fourth luma block.
        let has_chroma = tbs.len() > 4;
        let own_chroma = tbs.len() == 12;
        let (cb_root, cr_root) = match (has_chroma, own_chroma) {
            (false, _) => (false, false),
            (true, true) => (nz[4..8].contains(&true), nz[8..12].contains(&true)),
            (true, false) => (nz[4], nz[5]),
        };
        if has_chroma {
            encode_cbf_chroma(enc, ctx, cb_root, 0);
            encode_cbf_chroma(enc, ctx, cr_root, 0);
        }
        for i in 0..4 {
            let (cb, cr) = if own_chroma {
                (nz[4 + i], nz[8 + i])
            } else {
                (cb_root, cr_root)
            };
            if own_chroma {
                if cb_root {
                    encode_cbf_chroma(enc, ctx, cb, 1);
                }
                if cr_root {
                    encode_cbf_chroma(enc, ctx, cr, 1);
                }
            }
            encode_cbf_luma(enc, ctx, nz[i], 1);
            if nz[i] || cb || cr {
                encode_cu_qp_delta_if_needed(enc, ctx, aq, true, cb || cr);
            }
            if nz[i] {
                residual(enc, ctx, i);
            }
            if own_chroma {
                if cb {
                    residual(enc, ctx, 4 + i);
                }
                if cr {
                    residual(enc, ctx, 8 + i);
                }
            } else if i == 3 {
                if cb_root {
                    residual(enc, ctx, 4);
                }
                if cr_root {
                    residual(enc, ctx, 5);
                }
            }
        }
        return;
    }
    let mut cbf_chroma = false;
    for (i, _) in tbs.iter().enumerate().skip(1) {
        encode_cbf_chroma(enc, ctx, nz[i], 0);
        cbf_chroma |= nz[i];
    }
    // cbf_luma is inferred 1 at depth 0 of an inter CU without chroma cbf.
    if cbf_chroma {
        encode_cbf_luma(enc, ctx, nz[0], 0);
    }
    encode_cu_qp_delta_if_needed(enc, ctx, aq, true, cbf_chroma);
    for (i, _) in tbs.iter().enumerate().filter(|&(i, _)| nz[i]) {
        residual(enc, ctx, i);
    }
}

/// What a planning trial decided for a CU of a video P or B picture.
#[derive(Clone, Copy)]
enum CuDecision {
    Inter(InterChoice),
    Intra,
}

/// One slot per CU a CTU can hold: four 32×32, sixteen 16×16, sixty-four 8×8.
const DECISION_SLOTS: usize = 4 + 16 + 64;

/// The trial decisions of the CTU being coded, by [`decision_slot`], each with
/// the CU position it was made for. The commit pass codes a CU the way its
/// trial decided instead of searching again; the trial saw the same source
/// and reference, only slightly different contexts and neighbors.
type DecisionCache = [Option<(usize, usize, CuDecision)>; DECISION_SLOTS];

fn decision_slot(row: usize, col: usize, size: usize) -> usize {
    let (r, c) = (row % 64 / size, col % 64 / size);
    match size {
        32 => r * 2 + c,
        16 => 4 + r * 4 + c,
        _ => 20 + r * 8 + c,
    }
}

/// A cached inter decision re-derived against the CU's final neighbors: a
/// merge must still find its motion in the candidate list (possibly under
/// another index), and explicit vectors are re-coded against the current
/// predictors. `None` when the merge motion is no longer a candidate.
fn revalidate_inter(
    mut choice: InterChoice,
    geo: &CuGeometry,
    size: usize,
    strides: PlaneStrides,
    inter: &InterCtx<'_>,
) -> Option<InterChoice> {
    let (row, col) = (geo.lu_row, geo.lu_col);
    let (mut units, count) = choice.units();
    let mut first = None;
    for (index, unit) in units[..count].iter_mut().enumerate() {
        let rect = choice.part.unit(row, col, size, index);
        let no_merge = choice.part.no_merge().filter(|_| index == 1);
        if unit.merge {
            let merge = inter.merge_candidates_unit(strides, row, col, rect, first, no_merge);
            unit.idx = merge.iter().position(|&pu| pu == unit.pu)? as u8;
        } else {
            for list in 0..2 {
                if unit.pu.pred[list] {
                    let mvp = inter.amvp_predictors_unit(strides, row, col, rect, first, list);
                    (unit.mvp[list], unit.mvd[list]) =
                        crate::motion::amvp_coding(unit.pu.mv[list], &mvp);
                }
            }
        }
        first = Some((rect, unit.pu));
    }
    (choice.idx, choice.mvp, choice.mvd) = (units[0].idx, units[0].mvp, units[0].mvd);
    choice.second = units[1];
    Some(choice)
}

/// The best inter coding of a CU found by [`decide_inter`].
#[derive(Clone, Copy)]
struct InterTrial {
    choice: InterChoice,
    /// Rate-distortion cost J = SSE + λ·bits.
    cost: f32,
    /// The best merge candidate predicts the CU so well that no coefficient
    /// survives quantization: it is skipped, and neither a motion search nor
    /// intra prediction is worth trying.
    residual_free: bool,
    /// The buffers used by `commit_inter` still hold this trial's skip
    /// prediction or its quantized residual and reconstruction.
    prepared: bool,
}

/// Bits [`write_inter_syntax`] spends on `choice` from the current contexts.
#[allow(clippy::too_many_arguments)]
fn inter_bits(
    ctx: &ContextSet,
    aq: &AqCtuState,
    choice: &InterChoice,
    b_slice: bool,
    tbs: &[InterTb],
    scratch: &CompressionContext,
    any: bool,
) -> f32 {
    if choice.kind == InterKind::Skip {
        // cu_skip_flag and merge_idx: priced straight from their contexts,
        // without a copy of the whole context set.
        let neighbors = ctx.skip_neighbors;
        let skip = ctx.cu_skip_flag[usize::from(neighbors[0]) + usize::from(neighbors[1])];
        let c_max = crate::motion::MAX_MERGE_CAND as u8 - 1;
        let mut bits = skip.estimated_bits(1);
        if c_max > 0 {
            bits += ctx.merge_idx.estimated_bits(u8::from(choice.idx > 0));
            // The remaining truncated-unary bins are bypass coded.
            bits += f32::from(choice.idx.min(c_max - 1));
        }
        return bits;
    }
    let mut est = CabacEstimator::default();
    let mut trial_ctx = ctx.clone();
    let mut trial_aq = *aq;
    write_inter_syntax(
        &mut est,
        &mut trial_ctx,
        &mut trial_aq,
        choice,
        b_slice,
        tbs,
        &scratch.inter_nz,
        &scratch.inter_zz,
        any,
    );
    est.bits()
}

/// Choose how to code the CU at `geo` as an inter CU: skipped on the best
/// merge candidate, that candidate with a residual, or the vectors a motion
/// search finds, coded explicitly — in a B picture from either list or both,
/// whichever predicts the luma best for its vector bits. Nothing is written;
/// `rec` is used as scratch.
#[allow(clippy::too_many_arguments)]
fn decide_inter(
    ctx: &ContextSet,
    yuv: &Yuv,
    src: &CuSrcPlanes<'_>,
    rec: &mut CuRecPlanes<'_>,
    geo: &CuGeometry,
    par: &CuParams,
    strides: PlaneStrides,
    inter: &InterCtx<'_>,
    aq: &AqCtuState,
    scratch: &mut CompressionContext,
) -> InterTrial {
    let mut best = decide_inter_whole(ctx, yuv, src, rec, geo, par, strides, inter, aq, scratch);
    if best.residual_free {
        return best;
    }
    if best.choice.kind == InterKind::Skip {
        scratch.swap_inter_prediction();
        best.prepared = true;
        return best;
    }
    let (row, col, size) = (geo.lu_row, geo.lu_col, par.lu);
    // Two prediction units, where one did not do: a CU that keeps a
    // residual may hold two motions.
    if inter.shortcuts.two_units && size >= 16 {
        best = decide_inter_two(
            ctx, yuv, src, rec, geo, par, strides, inter, aq, scratch, best,
        );
    }
    // Also compare four transform units against one.
    let formats = par.chroma.is_monochrome() || (strides.sub_w == 2 && strides.sub_h == 2);
    if inter.shortcuts.transform_split && formats {
        // Each winning motion left its prediction in saved_pred. Splitting
        // changes the transform blocks only, so reuse those samples.
        scratch.swap_inter_prediction();
        let mut choice = best.choice;
        choice.tu_split = true;
        let (tbs, count) = inter_tbs(geo, par, strides, true);
        let tbs = &tbs[..count];
        if best.prepared {
            scratch.swap_inter_residuals();
        }
        // Splitting an 8×8 4:2:0 CU changes the luma TUs only. The two
        // chroma TUs still use the same prediction, QP and CABAC contexts.
        let reuse_chroma = size == 8 && tbs.len() == 6 && best.prepared;
        let quant_tbs = if reuse_chroma { &tbs[..4] } else { tbs };
        let mut any = inter_quantize(
            src, geo, par, strides, ctx, scratch, row, col, size, false, quant_tbs,
        );
        if reuse_chroma {
            let samples = tbs[4].offset..tbs[5].samples().end;
            let backup = &scratch.inter_residual_backup;
            if scratch.inter_rec.len() < samples.end {
                scratch.inter_rec.resize(samples.end, 0);
                scratch.inter_zz.resize(samples.end, 0);
            }
            scratch.inter_rec[samples.clone()].copy_from_slice(&backup.rec[samples.clone()]);
            scratch.inter_zz[samples.clone()].copy_from_slice(&backup.zz[samples]);
            scratch.inter_nz[4..6].copy_from_slice(&backup.nz[1..3]);
            any |= backup.nz[1] || backup.nz[2];
        }
        if any {
            store_inter_recon(rec, geo, tbs, scratch);
            let cost = region_sse_plain(yuv, rec.y, rec.cb, rec.cr, strides, row, col, size)
                + par.lambda
                    * inter_bits(ctx, aq, &choice, inter.pics.b_slice(), tbs, scratch, true);
            if cost < best.cost {
                return InterTrial {
                    choice,
                    cost,
                    residual_free: false,
                    prepared: true,
                };
            }
        }
        if best.prepared {
            scratch.swap_inter_residuals();
        }
    }
    best
}

/// [`decide_inter`]'s trial of two prediction units against `best`, the
/// CU as one.
#[allow(clippy::too_many_arguments)]
fn decide_inter_two(
    ctx: &ContextSet,
    yuv: &Yuv,
    src: &CuSrcPlanes<'_>,
    rec: &mut CuRecPlanes<'_>,
    geo: &CuGeometry,
    par: &CuParams,
    strides: PlaneStrides,
    inter: &InterCtx<'_>,
    aq: &AqCtuState,
    scratch: &mut CompressionContext,
    mut best: InterTrial,
) -> InterTrial {
    let size = par.lu;
    let search_lambda = par.lambda.sqrt();
    // The whole trial already packed the source for search and saved the
    // winning prediction. Compare both partitions against its search cost.
    let whole_bits = if best.choice.kind == InterKind::Amvp {
        2.0 + best
            .choice
            .mvd
            .iter()
            .zip(best.choice.pu.pred)
            .filter(|&(_, used)| used)
            .map(|(mvd, _)| mvd_cost(*mvd))
            .sum::<f32>()
    } else {
        1.0 + f32::from(best.choice.idx)
    };
    let whole_cost = crate::motion::block_sad(&scratch.inter_src, &scratch.saved_pred[0], size)
        as f32
        + search_lambda * whole_bits;
    for part in [PartMode::Horizontal, PartMode::Vertical] {
        if let Some(trial) = decide_inter_units(
            ctx,
            yuv,
            src,
            rec,
            geo,
            par,
            strides,
            inter,
            aq,
            scratch,
            part,
            whole_cost,
            best.choice.pu,
            best.prepared,
        ) {
            if trial.cost < best.cost {
                scratch.swap_inter_prediction();
                best = trial;
            } else if best.prepared {
                scratch.swap_inter_residuals();
            }
        }
    }
    best
}

/// Bits of a motion vector difference, roughly: what the search charges.
fn mvd_cost(mvd: (i32, i32)) -> f32 {
    let component = |v: i32| 1.0 + 2.0 * ((v.unsigned_abs() + 1) as f32).log2().floor();
    component(mvd.0) + component(mvd.1)
}

/// Two prediction units by `part` for the CU at `geo`: each takes the merge
/// candidate or the searched vector that predicts its luma best for the
/// bits, and if the two together beat `whole_cost` (the single unit's cost
/// by the same measure) the CU is priced in full. `seed` is the single
/// unit's motion, a place for the searches to start.
#[allow(clippy::too_many_arguments)]
fn decide_inter_units(
    ctx: &ContextSet,
    yuv: &Yuv,
    src: &CuSrcPlanes<'_>,
    rec: &mut CuRecPlanes<'_>,
    geo: &CuGeometry,
    par: &CuParams,
    strides: PlaneStrides,
    inter: &InterCtx<'_>,
    aq: &AqCtuState,
    scratch: &mut CompressionContext,
    part: PartMode,
    whole_cost: f32,
    seed: crate::motion::PuMotion,
    preserve_residuals: bool,
) -> Option<InterTrial> {
    use crate::motion::PuMotion;
    let (row, col, size) = (geo.lu_row, geo.lu_col, par.lu);
    let bit_depth = par.bit_depth.bits();
    let pics = inter.pics;
    let b_slice = pics.b_slice();
    let search_lambda = par.lambda.sqrt();
    let weight = scratch
        .pred_weights
        .filter(|_| !b_slice)
        .map_or(crate::motion::Weight::UNIT, |w| w.luma(bit_depth));
    let mut units = [PuPart::NONE; 2];
    let mut first = None;
    let mut total = 0.0;
    let limit = TWO_UNITS_FROM * whole_cost;
    let mut unit_src = std::mem::take(&mut scratch.unit_src);
    for (index, slot) in units.iter_mut().enumerate() {
        let rect = part.unit(row, col, size, index);
        let (r, c, w, h) = rect;
        unit_src.clear();
        for line in 0..h {
            let at = (r - row + line) * size + (c - col);
            unit_src.extend_from_slice(&scratch.inter_src[at..at + w]);
        }
        let no_merge = part.no_merge().filter(|_| index == 1);
        // The best merge candidate.
        let merge = inter.merge_candidates_unit(strides, row, col, rect, first, no_merge);
        let mut best = (f32::INFINITY, *slot);
        for idx in 0..merge.len() {
            if merge[..idx].contains(&merge[idx]) {
                continue;
            }
            predict_inter_rect(
                pics, r, c, w, h, merge[idx], strides, bit_depth, scratch, false,
            );
            let cost = crate::motion::rect_sad(&unit_src, &scratch.inter_pred_y, w, h) as f32
                + search_lambda * (1.0 + idx as f32);
            if cost < best.0 {
                best = (
                    cost,
                    PuPart {
                        merge: true,
                        pu: merge[idx],
                        idx: idx as u8,
                        mvp: [0; 2],
                        mvd: [(0, 0); 2],
                    },
                );
            }
        }
        // Searched vectors, one per list, and in a B slice both together.
        scratch.inter_pred_y.resize(size * size, 0);
        let mut mvp = [[(0i16, 0i16); 2]; 2];
        let mut found = [((0i16, 0i16), f32::INFINITY); 2];
        for list in 0..pics.lists() {
            mvp[list] = inter.amvp_predictors_unit(strides, row, col, rect, first, list);
            let from = |pu: PuMotion| if pu.pred[list] { pu.mv[list] } else { (0, 0) };
            let hint = inter.motion_hint[list].and_then(|hint| hint.at(r + h / 2, c + w / 2, 0));
            let starts = [
                mvp[list][0],
                mvp[list][1],
                from(merge[0]),
                from(merge[1]),
                from(merge[2]),
                from(seed),
                hint.unwrap_or_default(),
            ];
            let starts = &starts[..6 + usize::from(hint.is_some())];
            found[list] = crate::motion::search_rect(
                crate::motion::RefPlane {
                    data: &pics.list(list).y,
                    width: strides.w,
                    height: strides.h,
                },
                &unit_src,
                c,
                r,
                w,
                h,
                bit_depth,
                weight,
                starts,
                &mvp[list],
                search_lambda,
                &mut scratch.inter_pred_y,
                &mut scratch.interp,
            );
        }
        let mut pu = PuMotion::uni(0, found[0].0);
        let mut search_cost = found[0].1;
        if b_slice {
            let single = usize::from(found[1].1 < found[0].1);
            let bi = PuMotion::bi(found[0].0, found[1].0);
            predict_inter_rect(pics, r, c, w, h, bi, strides, bit_depth, scratch, false);
            let bi_sad = crate::motion::rect_sad(&unit_src, &scratch.inter_pred_y, w, h);
            let bi_bits = crate::motion::mvd_bits(found[0].0, &mvp[0])
                + crate::motion::mvd_bits(found[1].0, &mvp[1]);
            let bi_cost = bi_sad as f32 + search_lambda * bi_bits as f32;
            (pu, search_cost) = if bi_cost < found[single].1 + search_lambda {
                (bi, bi_cost)
            } else {
                (
                    PuMotion::uni(single, found[single].0),
                    found[single].1 + search_lambda,
                )
            };
        }
        // merge_flag and mvp flags on top of the vector difference.
        search_cost += 2.0 * search_lambda;
        if search_cost < best.0 && !merge.contains(&pu) {
            let mut unit = PuPart {
                merge: false,
                pu,
                idx: 0,
                mvp: [0; 2],
                mvd: [(0, 0); 2],
            };
            for list in 0..2 {
                if pu.pred[list] {
                    (unit.mvp[list], unit.mvd[list]) =
                        crate::motion::amvp_coding(pu.mv[list], &mvp[list]);
                }
            }
            best = (search_cost, unit);
        }
        *slot = best.1;
        total += best.0;
        // The other unit's cost can only add to this total.
        if total >= limit {
            scratch.unit_src = unit_src;
            return None;
        }
        first = Some((rect, best.1.pu));
    }
    scratch.unit_src = unit_src;
    // The same motion twice is the single unit over again.
    if units[0].pu == units[1].pu {
        return None;
    }
    let choice = InterChoice {
        kind: if units[0].merge {
            InterKind::Merge
        } else {
            InterKind::Amvp
        },
        pu: units[0].pu,
        idx: units[0].idx,
        mvp: units[0].mvp,
        mvd: units[0].mvd,
        part,
        second: units[1],
        tu_split: false,
    };
    let (tbs, count) = inter_tbs(geo, par, strides, false);
    let tbs = &tbs[..count];
    predict_inter_units(
        pics,
        row,
        col,
        size,
        part,
        [units[0].pu, units[1].pu],
        strides,
        bit_depth,
        scratch,
    );
    if preserve_residuals {
        scratch.swap_inter_residuals();
    }
    let any = inter_quantize(
        src, geo, par, strides, ctx, scratch, row, col, size, false, tbs,
    );
    if any {
        store_inter_recon(rec, geo, tbs, scratch);
    } else {
        store_inter_prediction(rec, geo, size, strides, scratch);
    }
    let cost = region_sse_plain(yuv, rec.y, rec.cb, rec.cr, strides, row, col, size)
        + par.lambda * inter_bits(ctx, aq, &choice, b_slice, tbs, scratch, any);
    Some(InterTrial {
        choice,
        cost,
        residual_free: false,
        prepared: any,
    })
}

/// Two prediction units are priced in full when their search cost is below
/// this share of the single unit's. Ten clips with B pictures, against no
/// two-unit CUs: 1.0 / 0.95 / 0.9 / 0.8 gave −0.7 / −0.5 / −0.7 / −0.3%
/// bitrate at equal VMAF and −0.9 / −0.8 / −0.5 / −0.3% at equal PSNR. The
/// searches are the cost (5–13% of single-thread time), not this pricing:
/// 0.9 saves only another 1–3%.
const TWO_UNITS_FROM: f32 = 1.0;

/// [`decide_inter`] with the CU as a single prediction unit. Leave the
/// winning prediction in `saved_pred`, except for an immediate residual-free
/// skip, which is ready for commit in `inter_pred_*`.
#[allow(clippy::too_many_arguments)]
fn decide_inter_whole(
    ctx: &ContextSet,
    yuv: &Yuv,
    src: &CuSrcPlanes<'_>,
    rec: &mut CuRecPlanes<'_>,
    geo: &CuGeometry,
    par: &CuParams,
    strides: PlaneStrides,
    inter: &InterCtx<'_>,
    aq: &AqCtuState,
    scratch: &mut CompressionContext,
) -> InterTrial {
    use crate::motion::PuMotion;
    let (row, col, size) = (geo.lu_row, geo.lu_col, par.lu);
    let bit_depth = par.bit_depth.bits();
    let pics = inter.pics;
    let b_slice = pics.b_slice();
    let merge = inter.merge_candidates(strides, row, col, size);
    let (tbs, count) = inter_tbs(geo, par, strides, false);
    let tbs = &tbs[..count];
    let sse = |rec: &CuRecPlanes<'_>| {
        region_sse_plain(yuv, rec.y, rec.cb, rec.cr, strides, row, col, size)
    };

    // Skip on each distinct merge candidate.
    let mut skip = (f32::INFINITY, 0u8);
    for idx in 0..merge.len() {
        if merge[..idx].contains(&merge[idx]) {
            continue;
        }
        predict_inter(
            pics, row, col, size, merge[idx], strides, bit_depth, scratch,
        );
        store_inter_prediction(rec, geo, size, strides, scratch);
        let choice = InterChoice::merged(InterKind::Skip, merge[idx], idx as u8);
        let cost =
            sse(rec) + par.lambda * inter_bits(ctx, aq, &choice, b_slice, tbs, scratch, false);
        if cost < skip.0 {
            scratch.swap_inter_prediction();
            skip = (cost, idx as u8);
        }
    }
    let merge_pu = merge[usize::from(skip.1)];
    let mut best = InterTrial {
        choice: InterChoice::merged(InterKind::Skip, merge_pu, skip.1),
        cost: skip.0,
        residual_free: false,
        prepared: false,
    };

    // Price the residual on the same samples that won the skip trial.
    scratch.swap_inter_prediction();
    if inter_quantize(
        src, geo, par, strides, ctx, scratch, row, col, size, false, tbs,
    ) {
        store_inter_recon(rec, geo, tbs, scratch);
        let choice = InterChoice {
            kind: InterKind::Merge,
            ..best.choice
        };
        let cost =
            sse(rec) + par.lambda * inter_bits(ctx, aq, &choice, b_slice, tbs, scratch, true);
        if cost < best.cost {
            best.choice = choice;
            best.cost = cost;
            best.prepared = true;
        }
    } else if !inter.search_despite_skip(row, col, size) {
        best.residual_free = true;
        best.prepared = true;
        return best;
    }

    // Searched vectors, one per list.
    scratch.inter_src.resize(size * size, 0);
    extract_block_dyn_into(
        src.y,
        src.src_yw,
        geo.src_yh,
        row,
        col,
        size,
        &mut scratch.inter_src,
    );
    let search_lambda = par.lambda.sqrt();
    // Save the merge threshold while its luma prediction is still in scratch.
    let search_limit = (inter.shortcuts.search_share > 0.0).then(|| {
        let sad = crate::motion::block_sad(&scratch.inter_src, &scratch.inter_pred_y, size);
        inter.shortcuts.search_share * sad as f32
    });
    // Search overwrites the working prediction. Keep the incumbent's
    // samples for skip, two-unit comparison and transform splitting.
    scratch.swap_inter_prediction();
    // Even a perfect prediction costs at least one MVD bit per coordinate.
    if search_limit.is_some_and(|limit| 2.0 * search_lambda >= limit) {
        return best;
    }
    scratch.inter_pred_y.resize(size * size, 0);
    let mut mvp = [[(0i16, 0i16); 2]; 2];
    let mut found = [((0i16, 0i16), f32::INFINITY); 2];
    for list in 0..pics.lists() {
        mvp[list] = inter.amvp_predictors(strides, row, col, size, list);
        let from_merge = |pu: PuMotion| if pu.pred[list] { pu.mv[list] } else { (0, 0) };
        let hint = inter.motion_hint[list].and_then(|hint| hint.at(row, col, size));
        let starts = [
            mvp[list][0],
            mvp[list][1],
            from_merge(merge[0]),
            from_merge(merge[1]),
            from_merge(merge[2]),
            hint.unwrap_or_default(),
        ];
        let starts = &starts[..5 + usize::from(hint.is_some())];
        found[list] = crate::motion::search(
            crate::motion::RefPlane {
                data: &pics.list(list).y,
                width: strides.w,
                height: strides.h,
            },
            &scratch.inter_src,
            col,
            row,
            size,
            bit_depth,
            scratch
                .pred_weights
                .filter(|_| !b_slice)
                .map_or(crate::motion::Weight::UNIT, |w| w.luma(bit_depth)),
            starts,
            &mvp[list],
            search_lambda,
            &mut scratch.inter_pred_y,
            &mut scratch.interp,
        );
    }
    // In a B slice, either list or both: whichever predicts the luma best
    // for its vector bits, as the search ranks vectors (a single list costs
    // one more bin). Only that one is priced in full; pricing the runner-up
    // or all three as well measured +0.05% / +0.15% bitrate for 5 to 10%
    // more time.
    let mut pu = PuMotion::uni(0, found[0].0);
    let mut search_cost = found[0].1;
    if b_slice {
        let single = usize::from(found[1].1 < found[0].1);
        let bi = PuMotion::bi(found[0].0, found[1].0);
        predict_inter_planes(pics, row, col, size, bi, strides, bit_depth, scratch, false);
        let bi_sad = crate::motion::block_sad(&scratch.inter_src, &scratch.inter_pred_y, size);
        let bi_bits = crate::motion::mvd_bits(found[0].0, &mvp[0])
            + crate::motion::mvd_bits(found[1].0, &mvp[1]);
        let bi_cost = bi_sad as f32 + search_lambda * bi_bits as f32;
        (pu, search_cost) = if bi_cost < found[single].1 + search_lambda {
            (bi, bi_cost)
        } else {
            (PuMotion::uni(single, found[single].0), found[single].1)
        };
    }
    // Unless a merge candidate already is that motion.
    if merge.contains(&pu) {
        return best;
    }
    // Or the search found nothing clearly better than the merge candidate,
    // which costs no vector bits.
    if search_limit.is_some_and(|limit| search_cost >= limit) {
        return best;
    }
    let mut choice = InterChoice {
        kind: InterKind::Amvp,
        pu,
        idx: 0,
        mvp: [0; 2],
        mvd: [(0, 0); 2],
        part: PartMode::Whole,
        second: PuPart::NONE,
        tu_split: false,
    };
    for list in 0..2 {
        if pu.pred[list] {
            (choice.mvp[list], choice.mvd[list]) =
                crate::motion::amvp_coding(pu.mv[list], &mvp[list]);
        }
    }
    predict_inter(pics, row, col, size, pu, strides, bit_depth, scratch);
    if best.prepared {
        scratch.swap_inter_residuals();
    }
    let any = inter_quantize(
        src, geo, par, strides, ctx, scratch, row, col, size, false, tbs,
    );
    if any {
        store_inter_recon(rec, geo, tbs, scratch);
    } else {
        store_inter_prediction(rec, geo, size, strides, scratch);
    }
    let cost = sse(rec) + par.lambda * inter_bits(ctx, aq, &choice, b_slice, tbs, scratch, any);
    if cost < best.cost {
        scratch.swap_inter_prediction();
        best.choice = choice;
        best.cost = cost;
        best.prepared = any;
    } else if best.prepared {
        scratch.swap_inter_residuals();
    }
    best
}

/// Code the CU at `geo` as [`decide_inter`] chose: write its syntax and its
/// reconstruction. Returns the CU's motion field entry.
#[allow(clippy::too_many_arguments)]
fn commit_inter<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    src: &CuSrcPlanes<'_>,
    rec: &mut CuRecPlanes<'_>,
    geo: &CuGeometry,
    par: &CuParams,
    strides: PlaneStrides,
    pics: RefPics<'_>,
    aq: &mut AqCtuState,
    scratch: &mut CompressionContext,
    mut choice: InterChoice,
    prepared: bool,
) -> CuMotion {
    let (row, col, size) = (geo.lu_row, geo.lu_col, par.lu);
    let (tbs, count) = inter_tbs(geo, par, strides, choice.tu_split);
    let tbs = &tbs[..count];
    let any = if prepared {
        choice.kind != InterKind::Skip
    } else {
        predict_inter_units(
            pics,
            row,
            col,
            size,
            choice.part,
            [choice.pu, choice.second.pu],
            strides,
            par.bit_depth.bits(),
            scratch,
        );
        choice.kind != InterKind::Skip
            && inter_quantize(
                src, geo, par, strides, ctx, scratch, row, col, size, false, tbs,
            )
    };
    if any {
        store_inter_recon(rec, geo, tbs, scratch);
    } else {
        store_inter_prediction(rec, geo, size, strides, scratch);
        if choice.kind == InterKind::Merge && choice.part == PartMode::Whole {
            // The trial found coefficients from these very contexts, so this
            // cannot happen; a skip on the same candidate is the same CU.
            choice.kind = InterKind::Skip;
        }
    }
    write_inter_syntax(
        enc,
        ctx,
        aq,
        &choice,
        pics.b_slice(),
        tbs,
        &scratch.inter_nz,
        &scratch.inter_zz,
        any,
    );
    let luma_cbf = any && scratch.inter_nz[0];
    let entry = |pu: crate::motion::PuMotion| {
        crate::motion::Motion {
            pu,
            skip: choice.kind == InterKind::Skip,
            luma_cbf,
        }
        .pack()
    };
    CuMotion {
        first: entry(choice.pu),
        second: (choice.part != PartMode::Whole).then(|| (choice.part, entry(choice.second.pu))),
        cbf: choice
            .tu_split
            .then(|| std::array::from_fn(|quadrant| any && scratch.inter_nz[quadrant])),
    }
}

/// Stream-wide choices of a video encode. The parameter sets carry them, so
/// they are fixed by the first picture and held for the whole stream.
#[cfg(feature = "video")]
pub(crate) struct VideoStream {
    seq: SeqInfo,
    quality: u8,
    qp: u8,
    cqo: i8,
    tools: PictureTools,
    sps_implicit_rdpcm: bool,
    wpp: bool,
    threads: usize,
    sao: bool,
    effort: crate::Speed,
    persistent_rice: bool,
    /// Scale of the activity-based QP offsets (see
    /// [`crate::video::VideoConfig::aq_strength`]).
    pub(crate) aq_strength: f32,
}

#[cfg(feature = "video")]
impl VideoStream {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        first: &Yuv,
        quality: u8,
        sao: bool,
        effort: crate::Speed,
        wpp: bool,
        threads: usize,
        persistent_rice: bool,
        seq: SeqInfo,
        b_pictures: bool,
    ) -> Self {
        let qp = quality_to_qp(quality);
        let transform_skip = transform_skip_for(first, qp, false);
        let (ts_context, ts_rotation, lossy_rdpcm) =
            rext_residual_tools(first.chroma, false, transform_skip, false, false);
        let tools = PictureTools {
            transform_skip,
            // Cross-component prediction has never been combined with P-slice
            // CU syntax (the IntraBC path excludes it too).
            cross_component: cross_component_enabled(first.chroma, false, false, true),
            scaling: crate::scaling::lists_for_qp(qp),
            transquant_bypass: false,
            ts_context,
            ts_rotation,
            lossy_rdpcm,
            // The inter CU coder does not write cu_chroma_qp_offset.
            chroma_qp_list: false,
            weighted_pred: true,
            inter_transform_flag: true,
            cabac_init_present: b_pictures,
        };
        VideoStream {
            seq,
            quality,
            qp,
            cqo: adaptive_chroma_qp_offset(first, first.chroma, false),
            tools,
            sps_implicit_rdpcm: lossy_rdpcm,
            // WPP needs at least two CTU columns to form a wavefront.
            wpp: wpp && (first.width as usize).div_ceil(64) >= 2,
            threads,
            sao,
            effort,
            persistent_rice,
            aq_strength: 1.0,
        }
    }

    /// VPS, SPS and PPS for the stream.
    pub(crate) fn parameter_sets(
        &self,
        yuv: &Yuv,
        color: Option<&crate::color::Cicp>,
    ) -> [Nalu; 3] {
        [
            build_vps_seq(
                yuv.width,
                yuv.height,
                yuv.chroma,
                yuv.bit_depth,
                self.sps_implicit_rdpcm,
                false,
                false,
                &self.seq,
            ),
            build_sps_seq(
                yuv.width,
                yuv.height,
                yuv.chroma,
                yuv.bit_depth,
                color,
                false,
                false,
                self.sps_implicit_rdpcm,
                self.persistent_rice,
                self.tools,
                &self.seq,
            ),
            build_pps_tiled(self.qp, false, self.wpp, 1, 1, self.cqo, false, self.tools),
        ]
    }

    /// Code one picture: an IDR, or with `inter` a P or B picture predicted
    /// from its references, at the stream's QP plus `qp_offset`. With `sao`, SAO
    /// is tried and kept if its offsets pay for their syntax in this picture;
    /// without, it is not tried. `qp_hint` adjusts the picture's adaptive
    /// quantization block by block. `recon` receives the reconstruction a
    /// decoder produces.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_picture(
        &self,
        yuv: &Yuv,
        inter: Option<&InterPic<'_>>,
        pool: &crate::pool::ThreadPool,
        recon: &mut ReconFrame,
        qp_offset: i8,
        sao: bool,
        qp_hint: Option<QpHint<'_>>,
    ) -> Result<Nalu, EncodeError> {
        // The picture's activity AQ map with the lookahead's deltas folded
        // in, one offset per quantization group.
        let qp = biased_qp(self.quality, qp_offset);
        let strength = self.aq_strength.clamp(0.0, 2.0);
        let aq_map = (activity_aq_enabled(qp, false) && (qp_hint.is_some() || strength != 1.0))
            .then(|| {
                use crate::aq::{MAX_AQ_OFFSET, QG_SIZE, QGS_PER_CTU, qg_z};
                let ctus_x = (yuv.width as usize).div_ceil(64);
                let ctus_y = (yuv.height as usize).div_ceil(64);
                let mut map = activity_qp_offsets(yuv, ctus_x, ctus_y, qp, false);
                if strength != 1.0 {
                    for offset in &mut map {
                        *offset = (f32::from(*offset) * strength)
                            .round()
                            .clamp(-f32::from(MAX_AQ_OFFSET), f32::from(MAX_AQ_OFFSET))
                            as i8;
                    }
                }
                let Some(hint) = qp_hint else {
                    return map;
                };
                let rows = hint.deltas.len().checked_div(hint.stride).unwrap_or(0);
                for (index, offset) in map.iter_mut().enumerate() {
                    let (ctu, z) = (index / QGS_PER_CTU, index % QGS_PER_CTU);
                    let side = 64 / QG_SIZE;
                    let Some((qr, qc)) = (0..side)
                        .flat_map(|r| (0..side).map(move |c| (r, c)))
                        .find(|&(r, c)| qg_z(r, c) == z)
                    else {
                        continue;
                    };
                    let (row, col) = (
                        (ctu / ctus_x) * 64 + qr * QG_SIZE,
                        (ctu % ctus_x) * 64 + qc * QG_SIZE,
                    );
                    // Mean delta of the hint blocks under this group.
                    let (mut sum, mut count) = (0i32, 0i32);
                    for by in row / 16..(row + QG_SIZE) / 16 {
                        for bx in col / 16..(col + QG_SIZE) / 16 {
                            if by < rows && bx < hint.stride {
                                sum += i32::from(hint.deltas[by * hint.stride + bx]);
                                count += 1;
                            }
                        }
                    }
                    if count > 0 {
                        let delta = (sum as f32 / count as f32).round() as i32;
                        *offset = (i32::from(*offset) + delta)
                            .clamp(-i32::from(MAX_AQ_OFFSET), i32::from(MAX_AQ_OFFSET))
                            as i8;
                    }
                }
                map
            });
        build_idr_slice(
            yuv,
            yuv.width,
            yuv.height,
            self.quality,
            false,
            ParallelPlan {
                wpp: self.wpp,
                threads: self.threads,
                tile_cols: 1,
                tile_rows: 1,
                pool,
            },
            self.sao && sao,
            self.effort,
            aq_map.as_deref(),
            qp_offset,
            self.cqo,
            false,
            false,
            false,
            self.persistent_rice,
            self.tools,
            inter,
            Some(recon),
            true,
        )
    }
}

/// Coded substreams of one region. The reconstruction stays inside the
/// leased [`crate::coder_scratch::CoderScratch`] the region was coded with
/// (the deblocked/SAO recon is read from there when needed); test builds also
/// carry owned copies for assertions.
struct RegionOutput {
    substreams: Vec<Vec<u8>>,
    /// Per-substream bin traces; empty unless the pass was asked to trace.
    traces: Vec<Vec<u16>>,
    #[cfg(test)]
    y: Vec<u16>,
    #[cfg(test)]
    cb: Vec<u16>,
    #[cfg(test)]
    cr: Vec<u16>,
    #[cfg(test)]
    unfiltered_y: Vec<u16>,
}

#[inline]
fn fill_cu_qp(map: &mut [u8], stride: usize, row: usize, col: usize, size: usize, qp: u8) {
    if map.is_empty() {
        return;
    }
    let row0 = row / 4;
    let col0 = col / 4;
    let side = size / 4;
    for grid_row in row0..row0 + side {
        map[grid_row * stride + col0..grid_row * stride + col0 + side].fill(qp);
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_region_pass(
    yuv: &Yuv,
    width: u32,
    height: u32,
    qp: u8,
    lossless: bool,
    wpp: bool,
    threads: usize,
    is_last_region: bool,
    pool: &crate::pool::ThreadPool,
    sao_params: Option<&[crate::sao::SaoCtu]>,
    aq_offsets: &[i8],
    chroma_qg: &[i8],
    sao_enabled: bool,
    cqo: i8,
    scc: bool,
    ibc: bool,
    ws: &mut crate::coder_scratch::CoderScratch,
    trace: bool,
    inter: Option<InterRef<'_>>,
) -> RegionOutput {
    use crate::coder_scratch::fill_resize;
    // A picture predicted from another one is a P slice as well. From here on
    // `ibc` means "P-slice CU syntax"; only the hash search stays IntraBC's.
    let ibc_search = ibc;
    let ibc = ibc || inter.is_some();
    let sub_w = yuv.chroma.sub_w();
    let sub_h = yuv.chroma.sub_h();
    // Planes are exactly the coded picture; nothing beyond it is coded or read.
    let w = coded_dim(width) as usize;
    let h = coded_dim(height) as usize;
    let cw = w / sub_w;
    let ch = h / sub_h;
    let src_yw = yuv.width as usize;
    let src_yh = yuv.height as usize;
    let src_cw = (yuv.width as usize).div_ceil(sub_w);
    let src_ch = (yuv.height as usize).div_ceil(sub_h);
    let lambda = intra_lambda(qp, yuv.bit_depth.bits());
    let cu_stride = w / 8;
    let mode_stride = w / 4;
    let crate::coder_scratch::CoderScratch {
        cc: scratch,
        rec_y,
        rec_cb,
        rec_cr,
        cu_depth,
        mode_map,
        edge_v,
        edge_h,
        bv_map,
        qp_map,
        ..
    } = ws;
    fill_resize(cu_depth, (w / 8) * (h / 8), 0u8);
    fill_resize(mode_map, (w / 4) * (h / 4), 0u8);
    fill_resize(edge_v, (w / 4) * (h / 4), 0u8);
    fill_resize(edge_h, (w / 4) * (h / 4), 0u8);
    fill_resize(bv_map, (w / 4) * (h / 4), crate::ibc::BV_INTRA);
    pad_plane_into(rec_y, &yuv.y, src_yw, src_yh, w, h);
    if yuv.chroma.is_monochrome() {
        rec_cb.clear();
        rec_cr.clear();
    } else {
        pad_plane_into(rec_cb, &yuv.cb, src_cw, src_ch, cw, ch);
        pad_plane_into(rec_cr, &yuv.cr, src_cw, src_ch, cw, ch);
    }
    let ctus_x = w.div_ceil(64);
    let ctus_y = h.div_ceil(64);
    // The SPS profile / range-extension signalling and the residual coder must
    // agree on this; it was resolved once per encode and stored on the scratch.
    let implicit_rdpcm = scratch.implicit_rdpcm;
    let persistent_rice = scratch.persistent_rice;
    let tools = scratch.tools;
    // IntraBC searches by source-block hash. Screen content repeats at
    // arbitrary distances, so a windowed motion search would miss nearly all of
    // it; hashing the source once per region turns the search into a lookup
    // that reaches the entire already-coded area.
    let ibc_table = ibc_search.then(|| crate::ibc::HashTable::build(&yuv.y, src_yw, src_yh));
    let ibc_hash = ibc_table.as_ref();
    // QpY on the 4x4 grid, used by the normative deblocking thresholds after
    // every CTU's delta has either been coded or inferred from its predictor.
    if aq_offsets.is_empty() {
        qp_map.clear();
    } else {
        fill_resize(qp_map, mode_stride * (h / 4), qp);
    }
    let strides = PlaneStrides {
        w,
        h,
        src_yw,
        src_yh,
        cw,
        src_cw,
        src_ch,
        sub_w,
        sub_h,
    };

    let mut traces: Vec<Vec<u16>> = Vec::new();
    let substreams = if !wpp {
        let mut cab = CabacEncoder::with_trace(trace);
        let mut ctx = init_context_set(qp, yuv, implicit_rdpcm, persistent_rice, ibc, tools);
        let mut ictx = init_intra_contexts(qp, ibc);
        // The palette predictor is reset at the start of every slice segment
        // (and therefore every tile) alongside the context variables.
        scratch
            .palette_pred
            .reset(if yuv.chroma.is_monochrome() { 1 } else { 3 });
        let mut aq_predictor = qp;
        for ctu_row in 0..ctus_y {
            for ctu_col in 0..ctus_x {
                let resolved_qp = code_one_ctu(
                    Entropy {
                        enc: &mut cab,
                        ctx: &mut ctx,
                        ictx: &mut ictx,
                    },
                    yuv,
                    CtuRecState {
                        rec_y: &mut *rec_y,
                        rec_cb: &mut *rec_cb,
                        rec_cr: &mut *rec_cr,
                        mode_map: &mut *mode_map,
                        cu_depth: &mut *cu_depth,
                        edge_v: &mut *edge_v,
                        edge_h: &mut *edge_h,
                        bv_map: &mut *bv_map,
                        qp_map: &mut *qp_map,
                        cu_stride,
                        mode_stride,
                    },
                    scratch,
                    strides,
                    SliceCoding {
                        qp,
                        cqo,
                        lambda,
                        lossless,
                        scc,
                        ibc,
                    },
                    ctu_row,
                    ctu_col,
                    aq_predictor,
                    aq_offsets,
                    chroma_qg,
                    sao_params,
                    sao_enabled,
                    ibc_hash,
                    inter,
                );
                aq_predictor = resolved_qp;
                let last = is_last_region && ctu_row == ctus_y - 1 && ctu_col == ctus_x - 1;
                cab.encode_terminate(last as u8); // end_of_slice_segment_flag
            }
        }
        if !is_last_region {
            cab.encode_terminate(1); // end_of_subset_one_bit closing this tile
        }
        let (bytes, bins) = cab.finish_with_trace();
        traces.push(bins);
        vec![bytes]
    } else if threads > 1 && ctus_y > 1 {
        let (rows, row_traces) = encode_wpp_parallel(
            yuv,
            CtuRecState {
                rec_y: &mut *rec_y,
                rec_cb: &mut *rec_cb,
                rec_cr: &mut *rec_cr,
                mode_map: &mut *mode_map,
                cu_depth: &mut *cu_depth,
                edge_v: &mut *edge_v,
                edge_h: &mut *edge_h,
                bv_map: &mut *bv_map,
                qp_map: &mut *qp_map,
                cu_stride,
                mode_stride,
            },
            strides,
            SliceCoding {
                qp,
                cqo,
                lambda,
                lossless,
                scc,
                ibc,
            },
            ctus_x,
            ctus_y,
            threads,
            is_last_region,
            pool,
            sao_params,
            aq_offsets,
            chroma_qg,
            sao_enabled,
            trace,
            scratch.rdoq_in_loop,
            scratch.rdoq.rd_sign_hiding,
            scratch.implicit_rdpcm,
            scratch.persistent_rice,
            scratch.tools,
            ibc_hash,
            inter,
        );
        traces = row_traces;
        rows
    } else {
        let mut substreams: Vec<Vec<u8>> = Vec::with_capacity(ctus_y);
        let mut prev_sync: Option<(
            ContextSet,
            IntraModeContexts,
            crate::palette::PalettePredictor,
        )> = None;
        let palette_comps = if yuv.chroma.is_monochrome() { 1 } else { 3 };
        for ctu_row in 0..ctus_y {
            let mut cab = CabacEncoder::with_trace(trace);
            let (mut ctx, mut ictx, palette_pred) = prev_sync.take().unwrap_or_else(|| {
                let mut pred = crate::palette::PalettePredictor::default();
                pred.reset(palette_comps);
                (
                    init_context_set(qp, yuv, implicit_rdpcm, persistent_rice, ibc, tools),
                    init_intra_contexts(qp, ibc),
                    pred,
                )
            });
            scratch.palette_pred = palette_pred;
            let mut this_sync = None;
            // The sequential WPP fallback obeys the same row-start QP reset as
            // the parallel path.
            let mut aq_predictor = qp;
            for ctu_col in 0..ctus_x {
                let resolved_qp = code_one_ctu(
                    Entropy {
                        enc: &mut cab,
                        ctx: &mut ctx,
                        ictx: &mut ictx,
                    },
                    yuv,
                    CtuRecState {
                        rec_y: &mut *rec_y,
                        rec_cb: &mut *rec_cb,
                        rec_cr: &mut *rec_cr,
                        mode_map: &mut *mode_map,
                        cu_depth: &mut *cu_depth,
                        edge_v: &mut *edge_v,
                        edge_h: &mut *edge_h,
                        bv_map: &mut *bv_map,
                        qp_map: &mut *qp_map,
                        cu_stride,
                        mode_stride,
                    },
                    scratch,
                    strides,
                    SliceCoding {
                        qp,
                        cqo,
                        lambda,
                        lossless,
                        scc,
                        ibc,
                    },
                    ctu_row,
                    ctu_col,
                    aq_predictor,
                    aq_offsets,
                    chroma_qg,
                    sao_params,
                    sao_enabled,
                    ibc_hash,
                    inter,
                );
                aq_predictor = resolved_qp;
                if ctu_col == 1 {
                    this_sync = Some((ctx.clone(), ictx.clone(), scratch.palette_pred.clone()));
                }
                let last = is_last_region && ctu_row == ctus_y - 1 && ctu_col == ctus_x - 1;
                cab.encode_terminate(last as u8); // end_of_slice_segment_flag
            }
            if ctu_row < ctus_y - 1 {
                cab.encode_terminate(1); // end_of_subset → carry WPP sync to next row
                prev_sync = this_sync;
            } else if !is_last_region {
                cab.encode_terminate(1); // end_of_subset closing this tile
            }
            let (bytes, bins) = cab.finish_with_trace();
            traces.push(bins);
            substreams.push(bytes);
        }
        substreams
    };

    #[cfg(test)]
    let unfiltered_y = rec_y.clone();

    // In-loop filters run after the complete region has been reconstructed.
    // Using filtered pixels for intra prediction would be non-conformant. Every
    // lossless CU is transquant-bypass, whose samples are exempt from filtering.
    if !lossless {
        if qp_map.is_empty() {
            crate::deblock::deblock(
                &mut *rec_y,
                w,
                h,
                &mut *rec_cb,
                &mut *rec_cr,
                cw,
                ch,
                qp,
                yuv.bit_depth,
                yuv.chroma,
                cqo,
                &*edge_v,
                &*edge_h,
            );
        } else {
            crate::deblock::deblock_with_qp_map(
                &mut *rec_y,
                w,
                h,
                &mut *rec_cb,
                &mut *rec_cr,
                cw,
                ch,
                qp,
                yuv.bit_depth,
                yuv.chroma,
                cqo,
                &*edge_v,
                &*edge_h,
                &*qp_map,
                mode_stride,
            );
        }
    }
    RegionOutput {
        substreams,
        traces,
        #[cfg(test)]
        y: rec_y.clone(),
        #[cfg(test)]
        cb: rec_cb.clone(),
        #[cfg(test)]
        cr: rec_cr.clone(),
        #[cfg(test)]
        unfiltered_y,
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_region_substreams(
    yuv: &Yuv,
    width: u32,
    height: u32,
    qp: u8,
    lossless: bool,
    wpp: bool,
    threads: usize,
    is_last_region: bool,
    pool: &crate::pool::ThreadPool,
    sao_enabled: bool,
    effort: crate::Speed,
    aq_override: Option<&[i8]>,
    cqo: i8,
    scc: bool,
    ibc: bool,
    implicit_rdpcm: bool,
    persistent_rice: bool,
    tools: PictureTools,
    // Reference picture: codes the region as a P slice.
    inter: Option<InterRef<'_>>,
    // Receives the final (deblocked, SAO-filtered) reconstruction.
    recon_out: Option<&mut ReconFrame>,
    // `Some`: SAO may be dropped from the region when its offsets do not pay
    // for their syntax; set to whether it was kept. The caller's slice header
    // must follow. `None`: SAO syntax is always written when enabled.
    mut sao_choice: Option<&mut bool>,
) -> RegionOutput {
    let mut ws = crate::coder_scratch::lease();
    ws.cc.rdoq_in_loop = effort.rdoq_in_loop();
    ws.cc.rdoq.rd_sign_hiding =
        effort.rd_sign_hiding() && !inter.is_some_and(|inter| inter.shortcuts.plain_sign_hiding);
    ws.cc.intra_exact_candidates = inter.map_or(LUMA_EXACT_RD_CANDIDATES, |inter| {
        inter.shortcuts.intra_candidates
    });
    ws.cc.implicit_rdpcm = implicit_rdpcm;
    ws.cc.persistent_rice = persistent_rice;
    ws.cc.tools = tools;
    // AQ analysis is source-only and identical for the SAO analysis/commit
    // passes. Compute it once here and share the compact per-QG offset table —
    // unless the caller supplies one sliced from the full picture this region
    // is a tile/grid cell of (local normalization would mis-allocate rate
    // across cells; see `encode_intra_opts`).
    let ctus_x = (width as usize).div_ceil(64);
    let ctus_y = (height as usize).div_ceil(64);
    let computed_offsets;
    let aq_offsets: &[i8] = if let Some(map) = aq_override {
        map
    } else if activity_aq_enabled(qp, lossless) {
        computed_offsets = activity_qp_offsets(yuv, ctus_x, ctus_y, qp, false);
        &computed_offsets
    } else {
        &[]
    };
    // Per-group chroma QP offsets (RExt list): an absolute rule, so every
    // region — grid cells included — derives its own from its source.
    let computed_chroma;
    let chroma_qg: &[i8] = match CHROMA_QP_LIST_RULE {
        Some((saturation, strength)) if tools.chroma_qp_list && !aq_offsets.is_empty() => {
            computed_chroma = if saturation {
                crate::aq::chroma_qp_offsets_saturation(yuv, ctus_x, ctus_y, strength)
            } else {
                crate::aq::chroma_qp_offsets(yuv, ctus_x, ctus_y, strength)
            };
            &computed_chroma
        }
        _ => &[],
    };
    if lossless || !sao_enabled {
        let output = encode_region_pass(
            yuv,
            width,
            height,
            qp,
            lossless,
            wpp,
            threads,
            is_last_region,
            pool,
            None,
            aq_offsets,
            chroma_qg,
            false,
            cqo,
            scc,
            ibc,
            &mut ws,
            false,
            inter,
        );
        if let Some(kept) = sao_choice.as_deref_mut() {
            *kept = false;
        }
        if let Some(recon) = recon_out {
            recon.capture(
                &mut ws,
                coded_dim(width) as usize,
                coded_dim(height) as usize,
                inter.map(|inter| inter.pics.distance),
            );
        }
        return output;
    }

    // SAO syntax precedes coding_tree_unit(), while its statistics are defined
    // on the fully reconstructed, deblocked picture. The region is therefore
    // coded once with every CTU's SAO switched off while recording each coded
    // bin; the chosen parameters are then spliced in by replaying that trace.
    // SAO bins use only the SAO contexts and never feed intra prediction, so
    // the CU decisions — and every recorded bin — are exactly those a second
    // encode with the final parameters would produce.
    let mut analysis = encode_region_pass(
        yuv,
        width,
        height,
        qp,
        false,
        wpp,
        threads,
        is_last_region,
        pool,
        None,
        aq_offsets,
        chroma_qg,
        true,
        cqo,
        scc,
        ibc,
        &mut ws,
        true,
        inter,
    );
    let stride = coded_dim(width) as usize;
    let coded_h = coded_dim(height) as usize;
    // The deblocked analysis reconstruction is still resident in the workspace.
    let ws_ref = &mut *ws;
    pad_plane_into(
        &mut ws_ref.sao_original,
        &yuv.y,
        yuv.width as usize,
        yuv.height as usize,
        stride,
        coded_h,
    );
    let lambda = intra_lambda(qp, yuv.bit_depth.bits());
    let bit_depth = yuv.bit_depth.bits();
    let luma = crate::sao::analyze_luma(
        crate::sao::SaoPlane {
            original: &ws_ref.sao_original,
            rec: &ws_ref.rec_y,
            stride,
            width: width as usize,
            height: height as usize,
            coded_height: coded_h,
            ctb_w: 64,
            ctb_h: 64,
            bit_depth,
        },
        lambda,
        pool,
    );
    let mut params: Vec<crate::sao::SaoCtu> = luma
        .into_iter()
        .map(|y| crate::sao::SaoCtu {
            y,
            ..Default::default()
        })
        .collect();
    // Chroma: the same search on the deblocked Cb/Cr planes, with the type
    // and edge class chosen jointly (the syntax shares them). The lambda is
    // twice the picture's chroma lambda: at 1× (4:2:0, q50–88, 5 pictures)
    // chroma SAO cost 0.3–1.0% bytes at fixed q for −0.6..−3.6% PSNR-YUV
    // BD-rate and ssimulacra2 ±0 on average (+0.8% worst); at 2× the PSNR
    // gain is −0.1..−3.6% for 0.2–0.8% bytes with the worst ssimulacra2 case
    // halved, and 4× forfeits most of the gain.
    const CHROMA_SAO_LAMBDA: f32 = 2.0;
    let chroma = !yuv.chroma.is_monochrome();
    if chroma {
        let (sub_w, sub_h) = (yuv.chroma.sub_w(), yuv.chroma.sub_h());
        let (stride_c, coded_hc) = (stride / sub_w, coded_h / sub_h);
        let (vis_w, vis_h) = (yuv.chroma_stride(), yuv.chroma_height());
        pad_plane_into(
            &mut ws_ref.sao_original_cb,
            &yuv.cb,
            vis_w,
            vis_h,
            stride_c,
            coded_hc,
        );
        pad_plane_into(
            &mut ws_ref.sao_original_cr,
            &yuv.cr,
            vis_w,
            vis_h,
            stride_c,
            coded_hc,
        );
        let geometry = crate::sao::SaoPlane {
            original: &[],
            rec: &[],
            stride: stride_c,
            width: (width as usize).div_ceil(sub_w),
            height: (height as usize).div_ceil(sub_h),
            coded_height: coded_hc,
            ctb_w: 64 / sub_w,
            ctb_h: 64 / sub_h,
            bit_depth,
        };
        crate::sao::analyze_chroma(
            crate::sao::SaoPlane {
                original: &ws_ref.sao_original_cb,
                rec: &ws_ref.rec_cb,
                ..geometry
            },
            crate::sao::SaoPlane {
                original: &ws_ref.sao_original_cr,
                rec: &ws_ref.rec_cr,
                ..geometry
            },
            lambda * chroma_lambda_scale(qp, yuv.chroma, cqo) * CHROMA_SAO_LAMBDA,
            &mut params,
            pool,
        );
    }
    let initial = init_context_set(
        qp,
        yuv,
        ws.cc.implicit_rdpcm,
        ws.cc.persistent_rice,
        ibc || inter.is_some(),
        ws.cc.tools,
    );
    let ctus_x = stride.div_ceil(64);
    if let Some(kept) = sao_choice.as_deref_mut()
        && params
            .iter()
            .all(|p| p.y.type_idx == 0 && p.cb.type_idx == 0)
    {
        // No CTU would change, so omit the SAO syntax and leave the
        // deblocked reconstruction in place.
        *kept = false;
        analysis.substreams = replay_with_sao(
            &analysis.traces,
            None,
            ctus_x,
            wpp,
            initial,
            bit_depth,
            chroma,
            pool,
        );
        analysis.traces = Vec::new();
        if let Some(recon) = recon_out {
            recon.capture(
                &mut ws,
                coded_dim(width) as usize,
                coded_dim(height) as usize,
                inter.map(|inter| inter.pics.distance),
            );
        }
        return analysis;
    }
    let substreams = replay_with_sao(
        &analysis.traces,
        Some(&params),
        ctus_x,
        wpp,
        initial.clone(),
        bit_depth,
        chroma,
        pool,
    );
    // With the choice open, also build the region without any SAO syntax; it
    // is cheap (a replay of recorded bins) and gives SAO's exact bit cost.
    let without_sao = sao_choice.is_some().then(|| {
        replay_with_sao(
            &analysis.traces,
            None,
            ctus_x,
            wpp,
            initial,
            bit_depth,
            chroma,
            pool,
        )
    });
    let sse_to_source = |ws: &crate::coder_scratch::CoderScratch| -> f64 {
        let plane = |rec: &[u16], src: &[u16]| -> f64 {
            rec.iter()
                .zip(src)
                .map(|(&r, &s)| (f64::from(r) - f64::from(s)).powi(2))
                .sum()
        };
        let mut sse = plane(&ws.rec_y, &ws.sao_original);
        if chroma {
            sse += plane(&ws.rec_cb, &ws.sao_original_cb) + plane(&ws.rec_cr, &ws.sao_original_cr);
        }
        sse
    };
    let unfiltered = without_sao.as_ref().map(|_| {
        (
            sse_to_source(&ws),
            ws.rec_y.clone(),
            ws.rec_cb.clone(),
            ws.rec_cr.clone(),
        )
    });
    // The analysis pass's reconstruction (and, in tests, its recon copies)
    // stays; only the substreams change.
    let mut output = analysis;
    output.substreams = substreams;
    output.traces = Vec::new();
    let ws_ref = &mut *ws;
    // SAO filters the whole coded picture, padding included, as the decoder
    // does; filtering only the visible crop left its last column/row unfiltered.
    crate::sao::apply_plane(
        &mut ws_ref.rec_y,
        stride,
        coded_h,
        64,
        64,
        bit_depth,
        |i| params[i].y,
        &mut ws_ref.sao_apply,
        pool,
    );
    if chroma {
        let (sub_w, sub_h) = (yuv.chroma.sub_w(), yuv.chroma.sub_h());
        let (stride_c, coded_hc) = (stride / sub_w, coded_h / sub_h);
        crate::sao::apply_plane(
            &mut ws_ref.rec_cb,
            stride_c,
            coded_hc,
            64 / sub_w,
            64 / sub_h,
            bit_depth,
            |i| params[i].cb,
            &mut ws_ref.sao_apply,
            pool,
        );
        crate::sao::apply_plane(
            &mut ws_ref.rec_cr,
            stride_c,
            coded_hc,
            64 / sub_w,
            64 / sub_h,
            bit_depth,
            |i| params[i].cr,
            &mut ws_ref.sao_apply,
            pool,
        );
    }
    // SAO stays only if the distortion it removes is worth its bits.
    if let (Some(kept), Some(without), Some((sse_before, y, cb, cr))) =
        (sao_choice, without_sao, unfiltered)
    {
        let bytes = |s: &[Vec<u8>]| s.iter().map(Vec::len).sum::<usize>() as f64;
        let bits = 8.0 * (bytes(&output.substreams) - bytes(&without));
        let gain = sse_before - sse_to_source(&ws);
        *kept = gain > f64::from(lambda) * bits;
        if !*kept {
            output.substreams = without;
            ws.rec_y = y;
            ws.rec_cb = cb;
            ws.rec_cr = cr;
        }
    }
    #[cfg(test)]
    {
        output.y = ws.rec_y.clone();
        output.cb = ws.rec_cb.clone();
        output.cr = ws.rec_cr.clone();
    }
    if let Some(recon) = recon_out {
        recon.capture(
            &mut ws,
            coded_dim(width) as usize,
            coded_dim(height) as usize,
            inter.map(|inter| inter.pics.distance),
        );
    }
    output
}

/// Re-emit a region from the bin traces of its analysis pass, writing `params`
/// as each CTU's SAO syntax in place of the recorded (all-off) syntax.
///
/// Regular bins carry their recorded probability state, so only the SAO
/// contexts are modeled here. They follow the slice's context rules: the
/// single substream of a non-WPP region starts from `initial`, and each WPP
/// row starts from the row above's state after its second CTU (§9.3.2.4), or
/// from `initial` when that row is too narrow to have one.
#[allow(clippy::too_many_arguments)]
fn replay_with_sao(
    traces: &[Vec<u16>],
    // `None` leaves the SAO syntax out altogether, for a slice whose header
    // switches SAO off.
    params: Option<&[crate::sao::SaoCtu]>,
    ctus_x: usize,
    wpp: bool,
    initial: ContextSet,
    bit_depth: u8,
    chroma: bool,
    pool: &crate::pool::ThreadPool,
) -> Vec<Vec<u8>> {
    if !wpp || traces.len() < 2 {
        let mut ctu = 0usize;
        let substreams = traces
            .iter()
            .map(|trace| {
                let ctx = initial.clone();
                let (bytes, coded) =
                    replay_substream(trace, params, ctu, ctus_x, ctx, bit_depth, chroma);
                ctu += coded;
                bytes
            })
            .collect();
        debug_assert!(params.is_none_or(|params| ctu == params.len()));
        return substreams;
    }
    // A WPP substream is one CTU row. Only the SAO contexts link the rows, and
    // they depend on nothing but the SAO syntax of each row's first two CTUs,
    // so the state every row starts from is known before any row is coded and
    // the rows replay independently, in parallel, to the same bytes.
    let mut starts = Vec::with_capacity(traces.len());
    let mut ctx = initial.clone();
    for row in 0..traces.len() {
        starts.push(ctx.clone());
        let Some(params) = params else { continue };
        if ctus_x < 2 {
            // Too narrow for a sync point: every row starts from `initial`.
            continue;
        }
        let mut sink = crate::cabac::engine::CabacContextUpdater;
        for col in 0..2 {
            crate::sao::encode_ctu(
                &mut sink,
                &mut ctx,
                &params[row * ctus_x + col],
                col > 0,
                row > 0,
                bit_depth,
                chroma,
            );
        }
    }
    let mut substreams = vec![Vec::new(); traces.len()];
    pool.scoped(|scope| {
        for (row, ((out, trace), ctx)) in substreams.iter_mut().zip(traces).zip(starts).enumerate()
        {
            scope.spawn(move || {
                let (bytes, coded) =
                    replay_substream(trace, params, row * ctus_x, ctus_x, ctx, bit_depth, chroma);
                assert_eq!(coded, ctus_x, "a WPP substream is one CTU row");
                *out = bytes;
            });
        }
    });
    substreams
}

/// Replay one substream whose first CTU is `first_ctu` (raster order), with
/// the SAO contexts starting from `ctx`. Returns its bytes and CTU count.
fn replay_substream(
    trace: &[u16],
    params: Option<&[crate::sao::SaoCtu]>,
    first_ctu: usize,
    ctus_x: usize,
    mut ctx: ContextSet,
    bit_depth: u8,
    chroma: bool,
) -> (Vec<u8>, usize) {
    use crate::cabac::bin_trace::{BYPASS, MARKER, REGULAR, SAO_BEGIN, SAO_END, TERMINATE};
    let mut enc = CabacEncoder::new();
    let mut ctu = first_ctu;
    let mut in_recorded_sao = false;
    for &record in trace {
        let payload = record >> 2;
        match record & 3 {
            MARKER if payload == SAO_BEGIN => {
                let (row, col) = (ctu / ctus_x, ctu % ctus_x);
                if let Some(params) = params {
                    crate::sao::encode_ctu(
                        &mut enc,
                        &mut ctx,
                        &params[ctu],
                        col > 0,
                        row > 0,
                        bit_depth,
                        chroma,
                    );
                }
                ctu += 1;
                in_recorded_sao = true;
            }
            MARKER => {
                debug_assert_eq!(payload, SAO_END);
                in_recorded_sao = false;
            }
            _ if in_recorded_sao => {}
            REGULAR => enc.encode_bin_with_state(
                ((payload >> 7) & 1) as u8,
                (payload & 63) as u8,
                ((payload >> 6) & 1) as u8,
            ),
            BYPASS => enc.encode_bypass(payload as u8),
            TERMINATE => enc.encode_terminate(payload as u8),
            _ => unreachable!(),
        }
    }
    (enc.finish(), ctu - first_ctu)
}

/// Post-emulation-prevention byte length of each substream as it will appear in the
/// concatenated slice segment data. HEVC §7.4.7.1 NOTE 3 requires entry-point offsets
/// to COUNT the emulation-prevention (0x03) bytes, so the sizes must be measured after
/// escaping — not on the raw RBSP. The escape state carries across substream
/// boundaries exactly as the global escaper in `to_length_prefixed_slices` will apply
/// it; the slice header ends byte-aligned on a non-zero (trailing-bit) byte, so the
/// header→data boundary never triggers an escape and starting from `0xff,0xff` is
/// faithful. A 0x03 triggered by a substream's first byte is attributed to that
/// substream (it is emitted while consuming that byte), which is where the decoder's
/// firstByte[] accounting places it.
fn epb_substream_lengths(substreams: &[Vec<u8>]) -> Vec<usize> {
    let mut lens = Vec::with_capacity(substreams.len());
    let mut prev = [0xffu8, 0xff];
    for s in substreams {
        let mut out = 0usize;
        for &b in s {
            if prev[0] == 0 && prev[1] == 0 && b <= 3 {
                out += 1; // emulation_prevention_three_byte (0x03)
                prev = [prev[1], 0x03];
            }
            out += 1;
            prev = [prev[1], b];
        }
        lens.push(out);
    }
    lens
}

/// Assemble slice-header entry points for the concatenated substreams (all but the
/// last) and return the concatenated slice data. Offsets are the POST-escape sizes.
fn assemble_substreams(hdr: &mut BitWriter, substreams: &[Vec<u8>]) -> Vec<u8> {
    let sizes = epb_substream_lengths(substreams);
    let num_entry = sizes.len().saturating_sub(1);
    hdr.write_ue(num_entry as u32);
    if num_entry > 0 {
        let max_off = sizes[..num_entry].iter().map(|&s| s - 1).max().unwrap_or(0);
        let offset_len = if max_off == 0 {
            1
        } else {
            usize::BITS - max_off.leading_zeros()
        };
        hdr.write_ue(offset_len - 1);
        for &s in &sizes[..num_entry] {
            hdr.write_bits((s - 1) as u32, offset_len);
        }
    }
    let mut data = Vec::with_capacity(substreams.iter().map(|s| s.len()).sum());
    for s in substreams {
        data.extend_from_slice(s);
    }
    data
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
/// Map quality (1-100) to HEVC QP (0-51): quality=100→QP~10, quality=1→QP=51.
pub(crate) fn quality_to_qp(quality: u8) -> u8 {
    ((100 - quality.clamp(1, 100) as u32) * 41 / 99 + 10).min(51) as u8
}

/// Quality→QP with a grid cell's slice-QP rebias applied.
fn biased_qp(quality: u8, qp_bias: i8) -> u8 {
    (i16::from(quality_to_qp(quality)) + i16::from(qp_bias)).clamp(0, 51) as u8
}

#[allow(clippy::too_many_arguments)]
fn build_idr_slice(
    yuv: &Yuv,
    width: u32,
    height: u32,
    quality: u8,
    lossless: bool,
    plan: ParallelPlan<'_>,
    sao: bool,
    effort: crate::Speed,
    aq_override: Option<&[i8]>,
    qp_bias: i8,
    cqo: i8,
    scc: bool,
    ibc: bool,
    implicit_rdpcm: bool,
    persistent_rice: bool,
    tools: PictureTools,
    // `Some` codes a trailing P or B picture predicted from `inter.pics`
    // instead of an IDR.
    inter: Option<&InterPic<'_>>,
    // Receives the decoder-identical reconstruction (after deblocking and SAO).
    recon_out: Option<&mut ReconFrame>,
    // Let the picture drop SAO (slice flags and all) when it does not pay.
    adaptive_sao: bool,
) -> Result<Nalu, EncodeError> {
    let ParallelPlan {
        wpp,
        threads,
        tile_cols,
        tile_rows,
        pool,
    } = plan;
    let qp_val: u8 = biased_qp(quality, qp_bias);

    // Encode the slice data. Without tiles the whole picture is one region emitting
    // a single substream (non-WPP) or one per CTU row (WPP). With tiles, each tile is
    // an independent region coded in parallel on the pool and its substreams are
    // concatenated in tile-scan order.
    let num_tiles = tile_cols * tile_rows;
    // The slice header is written afterwards: it says whether the picture
    // kept SAO, which a video picture only learns from coding it.
    let mut sao_kept = sao;
    let (substreams, entry_points) = if num_tiles <= 1 {
        let output = encode_region_substreams(
            yuv,
            width,
            height,
            qp_val,
            lossless,
            wpp,
            threads,
            true,
            pool,
            sao,
            effort,
            aq_override,
            cqo,
            scc,
            ibc,
            implicit_rdpcm,
            persistent_rice,
            tools,
            inter.map(|pic| InterRef {
                pics: pic.pics,
                intra_hint: pic.intra_hint,
                weights: pic.weights,
                motion_hint: pic.motion_hint,
                shortcuts: pic.shortcuts,
            }),
            recon_out,
            adaptive_sao.then_some(&mut sao_kept),
        );
        // No tiles and no WPP: one substream, and no entry-point block.
        (output.substreams, wpp)
    } else {
        debug_assert!(
            inter.is_none() && recon_out.is_none(),
            "video pictures are not tiled"
        );
        let w = coded_dim(width) as usize;
        let h = coded_dim(height) as usize;
        let ctus_x = w.div_ceil(64);
        let ctus_y = h.div_ceil(64);
        // Uniform-spacing CTB boundaries (must match the decoder's derivation from
        // num_tile_columns_minus1/num_tile_rows_minus1 in the PPS).
        let col_bd: Vec<usize> = (0..=tile_cols).map(|i| i * ctus_x / tile_cols).collect();
        let row_bd: Vec<usize> = (0..=tile_rows).map(|j| j * ctus_y / tile_rows).collect();
        // The last tile column/row ends at the picture edge, mid-CTB.
        let bounds: Vec<_> = row_bd
            .array_windows::<2>()
            .flat_map(|&[top, bottom]| {
                let y0 = top * 64;
                let th = (bottom * 64).min(h) - y0;
                col_bd.array_windows::<2>().map(move |&[left, right]| {
                    let x0 = left * 64;
                    let tw = (right * 64).min(w) - x0;
                    (x0, y0, tw, th)
                })
            })
            .collect();
        // AQ is normalized against the WHOLE picture: compute (or take) the
        // full map here and hand each tile its window, so rate still shifts
        // between flat and textured tiles instead of each tile spending as if
        // it were an average picture.
        let computed_map;
        let full_map: Option<&[i8]> = if let Some(map) = aq_override {
            Some(map)
        } else if activity_aq_enabled(qp_val, lossless) {
            computed_map = activity_qp_offsets(yuv, ctus_x, ctus_y, qp_val, lossless);
            Some(&computed_map)
        } else {
            None
        };
        let tile_maps: Vec<Vec<i8>> = bounds
            .iter()
            .map(|&(x0, y0, tw, th)| {
                let Some(map) = full_map else {
                    return Vec::new();
                };
                let (ltx, lty) = (tw.div_ceil(64), th.div_ceil(64));
                const QGS: usize = crate::aq::QGS_PER_CTU;
                let mut local = vec![0i8; ltx * lty * QGS];
                for r in 0..lty {
                    for c in 0..ltx {
                        for q in 0..QGS {
                            local[(r * ltx + c) * QGS + q] = map
                                .get(((y0 / 64 + r) * ctus_x + x0 / 64 + c) * QGS + q)
                                .copied()
                                .unwrap_or(0);
                        }
                    }
                }
                local
            })
            .collect();
        // Tiles run concurrently AND each WPP-parallelizes its rows internally (nested
        // on the shared pool). Give every tile the full thread count and let the pool's
        // single work queue balance the combined tile×row tasks across the cores.
        let tile_threads = threads;
        let mut tile_outputs: Vec<Option<RegionOutput>> =
            std::iter::repeat_with(|| None).take(num_tiles).collect();
        pool.scoped(|s| {
            for (idx, ((&(x0, y0, tw, th), tile_map), slot)) in bounds
                .iter()
                .zip(&tile_maps)
                .zip(&mut tile_outputs)
                .enumerate()
            {
                let is_last = idx == num_tiles - 1;
                s.spawn(move || {
                    let tile_yuv = extract_tile_yuv(yuv, x0, y0, tw, th);
                    let output = encode_region_substreams(
                        &tile_yuv,
                        tw as u32,
                        th as u32,
                        qp_val,
                        lossless,
                        wpp,
                        tile_threads,
                        is_last,
                        pool,
                        sao,
                        effort,
                        full_map.map(|_| tile_map.as_slice()),
                        cqo,
                        scc,
                        ibc,
                        implicit_rdpcm,
                        persistent_rice,
                        tools,
                        None,
                        None,
                        None,
                    );
                    *slot = Some(output);
                });
            }
        });
        let mut all = Vec::new();
        for output in tile_outputs.into_iter() {
            let output = output.expect("tile worker did not produce output");
            all.extend(output.substreams);
        }
        (all, true)
    };

    let mut hdr = BitWriter::new();
    // IDR_N_LP (no leading pictures — correct for a single still image and for
    // a closed GOP; x265 and Apple use this), or the trailing-picture type.
    let nal_type = inter.map_or(20, |pic| pic.nal_type);
    nalu_header(&mut hdr, nal_type);

    hdr.write_bit(true); // first_slice_segment_in_pic_flag
    // IRAP pictures (types 16-23, incl. IDR_W_RADL=19) must write no_output_of_prior_pics_flag
    if inter.is_none() {
        hdr.write_bit(false); // no_output_of_prior_pics_flag = 0
    }
    hdr.write_ue(0); // slice_pic_parameter_set_id = 0
    let p_slice = ibc || inter.is_some();
    let b_slice = inter.is_some_and(|pic| pic.pics.b_slice());
    // slice_type: P (1) when IntraBC is enabled — the picture references itself
    // through RefPicList0, which requires a P slice even though the picture is
    // still an IRAP with no other reference. A video picture predicted from
    // both directions is B (0). Otherwise I (2).
    hdr.write_ue(match (b_slice, p_slice) {
        (true, _) => 0,
        (false, true) => 1,
        (false, false) => 2,
    });
    if let Some(pic) = inter {
        // Non-IDR pictures carry their POC and reference picture set (§7.3.6.1).
        hdr.write_bits(pic.poc & ((1 << LOG2_MAX_POC_LSB) - 1), LOG2_MAX_POC_LSB); // slice_pic_order_cnt_lsb
        // The SPS holds no candidate sets, so each slice codes its own
        // st_ref_pic_set(0) (§7.3.7); index 0 has no inter-RPS prediction.
        hdr.write_bit(false); // short_term_ref_pic_set_sps_flag
        hdr.write_ue(pic.before.len() as u32); // num_negative_pics
        hdr.write_ue(pic.after.len() as u32); // num_positive_pics
        let mut prev = pic.poc;
        for &(poc, used) in pic.before {
            debug_assert!(poc < prev, "negative RPS entries run nearest first");
            hdr.write_ue(prev - poc - 1); // delta_poc_s0_minus1
            hdr.write_bit(used); // used_by_curr_pic_s0_flag
            prev = poc;
        }
        let mut prev = pic.poc;
        for &(poc, used) in pic.after {
            debug_assert!(poc > prev, "positive RPS entries run nearest first");
            hdr.write_ue(poc - prev - 1); // delta_poc_s1_minus1
            hdr.write_bit(used); // used_by_curr_pic_s1_flag
            prev = poc;
        }
        // Present because the SPS sets sps_temporal_mvp_enabled_flag.
        hdr.write_bit(true); // slice_temporal_mvp_enabled_flag
    }
    // slice_sao_luma_flag / slice_sao_chroma_flag — present because the SPS enables
    // SAO. slice_sao_chroma_flag is only present when ChromaArrayType != 0 (HEVC
    // §7.3.6.1), so it is omitted for monochrome.
    hdr.write_bit(sao_kept); // slice_sao_luma_flag
    if !yuv.chroma.is_monochrome() {
        hdr.write_bit(sao_kept); // slice_sao_chroma_flag
    }
    if p_slice {
        // P-slice reference configuration (§7.3.6.1). Everything here is either
        // the PPS default or absent for this stream shape:
        //   num_ref_idx_active_override_flag = 0  → one active L0 entry, the
        //     current picture (NumPicTotalCurr = 1 via pps_curr_pic_ref_enabled)
        //   lists_modification_present_flag = 0   → no list_entry_l0
        //   cabac_init_present_flag = 0           → initType 1
        //   slice_temporal_mvp_enabled_flag is absent for an IDR → inferred 0
        //   weighted_pred_flag = 0                → no pred_weight_table
        //   motion_vector_resolution_control_idc = 0 → no use_integer_mv_flag
        // One active entry per list is also the PPS default for list 1, which
        // is the nearest "used" picture after this one.
        hdr.write_bit(false); // num_ref_idx_active_override_flag
        if b_slice {
            hdr.write_bit(false); // mvd_l1_zero_flag
        }
        if tools.cabac_init_present {
            // A B slice with the flag set takes initType 1, the P slices'.
            hdr.write_bit(b_slice); // cabac_init_flag
        }
        // The collocated picture of a video slice; collocated_ref_idx is
        // absent with one picture per list.
        if b_slice && let Some(pic) = inter {
            hdr.write_bit(pic.pics.col_from_l0); // collocated_from_l0_flag
        }
        // weighted_bipred_flag is 0: B slices carry no weight table.
        if tools.weighted_pred && !b_slice {
            // pred_weight_table() (§7.3.6.3) for the one reference picture.
            let weights = inter.and_then(|pic| pic.weights);
            let mono = yuv.chroma.is_monochrome();
            // Without weights the denominator is free: 0 is its shortest code.
            let denom = weights.map_or(0, |_| u32::from(PredWeights::LOG2_DENOM));
            hdr.write_ue(denom); // luma_log2_weight_denom
            if !mono {
                hdr.write_se(0); // delta_chroma_log2_weight_denom
            }
            hdr.write_bit(weights.is_some()); // luma_weight_l0_flag[0]
            if !mono {
                hdr.write_bit(weights.is_some()); // chroma_weight_l0_flag[0]
            }
            if let Some(w) = weights {
                hdr.write_se(i32::from(w.delta_weight)); // delta_luma_weight_l0
                hdr.write_se(i32::from(w.luma_offset)); // luma_offset_l0
                if !mono {
                    for _ in 0..2 {
                        hdr.write_se(i32::from(w.delta_weight)); // delta_chroma_weight_l0
                        // 0 keeps mid-gray fixed: the offset the decoder
                        // derives is 128 − 128 · weight.
                        hdr.write_se(0); // delta_chroma_offset_l0
                    }
                }
            }
        }
        // MaxNumMergeCand = 1: this encoder codes every IntraBC PU with an
        // explicit block vector, so a longer merge list would only cost bits.
        // A video P or B slice merges from up to MAX_MERGE_CAND candidates.
        let max_merge = if inter.is_some() {
            crate::motion::MAX_MERGE_CAND as u32
        } else {
            1
        };
        hdr.write_ue(5 - max_merge); // five_minus_max_num_merge_cand
    }
    // The shared PPS carries the unbiased base QP (grid cells share one hvcC
    // parameter-set config, so a per-cell PPS init_qp would never reach the
    // decoder); a rebased grid cell shifts its QP here instead.
    hdr.write_se(i32::from(qp_val) - i32::from(quality_to_qp(quality))); // slice_qp_delta
    if tools.chroma_qp_list {
        hdr.write_bit(true); // cu_chroma_qp_offset_enabled_flag
    }
    // slice_loop_filter_across_slices_enabled_flag — REQUIRED here by HEVC §7.3.6.1:
    // it is present whenever pps_loop_filter_across_slices_enabled_flag (set in our
    // PPS) is 1 and (slice_sao_luma_flag || slice_sao_chroma_flag || deblocking not
    // disabled). Deblocking remains enabled, so it is present even without SAO.
    // Omitting it leaves the slice header one bit short: a strict decoder consumes
    // the byte_alignment() '1' bit as this flag, then reads the following padding
    // '0' as alignment_bit_equal_to_one and rejects the slice (the
    // "alignment_bit_equal_to_one=0 / undecodable NALU 20" seen in recent ffmpeg).
    // Value 1 matches x265 and is a no-op for a single-slice picture.
    hdr.write_bit(true); // slice_loop_filter_across_slices_enabled_flag = 1
    // With WPP or tiles the slice header ends with the per-substream entry
    // points.
    let slice_data = if entry_points {
        assemble_substreams(&mut hdr, &substreams)
    } else {
        substreams.into_iter().next().unwrap_or_default()
    };

    hdr.rbsp_trailing_bits(); // byte_alignment() ending the slice header
    let mut nalu_data = hdr.finish();
    nalu_data.extend_from_slice(&slice_data);

    Ok(Nalu {
        _nal_type: nal_type,
        data: nalu_data,
    })
}

/// Pad a plane to (dst_w × dst_h) by edge-replication.
#[allow(dead_code)]
fn pad_plane(src: &[u16], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<u16> {
    let mut out = Vec::new();
    pad_plane_into(&mut out, src, src_w, src_h, dst_w, dst_h);
    out
}

/// [`pad_plane`] into a reusable buffer: every element of the (dst_w × dst_h)
/// output is written, so recycled workspace contents can never leak through.
fn pad_plane_into(
    out: &mut Vec<u16>,
    src: &[u16],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) {
    out.clear();
    out.resize(dst_w * dst_h, 128u16);
    for r in 0..dst_h {
        let sr = r.min(src_h - 1);
        let src_row = &src[sr * src_w..sr * src_w + src_w];
        let dst_row = &mut out[r * dst_w..r * dst_w + dst_w];

        dst_row[..src_w].copy_from_slice(src_row);

        let edge = src_row[src_w - 1];
        dst_row[src_w..].fill(edge);
    }
}

/// Copy a `tw × th` window starting at (x0, y0) out of a plane, replicating the
/// source edge for any part of the window past the plane bounds.
fn extract_plane(
    src: &[u16],
    sw: usize,
    sh: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
) -> Vec<u16> {
    let mut out = vec![0u16; tw * th];
    for r in 0..th {
        let sr = (y0 + r).min(sh - 1);
        let base = sr * sw;
        let dst = &mut out[r * tw..r * tw + tw];
        // Interior columns copy directly; the tail (past sw) replicates the edge.
        let copy = tw.min(sw.saturating_sub(x0));
        for (c, d) in dst.iter_mut().enumerate().take(copy) {
            *d = src[base + x0 + c];
        }
        if copy < tw {
            let edge = src[base + sw - 1];
            dst[copy..].fill(edge);
        }
    }
    out
}

/// Extract one HEVC tile as a standalone sub-picture whose coded size is the tile's
/// (CTB-aligned) pixel span. Encoding this sub-picture independently reproduces exact
/// tile semantics: the tile's edge CTBs see "picture edge" (unavailable) neighbors,
/// which is precisely how a decoder treats cross-tile neighbors — so no cross-tile
/// prediction ever occurs, and no availability refactor is needed.
fn extract_tile_yuv(yuv: &Yuv, x0: usize, y0: usize, tw: usize, th: usize) -> Yuv {
    let sw = yuv.width as usize;
    let sh = yuv.height as usize;
    let y = extract_plane(&yuv.y, sw, sh, x0, y0, tw, th);
    let (cb, cr) = if yuv.chroma.is_monochrome() {
        (Vec::new(), Vec::new())
    } else {
        let subw = yuv.chroma.sub_w();
        let subh = yuv.chroma.sub_h();
        let scw = sw.div_ceil(subw);
        let sch = sh.div_ceil(subh);
        let (cx, cy) = (x0 / subw, y0 / subh);
        let (ctw, cth) = (tw / subw, th / subh);
        (
            extract_plane(&yuv.cb, scw, sch, cx, cy, ctw, cth),
            extract_plane(&yuv.cr, scw, sch, cx, cy, ctw, cth),
        )
    };
    Yuv {
        y,
        cb,
        cr,
        width: tw as u32,
        height: th as u32,
        display_w: tw as u32,
        display_h: th as u32,
        chroma: yuv.chroma,
        bit_depth: yuv.bit_depth,
    }
}

/// Choose a uniform tile grid (columns, rows) targeting `par`-way tile parallelism
/// while keeping tiles reasonably large (≥ `MIN_CTB` per side) and roughly square, so
/// the seam/entry-point overhead of tiling stays small. Returns (1, 1) — no tiles —
/// when there is no parallelism to exploit or the picture is too small to split.
fn choose_tile_grid(ctus_x: usize, ctus_y: usize, par: usize) -> (usize, usize) {
    if par <= 1 {
        return (1, 1);
    }
    const MIN_CTB: usize = 4; // ≥256-px tiles keep prediction seams and overhead low
    let max_cols = (ctus_x / MIN_CTB).max(1);
    let max_rows = (ctus_y / MIN_CTB).max(1);
    let mut best = (1usize, 1usize);
    let mut best_score = i64::MAX;
    for rows in 1..=max_rows {
        for cols in 1..=max_cols {
            let n = cols * rows;
            if n > par {
                break;
            }
            let tw = ctus_x / cols;
            let th = ctus_y / rows;
            // Prefer counts near `par`, breaking ties toward square tiles.
            let score = (par as i64 - n as i64) * 1000 + (tw as i64 - th as i64).abs();
            if score < best_score {
                best_score = score;
                best = (cols, rows);
            }
        }
    }
    best
}

#[derive(Clone, Copy)]
struct IntraModeCandidate {
    mode: u8,
    cost: f32,
}

/// Stable insertion for the short, fixed-size SATD lists. Compare the
/// original cost in every slot so the comparisons are independent. Once
/// it wins a slot, shift the entire suffix, including any tied entries.
#[inline]
fn insert_by_cost<T: Copy, const N: usize>(
    list: &mut [T; N],
    mut candidate: T,
    cost: impl Fn(&T) -> f32,
) {
    let new_cost = cost(&candidate);
    *list = list.map(|old| {
        if new_cost < cost(&old) {
            core::mem::replace(&mut candidate, old)
        } else {
            old
        }
    });
}

#[inline]
fn update_intra_candidate<const N: usize>(
    candidates: &mut [IntraModeCandidate; N],
    mode: u8,
    cost: f32,
) {
    insert_by_cost(candidates, IntraModeCandidate { mode, cost }, |entry| {
        entry.cost
    });
}

#[inline]
fn estimated_luma_mode_bins(mode: u8, mpm: &[u8; 3]) -> u32 {
    match mpm.iter().position(|&candidate| candidate == mode) {
        Some(0) => 2,           // prev_intra_luma_pred_flag + mpm_idx "0"
        Some(1) | Some(2) => 3, // prev flag + two bypass bins
        None => 6,              // prev flag + rem_intra_luma_pred_mode[5]
        Some(_) => unreachable!(),
    }
}

#[inline]
fn estimate_luma_mode_bits(ictx: &mut IntraModeContexts, mode: u8, mpm: &[u8; 3]) -> f32 {
    if let Some(idx) = mpm.iter().position(|&candidate| candidate == mode) {
        ictx.prev_intra_luma_pred_flag.estimate_and_update(1) + if idx == 0 { 1.0 } else { 2.0 }
    } else {
        ictx.prev_intra_luma_pred_flag.estimate_and_update(0) + 5.0
    }
}

#[inline]
fn push_sorted_unique_candidate(
    candidates: &mut [IntraModeCandidate],
    len: &mut usize,
    candidate: IntraModeCandidate,
) {
    debug_assert!(*len < candidates.len());
    if candidates[..*len]
        .iter()
        .any(|entry| entry.mode == candidate.mode)
    {
        return;
    }
    let pos = candidates[..*len]
        .iter()
        .position(|entry| candidate.cost < entry.cost)
        .unwrap_or(*len);
    for index in (pos..*len).rev() {
        candidates[index + 1] = candidates[index];
    }
    candidates[pos] = candidate;
    *len += 1;
}

/// Bound the expensive reconstruction pass for the lossless CU search (lossy
/// CUs rank their whole shortlist with [`luma_rate_proxy`] instead).
#[inline]
fn full_rdo_candidate_count(candidates: &[IntraModeCandidate], lu: usize) -> usize {
    let min_count = 2.min(candidates.len());
    let max_count = (if lu == 8 { 3 } else { 2 }).min(candidates.len());
    if min_count == max_count {
        return min_count;
    }
    let limit = candidates[0].cost * 1.20;
    let mut count = min_count;
    while count < max_count && candidates[count].cost <= limit {
        count += 1;
    }
    count
}

/// Lossy CUs give this many luma candidates the exact reconstruction RD, chosen
/// from the full RMD + MPM shortlist by [`luma_rate_proxy`]-based J.
///
/// The SATD shortlist order is a weak predictor of the RD winner — its first
/// entry wins only 35–45% of 8×8 and 15–45% of 32×32 CUs — so passing every
/// candidate to exact RD is worth −1.9% BD-rate, but costs 1.3×. Ranking them by
/// a quantized proxy J first and keeping three recovers all of it.
const LUMA_EXACT_RD_CANDIDATES: usize = 3;

/// Eight RMD modes, up to three missing MPMs and two implicit RDPCM modes.
const MAX_RD_MODES: usize = 13;

/// Estimated residual bits of a TB from its plainly quantized levels:
/// `a·nonzero + b·Σlog2(1+|level|) + c·log2(1+last)`, least-squares fitted
/// per TB size to the CABAC estimate over photos and screen content
/// (r = 0.992 / 0.997 / 0.999 at 8 / 16 / 32).
#[inline]
fn luma_rate_proxy(stats: &crate::hevc_transform::QuantizedTbStats, lu: usize) -> f32 {
    let (per_coeff, per_log_level, per_log_last) = match lu {
        8 => (1.08, 1.558, 8.551),
        16 => (2.16, 1.263, 9.969),
        _ => (2.45, 1.142, 24.53),
    };
    if stats.nonzero == 0 {
        return 1.0;
    }
    (per_coeff * stats.nonzero as f32
        + per_log_level * stats.log_levels
        + per_log_last * (1.0 + stats.last as f32).log2())
    .max(4.0)
}

fn encode_luma_mode<W: CabacWriter>(
    enc: &mut W,
    ictx: &mut IntraModeContexts,
    mode: u8,
    mpm: &[u8; 3],
) {
    if let Some(idx) = mpm.iter().position(|&candidate| candidate == mode) {
        enc.encode_bin(1, &mut ictx.prev_intra_luma_pred_flag);
        // mpm_idx TR(cMax=2) bypass: 0→"0", 1→"10", 2→"11".
        match idx {
            0 => enc.encode_bypass(0),
            1 => {
                enc.encode_bypass(1);
                enc.encode_bypass(0);
            }
            _ => {
                enc.encode_bypass(1);
                enc.encode_bypass(1);
            }
        }
    } else {
        enc.encode_bin(0, &mut ictx.prev_intra_luma_pred_flag);
        // Inverse of the decoder's sorted-MPM insertion process.
        let mut rem = mode as i32;
        for &candidate in mpm {
            if candidate < mode {
                rem -= 1;
            }
        }
        for bit in (0..5).rev() {
            enc.encode_bypass(((rem >> bit) & 1) as u8);
        }
    }
}

/// Code only `prev_intra_luma_pred_flag` (the context-coded bin) for one PU.
/// HEVC PART_NxN codes all four flags before any `mpm_idx`/`rem_intra` bins, so
/// the flag and remainder are split from `encode_luma_mode`.
fn encode_luma_mode_flag<W: CabacWriter>(
    enc: &mut W,
    ictx: &mut IntraModeContexts,
    mode: u8,
    mpm: &[u8; 3],
) {
    let in_mpm = mpm.contains(&mode);
    enc.encode_bin(in_mpm as u8, &mut ictx.prev_intra_luma_pred_flag);
}

/// Code the `mpm_idx` or `rem_intra_luma_pred_mode` bypass bins for one PU, the
/// `prev_intra_luma_pred_flag` having already been coded by
/// [`encode_luma_mode_flag`].
fn encode_luma_mode_rem<W: CabacWriter>(enc: &mut W, mode: u8, mpm: &[u8; 3]) {
    if let Some(idx) = mpm.iter().position(|&candidate| candidate == mode) {
        match idx {
            0 => enc.encode_bypass(0),
            1 => {
                enc.encode_bypass(1);
                enc.encode_bypass(0);
            }
            _ => {
                enc.encode_bypass(1);
                enc.encode_bypass(1);
            }
        }
    } else {
        let mut rem = mode as i32;
        for &candidate in mpm {
            if candidate < mode {
                rem -= 1;
            }
        }
        for bit in (0..5).rev() {
            enc.encode_bypass(((rem >> bit) & 1) as u8);
        }
    }
}

/// Decision distortion of an `n×n` block: the perceptually weighted squared
/// error of [`crate::cost::weighted_sse`], the one measure every RD decision
/// of the lossy path compares.
#[inline]
fn block_sse(orig: &[u16], rec: &[u16], n: usize) -> f32 {
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: both target features are available, and the kernel
        // checks that both slices contain the full block.
        return unsafe { crate::avx::block_sse_avx2_fma(orig, rec, n) };
    }
    crate::cost::weighted_sse(n, n, |r, c| {
        i32::from(orig[r * n + c]) - i32::from(rec[r * n + c])
    })
}

/// Distortion between a contiguous `n×n` original block and an `n×n` region of
/// a strided reconstruction plane at (row, col); see [`block_sse`].
#[inline]
fn sse_plane(orig: &[u16], plane: &[u16], row: usize, col: usize, stride: usize, n: usize) -> f32 {
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    if n >= 8 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        let rec = &plane[row * stride + col..];
        // SAFETY: both target features are available, and the kernel
        // checks that the full region fits in the supplied slices.
        return unsafe { crate::avx::plane_sse_avx2_fma(orig, rec, stride, n) };
    }
    crate::cost::weighted_sse(n, n, |r, c| {
        i32::from(orig[r * n + c]) - i32::from(plane[(row + r) * stride + col + c])
    })
}

/// HEVC RExt implicit residual-DPCM direction for an intra prediction mode.
/// The tool is inferred—there is no CU/TU syntax element—when the SPS enables
/// `implicit_rdpcm_enabled_flag` and the TU is transform-skipped or transquant
/// bypassed. HM applies vertical RDPCM to mode 26 and horizontal RDPCM to mode
/// 10, after the 4:2:2 chroma mode remapping has already been performed.
/// HEVC §8.4.4.2.6 `disableIntraBoundaryFilter`: the pure-vertical (26) /
/// horizontal (10) luma boundary filter is **skipped** when
/// `implicit_rdpcm_enabled_flag` is 1 and the block is transquant-bypass —
/// those are exactly the blocks whose residual is differentially coded, and
/// filtering the prediction edge would fight the RDPCM accumulation.
///
/// `implicit_rdpcm_enabled_flag` is only ever set for lossless streams, where
/// every CU is transquant-bypass, so the two conditions collapse into the one
/// flag. The DC edge filtering of
/// §8.4.4.2.5 is *not* gated by this variable — HM's `enableEdgeFilters` gates
/// both, but gating DC as well leaves a residual mismatch against the decoders
/// that implement the rule, so the narrower spec reading is the correct one.
#[inline]
fn intra_boundary_filter_enabled(implicit_rdpcm: bool) -> bool {
    !implicit_rdpcm
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ImplicitRdpcm {
    Off,
    Horizontal,
    Vertical,
}

#[inline]
fn implicit_rdpcm_mode(intra_mode: u8, enabled: bool) -> ImplicitRdpcm {
    if !enabled {
        return ImplicitRdpcm::Off;
    }
    match intra_mode {
        10 => ImplicitRdpcm::Horizontal,
        26 => ImplicitRdpcm::Vertical,
        _ => ImplicitRdpcm::Off,
    }
}

/// Convert a raster-order, unquantized lossless prediction residual into the
/// coefficient samples decoded by HEVC implicit RDPCM. This is the lossless
/// branch of HM's `applyForwardRDPCM`: the first sample on each prediction line
/// is unchanged and every following sample is differenced from its predecessor.
#[inline]
fn forward_lossless_rdpcm_into(
    residual: &[i32],
    n: usize,
    mode: ImplicitRdpcm,
    levels: &mut [i16],
) {
    debug_assert!(residual.len() >= n * n);
    debug_assert!(levels.len() >= n * n);

    match mode {
        ImplicitRdpcm::Off => {
            for (dst, &src) in levels[..n * n].iter_mut().zip(&residual[..n * n]) {
                *dst = src as i16;
            }
        }
        ImplicitRdpcm::Horizontal => {
            for (src_row, dst_row) in residual[..n * n]
                .chunks_exact(n)
                .zip(levels[..n * n].chunks_exact_mut(n))
            {
                let mut previous = 0i32;
                for (&sample, dst) in src_row.iter().zip(dst_row) {
                    *dst = (sample - previous) as i16;
                    previous = sample;
                }
            }
        }
        ImplicitRdpcm::Vertical => {
            let (src_first, src_rest) = residual[..n * n].split_at(n);
            let (dst_first, dst_rest) = levels[..n * n].split_at_mut(n);
            for (dst, &sample) in dst_first.iter_mut().zip(src_first) {
                *dst = sample as i16;
            }
            for (current, (previous, dst)) in src_rest.chunks_exact(n).zip(
                residual[..n * (n - 1)]
                    .chunks_exact(n)
                    .zip(dst_rest.chunks_exact_mut(n)),
            ) {
                for ((&sample, &above), out) in current.iter().zip(previous).zip(dst) {
                    *out = (sample - above) as i16;
                }
            }
        }
    }
}

/// Reference inverse used by tests and by future decoder-side reuse. Keeping it
/// next to the forward path makes the exact cumulative-sum semantics explicit.
#[cfg(test)]
fn inverse_lossless_rdpcm_into(
    levels: &[i16],
    n: usize,
    mode: ImplicitRdpcm,
    residual: &mut [i32],
) {
    debug_assert!(levels.len() >= n * n);
    debug_assert!(residual.len() >= n * n);

    match mode {
        ImplicitRdpcm::Off => {
            for (dst, &src) in residual[..n * n].iter_mut().zip(&levels[..n * n]) {
                *dst = src as i32;
            }
        }
        ImplicitRdpcm::Horizontal => {
            for (src_row, dst_row) in levels[..n * n]
                .chunks_exact(n)
                .zip(residual[..n * n].chunks_exact_mut(n))
            {
                let mut accumulator = 0i32;
                for (&delta, dst) in src_row.iter().zip(dst_row) {
                    accumulator += delta as i32;
                    *dst = accumulator;
                }
            }
        }
        ImplicitRdpcm::Vertical => {
            for col in 0..n {
                let mut accumulator = 0i32;
                for (src_row, dst_row) in levels[..n * n]
                    .chunks_exact(n)
                    .zip(residual[..n * n].chunks_exact_mut(n))
                {
                    accumulator += src_row[col] as i32;
                    dst_row[col] = accumulator;
                }
            }
        }
    }
}

const CHROMA_DM_SYNTAX_IDX: u8 = 4;

#[derive(Clone, Copy, Debug)]
struct ChromaModeCandidate {
    /// Actual intra prediction mode used by §8.4.4.2 prediction.
    pred_mode: u8,
    /// `intra_chroma_pred_mode`: 0..=3 are explicit, 4 is DM_CHROMA.
    syntax_idx: u8,
    /// First-pass SATD + fractional mode-rate cost.
    cost: f32,
}

/// HEVC's five chroma candidates: planar, vertical, horizontal, DC and
/// DM_CHROMA. When DM resolves to one of the four explicit modes, angular mode
/// 34 replaces that explicit entry so all five candidates remain distinct.
#[inline]
fn chroma_mode_candidates(
    luma_mode: u8,
    chroma: crate::fmt::ChromaFormat,
) -> [ChromaModeCandidate; 5] {
    // Candidate substitution is defined in the nominal 0..=34 mode space. The
    // 4:2:2 directional remap is applied afterwards to the actual prediction
    // mode, including the replacement mode 34 (which maps to 31).
    let mut explicit = [0u8, 26, 10, 1];
    for mode in &mut explicit {
        if *mode == luma_mode {
            *mode = 34;
        }
    }
    let map_mode = |mode: u8| {
        if matches!(chroma, crate::fmt::ChromaFormat::Yuv422) {
            MODE_422_MAP[mode as usize]
        } else {
            mode
        }
    };
    let dm_mode = map_mode(luma_mode);
    let explicit = explicit.map(map_mode);
    [
        ChromaModeCandidate {
            pred_mode: explicit[0],
            syntax_idx: 0,
            cost: f32::MAX,
        },
        ChromaModeCandidate {
            pred_mode: explicit[1],
            syntax_idx: 1,
            cost: f32::MAX,
        },
        ChromaModeCandidate {
            pred_mode: explicit[2],
            syntax_idx: 2,
            cost: f32::MAX,
        },
        ChromaModeCandidate {
            pred_mode: explicit[3],
            syntax_idx: 3,
            cost: f32::MAX,
        },
        ChromaModeCandidate {
            pred_mode: dm_mode,
            syntax_idx: CHROMA_DM_SYNTAX_IDX,
            cost: f32::MAX,
        },
    ]
}

#[inline]
fn estimated_chroma_mode_bins(syntax_idx: u8) -> u32 {
    if syntax_idx == CHROMA_DM_SYNTAX_IDX {
        1
    } else {
        3
    }
}

#[inline]
fn estimate_chroma_mode_bits(ictx: &mut IntraModeContexts, syntax_idx: u8) -> f32 {
    if syntax_idx == CHROMA_DM_SYNTAX_IDX {
        ictx.intra_chroma_pred_mode.estimate_and_update(0)
    } else {
        ictx.intra_chroma_pred_mode.estimate_and_update(1) + 2.0
    }
}

fn encode_chroma_mode<W: CabacWriter>(enc: &mut W, ictx: &mut IntraModeContexts, syntax_idx: u8) {
    if syntax_idx == CHROMA_DM_SYNTAX_IDX {
        enc.encode_bin(0, &mut ictx.intra_chroma_pred_mode);
    } else {
        debug_assert!(syntax_idx < CHROMA_DM_SYNTAX_IDX);
        enc.encode_bin(1, &mut ictx.intra_chroma_pred_mode);
        enc.encode_bypass((syntax_idx >> 1) & 1);
        enc.encode_bypass(syntax_idx & 1);
    }
}

#[inline]
fn update_chroma_candidate(
    candidates: &mut [ChromaModeCandidate; 5],
    candidate: ChromaModeCandidate,
) {
    insert_by_cost(candidates, candidate, |entry| entry.cost);
}

/// Decide whether the SATD winner is clear enough to commit directly or needs
/// one exact reconstruction-RDO challenger. Chroma has only five legal modes,
/// so all modes still participate in the proxy ranking; the expensive transform,
/// inverse transform and residual-rate walk are reserved for genuinely ambiguous
/// blocks. 4:4:4 gets the widest window because independent chroma directions are
/// most valuable there, while 4:2:0 uses the tightest window.
#[inline]
fn full_rdo_chroma_count(
    candidates: &[ChromaModeCandidate; 5],
    chroma: crate::fmt::ChromaFormat,
) -> usize {
    let threshold = match chroma {
        crate::fmt::ChromaFormat::Yuv444 => 1.08,
        crate::fmt::ChromaFormat::Yuv422 => 1.05,
        crate::fmt::ChromaFormat::Yuv420 => 1.03,
        crate::fmt::ChromaFormat::Monochrome => return 1,
    };
    if candidates[1].cost <= candidates[0].cost * threshold {
        2
    } else {
        1
    }
}

/// HEVC Table 8-3: luma→chroma intra mode mapping for 4:2:2 (DM_CHROMA).
static MODE_422_MAP: [u8; 35] = [
    0, 1, 2, 2, 2, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 19, 20, 21, 22, 23, 23, 24, 24, 25, 25,
    26, 27, 27, 28, 28, 29, 29, 30, 31,
];

fn mpm_list(cand_a: u8, cand_b: u8) -> [u8; 3] {
    const PLANAR: u8 = 0;
    const DC: u8 = 1;
    const ANG26: u8 = 26;
    if cand_a == cand_b {
        if cand_a < 2 {
            [PLANAR, DC, ANG26]
        } else {
            let m1 = 2 + ((cand_a as i32 - 2 - 1 + 32) % 32) as u8;
            let m2 = 2 + ((cand_a as i32 - 2 + 1) % 32) as u8;
            [cand_a, m1, m2]
        }
    } else {
        let third = if cand_a != PLANAR && cand_b != PLANAR {
            PLANAR
        } else if cand_a != DC && cand_b != DC {
            DC
        } else {
            ANG26
        };
        [cand_a, cand_b, third]
    }
}

/// Decode-order availability for the block containing neighbor pixel (nr,nc),
/// relative to the current block at (cur_r,cur_c). CTUs raster, sub-blocks Z-scan.
fn is_block_decoded(
    nr: usize,
    nc: usize,
    cur_r: usize,
    cur_c: usize,
    ctb: usize,
    width: usize,
) -> bool {
    if nc >= width {
        return false;
    }
    let blk = 8usize;
    let ctus_x = width.div_ceil(ctb);
    let grid = ctb / blk; // sub-blocks per side
    let order = |r: usize, c: usize| -> i64 {
        let ci = (r / ctb) * ctus_x + (c / ctb);
        // Hierarchical Z-scan (Morton) of the sub-block within the CTB.
        let mut sr = ((r % ctb) / blk) as u64;
        let mut sc = ((c % ctb) / blk) as u64;
        let mut z: u64 = 0;
        let mut bit = 0;
        let mut g = grid;
        while g > 1 {
            z |= (sc & 1) << (2 * bit);
            z |= (sr & 1) << (2 * bit + 1);
            sr >>= 1;
            sc >>= 1;
            bit += 1;
            g >>= 1;
        }
        let cells = (grid * grid) as i64;
        ci as i64 * cells + z as i64
    };
    order(nr, nc) < order(cur_r, cur_c)
}

/// Intra RD lambda for `qp`, in the raw sample domain of `bit_depth`.
///
/// `base · 2^((qp−12)/3)` is calibrated for 8-bit distortion. Every extra bit
/// of sample depth scales SSE by 4 at the same QP (the quantizer step scales
/// with it), so λ must scale by 4^(bitDepth−8) too — as HM does by
/// normalizing its distortion. Without it a 10-bit encode weighs rate 16×
/// too lightly and overspends (measured +12% BD-rate on 8→10-bit expanded
/// sources; −5% better than 8-bit once scaled).
fn intra_lambda(qp: u8, bit_depth: u8) -> f32 {
    let depth_scale = (1u32 << (2 * u32::from(bit_depth.saturating_sub(8)))) as f32;
    lambda_base_factor() * 2f32.powf((qp as f32 - 12.0) / 3.0) * depth_scale
}

/// Base factor of the intra lambda `λ = base · 2^((qp−12)/3)` (HM's 0.57).
fn lambda_base_factor() -> f32 {
    LAMBDA_BASE_DEFAULT
}

const LAMBDA_BASE_DEFAULT: f32 = 0.57;

/// Picture-level Cb/Cr QP offset.
///
/// 4:4:4 takes a constant +3: without 4:2:0's QpC table (which already lowers
/// chroma QP at mid/high QP) and with full-resolution chroma, 4:4:4 chroma was
/// overspent. Against the 4:2:0 rule below, +3 is −4.0% / −10.0% (Fast) and
/// −4.2% / −10.2% (Slow) ssimulacra2 / CVVDP BD-rate; +4 trades ~0.6% ss2 for
/// ~1% CVVDP. Keeping the texture ramp under the constant measured worse.
///
/// 4:2:0 and 4:2:2: more chroma bits for textured pictures (mean 8×8
/// log-variance ramping from `LOG_VARIANCE_LOW` to `_HIGH`), none for
/// flat/dark ones whose chroma is already cheap. `DEPTH` is where the two
/// perceptual metrics disagree: ssimulacra2 keeps rewarding chroma bits down
/// to −4, ColorVideoVDP prefers 0 (it spends the bits on luma). −2 is the
/// compromise — against libx265 it is −4.4% / −1.3% (ssimulacra2 / CVVDP
/// BD-rate) on Kodak and −0.6% / +2.9% on jyrki31, versus −5.5% / +0.4% and
/// −0.8% / +6.1% at −4.
///
/// `chroma` is the coded format; it is passed separately because the grid
/// path analyses a luma-only (monochrome) copy of the source.
pub(crate) fn adaptive_chroma_qp_offset(
    yuv: &Yuv,
    chroma: crate::fmt::ChromaFormat,
    lossless: bool,
) -> i8 {
    const OFFSET_444: i8 = 3;
    if lossless {
        return 0;
    }
    if matches!(chroma, crate::fmt::ChromaFormat::Yuv444) {
        return OFFSET_444;
    }
    const DEPTH: f32 = 2.0;
    const LOG_VARIANCE_LOW: f32 = 1.2;
    const LOG_VARIANCE_HIGH: f32 = 2.6;
    let mean_log_variance = crate::aq::picture_mean_ctu_log_variance(yuv);
    let scale = ((mean_log_variance - LOG_VARIANCE_LOW) / (LOG_VARIANCE_HIGH - LOG_VARIANCE_LOW))
        .clamp(0.0, 1.0);
    -((DEPTH * scale).fast_round() as i8)
}

/// Chroma QP derivation from luma QP (HEVC §8.6.1), including the PPS Cb/Cr
/// offset. The mapping table from qPi to QpC applies only to 4:2:0
/// (ChromaArrayType 1); for 4:2:2 (and 4:4:4) QpC = qPi clamped to 51.
fn chroma_qp_for(qp: u8, chroma: crate::fmt::ChromaFormat, cqo: i8) -> u8 {
    let qpi = (qp as i32 + i32::from(cqo)).clamp(0, 57);
    match chroma {
        crate::fmt::ChromaFormat::Yuv420 => {
            static QP_C: [u8; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];
            if qpi < 30 {
                qpi as u8
            } else if qpi > 43 {
                (qpi - 6) as u8
            } else {
                QP_C[(qpi - 30) as usize]
            }
        }
        // Monochrome has no chroma; value is unused. Return luma QP for definiteness.
        crate::fmt::ChromaFormat::Monochrome => qpi.min(51) as u8,
        crate::fmt::ChromaFormat::Yuv422 | crate::fmt::ChromaFormat::Yuv444 => qpi.min(51) as u8,
    }
}

/// Effective chroma rate multiplier relative to the luma lambda. HM applies the
/// inverse relation as a chroma distortion weight; multiplying lambda by
/// `2^((QpC-QpY)/3)` is algebraically identical and avoids touching distortion.
/// Only 4:2:0 has a non-linear QpC mapping in this encoder.
#[inline]
fn chroma_lambda_scale(qp_y: u8, chroma: crate::fmt::ChromaFormat, cqo: i8) -> f32 {
    const DELTA_SCALE: [f32; 7] = [
        1.0,
        0.793_700_5,
        0.629_960_54,
        0.5,
        0.396_850_26,
        0.314_980_27,
        0.25,
    ];
    let qp_c = chroma_qp_for(qp_y, chroma, cqo);
    let delta = qp_y as i32 - qp_c as i32;
    if (0..=6).contains(&delta) {
        DELTA_SCALE[delta as usize]
    } else {
        // Negative delta (chroma QP above luma via the PPS offset) or beyond the
        // table: exact 2^(−delta/3), matching the table's law.
        2f32.powf(-(delta as f32) / 3.0)
    }
}

struct CuGeometry {
    lu_row: usize,
    lu_col: usize,
    ch_row: usize,
    ch_col: usize,
    yw_stride: usize,
    src_yh: usize,
    cw_stride: usize,
    src_cw: usize,
    src_ch: usize,
    /// Stride of the 4×4 luma prediction-mode map used for MPM derivation.
    mode_stride: usize,
}

/// The three entropy-coding state objects, threaded together so the per-CU
/// coding functions take one argument instead of three. Holds mutable borrows
/// so callers keep ownership (the RD trials clone the underlying objects and
/// build a fresh bundle per trial).
struct Entropy<'a, W: CabacWriter> {
    enc: &'a mut W,
    ctx: &'a mut ContextSet,
    ictx: &'a mut IntraModeContexts,
}

struct CuSrcPlanes<'a> {
    y: &'a [u16],
    cb: &'a [u16],
    cr: &'a [u16],
    src_yw: usize,
}

struct CuRecPlanes<'a> {
    y: &'a mut [u16],
    cb: &'a mut [u16],
    cr: &'a mut [u16],
}

struct CuParams {
    qp: u8,
    cqo: i8,
    chroma: crate::fmt::ChromaFormat,
    bit_depth: crate::fmt::BitDepth,
    /// Luma CU/prediction side: 8, 16, or 32. The root TU may either match
    /// this size or split once into four child TUs.
    lu: usize,
    /// Frame-constant intra RD multiplier, precomputed once from the slice QP.
    lambda: f32,
    /// Lossless (transquant-bypass) coding: code `cu_transquant_bypass_flag = 1`,
    /// skip transform/quantization, and apply inferred RDPCM for pure H/V modes.
    lossless: bool,
    /// Screen-content coding: `palette_mode_flag` is present in this CU's syntax.
    scc: bool,
    /// IntraBC: this CU carries `cu_skip_flag` / `pred_mode_flag` and may be a
    /// block copy.
    ibc: bool,
}

/// CU-QP-delta state for one 64x64 quantization group. The state is copied for
/// speculative RDO branches and committed only by the selected coding path.
#[derive(Clone, Copy, Debug)]
struct AqCtuState {
    enabled: bool,
    predictor: u8,
    target: u8,
    coded: bool,
    /// The chroma QP offset group state (RExt `cu_chroma_qp_offset`), which
    /// shares the quantization groups.
    chroma: ChromaQpAdj,
}

/// `IsCuChromaQpOffsetCoded` bookkeeping of the current chroma QP offset
/// group: `idx` is the value [`encode_cu_chroma_qp_offset`] codes (0 = flag
/// 0, else 1 + list index) and the offset every chroma QP of the group uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ChromaQpAdj {
    enabled: bool,
    idx: u8,
    coded: bool,
}

impl AqCtuState {
    #[inline]
    fn resolved_qp(self) -> u8 {
        if !self.enabled || self.coded {
            self.target
        } else {
            self.predictor
        }
    }
}

/// Encode HEVC `cu_qp_delta_abs` and `cu_qp_delta_sign_flag`. The absolute
/// value uses truncated unary with cMax=5, followed by bypass EG0 for larger
/// values (HEVC §9.3.3.5). AQ clamps per-group offsets to ±MAX_AQ_OFFSET (so a
/// delta against the predicted QP can reach twice that), and the complete binarizer
/// avoids baking that policy into the syntax writer.
fn encode_cu_qp_delta<W: CabacWriter>(enc: &mut W, ctx: &mut ContextSet, aq: &mut AqCtuState) {
    if !aq.enabled || aq.coded {
        return;
    }
    let delta = i32::from(aq.target) - i32::from(aq.predictor);
    let abs = delta.unsigned_abs();
    let prefix = abs.min(5);
    for bin in 0..prefix {
        enc.encode_bin(1, &mut ctx.cu_qp_delta_abs[usize::from(bin != 0)]);
    }
    if prefix < 5 {
        enc.encode_bin(0, &mut ctx.cu_qp_delta_abs[usize::from(prefix != 0)]);
    } else {
        let code_num = abs - 5;
        let value = code_num + 1;
        let order = 31 - value.leading_zeros();
        for _ in 0..order {
            enc.encode_bypass(1);
        }
        enc.encode_bypass(0);
        for bit in (0..order).rev() {
            enc.encode_bypass(((value >> bit) & 1) as u8);
        }
    }
    if abs != 0 {
        enc.encode_bypass(u8::from(delta < 0));
    }
    aq.coded = true;
}

/// `chroma_qp_offset()` of a transform unit with a coded chroma residual
/// (§7.3.8.10, once per chroma QP offset group): `cu_chroma_qp_offset_flag`,
/// then `cu_chroma_qp_offset_idx` as truncated unary (cMax = list length − 1)
/// on its single context.
fn encode_cu_chroma_qp_offset<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    aq: &mut AqCtuState,
) {
    let state = &mut aq.chroma;
    if !state.enabled || state.coded {
        return;
    }
    enc.encode_bin(u8::from(state.idx != 0), &mut ctx.cu_chroma_qp_offset_flag);
    if state.idx != 0 {
        let value = usize::from(state.idx - 1);
        let max = CHROMA_QP_OFFSET_LIST.len() - 1;
        for _ in 0..value {
            enc.encode_bin(1, &mut ctx.cu_chroma_qp_offset_idx);
        }
        if value < max {
            enc.encode_bin(0, &mut ctx.cu_chroma_qp_offset_idx);
        }
    }
    state.coded = true;
}

/// The QP syntax at the head of a transform unit's residuals: `cu_qp_delta`
/// when any residual is coded, `chroma_qp_offset()` when a chroma one is.
#[inline]
fn encode_cu_qp_delta_if_needed<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    aq: &mut AqCtuState,
    need_qp: bool,
    cbf_chroma: bool,
) {
    if need_qp {
        encode_cu_qp_delta(enc, ctx, aq);
    }
    if cbf_chroma {
        encode_cu_chroma_qp_offset(enc, ctx, aq);
    }
}

/// Frame-constant coding parameters threaded through the CTU/CU intra RD search.
#[derive(Clone, Copy)]
struct SliceCoding {
    qp: u8,
    /// Shared Cb/Cr QP offset for this picture (see `adaptive_chroma_qp_offset`).
    cqo: i8,
    lambda: f32,
    lossless: bool,
    /// Screen-content tools: every CU ≤ MaxTbSize may be coded as a palette CU.
    scc: bool,
    /// IntraBC: the picture is a P slice referencing itself, so every CU may
    /// instead be coded as a block copy from the already-reconstructed area.
    ibc: bool,
}

/// Mutable reconstruction and neighbor-map state for coding one CTU (or a WPP row
/// band): the padded reconstruction planes plus the per-8×8 CU-depth and per-4×4
/// intra-mode maps and their strides. Passed by value so a per-CTU reborrow yields
/// plain `&mut [_]` fields (the body uses them directly).
struct CtuRecState<'a> {
    rec_y: &'a mut [u16],
    rec_cb: &'a mut [u16],
    rec_cr: &'a mut [u16],
    mode_map: &'a mut [u8],
    cu_depth: &'a mut [u8],
    edge_v: &'a mut [u8],
    edge_h: &'a mut [u8],
    bv_map: &'a mut [crate::ibc::FieldEntry],
    qp_map: &'a mut [u8],
    cu_stride: usize,
    mode_stride: usize,
}

/// How one region (whole picture or one HEVC tile) is parallelized and terminated.
#[derive(Clone, Copy)]
struct ParallelPlan<'a> {
    wpp: bool,
    threads: usize,
    tile_cols: usize,
    tile_rows: usize,
    pool: &'a crate::pool::ThreadPool,
}

/// Luma position/stride geometry for committing one split (NxN child) TB.
#[derive(Clone, Copy)]
struct LumaSplitGeom {
    stride: usize,
    coded_yh: usize,
    block_row: usize,
    block_col: usize,
    parent: usize,
}

/// Per-TB luma coding parameters and pixel-format constants.
#[derive(Clone, Copy)]
struct LumaTbCoding {
    mode: u8,
    qp: u8,
    bit_depth: u8,
    max_val: u16,
    neutral: u16,
    lambda: f32,
    lossless: bool,
}

/// The four chroma planes involved in a chroma-TB decision: the two source planes
/// and the two mutable reconstruction planes.
struct ChromaPlanes<'a> {
    src_cb: &'a [u16],
    src_cr: &'a [u16],
    rec_cb: &'a mut [u16],
    rec_cr: &'a mut [u16],
}

/// Chroma/luma stride + position geometry shared by chroma-TB commit and search.
#[derive(Clone, Copy)]
struct ChromaSplitGeom {
    src_cw: usize,
    src_ch: usize,
    cw_stride: usize,
    coded_ch_h: usize,
    lu_row: usize,
    lu_col: usize,
    parent_luma: usize,
    yw_stride: usize,
    coded_yh: usize,
}

/// Chroma coding parameters and pixel-format constants (no per-candidate mode).
#[derive(Clone, Copy)]
struct ChromaCoding {
    chroma: crate::fmt::ChromaFormat,
    chroma_qp: u8,
    bit_depth: u8,
    max_val: u16,
    lambda: f32,
}

/// Options for one chroma-mode RD evaluation.
struct ChromaEvalOpts {
    candidate: ChromaModeCandidate,
    estimate_rate: bool,
    winner_rdoq: bool,
    cost_limit: f32,
    /// Offset of this TU's reconstructed luma residual in
    /// `ccp_child_luma_res` when its DM chroma may use cross-component
    /// prediction (4:4:4, coded luma, the picture enables the tool).
    ccp_luma: Option<usize>,
}

/// Stride/position geometry for the PART_NxN intra CU coder.
#[derive(Clone, Copy)]
struct NxnGeom {
    lu_row: usize,
    lu_col: usize,
    yw_stride: usize,
    src_yh: usize,
    cw_stride: usize,
    src_cw: usize,
    src_ch: usize,
    coded_yh: usize,
    coded_ch_h: usize,
    mode_stride: usize,
}

/// Coding parameters for the PART_NxN intra CU coder.
#[derive(Clone, Copy)]
struct NxnParams {
    qp_slice: u8,
    cqo: i8,
    qp: u8,
    chroma: crate::fmt::ChromaFormat,
    bit_depth: crate::fmt::BitDepth,
    lambda: f32,
}

/// Luma position of one CU: min-CU grid row/col and the CU side (8/16/32).
#[derive(Clone, Copy)]
struct CuPos {
    lu_row: usize,
    lu_col: usize,
    lu: usize,
}

struct ChromaTb {
    cb_zz: [i16; 1024],
    cb_nz: bool,
    cr_zz: [i16; 1024],
    cr_nz: bool,
}

impl ChromaTb {
    const fn new() -> Self {
        Self {
            cb_zz: [0; 1024],
            cb_nz: false,
            cr_zz: [0; 1024],
            cr_nz: false,
        }
    }
}

/// Packed coefficient storage for both the normal one-level transform search and
/// the complete 32→16→8→4 lossless quadtree. Chroma coefficients follow child
/// Z-order and, for 4:2:2, upper/lower TB order inside each child. Keeping this in
/// the persistent compression context avoids per-CU allocation.
struct TuTreeScratch {
    y_zz: [i16; 1024],
    cb_zz: [i16; 1024],
    cr_zz: [i16; 1024],
    y_nz: [bool; 4],
    cb_nz: [bool; 8],
    cr_nz: [bool; 8],
    y_scan_idx: [u8; 4],
    /// transform_skip_flag of each 4×4 luma child (always false for larger TBs).
    y_ts: [bool; 4],
    /// Whether each 4×4 luma child is coded with implicit RDPCM (transform
    /// skip + intra mode 10/26 with the tool on), which turns its sign hiding
    /// off (§7.3.8.11).
    y_rdpcm: [bool; 4],
    chroma_scan_idx: [u8; 8],
    /// Whether each child TU's chroma uses the DM mode — with a coded luma
    /// residual, the condition for `cross_comp_pred()` in a 4:4:4 picture
    /// that enables cross-component prediction.
    chroma_dm: [bool; 4],
    /// Each child TU's ResScaleVal for Cb and Cr (0 = no prediction).
    ccp_scale: [[i8; 2]; 4],
    split: [bool; 85],
    node_y_nz: [bool; 85],
    node_y_scan_idx: [u8; 85],
    node_cb_nz: [[bool; 2]; 85],
    node_cr_nz: [[bool; 2]; 85],
    node_chroma_offset: [[u16; 2]; 85],
    node_chroma_side: [u8; 85],
    node_chroma_scan_idx: [u8; 85],
}

impl TuTreeScratch {
    const fn new() -> Self {
        Self {
            y_zz: [0; 1024],
            cb_zz: [0; 1024],
            cr_zz: [0; 1024],
            y_nz: [false; 4],
            cb_nz: [false; 8],
            cr_nz: [false; 8],
            y_scan_idx: [0; 4],
            y_ts: [false; 4],
            y_rdpcm: [false; 4],
            chroma_scan_idx: [0; 8],
            chroma_dm: [false; 4],
            ccp_scale: [[0; 2]; 4],
            split: [false; 85],
            node_y_nz: [false; 85],
            node_y_scan_idx: [0; 85],
            node_cb_nz: [[false; 2]; 85],
            node_cr_nz: [[false; 2]; 85],
            node_chroma_offset: [[0; 2]; 85],
            node_chroma_side: [0; 85],
            node_chroma_scan_idx: [0; 85],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TuLayout {
    Unsplit,
    Split,
    Recursive,
}

/// Per-slice reusable working set for CU prediction, transform and RDO. Keeping
/// the largest 32×32 buffers in one heap allocation removes repeated stack
/// zeroing and return-value memmoves from every mode/CU while remaining safe and
/// naturally private to each parallel tile encoder.
#[repr(align(64))]
pub(crate) struct CompressionContext {
    satd: crate::cost::SatdFn,
    fwd_transform: crate::hevc_transform::FwdTransformFn,
    inv_transform: crate::hevc_transform::InvTransformFn,
    dequantize: crate::hevc_transform::DequantizeFn,
    last_tu_layout: TuLayout,
    orig: Box<[u16]>,
    chroma_orig_cb: Box<[u16]>,
    chroma_orig_cr: Box<[u16]>,
    pred: Box<[u16]>,
    best_pred: Box<[u16]>,
    reconstructed: Box<[u16]>,
    residual: Box<[i32]>,
    best_residual: Box<[i32]>,
    coeff: Box<[i32]>,
    best_coeff: Box<[i32]>,
    /// 8×8 luma samples indexed by mode, and coefficients by proxy shortlist slot.
    pred8: Box<[[u16; 64]; 35]>,
    coeff8: Box<[[i32; 64]; MAX_RD_MODES]>,
    dequant: Box<[i32]>,
    inverse: Box<[i32]>,
    transform_tmp: Box<[i32]>,
    levels: Box<[i16]>,
    best_levels: Box<[i16]>,
    scanned: [i16; 1024],
    angular: intra::AngularScratch,
    chroma_tbs: [ChromaTb; 2],
    tu_tree: TuTreeScratch,
    rdoq: crate::hevc_transform::RdoqScratch,
    cu64: Cu64Scratch,
    /// When set (Speed::Slow), the reconstructed intra shortlist is RDOQ'd
    /// inside the RD loop rather than only the committed winner.
    rdoq_in_loop: bool,
    /// Intra modes of a lossy CU that get the exact reconstruction pass:
    /// [`LUMA_EXACT_RD_CANDIDATES`] unless an inter picture's
    /// [`Shortcuts`] say fewer for the CU at hand.
    intra_exact_candidates: usize,
    /// `implicit_rdpcm_enabled_flag`. Drives three things that must agree: the
    /// SPS range-extension bit, whether lossless residuals are differentially
    /// coded, and whether the intra boundary filter is suppressed.
    implicit_rdpcm: bool,
    /// `persistent_rice_adaptation_enabled_flag`, as requested by the caller.
    /// The SPS bit and the residual coder's `StatCoeff` state must agree, so
    /// both derive from [`persistent_rice_enabled`] with this value.
    persistent_rice: bool,
    /// Picture-level coding tools the PPS enables (see [`PictureTools`]).
    tools: PictureTools,
    /// ResScaleVal for Cb and Cr of the unsplit TU of the CU being coded.
    unsplit_ccp_scale: [i8; 2],
    /// Reconstructed luma residual of the unsplit TU, the cross-component
    /// predictor of its chroma residuals.
    ccp_luma_res: Box<[i32]>,
    /// The same for the four child TUs of a split TU or PART_NxN, packed by
    /// child index.
    ccp_child_luma_res: Box<[i32]>,
    /// Cb/Cr scales the last [`evaluate_chroma_mode`] call coded with.
    eval_ccp_scale: [i8; 2],
    /// Slice/tile/WPP-row persistent palette predictor (SCC §9.3.2.3). It lives
    /// in the workspace rather than the context set because RD trials must read
    /// it without paying for a clone; only a committing sink updates it.
    palette_pred: crate::palette::PalettePredictor,
    /// Palette analysis working set for the CU currently under evaluation.
    palette_cand: Box<crate::palette::PaletteCu>,
    palette_runs: Vec<crate::palette::PaletteRun>,
    /// Color lookup table reused by every block histogram.
    palette_colors: Box<crate::palette::ColorIndex>,
    /// Block vector of the CU just coded, or `None` when it was intra/palette.
    /// Read back by [`encode_cu_leaf`] to publish the motion field.
    last_cu_bv: Option<(i16, i16)>,
    /// [`inter_quantize`]'s levels in scan order, reconstruction, and whether
    /// each block has a nonzero level. Blocks are packed by sample count.
    inter_zz: Vec<i16>,
    inter_rec: Vec<u16>,
    inter_nz: [bool; INTER_TBS],
    /// Keep the incumbent's residual trial available while pricing a challenger.
    inter_residual_backup: InterResidualBackup,
    /// [`predict_inter`]'s prediction of the current block.
    inter_pred_y: Vec<u16>,
    /// Incumbent prediction across merge, motion and transform-split trials.
    saved_pred: [Vec<u16>; 3],
    /// A CU's prediction while it is assembled from two prediction units,
    /// and the source of one unit.
    unit_pred_y: Vec<u16>,
    unit_pred_cb: Vec<u16>,
    unit_pred_cr: Vec<u16>,
    unit_src: Vec<u16>,
    inter_pred_cb: Vec<u16>,
    inter_pred_cr: Vec<u16>,
    /// Source luma block for the motion search.
    inter_src: Vec<u16>,
    interp: crate::motion::InterpScratch,
    /// Each list's intermediate prediction of a bi-predicted block: luma,
    /// then Cb, then Cr.
    inter_mid: [Vec<u16>; 2],
    /// Motion field entry of the last coded CU when it was an inter CU.
    last_cu_motion: Option<CuMotion>,
    decisions: DecisionCache,
    /// Weighted prediction of the picture being coded.
    pred_weights: Option<PredWeights>,
    /// Buffers of [`search_cu32`], taken out while it runs.
    cu_search: Cu32Search,
}

#[derive(Default)]
struct InterResidualBackup {
    zz: Vec<i16>,
    rec: Vec<u16>,
    nz: [bool; INTER_TBS],
}

/// Per-TU coefficient storage for the 64×64-CU (four-32×32-TU) CTU path: four
/// 32×32 luma TBs plus four 16×16 chroma TB pairs, in Z order.
struct Cu64Scratch {
    y_zz: Box<[[i16; 1024]]>,
    cb_zz: Box<[[i16; 256]]>,
    cr_zz: Box<[[i16; 256]]>,
    y_nz: Box<[bool]>,
    cb_nz: Box<[bool]>,
    cr_nz: Box<[bool]>,
}

impl Cu64Scratch {
    fn new() -> Self {
        Self {
            y_zz: vec![[0; 1024]; 4].into_boxed_slice(),
            cb_zz: vec![[0; 256]; 4].into_boxed_slice(),
            cr_zz: vec![[0; 256]; 4].into_boxed_slice(),
            y_nz: vec![false; 4].into_boxed_slice(),
            cb_nz: vec![false; 4].into_boxed_slice(),
            cr_nz: vec![false; 4].into_boxed_slice(),
        }
    }
}

impl CompressionContext {
    /// Reconstruct the quantized residual before any cross-component
    /// contribution. A cleared CBF makes the inverse identically zero.
    #[inline]
    fn inverse_residual(&mut self, n: usize, qp: u8, bit_depth: u8, luma: bool, nonzero: bool) {
        if !nonzero {
            self.inverse[..n * n].fill(0);
            return;
        }
        crate::hevc_transform::run_dequantize(
            self.dequantize,
            &self.levels,
            n,
            qp,
            bit_depth,
            self.tools.scaling.and_then(|s| s.factor(n, luma)),
            &mut self.dequant,
        );
        crate::hevc_transform::run_inv_transform(
            self.inv_transform,
            &self.dequant,
            n,
            bit_depth,
            &mut self.inverse,
            &mut self.transform_tmp,
            luma,
        );
    }

    #[inline]
    fn luma_trial_distortion(
        &mut self,
        n: usize,
        qp: u8,
        bit_depth: u8,
        max_val: u16,
        nonzero: bool,
    ) -> f32 {
        let len = n * n;
        let rec = if nonzero {
            self.inverse_residual(n, qp, bit_depth, true, nonzero);
            intra::reconstruct_into(
                &self.pred[..len],
                &self.inverse[..len],
                n,
                max_val,
                &mut self.reconstructed,
            );
            &self.reconstructed[..len]
        } else {
            &self.pred[..len]
        };
        block_sse(&self.orig[..len], rec, n)
    }

    #[inline]
    fn chroma_source(&self, component: usize, offset: usize, len: usize) -> &[u16] {
        let plane = if component == 0 {
            &self.chroma_orig_cb
        } else {
            &self.chroma_orig_cr
        };
        &plane[offset..offset + len]
    }

    pub(crate) fn new() -> Self {
        Self {
            satd: crate::cost::resolve_satd(),
            fwd_transform: crate::hevc_transform::resolve_fwd_transform(),
            inv_transform: crate::hevc_transform::resolve_inv_transform(),
            dequantize: crate::hevc_transform::resolve_dequantize(),
            last_tu_layout: TuLayout::Unsplit,
            orig: vec![0; 1024].into_boxed_slice(),
            chroma_orig_cb: vec![0; 1024].into_boxed_slice(),
            chroma_orig_cr: vec![0; 1024].into_boxed_slice(),
            pred: vec![0; 1024].into_boxed_slice(),
            best_pred: vec![0; 1024].into_boxed_slice(),
            reconstructed: vec![0; 1024].into_boxed_slice(),
            residual: vec![0; 1024].into_boxed_slice(),
            best_residual: vec![0; 1024].into_boxed_slice(),
            coeff: vec![0; 1024].into_boxed_slice(),
            best_coeff: vec![0; 1024].into_boxed_slice(),
            pred8: Box::new([[0; 64]; 35]),
            coeff8: Box::new([[0; 64]; MAX_RD_MODES]),
            dequant: vec![0; 1024].into_boxed_slice(),
            inverse: vec![0; 1024].into_boxed_slice(),
            transform_tmp: vec![0; 1024].into_boxed_slice(),
            levels: vec![0; 1024].into_boxed_slice(),
            best_levels: vec![0; 1024].into_boxed_slice(),
            scanned: [0; 1024],
            angular: intra::AngularScratch::new(),
            chroma_tbs: [ChromaTb::new(), ChromaTb::new()],
            tu_tree: TuTreeScratch::new(),
            rdoq: crate::hevc_transform::RdoqScratch::new(),
            cu64: Cu64Scratch::new(),
            rdoq_in_loop: false,
            intra_exact_candidates: LUMA_EXACT_RD_CANDIDATES,
            implicit_rdpcm: false,
            persistent_rice: true,
            tools: PictureTools::default(),
            unsplit_ccp_scale: [0; 2],
            ccp_luma_res: vec![0; 1024].into_boxed_slice(),
            ccp_child_luma_res: vec![0; 1024].into_boxed_slice(),
            eval_ccp_scale: [0; 2],
            palette_pred: crate::palette::PalettePredictor::default(),
            palette_cand: crate::palette::PaletteCu::new(),
            palette_runs: Vec::new(),
            palette_colors: crate::palette::ColorIndex::new(),
            last_cu_bv: None,
            inter_zz: Vec::new(),
            inter_rec: Vec::new(),
            inter_nz: [false; INTER_TBS],
            inter_residual_backup: InterResidualBackup::default(),
            inter_pred_y: Vec::new(),
            saved_pred: Default::default(),
            unit_pred_y: Vec::new(),
            unit_pred_cb: Vec::new(),
            unit_pred_cr: Vec::new(),
            unit_src: Vec::new(),
            inter_pred_cb: Vec::new(),
            inter_pred_cr: Vec::new(),
            inter_src: Vec::new(),
            interp: crate::motion::InterpScratch::default(),
            inter_mid: [Vec::new(), Vec::new()],
            last_cu_motion: None,
            decisions: [None; DECISION_SLOTS],
            pred_weights: None,
            cu_search: Cu32Search::default(),
        }
    }

    fn swap_inter_prediction(&mut self) {
        let [y, cb, cr] = &mut self.saved_pred;
        std::mem::swap(y, &mut self.inter_pred_y);
        std::mem::swap(cb, &mut self.inter_pred_cb);
        std::mem::swap(cr, &mut self.inter_pred_cr);
    }

    // These buffers are enough to commit a prepared non-skip trial even
    // after another motion has replaced the scratch prediction.
    fn swap_inter_residuals(&mut self) {
        let backup = &mut self.inter_residual_backup;
        std::mem::swap(&mut self.inter_zz, &mut backup.zz);
        std::mem::swap(&mut self.inter_rec, &mut backup.rec);
        std::mem::swap(&mut self.inter_nz, &mut backup.nz);
    }

    #[inline]
    fn satd(&self, orig: &[u16], pred: &[u16], n: usize) -> u32 {
        // SAFETY: the resolver selects only implementations supported by the CPU.
        unsafe { (self.satd)(orig, pred, n) }
    }
}

/// Coded and source plane dimensions for a frame, shared by the per-CU coding
/// and RD-distortion routines. `w`/`cw` are the 64-aligned coded luma/chroma
/// strides; `src_*` are the true (pre-padding) source plane extents used for
/// edge clamping; `sub_w`/`sub_h` are the chroma subsampling factors.
#[derive(Clone, Copy)]
struct PlaneStrides {
    /// Coded picture width = luma plane stride (a multiple of 8, not of the
    /// CTB size: right-edge CTBs may be partial).
    w: usize,
    /// Coded picture height.
    h: usize,
    src_yw: usize,
    src_yh: usize,
    cw: usize,
    src_cw: usize,
    src_ch: usize,
    sub_w: usize,
    sub_h: usize,
}

/// How a CU-quadtree node relates to the coded picture (§7.3.8.4).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NodeFit {
    /// Entirely inside: split_cu_flag is coded (above the minimum CB size).
    Inside,
    /// Crosses the right/bottom picture edge: the split is inferred, no flag.
    Crossing,
    /// Entirely outside: not coded at all.
    Outside,
}

#[inline]
fn node_fit(strides: PlaneStrides, row: usize, col: usize, size: usize) -> NodeFit {
    if row >= strides.h || col >= strides.w {
        NodeFit::Outside
    } else if row + size > strides.h || col + size > strides.w {
        NodeFit::Crossing
    } else {
        NodeFit::Inside
    }
}

/// Mutable picture state shared by recursive CU decisions. All maps are indexed
/// on the SPS minimum-CU (8×8 luma) grid.
struct CuTreeState<'a> {
    yuv: &'a Yuv,
    /// Shared Cb/Cr QP offset for this picture.
    cqo: i8,
    rec_y: &'a mut [u16],
    rec_cb: &'a mut [u16],
    rec_cr: &'a mut [u16],
    strides: PlaneStrides,
    qp: u8,
    lambda: f32,
    mode_map: &'a mut [u8],
    cu_depth: &'a mut [u8],
    edge_v: &'a mut [u8],
    edge_h: &'a mut [u8],
    bv_map: &'a mut [crate::ibc::FieldEntry],
    qp_map: &'a mut [u8],
    cu_stride: usize,
    mode_stride: usize,
    lossless: bool,
    scc: bool,
    ibc: bool,
    /// Source-block hash index for the IntraBC search, built once per region.
    ibc_hash: Option<&'a crate::ibc::HashTable>,
    /// Reference pictures of a video P or B picture: every CU may instead be
    /// predicted from them.
    inter_ref: Option<InterRef<'a>>,
    aq: AqCtuState,
    /// This CTU's AQ offsets, one per quantization group in Z order.
    qg_offsets: [i8; crate::aq::QGS_PER_CTU],
    /// This CTU's chroma QP offsets per group (RExt list; all zero when off).
    chroma_qg: [i8; crate::aq::QGS_PER_CTU],
    /// The picture's PPS Cb/Cr offset; `cqo` is this plus the group's offset.
    pic_cqo: i8,
    slice_qp: u8,
    slice_lambda: f32,
    /// qPY_PREV: QpY of the last CU of the previous quantization group in
    /// decoding order (§8.6.1), threaded across CTUs and reset per WPP row /
    /// region by the caller.
    prev_qp: u8,
    scratch: &'a mut CompressionContext,
}

/// λ ∝ 2^(QP/3): the scale for an AQ QP offset of −MAX_AQ_OFFSET..=MAX_AQ_OFFSET.
static AQ_LAMBDA_SCALE: [f32; 13] = [
    0.25,
    0.314_980_27,
    0.396_850_26,
    0.5,
    0.629_960_54,
    0.793_700_5,
    1.0,
    1.259_921_1,
    1.587_401,
    2.0,
    2.519_842,
    3.174_802,
    4.0,
];
const MAX_AQ: i16 = crate::aq::MAX_AQ_OFFSET as i16;
const _: () = assert!(AQ_LAMBDA_SCALE.len() == 2 * MAX_AQ as usize + 1);

impl CuTreeState<'_> {
    /// Begin a quantization group at the quadtree node (`row`, `col`, `size`)
    /// if the node is at least QG_SIZE (§7.3.8.4 resets IsCuQpDeltaCoded
    /// there; smaller nodes stay in their parent's group): set the node's AQ
    /// target QP and λ and derive the predicted QP per §8.6.1. qPY_A/qPY_B
    /// come from the coded CU left of / above the group when it lies in the
    /// same CTB (the per-4×4 `qp_map` holds each coded CU's QpY exactly as a
    /// decoder derives it), otherwise from qPY_PREV.
    /// Whether the leaf trial that just ran coded its CU as a skipped CU.
    /// (Also stopping at cheap non-skipped inter CUs was measured: any
    /// threshold that saved 15% of the time cost 9% in bitrate.)
    fn last_trial_skipped(&self) -> bool {
        self.scratch
            .last_cu_motion
            .and_then(|motion| crate::motion::Motion::unpack(motion.first))
            .is_some_and(|m| m.skip)
    }

    /// Record a leaf trial's outcome (`None` = intra) in the motion field of
    /// a video P or B picture, so that the trials of the CUs after it derive
    /// their merge and AMVP candidates from what its neighbors would be
    /// rather than from whatever was there before. The commit pass rewrites
    /// every entry.
    fn publish_trial_motion(
        &mut self,
        row: usize,
        col: usize,
        size: usize,
        motion: Option<CuMotion>,
    ) {
        if self.inter_ref.is_none() {
            return;
        }
        motion
            .unwrap_or(CuMotion {
                first: crate::ibc::BV_INTRA,
                second: None,
                cbf: None,
            })
            .write(&mut *self.bv_map, self.mode_stride, row, col, size);
    }

    fn start_qg(&mut self, row: usize, col: usize, size: usize) {
        if !self.aq.enabled || size < crate::aq::QG_SIZE {
            return;
        }
        // A node larger than one group (a 32×32 CU, or the 64 node) carries a
        // single cu_qp_delta: code it at the mean of the groups it covers.
        let side = (size / crate::aq::QG_SIZE).min(64 / crate::aq::QG_SIZE);
        let (qr0, qc0) = (
            (row % 64) / crate::aq::QG_SIZE,
            (col % 64) / crate::aq::QG_SIZE,
        );
        let mut sum = 0i16;
        let mut chroma_sum = 0i16;
        for qr in qr0..qr0 + side {
            for qc in qc0..qc0 + side {
                sum += i16::from(self.qg_offsets[crate::aq::qg_z(qr, qc)]);
                chroma_sum += i16::from(self.chroma_qg[crate::aq::qg_z(qr, qc)]);
            }
        }
        let offset = (f32::from(sum) / (side * side) as f32).fast_round() as i16;
        let target = (i16::from(self.slice_qp) + offset).clamp(0, 51) as u8;
        let delta = (i16::from(target) - i16::from(self.slice_qp)).clamp(-MAX_AQ, MAX_AQ);
        let qp_at = |r: usize, c: usize| self.qp_map[(r / 4) * self.mode_stride + c / 4];
        let a = if !col.is_multiple_of(64) {
            qp_at(row, col - 1)
        } else {
            self.prev_qp
        };
        let b = if !row.is_multiple_of(64) {
            qp_at(row - 1, col)
        } else {
            self.prev_qp
        };
        self.qp = target;
        self.lambda = self.slice_lambda * AQ_LAMBDA_SCALE[(delta + MAX_AQ) as usize];
        // The chroma QP offset group (same node): one offset for the groups
        // the node covers, applied to every chroma QP derived below it.
        let chroma_enabled = self.aq.chroma.enabled;
        let chroma_offset = if chroma_enabled {
            (f32::from(chroma_sum) / (side * side) as f32)
                .fast_round()
                .clamp(-3.0, 3.0) as i8
        } else {
            0
        };
        self.cqo = self.pic_cqo + chroma_offset;
        self.aq = AqCtuState {
            enabled: true,
            predictor: ((u16::from(a) + u16::from(b) + 1) >> 1) as u8,
            target,
            coded: false,
            chroma: ChromaQpAdj {
                enabled: chroma_enabled,
                idx: chroma_qp_list_index(chroma_offset),
                coded: false,
            },
        };
    }

    /// Close the quantization group begun at a node of `size`: its last CU's
    /// QpY becomes qPY_PREV for the next group.
    fn end_qg(&mut self, size: usize) {
        if self.aq.enabled && size >= crate::aq::QG_SIZE {
            self.prev_qp = self.aq.resolved_qp();
        }
    }
}

#[inline]
fn split_cu_context(depths: &[u8], row: usize, col: usize, depth: u8, stride: usize) -> usize {
    let br = row / 8;
    let bc = col / 8;
    let left_deeper = bc > 0 && depths[br * stride + bc - 1] > depth;
    let above_deeper = br > 0 && depths[(br - 1) * stride + bc] > depth;
    left_deeper as usize + above_deeper as usize
}

#[inline]
fn fill_cu_depth(depths: &mut [u8], row: usize, col: usize, size: usize, depth: u8, stride: usize) {
    let side = size / 8;
    let br0 = row / 8;
    let bc0 = col / 8;
    for r in 0..side {
        depths[(br0 + r) * stride + bc0..(br0 + r) * stride + bc0 + side].fill(depth);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn encode_cu_leaf<W: CabacWriter>(
    cab: &mut W,
    ctx: &mut ContextSet,
    ictx: &mut IntraModeContexts,
    state: &mut CuTreeState<'_>,
    row: usize,
    col: usize,
    size: usize,
    depth: u8,
) {
    let coded_h = state.rec_y.len() / state.strides.w;
    let ibc_ctx = state.ibc_hash.map(|hash| IbcCtx {
        hash,
        bv_map: &*state.bv_map,
        mode_stride: state.mode_stride,
        coded_w: state.strides.w,
        coded_h,
    });
    let inter = inter_ctx_at(state.inter_ref, &*state.bv_map, state.mode_stride, row, col);
    code_one_cu(
        Entropy {
            enc: cab,
            ctx,
            ictx,
        },
        state.yuv,
        CuRecPlanes {
            y: &mut *state.rec_y,
            cb: &mut *state.rec_cb,
            cr: &mut *state.rec_cr,
        },
        CuPos {
            lu_row: row,
            lu_col: col,
            lu: size,
        },
        state.strides,
        SliceCoding {
            qp: state.qp,
            cqo: state.cqo,
            lambda: state.lambda,
            lossless: state.lossless,
            scc: state.scc,
            ibc: state.ibc,
        },
        &mut *state.mode_map,
        state.mode_stride,
        &mut state.aq,
        &mut *state.scratch,
        ibc_ctx,
        inter,
    );
    fill_cu_qp(
        &mut *state.qp_map,
        state.mode_stride,
        row,
        col,
        size,
        state.aq.resolved_qp(),
    );
    // Publish the CU's deblocking edges and motion field. An IntraBC CU's only
    // transform edge is its own boundary, and its boundary strength depends on
    // what sits across it, so it is marked separately from the intra path's
    // unconditional strength 2.
    let motion = state.scratch.last_cu_motion;
    match state.scratch.last_cu_bv {
        _ if motion.is_some() => mark_inter_edges(
            &mut *state.edge_v,
            &mut *state.edge_h,
            &*state.bv_map,
            state.mode_stride,
            row,
            col,
            size,
            motion.expect("checked by the guard"),
        ),
        None => mark_deblock_edges(
            &mut *state.edge_v,
            &mut *state.edge_h,
            state.mode_stride,
            row,
            col,
            size,
            state.scratch.last_tu_layout,
            &state.scratch.tu_tree.split,
        ),
        Some(bv) => mark_ibc_edges(
            &mut *state.edge_v,
            &mut *state.edge_h,
            &*state.bv_map,
            state.mode_stride,
            row,
            col,
            size,
            bv,
        ),
    }
    motion
        .unwrap_or_else(|| CuMotion {
            first: state
                .scratch
                .last_cu_bv
                .map(|bv| crate::ibc::pack_bv(bv.0, bv.1))
                .unwrap_or(crate::ibc::BV_INTRA),
            second: None,
            cbf: None,
        })
        .write(&mut *state.bv_map, state.mode_stride, row, col, size);
    fill_cu_depth(&mut *state.cu_depth, row, col, size, depth, state.cu_stride);
}

/// Deblocking edges of an IntraBC coding unit. PART_2Nx2N with
/// `rqt_root_cbf = 0` has no internal transform or prediction edges, so only
/// the CU boundary is filtered, at the strength §8.7.2.4 derives from the two
/// sides' prediction modes and block vectors.
#[allow(clippy::too_many_arguments)]
fn mark_ibc_edges(
    edge_v: &mut [u8],
    edge_h: &mut [u8],
    bv_map: &[crate::ibc::FieldEntry],
    stride: usize,
    row: usize,
    col: usize,
    size: usize,
    bv: (i16, i16),
) {
    let current = crate::ibc::pack_bv(bv.0, bv.1);
    if col != 0 {
        let gx = col / 4;
        for gy in row / 4..(row + size) / 4 {
            let neighbor = bv_map[gy * stride + gx - 1];
            edge_v[gy * stride + gx] = crate::ibc::boundary_strength(current, neighbor);
        }
    }
    if row != 0 {
        let gy = row / 4;
        for gx in col / 4..(col + size) / 4 {
            let neighbor = bv_map[(gy - 1) * stride + gx];
            edge_h[gy * stride + gx] = crate::ibc::boundary_strength(current, neighbor);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mark_deblock_edges(
    edge_v: &mut [u8],
    edge_h: &mut [u8],
    stride: usize,
    row: usize,
    col: usize,
    size: usize,
    layout: TuLayout,
    split: &[bool; 85],
) {
    let mut mark_box = |r: usize, c: usize, side: usize| {
        if c != 0 && c.is_multiple_of(8) {
            let gx = c / 4;
            for gy in r / 4..(r + side) / 4 {
                edge_v[gy * stride + gx] = 2;
            }
        }
        if r != 0 && r.is_multiple_of(8) {
            let gy = r / 4;
            for gx in c / 4..(c + side) / 4 {
                edge_h[gy * stride + gx] = 2;
            }
        }
    };
    mark_box(row, col, size);
    match layout {
        TuLayout::Unsplit => {}
        TuLayout::Split => {
            let child = size / 2;
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                mark_box(row + dy * child, col + dx * child, child);
            }
        }
        TuLayout::Recursive => {
            fn walk(
                mark: &mut impl FnMut(usize, usize, usize),
                split: &[bool; 85],
                node: usize,
                row: usize,
                col: usize,
                size: usize,
            ) {
                mark(row, col, size);
                if size > 4 && split[node] {
                    let child = size / 2;
                    for (q, (dy, dx)) in [(0, 0), (0, 1), (1, 0), (1, 1)].into_iter().enumerate() {
                        walk(
                            mark,
                            split,
                            node * 4 + 1 + q,
                            row + dy * child,
                            col + dx * child,
                            child,
                        );
                    }
                }
            }
            walk(&mut mark_box, split, 0, row, col, size);
        }
    }
}

/// Source-only split proxy. `score >= 1` means the expected prediction
/// improvement is large enough to pay for the extra CU syntax at the current QP.
/// It is deliberately not a second encoder: no prediction buffers, transforms,
/// quantization, reconstruction, CABAC contexts, or rollback are touched here.
///
/// Currently superseded by the full `rdo_cu32_plan` search; retained as the cheap
/// pruner a production SATD-gated hybrid would run before paying for full RDO.
#[allow(dead_code)]
#[inline]
fn fast_cu_split_score(state: &CuTreeState<'_>, row: usize, col: usize, size: usize) -> f32 {
    let shift = state.yuv.bit_depth.bits().saturating_sub(8) as u32;
    let half = size / 2;
    let mut sum = 0u64;
    let mut sum_sq = 0u64;
    let mut q_sum = [0u64; 4];
    let mut q_sum_sq = [0u64; 4];
    let mut min_sample = u16::MAX;
    let mut max_sample = 0u16;
    let mut grad_sum = 0u64;
    let mut signed_grad_x = 0i64;
    let mut signed_grad_y = 0i64;
    let mut midline_sse = 0u64;

    for r in 0..size {
        let sy = (row + r).min(state.strides.src_yh - 1);
        for c in 0..size {
            let sx = (col + c).min(state.strides.src_yw - 1);
            let sample = state.yuv.y[sy * state.strides.src_yw + sx] >> shift;
            let v = sample as u64;
            sum += v;
            sum_sq += v * v;
            min_sample = min_sample.min(sample);
            max_sample = max_sample.max(sample);
            let q = (r >= half) as usize * 2 + (c >= half) as usize;
            q_sum[q] += v;
            q_sum_sq[q] += v * v;

            if c > 0 {
                let left_x = (col + c - 1).min(state.strides.src_yw - 1);
                let left = state.yuv.y[sy * state.strides.src_yw + left_x] >> shift;
                let diff = sample as i32 - left as i32;
                grad_sum += diff.unsigned_abs() as u64;
                signed_grad_x += diff as i64;
                if c == half {
                    midline_sse += (diff * diff) as u64;
                }
            }
            if r > 0 {
                let above_y = (row + r - 1).min(state.strides.src_yh - 1);
                let above = state.yuv.y[above_y * state.strides.src_yw + sx] >> shift;
                let diff = sample as i32 - above as i32;
                grad_sum += diff.unsigned_abs() as u64;
                signed_grad_y += diff as i64;
                if r == half {
                    midline_sse += (diff * diff) as u64;
                }
            }
        }
    }

    let pixels = (size * size) as f32;
    let mean = sum as f32 / pixels;
    let variance = (sum_sq as f32 / pixels - mean * mean).max(0.0);
    let q_pixels = (half * half) as f32;
    let mut within_variance = 0.0f32;
    for q in 0..4 {
        let q_mean = q_sum[q] as f32 / q_pixels;
        within_variance += (q_sum_sq[q] as f32 / q_pixels - q_mean * q_mean).max(0.0);
    }
    within_variance *= 0.25;

    let range = max_sample - min_sample;
    let qp = state.qp as f32;
    let flat_range = 2 + (state.qp / 18) as u16;
    let flat_variance = 1.5 + qp * 0.12;
    if range <= flat_range && variance <= flat_variance {
        return 0.0;
    }

    // Splitting can mainly recover the energy between quadrant means. Uniform
    // ramps also have large between-quadrant energy, but a single angular mode
    // predicts them well; gradient coherence discounts that false split signal.
    // A sharp edge crossing the split boundary is handled separately by the
    // midline term, so coherent step edges are not incorrectly suppressed.
    let between_energy = (variance - within_variance).max(0.0) * pixels;
    let coherence = if grad_sum == 0 {
        1.0
    } else {
        ((signed_grad_x.unsigned_abs() + signed_grad_y.unsigned_abs()) as f32 / grad_sum as f32)
            .min(1.0)
    };
    let incoherent = 1.0 - coherence;
    let predicted_gain = between_energy * incoherent * incoherent
        + midline_sse as f32 * if size == 32 { 0.35 } else { 0.50 };

    // Four children add three extra CU headers/modes plus more CBF/residual
    // signaling. Lambda already carries the QP dependence, while the larger
    // penalty at 16×16 avoids exploding into 8×8 CUs for mild texture.
    let extra_bits = if size == 32 { 52.0 } else { 76.0 };
    // Measurements above are normalized to 8-bit. Scale the rate term into
    // that same domain; the committed encoder compares raw-domain SSE, whose
    // magnitude grows by 4^shift for every extra source bit.
    let distortion_scale = (1u32 << (2 * shift)) as f32;
    let lambda = (if state.lossless {
        state.lambda.max(1.0)
    } else {
        state.lambda
    }) / distortion_scale;
    let rate_penalty = (lambda * extra_bits).max(1.0 / distortion_scale);
    let mut score = predicted_gain / rate_penalty;

    // Strong incoherent local texture is a reliable split signal even when its
    // four quadrant means happen to be similar (between_energy is then small).
    let avg_gradient = grad_sum as f32 / (2 * size * (size - 1)).max(1) as f32;
    let texture_limit = if size == 32 {
        48.0 + qp * 2.0
    } else {
        96.0 + qp * 2.8
    };
    let gradient_limit = if size == 32 {
        6.0 + qp * 0.10
    } else {
        9.0 + qp * 0.12
    };
    if within_variance >= texture_limit && avg_gradient >= gradient_limit && coherence < 0.55 {
        score = score.max(1.25);
    }
    score
}

/// SSE (luma + chroma) between the reconstruction and the source over the
/// `size×size` luma region at (row, col). Source reads are clamped to the true
/// picture extent so partial edge CUs compare against replicated borders.
fn cu_region_sse(tree: &CuTreeState<'_>, row: usize, col: usize, size: usize) -> f32 {
    region_sse(
        tree.yuv,
        tree.rec_y,
        tree.rec_cb,
        tree.rec_cr,
        tree.strides,
        row,
        col,
        size,
    )
}

/// Decision distortion (see [`block_sse`]) of one square luma region plus its
/// co-located chroma, measured against the source with edge clamping. CU-split
/// decisions compare this.
#[allow(clippy::too_many_arguments)]
fn region_sse(
    yuv: &Yuv,
    rec_y: &[u16],
    rec_cb: &[u16],
    rec_cr: &[u16],
    s: PlaneStrides,
    row: usize,
    col: usize,
    size: usize,
) -> f32 {
    let mut sse = crate::cost::weighted_sse(size, size, |r, c| {
        let sy = (row + r).min(s.src_yh - 1);
        let sx = (col + c).min(s.src_yw - 1);
        i32::from(yuv.y[sy * s.src_yw + sx]) - i32::from(rec_y[(row + r) * s.w + col + c])
    });
    if !rec_cb.is_empty() {
        let (cw_s, ch_s) = (size / s.sub_w, size / s.sub_h);
        let (cr0, cc0) = (row / s.sub_h, col / s.sub_w);
        for (rec_plane, src_plane) in [(rec_cb, &yuv.cb), (rec_cr, &yuv.cr)] {
            sse += crate::cost::weighted_sse(ch_s, cw_s, |r, c| {
                let sy = (cr0 + r).min(s.src_ch - 1);
                let sx = (cc0 + c).min(s.src_cw - 1);
                i32::from(src_plane[sy * s.src_cw + sx])
                    - i32::from(rec_plane[(cr0 + r) * s.cw + cc0 + c])
            });
        }
    }
    sse
}

/// Plain reconstruction SSE of one square luma region plus its co-located
/// chroma. The screen-content tools (palette, IntraBC) price their candidates
/// in plain SSE, so the intra CU they compete with is measured the same way.
#[allow(clippy::too_many_arguments)]
fn region_sse_plain(
    yuv: &Yuv,
    rec_y: &[u16],
    rec_cb: &[u16],
    rec_cr: &[u16],
    s: PlaneStrides,
    row: usize,
    col: usize,
    size: usize,
) -> f32 {
    let mut sse = plane_sse_plain(
        &yuv.y,
        rec_y,
        (s.src_yw, s.src_yh),
        s.w,
        (row, col),
        (size, size),
    );
    if !rec_cb.is_empty() {
        let pos = (row / s.sub_h, col / s.sub_w);
        let size = (size / s.sub_w, size / s.sub_h);
        for (src, rec) in [(&yuv.cb, rec_cb), (&yuv.cr, rec_cr)] {
            sse += plane_sse_plain(src, rec, (s.src_cw, s.src_ch), s.cw, pos, size);
        }
    }
    // Even the largest CU's sum fits in the exact integer range of f64,
    // so casting the integer sum directly gives the same f32 distortion.
    sse as f32
}

/// Integer SSE for one plane, repeating the source border over padding.
fn plane_sse_plain(
    src: &[u16],
    rec: &[u16],
    (src_w, src_h): (usize, usize),
    rec_stride: usize,
    (row, col): (usize, usize),
    (w, h): (usize, usize),
) -> u64 {
    let square = |a: u16, b: u16| {
        let d = u32::from(a.abs_diff(b));
        u64::from(d * d)
    };
    let mut sse = 0;
    for r in row..row + h {
        let sy = r.min(src_h - 1) * src_w;
        let source = &src[sy..sy + src_w];
        let at = r * rec_stride + col;
        let recon = &rec[at..at + w];
        sse += if col + w <= src_w {
            source[col..col + w]
                .iter()
                .zip(recon)
                .map(|(&a, &b)| square(a, b))
                .sum::<u64>()
        } else {
            recon
                .iter()
                .enumerate()
                .map(|(c, &b)| square(source[(col + c).min(src_w - 1)], b))
                .sum::<u64>()
        };
    }
    sse
}

/// Trial-encode one CU into a fractional-bit estimator (real reconstruction into
/// rec, but no bitstream/context commit) and return its RD cost J = SSE + λ·bits.
/// Contexts are cloned so the caller's real state is untouched; the reconstruction
/// left in rec is overwritten later when the chosen plan is committed for real.
fn cost_leaf(
    tree: &mut CuTreeState<'_>,
    row: usize,
    col: usize,
    size: usize,
    base_ctx: &ContextSet,
    base_ictx: &IntraModeContexts,
) -> f32 {
    let mut aq = tree.aq;
    cost_leaf_with_aq(tree, row, col, size, base_ctx, base_ictx, &mut aq)
}

/// [`cost_leaf`] with caller-owned AQ state, so a sequence of leaf trials that
/// models one coded unit charges the cu_qp_delta bits exactly once instead of
/// once per trial.
#[allow(clippy::too_many_arguments)]
fn cost_leaf_with_aq(
    tree: &mut CuTreeState<'_>,
    row: usize,
    col: usize,
    size: usize,
    base_ctx: &ContextSet,
    base_ictx: &IntraModeContexts,
    aq: &mut AqCtuState,
) -> f32 {
    let mut est = CabacEstimator::default();
    let mut ctx = base_ctx.clone();
    let mut ictx = base_ictx.clone();
    let coded_h = tree.rec_y.len() / tree.strides.w;
    let ibc_ctx = tree.ibc_hash.map(|hash| IbcCtx {
        hash,
        bv_map: &*tree.bv_map,
        mode_stride: tree.mode_stride,
        coded_w: tree.strides.w,
        coded_h,
    });
    let inter = inter_ctx_at(tree.inter_ref, &*tree.bv_map, tree.mode_stride, row, col);
    code_one_cu(
        Entropy {
            enc: &mut est,
            ctx: &mut ctx,
            ictx: &mut ictx,
        },
        tree.yuv,
        CuRecPlanes {
            y: &mut *tree.rec_y,
            cb: &mut *tree.rec_cb,
            cr: &mut *tree.rec_cr,
        },
        CuPos {
            lu_row: row,
            lu_col: col,
            lu: size,
        },
        tree.strides,
        SliceCoding {
            qp: tree.qp,
            cqo: tree.cqo,
            lambda: tree.lambda,
            lossless: tree.lossless,
            scc: tree.scc,
            ibc: tree.ibc,
        },
        &mut *tree.mode_map,
        tree.mode_stride,
        aq,
        &mut *tree.scratch,
        ibc_ctx,
        inter,
    );
    cu_region_sse(tree, row, col, size) + tree.lambda * est.bits()
}

/// Rate–distortion CU-quadtree decision for one 32×32 region: the real J of
/// {32} vs {four 16s, each the cheaper of a 16 and its four 8s}, measured by
/// actually encoding each candidate (`cost_leaf`), with an exact early exit
/// once the accumulated split cost reaches the whole-32 cost.
///
/// A source-statistics proxy (`fast_cu_split_score`) used to skip trials on
/// "confidently flat" 32s, trust its no-split verdict on textured ones and gate
/// the 8×8 walk. Trialling every node instead costs ~3% encode time and is
/// worth −8.5% ssimulacra2 / −4.9% CVVDP BD-rate on screen content (photos
/// unchanged on average): sharp synthetic edges are exactly where a source
/// proxy misjudges the coded cost.
///
/// The winning [`Cu32Plan`] is committed once by [`commit_cu32_plan`]. Only
/// the nodes [`memoized_search`] leaves out still take this path.
fn rdo_cu32_plan(
    tree: &mut CuTreeState<'_>,
    row: usize,
    col: usize,
    ctx: &ContextSet,
    ictx: &IntraModeContexts,
) -> Cu32Plan {
    if node_fit(tree.strides, row, col, 32) != NodeFit::Inside {
        return rdo_edge_cu32_plan(tree, row, col, ctx, ictx);
    }

    // Trials run each node in its own quantization-group operating point;
    // qPY_PREV is left untouched (only the commit advances it). Start the
    // group before reading λ: the split-flag cost uses the group's λ.
    tree.start_qg(row, col, 32);
    // A coded split_cu_flag is a single context bin ≈ 1 bit; charge λ for each.
    let flag = tree.lambda;
    let cost_32 = cost_leaf(tree, row, col, 32, ctx, ictx);
    // A skipped CU is as cheap as coding gets: its parts are not tried.
    if tree.last_trial_skipped() {
        return Cu32Plan::default();
    }

    let mut cost_split = 0.0;
    let mut split_16 = [false; 4];
    for (index, (dy, dx)) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)]
        .into_iter()
        .enumerate()
    {
        let r = row + dy * 16;
        let c = col + dx * 16;
        // Every remaining trial can only add cost: once the accumulated split
        // cost reaches the whole-32 cost the comparison is already decided.
        cost_split += flag;
        if cost_split >= cost_32 {
            return Cu32Plan::default();
        }
        tree.start_qg(r, c, 16);
        let cost_16 = cost_leaf(tree, r, c, 16, ctx, ictx);
        let motion_16 = tree.scratch.last_cu_motion;
        if tree.last_trial_skipped() {
            tree.publish_trial_motion(r, c, 16, motion_16);
            cost_split += cost_16;
            continue;
        }
        let mut cost_8 = flag;
        for (ey, ex) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)] {
            cost_8 += cost_leaf(tree, r + ey * 8, c + ex * 8, 8, ctx, ictx);
            // Later trials read their neighbors' motion from the field.
            let motion_8 = tree.scratch.last_cu_motion;
            tree.publish_trial_motion(r + ey * 8, c + ex * 8, 8, motion_8);
        }
        // Both sub-options pay this 16-level split_cu_flag (0 or 1).
        split_16[index] = cost_8 < cost_16;
        if !split_16[index] {
            tree.publish_trial_motion(r, c, 16, motion_16);
        }
        cost_split += cost_16.min(cost_8);
    }

    if cost_32 <= cost_split {
        Cu32Plan::default()
    } else {
        Cu32Plan {
            split_32: true,
            split_16,
        }
    }
}

/// [`rdo_cu32_plan`] for a 32×32 node crossing the picture edge: its split is
/// inferred, children beyond the edge do not exist, crossing 16×16 children
/// split implicitly into their in-picture 8×8s, and only fully-inside 16×16
/// children still choose between one 16 and four 8s (their flag is coded).
fn rdo_edge_cu32_plan(
    tree: &mut CuTreeState<'_>,
    row: usize,
    col: usize,
    ctx: &ContextSet,
    ictx: &IntraModeContexts,
) -> Cu32Plan {
    tree.start_qg(row, col, 32);
    let flag = tree.lambda;
    let mut split_16 = [false; 4];
    for (index, (dy, dx)) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)]
        .into_iter()
        .enumerate()
    {
        let r = row + dy * 16;
        let c = col + dx * 16;
        split_16[index] = match node_fit(tree.strides, r, c, 16) {
            NodeFit::Outside => false,
            NodeFit::Crossing => true,
            NodeFit::Inside => {
                tree.start_qg(r, c, 16);
                let cost_16 = cost_leaf(tree, r, c, 16, ctx, ictx);
                let motion_16 = tree.scratch.last_cu_motion;
                if tree.last_trial_skipped() {
                    tree.publish_trial_motion(r, c, 16, motion_16);
                    false
                } else {
                    let mut cost_8 = flag;
                    for (ey, ex) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)] {
                        cost_8 += cost_leaf(tree, r + ey * 8, c + ex * 8, 8, ctx, ictx);
                        let motion_8 = tree.scratch.last_cu_motion;
                        tree.publish_trial_motion(r + ey * 8, c + ex * 8, 8, motion_8);
                    }
                    if cost_8 >= cost_16 {
                        tree.publish_trial_motion(r, c, 16, motion_16);
                    }
                    cost_8 < cost_16
                }
            }
        };
    }
    Cu32Plan {
        split_32: true,
        split_16,
    }
}

/// Compact plan for one representable 32×32 subtree. `split_32 == false`
/// ignores `split_16`; otherwise each bit selects four 8×8 children for the
/// corresponding 16×16 quadrant in Z order.
#[derive(Clone, Copy, Default)]
struct Cu32Plan {
    split_32: bool,
    split_16: [bool; 4],
}

/// Master switch for the 64×64-CU (four-32×32-TU) CTU path. The coder is
/// complete and conformant (hpvcd / Apple sips / libheif all decode it, across
/// Single/Wpp/GridWpp), but it is DISABLED: measured on flat/synthetic and
/// natural sets, the direct win is tiny (~22 bits per ultra-flat CTU) and it
/// is dominated by downstream context/MPM divergence that flips later CTU
/// decisions quasi-randomly — per-image BD-rate swung −0.9%..+0.7% with mean
/// ≈ +0.1% (worse) across every acceptance policy tried (J-only, pure-win
/// J+SSE, decisive-margin). Re-enable and re-measure if the mode search or
/// context modeling changes materially; see the hevc-lossy-rdo memory note.
const CU64_ENABLED_DEFAULT: bool = false;

/// Knobs for the 64×64-CU path: [`CU64_ENABLED_DEFAULT`] enables it,
/// [`cu64_gate`] is the per-quadrant flatness threshold a CTU must sit below
/// to be a candidate, [`cu64_margin`] the rate margin (in bits) the 64-CU must
/// beat the four-32 alternative by.
fn cu64_enabled() -> bool {
    CU64_ENABLED_DEFAULT
}

fn cu64_gate() -> f32 {
    // A CTU is a 64×64-CU candidate only if every quadrant is this flat.
    0.25
}

fn cu64_margin() -> f32 {
    0.0
}

const CU64_SAVED_SYNTAX_BITS: f32 = 22.0;
const CU64_PREFILTER_SLACK: f32 = 1.0;

fn ctu_cu64_choice(tree: &mut CuTreeState<'_>, row: usize, col: usize) -> Option<(u8, [u8; 3])> {
    // A 64×64 CU is coded by `code_ctu_as_cu64`, which writes its own CU syntax
    // and knows nothing about the screen-content tools — no cu_skip_flag /
    // pred_mode_flag for a P slice and no palette_mode_flag. It is disabled by
    // default; keep it off entirely once those elements are in the syntax.
    if !cu64_enabled()
        || node_fit(tree.strides, row, col, 64) != NodeFit::Inside
        || tree.lossless
        || tree.scc
        || tree.ibc
        || !matches!(tree.yuv.chroma, crate::fmt::ChromaFormat::Yuv420)
    {
        return None;
    }
    // Only confidently flat CTUs: every quadrant below the no-trial band, so
    // the four-32 alternative is exactly four unsplit 32×32 CUs (the plan
    // machinery would return `Cu32Plan::default()` for each without trials).
    for (dy, dx) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)] {
        if fast_cu_split_score(tree, row + dy * 32, col + dx * 32, 32) >= cu64_gate() {
            return None;
        }
    }

    let stride = tree.strides.w;
    let coded_yh = tree.rec_y.len() / stride;
    let neutral = tree.yuv.bit_depth.neutral();
    let max_val = tree.yuv.bit_depth.max_val();

    // MPM derivation for the CU at the CTU origin: the above neighbor is in the
    // previous CTB row, so cand_b is always DC (same rule as `encode_cu`).
    let mode_at = |r: usize, c: usize| tree.mode_map[(r / 4) * tree.mode_stride + c / 4];
    let cand_a = if col > 0 && is_block_decoded(row, col - 1, row, col, 64, stride) {
        mode_at(row, col - 1)
    } else {
        intra::DC
    };
    let mpm = mpm_list(cand_a, intra::DC);

    let mut candidates = [0u8; 7];
    let mut count = 0usize;
    for mode in [intra::PLANAR, intra::DC, 10, 26, mpm[0], mpm[1], mpm[2]] {
        if !candidates[..count].contains(&mode) {
            candidates[count] = mode;
            count += 1;
        }
    }

    let lambda_mode = tree.lambda.sqrt();
    let mut shared_satd = [0f32; 7];
    let mut independent_best = 0f32;
    for (dy, dx) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)] {
        let r = row + dy * 32;
        let c = col + dx * 32;
        extract_block_n_into::<32>(
            &tree.yuv.y,
            tree.strides.src_yw,
            tree.strides.src_yh,
            r,
            c,
            &mut tree.scratch.orig,
        );
        let (corner0, above0, left0) = intra::get_reference_samples(
            tree.rec_y,
            intra::LumaRefGeometry {
                stride,
                block_row: r,
                block_col: c,
                height: coded_yh,
                n: 32,
                ctu: 64,
                ctus_x: stride.div_ceil(64),
                min_pu: 8,
                neutral,
            },
        );
        let (fc, fa, fl) =
            intra::filter_luma_refs(corner0, &above0, &left0, 32, max_val.count_ones());
        let mut quadrant_best = f32::MAX;
        for (slot, &mode) in candidates[..count].iter().enumerate() {
            let (corner, above, left): (u16, &[u16], &[u16]) =
                if intra::should_filter_refs(mode, 32) {
                    (fc, &fa, &fl)
                } else {
                    (corner0, &above0, &left0)
                };
            match mode {
                intra::PLANAR => {
                    intra::predict_planar_into(above, left, 32, &mut tree.scratch.pred)
                }
                intra::DC => intra::predict_dc_into(above, left, 32, true, &mut tree.scratch.pred),
                _ => intra::predict_angular_into(
                    corner,
                    above,
                    left,
                    32,
                    mode,
                    intra_boundary_filter_enabled(tree.scratch.implicit_rdpcm),
                    max_val as i32,
                    &mut tree.scratch.pred,
                    &mut tree.scratch.angular,
                ),
            }
            let satd = tree
                .scratch
                .satd(&tree.scratch.orig[..1024], &tree.scratch.pred[..1024], 32)
                as f32;
            shared_satd[slot] += satd;
            let with_bins = satd + lambda_mode * estimated_luma_mode_bins(mode, &mpm) as f32;
            quadrant_best = quadrant_best.min(with_bins);
        }
        independent_best += quadrant_best;
    }

    let mut best_slot = 0usize;
    let mut best_cost = f32::MAX;
    for (slot, &mode) in candidates[..count].iter().enumerate() {
        let cost = shared_satd[slot] + lambda_mode * estimated_luma_mode_bins(mode, &mpm) as f32;
        if cost < best_cost {
            best_cost = cost;
            best_slot = slot;
        }
    }

    // Loose prefilter only — the caller settles 64-vs-32 with a real rate
    // trial. A shared mode this much worse than four independent modes cannot
    // recover the header saving, so don't pay for its trial.
    if best_cost <= independent_best + lambda_mode * (CU64_SAVED_SYNTAX_BITS * CU64_PREFILTER_SLACK)
    {
        Some((candidates[best_slot], mpm))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn code_ctu_as_cu64<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    ictx: &mut IntraModeContexts,
    tree: &mut CuTreeState<'_>,
    row: usize,
    col: usize,
    luma_mode: u8,
    mpm: [u8; 3],
    commit: bool,
) {
    let stride = tree.strides.w;
    let cw_stride = tree.strides.cw;
    let coded_yh = tree.rec_y.len() / stride;
    let coded_ch = tree.rec_cb.len() / cw_stride.max(1);
    let bit_depth = tree.yuv.bit_depth;
    let neutral = bit_depth.neutral();
    let max_val = bit_depth.max_val();
    let qp_slice = tree.qp;
    let qp = qp_slice + bit_depth.qp_bd_offset();
    let chroma = tree.yuv.chroma;
    let chroma_qp = chroma_qp_for(qp_slice, chroma, tree.cqo) + bit_depth.qp_bd_offset();
    let lambda = tree.lambda;
    let chroma_lambda = lambda * chroma_lambda_scale(qp_slice, chroma, tree.cqo);
    let luma_scan_idx = dct::scan_idx_for(luma_mode, 5, true, false);
    let luma_scan = dct::coeff_scan(5, luma_scan_idx);
    static Z: [(usize, usize); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];

    // ── Luma: four 32×32 TBs in Z order (predict → DCT → RDOQ → recon) ──────
    let mut est_ctx = ctx.clone();
    for (t, (dy, dx)) in Z.into_iter().enumerate() {
        let r = row + dy * 32;
        let c = col + dx * 32;
        extract_block_n_into::<32>(
            &tree.yuv.y,
            tree.strides.src_yw,
            tree.strides.src_yh,
            r,
            c,
            &mut tree.scratch.orig,
        );
        let (corner0, above0, left0) = intra::get_reference_samples(
            tree.rec_y,
            intra::LumaRefGeometry {
                stride,
                block_row: r,
                block_col: c,
                height: coded_yh,
                n: 32,
                ctu: 64,
                ctus_x: stride.div_ceil(64),
                min_pu: 8,
                neutral,
            },
        );
        let (corner, above, left) = if intra::should_filter_refs(luma_mode, 32) {
            intra::filter_luma_refs(corner0, &above0, &left0, 32, bit_depth.bits() as u32)
        } else {
            (corner0, above0, left0)
        };
        match luma_mode {
            intra::PLANAR => intra::predict_planar_into(&above, &left, 32, &mut tree.scratch.pred),
            intra::DC => intra::predict_dc_into(&above, &left, 32, true, &mut tree.scratch.pred),
            _ => intra::predict_angular_into(
                corner,
                &above,
                &left,
                32,
                luma_mode,
                intra_boundary_filter_enabled(tree.scratch.implicit_rdpcm),
                max_val as i32,
                &mut tree.scratch.pred,
                &mut tree.scratch.angular,
            ),
        }
        let scratch = &mut *tree.scratch;
        intra::compute_residual_i32_into(
            &scratch.orig[..1024],
            &scratch.pred[..1024],
            32,
            &mut scratch.residual,
        );
        crate::hevc_transform::run_fwd_transform(
            scratch.fwd_transform,
            &scratch.residual[..1024],
            32,
            bit_depth.bits(),
            &mut scratch.coeff,
            &mut scratch.transform_tmp,
            false,
        );
        let tb = crate::hevc_transform::RdoqTb {
            coeff: &scratch.coeff,
            n: 32,
            qp,
            bit_depth: bit_depth.bits(),
            scan: luma_scan,
            scan_idx: luma_scan_idx,
            lambda,
            scaling: scratch.tools.scaling.and_then(|s| s.table(32, true)),
            transform_skip: false,
        };
        crate::hevc_transform::rdoq_luma_at_depth_with_sign_hiding_into(
            &tb,
            1,
            &est_ctx,
            &mut scratch.levels,
            &mut scratch.rdoq,
        );
        let nonzero =
            dct::scan_levels(&scratch.levels, &mut scratch.cu64.y_zz[t], 5, luma_scan_idx);
        scratch.cu64.y_nz[t] = nonzero;
        let _ = est_ctx.cbf_luma[0].estimate_and_update(nonzero as u8);
        if nonzero {
            advance_residual_contexts(
                &mut est_ctx,
                &scratch.cu64.y_zz[t],
                5,
                true,
                luma_scan_idx,
                true,
            );
        }
        scratch.inverse_residual(32, qp, bit_depth.bits(), true, nonzero);
        intra::reconstruct_into(
            &scratch.pred[..1024],
            &scratch.inverse[..1024],
            32,
            max_val,
            &mut scratch.reconstructed,
        );
        for (src_row, dst_row) in scratch
            .reconstructed
            .as_chunks::<32>()
            .0
            .iter()
            .zip(tree.rec_y[r * stride + c..].chunks_mut(stride))
        {
            dst_row[..32].copy_from_slice(src_row);
        }
    }

    // ── Chroma mode: SATD proxy over the five legal candidates ─────────────
    let ch_row = row / 2;
    let ch_col = col / 2;
    let mut explicit = [intra::PLANAR, 26, 10, intra::DC];
    for mode in &mut explicit {
        if *mode == luma_mode {
            *mode = 34;
        }
    }
    // (pred_mode, syntax_idx); DM first for its one-bin syntax.
    let all_candidates = [
        (luma_mode, CHROMA_DM_SYNTAX_IDX),
        (explicit[0], 0u8),
        (explicit[1], 1),
        (explicit[2], 2),
        (explicit[3], 3),
    ];
    let chroma_satd_lambda = chroma_lambda.sqrt();
    let mut best_chroma = (luma_mode, CHROMA_DM_SYNTAX_IDX);
    let mut best_chroma_cost = f32::MAX;
    let mut orig16 = [0u16; 256];
    for (pred_mode, syntax_idx) in all_candidates {
        let mut cost = chroma_satd_lambda * estimated_chroma_mode_bins(syntax_idx) as f32;
        'tbs: for (dy, dx) in Z {
            let cr_ = ch_row + dy * 16;
            let cc = ch_col + dx * 16;
            let ((bc0, ba, bl), (rc0, ra, rl)) = intra::get_reference_samples_chroma_pair(
                tree.rec_cb,
                tree.rec_cr,
                intra::ChromaRefGeometry {
                    stride: cw_stride,
                    block_row: cr_,
                    block_col: cc,
                    chroma_h: coded_ch,
                    n: 16,
                    sub_w: 2,
                    sub_h: 2,
                    luma_w: stride,
                    luma_h: coded_yh,
                    luma_ctus_x: stride.div_ceil(64),
                    min_luma_pu: 8,
                    cur_luma_row: row + dy * 32,
                    cur_luma_col: col + dx * 32,
                    neutral,
                },
            );
            for component in 0..2 {
                let (source, corner, above, left) = if component == 0 {
                    (&tree.yuv.cb, bc0, &ba, &bl)
                } else {
                    (&tree.yuv.cr, rc0, &ra, &rl)
                };
                extract_block_dyn_into(
                    source,
                    tree.strides.src_cw,
                    tree.strides.src_ch,
                    cr_,
                    cc,
                    16,
                    &mut orig16,
                );
                intra::predict_chroma_tb_into(
                    pred_mode,
                    corner,
                    above,
                    left,
                    16,
                    max_val as i32,
                    &mut tree.scratch.pred,
                    &mut tree.scratch.angular,
                );
                cost += tree.scratch.satd(&orig16, &tree.scratch.pred[..256], 16) as f32;
                if cost >= best_chroma_cost {
                    break 'tbs;
                }
            }
        }
        if cost < best_chroma_cost {
            best_chroma_cost = cost;
            best_chroma = (pred_mode, syntax_idx);
        }
    }
    let (chroma_mode, chroma_syntax_idx) = best_chroma;
    let chroma_scan_idx = dct::scan_idx_for(chroma_mode, 4, false, false);
    let chroma_scan = dct::coeff_scan(4, chroma_scan_idx);

    for (t, (dy, dx)) in Z.into_iter().enumerate() {
        let cr_ = ch_row + dy * 16;
        let cc = ch_col + dx * 16;
        let ((bc0, ba, bl), (rc0, ra, rl)) = intra::get_reference_samples_chroma_pair(
            tree.rec_cb,
            tree.rec_cr,
            intra::ChromaRefGeometry {
                stride: cw_stride,
                block_row: cr_,
                block_col: cc,
                chroma_h: coded_ch,
                n: 16,
                sub_w: 2,
                sub_h: 2,
                luma_w: stride,
                luma_h: coded_yh,
                luma_ctus_x: stride.div_ceil(64),
                min_luma_pu: 8,
                cur_luma_row: row + dy * 32,
                cur_luma_col: col + dx * 32,
                neutral,
            },
        );
        for component in 0..2 {
            let (corner, above, left) = if component == 0 {
                (bc0, &ba, &bl)
            } else {
                (rc0, &ra, &rl)
            };
            {
                let source = if component == 0 {
                    &tree.yuv.cb
                } else {
                    &tree.yuv.cr
                };
                extract_block_dyn_into(
                    source,
                    tree.strides.src_cw,
                    tree.strides.src_ch,
                    cr_,
                    cc,
                    16,
                    &mut orig16,
                );
            }
            intra::predict_chroma_tb_into(
                chroma_mode,
                corner,
                above,
                left,
                16,
                max_val as i32,
                &mut tree.scratch.pred,
                &mut tree.scratch.angular,
            );
            let scratch = &mut *tree.scratch;
            intra::compute_residual_i32_into(
                &orig16,
                &scratch.pred[..256],
                16,
                &mut scratch.residual,
            );
            crate::hevc_transform::run_fwd_transform(
                scratch.fwd_transform,
                &scratch.residual[..256],
                16,
                bit_depth.bits(),
                &mut scratch.coeff,
                &mut scratch.transform_tmp,
                false,
            );
            let tb = crate::hevc_transform::RdoqTb {
                coeff: &scratch.coeff,
                n: 16,
                qp: chroma_qp,
                bit_depth: bit_depth.bits(),
                scan: chroma_scan,
                scan_idx: chroma_scan_idx,
                lambda: chroma_lambda,
                scaling: scratch.tools.scaling.and_then(|s| s.table(16, false)),
                transform_skip: false,
            };
            crate::hevc_transform::rdoq_chroma_at_depth_with_sign_hiding_into(
                &tb,
                1,
                &est_ctx,
                &mut scratch.levels,
                &mut scratch.rdoq,
            );
            let zigzag = if component == 0 {
                &mut scratch.cu64.cb_zz[t]
            } else {
                &mut scratch.cu64.cr_zz[t]
            };
            let nonzero = dct::scan_levels(&scratch.levels, zigzag, 4, chroma_scan_idx);
            if component == 0 {
                scratch.cu64.cb_nz[t] = nonzero;
            } else {
                scratch.cu64.cr_nz[t] = nonzero;
            }
            let _ = est_ctx.cbf_chroma[1].estimate_and_update(nonzero as u8);
            if nonzero {
                let zz: &[i16; 256] = if component == 0 {
                    &scratch.cu64.cb_zz[t]
                } else {
                    &scratch.cu64.cr_zz[t]
                };
                advance_residual_contexts(&mut est_ctx, zz, 4, false, chroma_scan_idx, true);
            }
            scratch.inverse_residual(16, chroma_qp, bit_depth.bits(), false, nonzero);
            intra::reconstruct_into(
                &scratch.pred[..256],
                &scratch.inverse[..256],
                16,
                max_val,
                &mut scratch.reconstructed,
            );
            let rec_plane = if component == 0 {
                &mut *tree.rec_cb
            } else {
                &mut *tree.rec_cr
            };
            for (src_row, dst_row) in scratch
                .reconstructed
                .as_chunks::<16>()
                .0
                .iter()
                .take(16)
                .zip(rec_plane[cr_ * cw_stride + cc..].chunks_mut(cw_stride))
            {
                dst_row[..16].copy_from_slice(src_row);
            }
        }
    }

    // ── Emission: CU header + transform tree (§7.3.8.8 / §7.3.8.10) ────────
    encode_luma_mode(enc, ictx, luma_mode, &mpm);
    if commit {
        for br in 0..16 {
            let base = (row / 4 + br) * tree.mode_stride + col / 4;
            tree.mode_map[base..base + 16].fill(luma_mode);
        }
    }
    encode_chroma_mode(enc, ictx, chroma_syntax_idx);

    let scratch = &mut *tree.scratch;
    let root_cb = scratch.cu64.cb_nz.iter().any(|&nz| nz);
    let root_cr = scratch.cu64.cr_nz.iter().any(|&nz| nz);
    // Root split_transform_flag is inferred (64 > MaxTbLog2SizeY); the root
    // chroma cbfs are still coded at trafoDepth 0 before the child nodes.
    encode_cbf_chroma(enc, ctx, root_cb, 0);
    encode_cbf_chroma(enc, ctx, root_cr, 0);
    for t in 0..4 {
        enc.encode_bin(
            0,
            &mut ctx.split_transform_flag[split_transform_context(32)],
        );
        if root_cb {
            encode_cbf_chroma(enc, ctx, scratch.cu64.cb_nz[t], 1);
        }
        if root_cr {
            encode_cbf_chroma(enc, ctx, scratch.cu64.cr_nz[t], 1);
        }
        encode_cbf_luma(enc, ctx, scratch.cu64.y_nz[t], 1);
        let cbf_chroma = scratch.cu64.cb_nz[t] || scratch.cu64.cr_nz[t];
        let need_qp = scratch.cu64.y_nz[t] || cbf_chroma;
        encode_cu_qp_delta_if_needed(enc, ctx, &mut tree.aq, need_qp, cbf_chroma);
        if scratch.cu64.y_nz[t] {
            encode_residual(
                enc,
                ctx,
                &scratch.cu64.y_zz[t],
                5,
                true,
                luma_scan_idx,
                true,
            );
        }
        if scratch.cu64.cb_nz[t] {
            encode_residual(
                enc,
                ctx,
                &scratch.cu64.cb_zz[t],
                4,
                false,
                chroma_scan_idx,
                true,
            );
        }
        if scratch.cu64.cr_nz[t] {
            encode_residual(
                enc,
                ctx,
                &scratch.cu64.cr_zz[t],
                4,
                false,
                chroma_scan_idx,
                true,
            );
        }
    }

    if commit {
        fill_cu_qp(
            &mut *tree.qp_map,
            tree.mode_stride,
            row,
            col,
            64,
            tree.aq.resolved_qp(),
        );
        mark_deblock_edges(
            &mut *tree.edge_v,
            &mut *tree.edge_h,
            tree.mode_stride,
            row,
            col,
            64,
            TuLayout::Split,
            &scratch.tu_tree.split,
        );
        fill_cu_depth(&mut *tree.cu_depth, row, col, 64, 0, tree.cu_stride);
    }
}

/// Encode a preselected 32×32 subtree with no speculative branches. Every leaf
/// gets the normal winner-only RDOQ exactly once.
#[allow(clippy::too_many_arguments)]
fn commit_cu32_plan(
    cab: &mut CabacEncoder,
    ctx: &mut ContextSet,
    ictx: &mut IntraModeContexts,
    state: &mut CuTreeState<'_>,
    row: usize,
    col: usize,
    depth: u8,
    plan: Cu32Plan,
) {
    // Nodes crossing the picture edge split implicitly: no split_cu_flag.
    let fit_32 = node_fit(state.strides, row, col, 32);
    debug_assert!(fit_32 != NodeFit::Outside);
    debug_assert!(plan.split_32 || fit_32 == NodeFit::Inside);
    state.start_qg(row, col, 32);
    if fit_32 == NodeFit::Inside {
        let split_ctx = split_cu_context(state.cu_depth, row, col, depth, state.cu_stride);
        if !plan.split_32 {
            cab.encode_bin(0, &mut ctx.split_cu_flag[split_ctx]);
            encode_cu_leaf(cab, ctx, ictx, state, row, col, 32, depth);
            state.end_qg(32);
            return;
        }
        cab.encode_bin(1, &mut ctx.split_cu_flag[split_ctx]);
    }

    for (index, (dy, dx)) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)]
        .into_iter()
        .enumerate()
    {
        let child_row = row + dy * 16;
        let child_col = col + dx * 16;
        let child_depth = depth + 1;
        let fit_16 = node_fit(state.strides, child_row, child_col, 16);
        if fit_16 == NodeFit::Outside {
            continue;
        }
        state.start_qg(child_row, child_col, 16);
        let child_ctx = split_cu_context(
            state.cu_depth,
            child_row,
            child_col,
            child_depth,
            state.cu_stride,
        );
        if plan.split_16[index] || fit_16 == NodeFit::Crossing {
            if fit_16 == NodeFit::Inside {
                cab.encode_bin(1, &mut ctx.split_cu_flag[child_ctx]);
            }
            for (cy, cx) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)] {
                let (r8, c8) = (child_row + cy * 8, child_col + cx * 8);
                // The picture is a multiple of the 8×8 minimum CB, so an 8×8
                // node is either fully inside or absent.
                if node_fit(state.strides, r8, c8, 8) == NodeFit::Outside {
                    continue;
                }
                encode_cu_leaf(cab, ctx, ictx, state, r8, c8, 8, child_depth + 1);
            }
        } else {
            cab.encode_bin(0, &mut ctx.split_cu_flag[child_ctx]);
            encode_cu_leaf(cab, ctx, ictx, state, child_row, child_col, 16, child_depth);
        }
        state.end_qg(16);
    }
    state.end_qg(32);
}

/// Whether the 32×32 node at (`row`, `col`) is decided by [`search_cu32`].
/// Edge nodes keep the plan/commit pair (their split is partly inferred), and
/// so do the screen-content tools: the palette predictor is slice state that
/// only a committing sink may advance.
fn memoized_search(tree: &CuTreeState<'_>, row: usize, col: usize) -> bool {
    !tree.lossless
        && !tree.scc
        && !tree.ibc
        && node_fit(tree.strides, row, col, 32) == NodeFit::Inside
}

/// The QP / λ / cu_qp_delta state a coded CU advances.
#[derive(Clone, Copy)]
struct TreeQp {
    qp: u8,
    lambda: f32,
    aq: AqCtuState,
    prev_qp: u8,
}

impl TreeQp {
    fn of(tree: &CuTreeState<'_>) -> Self {
        Self {
            qp: tree.qp,
            lambda: tree.lambda,
            aq: tree.aq,
            prev_qp: tree.prev_qp,
        }
    }

    fn apply(self, tree: &mut CuTreeState<'_>) {
        tree.qp = self.qp;
        tree.lambda = self.lambda;
        tree.aq = self.aq;
        tree.prev_qp = self.prev_qp;
    }
}

/// Picture-side state that coding CUs inside a square node leaves behind:
/// the node's reconstruction and every 4×4 / 8×8 map a later CU or the
/// in-loop filters read. Saved before an alternative is coded in place, then
/// restored to undo it or to bring back the alternative that won.
#[derive(Default)]
struct NodeState {
    samples: Vec<u16>,
    grid: Vec<u8>,
    bv: Vec<crate::ibc::FieldEntry>,
    qp: Option<TreeQp>,
}

fn save_rect<T: Copy>(
    plane: &[T],
    stride: usize,
    rect: (usize, usize, usize, usize),
    out: &mut Vec<T>,
) {
    let (row, col, h, w) = rect;
    if plane.is_empty() {
        return;
    }
    for r in row..row + h {
        out.extend_from_slice(&plane[r * stride + col..r * stride + col + w]);
    }
}

fn restore_rect<'a, T: Copy>(
    plane: &mut [T],
    stride: usize,
    rect: (usize, usize, usize, usize),
    src: &'a [T],
) -> &'a [T] {
    let (row, col, h, w) = rect;
    if plane.is_empty() {
        return src;
    }
    for (i, r) in (row..row + h).enumerate() {
        plane[r * stride + col..r * stride + col + w].copy_from_slice(&src[i * w..(i + 1) * w]);
    }
    &src[h * w..]
}

impl NodeState {
    fn rects(
        tree: &CuTreeState<'_>,
        row: usize,
        col: usize,
        size: usize,
    ) -> [(usize, usize, usize, usize); 3] {
        let s = tree.strides;
        [
            (row, col, size, size),
            (row / s.sub_h, col / s.sub_w, size / s.sub_h, size / s.sub_w),
            (row / 4, col / 4, size / 4, size / 4),
        ]
    }

    fn save(&mut self, tree: &CuTreeState<'_>, row: usize, col: usize, size: usize) {
        let [luma, chroma, grid] = Self::rects(tree, row, col, size);
        let (w, cw, ms) = (tree.strides.w, tree.strides.cw, tree.mode_stride);
        self.samples.clear();
        save_rect(tree.rec_y, w, luma, &mut self.samples);
        save_rect(tree.rec_cb, cw, chroma, &mut self.samples);
        save_rect(tree.rec_cr, cw, chroma, &mut self.samples);
        self.grid.clear();
        for map in [&*tree.mode_map, &*tree.qp_map, &*tree.edge_v, &*tree.edge_h] {
            save_rect(map, ms, grid, &mut self.grid);
        }
        save_rect(
            tree.cu_depth,
            tree.cu_stride,
            (row / 8, col / 8, size / 8, size / 8),
            &mut self.grid,
        );
        self.bv.clear();
        save_rect(tree.bv_map, ms, grid, &mut self.bv);
        self.qp = Some(TreeQp::of(tree));
    }

    fn restore(&self, tree: &mut CuTreeState<'_>, row: usize, col: usize, size: usize) {
        let [luma, chroma, grid] = Self::rects(tree, row, col, size);
        let (w, cw, ms) = (tree.strides.w, tree.strides.cw, tree.mode_stride);
        let rest = restore_rect(tree.rec_y, w, luma, &self.samples);
        let rest = restore_rect(tree.rec_cb, cw, chroma, rest);
        restore_rect(tree.rec_cr, cw, chroma, rest);
        let rest = restore_rect(tree.mode_map, ms, grid, &self.grid);
        let rest = restore_rect(tree.qp_map, ms, grid, rest);
        let rest = restore_rect(tree.edge_v, ms, grid, rest);
        let rest = restore_rect(tree.edge_h, ms, grid, rest);
        restore_rect(
            tree.cu_depth,
            tree.cu_stride,
            (row / 8, col / 8, size / 8, size / 8),
            rest,
        );
        restore_rect(tree.bv_map, ms, grid, &self.bv);
        self.qp.expect("restore of a saved node").apply(tree);
    }
}

/// Buffers of [`search_cu32`], kept in the workspace between CTUs.
#[derive(Default)]
struct Cu32Search {
    leaf_32: NodeState,
    entry_16: NodeState,
    leaf_16: NodeState,
    entry_qg: NodeState,
    best_qg: NodeState,
    leaf_32_bins: CabacTracer,
    split_32_bins: CabacTracer,
    leaf_16_bins: CabacTracer,
    split_16_bins: CabacTracer,
    best_bins: CabacTracer,
}

/// [`search_cu32`]'s QP probe direction: a quantization group whose
/// target-QP coding takes more than this many bits tries QP+1, a cheaper one
/// QP−1. A one-split decision tree fitted on the exact cost of every 32×32
/// group at target−2..=target+2 (12 images, q40–92, 4:2:0); its one probe
/// recovers ~60% of the cost reduction of trying all five QPs.
const QP_PROBE_BITS: f32 = 1720.0;

/// The coded node a [`search_cu32_at`] settled on: its contexts, distortion
/// and rate. Its bins are in `Cu32Search::split_32_bins` or `leaf_32_bins`,
/// as `split` says, and its reconstruction and maps are in place.
struct NodeResult {
    ctx: ContextSet,
    ictx: IntraModeContexts,
    dist: f32,
    bits: f32,
    split: bool,
    plan: Cu32Plan,
}

/// Memoized CU-quadtree search for one 32×32 node: the same {32} vs
/// {four 16s, each the cheaper of a 16 and its four 8s} decision as
/// [`rdo_cu32_plan`], but every alternative is coded exactly as the bitstream
/// would carry it — real contexts threaded in Z order, the winning sibling's
/// reconstruction and maps in place before the next sibling, the complete
/// mode/TU/chroma search — into a [`CabacTracer`]. The winner's bins are then
/// replayed into `cab` and its contexts adopted, so nothing is searched twice
/// and the decision prices exactly what is emitted.
///
/// Against [`rdo_cu32_plan`] + [`commit_cu32_plan`] (cheap estimator trials,
/// then a full re-search of the winner): −0.56% ssimulacra2 / −0.52% CVVDP
/// BD-rate at 0.86× encode time in Fast, −0.44 / −0.45 at 0.81× in Slow.
///
/// Each node is one quantization group. After the search at AQ's target QP,
/// one probe re-codes the winning partition at target ± 1 (direction from
/// [`QP_PROBE_BITS`]) and keeps the cheaper coding: −1.0% ssimulacra2 /
/// −1.0% CVVDP at 1.24× time in Fast, −1.2 / −1.25 at 1.33× in Slow. A full
/// re-search at the probed QP would add only ~0.3–0.6% at 1.5–1.8× more
/// time, and searching all of target ± 2 −2.8% at 4.4×: the gain needs real
/// encodes (it is not predictable from source statistics) and grows roughly
/// with their number.
fn search_cu32(
    cab: &mut CabacEncoder,
    ctx: &mut ContextSet,
    ictx: &mut IntraModeContexts,
    tree: &mut CuTreeState<'_>,
    row: usize,
    col: usize,
) {
    let mut s = std::mem::take(&mut tree.scratch.cu_search);
    tree.start_qg(row, col, 32);
    s.entry_qg.save(tree, row, col, 32);
    let node = search_cu32_at(&mut s, ctx, ictx, tree, row, col, None);
    let (mut ctx_won, mut ictx_won) = (node.ctx, node.ictx);
    let won = if node.split {
        &mut s.split_32_bins
    } else {
        &mut s.leaf_32_bins
    };
    std::mem::swap(&mut s.best_bins, won);
    // QP probe. The group's AQ λ prices both codings: AQ decides how much the
    // region matters, the probe only picks its quantizer. A group that coded
    // no residual (so no cu_qp_delta) gains nothing from another QP.
    if tree.aq.enabled && tree.aq.coded {
        let lambda = tree.lambda;
        let cost = node.dist + lambda * node.bits;
        let qp = i16::from(tree.qp) + if node.bits > QP_PROBE_BITS { 1 } else { -1 };
        if (0..=51).contains(&qp) {
            s.best_qg.save(tree, row, col, 32);
            s.entry_qg.restore(tree, row, col, 32);
            tree.qp = qp as u8;
            tree.aq.target = qp as u8;
            let probe = search_cu32_at(&mut s, ctx, ictx, tree, row, col, Some(node.plan));
            if probe.dist + lambda * probe.bits < cost {
                let won = if probe.split {
                    &mut s.split_32_bins
                } else {
                    &mut s.leaf_32_bins
                };
                std::mem::swap(&mut s.best_bins, won);
                (ctx_won, ictx_won) = (probe.ctx, probe.ictx);
            } else {
                s.best_qg.restore(tree, row, col, 32);
            }
        }
    }
    cab.replay(&s.best_bins.trace);
    (*ctx, *ictx) = (ctx_won, ictx_won);
    tree.end_qg(32);
    tree.scratch.cu_search = s;
}

/// One [`search_cu32`] decision at the tree's current QP and λ, leaving the
/// winner's reconstruction and maps in place.
fn search_cu32_at(
    s: &mut Cu32Search,
    ctx: &ContextSet,
    ictx: &IntraModeContexts,
    tree: &mut CuTreeState<'_>,
    row: usize,
    col: usize,
    forced: Option<Cu32Plan>,
) -> NodeResult {
    const Z: [(usize, usize); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];
    let lambda = tree.lambda;
    let flag_32 = split_cu_context(tree.cu_depth, row, col, 1, tree.cu_stride);

    // One 32×32 CU.
    let (mut ctx_leaf, mut ictx_leaf) = (ctx.clone(), ictx.clone());
    let skip_leaf = forced.is_some_and(|p| p.split_32);
    let skip_split = forced.is_some_and(|p| !p.split_32);
    let (mut dist_leaf, mut cost_leaf) = (f32::INFINITY, f32::INFINITY);
    s.leaf_32_bins.clear();
    if !skip_leaf {
        s.leaf_32_bins
            .encode_bin(0, &mut ctx_leaf.split_cu_flag[flag_32]);
        encode_cu_leaf(
            &mut s.leaf_32_bins,
            &mut ctx_leaf,
            &mut ictx_leaf,
            tree,
            row,
            col,
            32,
            1,
        );
        dist_leaf = cu_region_sse(tree, row, col, 32);
        cost_leaf = dist_leaf + lambda * s.leaf_32_bins.bits();
        // A QP probe follows the original partition. With no alternative
        // to try, the reconstruction and maps are already in place.
        if skip_split {
            return NodeResult {
                ctx: ctx_leaf,
                ictx: ictx_leaf,
                dist: dist_leaf,
                bits: s.leaf_32_bins.bits(),
                split: false,
                plan: Cu32Plan::default(),
            };
        }
        s.leaf_32.save(tree, row, col, 32);
        s.entry_qg.restore(tree, row, col, 32);
    }

    // Four 16×16 nodes; each settles before the next one is searched.
    let (mut ctx_split, mut ictx_split) = (ctx.clone(), ictx.clone());
    s.split_32_bins.clear();
    s.split_32_bins
        .encode_bin(1, &mut ctx_split.split_cu_flag[flag_32]);
    let mut dist_split = 0.0;
    let mut split_wins = true;
    let mut plan = Cu32Plan {
        split_32: true,
        split_16: [false; 4],
    };
    'quadrants: for (index, (dy, dx)) in Z.into_iter().enumerate() {
        // Every remaining node only adds cost.
        if dist_split + lambda * s.split_32_bins.bits() >= cost_leaf {
            split_wins = false;
            break;
        }
        let (r, c) = (row + dy * 16, col + dx * 16);
        tree.start_qg(r, c, 16);
        let flag_16 = split_cu_context(tree.cu_depth, r, c, 2, tree.cu_stride);
        if forced.is_none() {
            s.entry_16.save(tree, r, c, 16);
        }

        let only_8 = forced.is_some_and(|p| p.split_16[index]);
        let only_16 = forced.is_some_and(|p| !p.split_16[index]);
        let (mut ctx_16, mut ictx_16) = (ctx_split.clone(), ictx_split.clone());
        let (mut dist_16, mut cost_16) = (f32::INFINITY, f32::INFINITY);
        s.leaf_16_bins.clear();
        if !only_8 {
            s.leaf_16_bins
                .encode_bin(0, &mut ctx_16.split_cu_flag[flag_16]);
            encode_cu_leaf(
                &mut s.leaf_16_bins,
                &mut ctx_16,
                &mut ictx_16,
                tree,
                r,
                c,
                16,
                2,
            );
            dist_16 = cu_region_sse(tree, r, c, 16);
            if only_16 {
                (ctx_split, ictx_split) = (ctx_16, ictx_16);
                s.split_32_bins.append(&s.leaf_16_bins);
                dist_split += dist_16;
                tree.end_qg(16);
                continue;
            }
            cost_16 = dist_16 + lambda * s.leaf_16_bins.bits();
            s.leaf_16.save(tree, r, c, 16);
            s.entry_16.restore(tree, r, c, 16);
        }

        let (mut ctx_8, mut ictx_8) = (ctx_split.clone(), ictx_split.clone());
        s.split_16_bins.clear();
        s.split_16_bins
            .encode_bin(1, &mut ctx_8.split_cu_flag[flag_16]);
        let mut dist_8 = 0.0;
        let mut eights_win = true;
        // Check both alternatives against the whole CU. Match the grouping
        // of the distortion and tracer sums at the final comparison: the
        // rounded cost of this 16 alone cannot be added to a rounded prefix.
        let whole_cost =
            |dist, bits| (dist_split + dist) + lambda * (s.split_32_bins.bits() + bits);
        let loses_16 = !skip_leaf && whole_cost(dist_16, s.leaf_16_bins.bits()) >= cost_leaf;
        for (ey, ex) in Z {
            if loses_16 && whole_cost(dist_8, s.split_16_bins.bits()) >= cost_leaf {
                // All remaining costs are nonnegative, and ties keep the 32.
                split_wins = false;
                break 'quadrants;
            }
            if dist_8 + lambda * s.split_16_bins.bits() >= cost_16 {
                eights_win = false;
                break;
            }
            let (r8, c8) = (r + ey * 8, c + ex * 8);
            encode_cu_leaf(
                &mut s.split_16_bins,
                &mut ctx_8,
                &mut ictx_8,
                tree,
                r8,
                c8,
                8,
                3,
            );
            dist_8 += cu_region_sse(tree, r8, c8, 8);
        }
        if eights_win && dist_8 + lambda * s.split_16_bins.bits() < cost_16 {
            plan.split_16[index] = true;
            (ctx_split, ictx_split) = (ctx_8, ictx_8);
            s.split_32_bins.append(&s.split_16_bins);
            dist_split += dist_8;
        } else {
            s.leaf_16.restore(tree, r, c, 16);
            (ctx_split, ictx_split) = (ctx_16, ictx_16);
            s.split_32_bins.append(&s.leaf_16_bins);
            dist_split += dist_16;
        }
        tree.end_qg(16);
    }

    if split_wins && dist_split + lambda * s.split_32_bins.bits() < cost_leaf {
        NodeResult {
            ctx: ctx_split,
            ictx: ictx_split,
            dist: dist_split,
            bits: s.split_32_bins.bits(),
            split: true,
            plan,
        }
    } else {
        s.leaf_32.restore(tree, row, col, 32);
        NodeResult {
            ctx: ctx_leaf,
            ictx: ictx_leaf,
            dist: dist_leaf,
            bits: s.leaf_32_bins.bits(),
            split: false,
            plan: Cu32Plan::default(),
        }
    }
}

#[inline]
fn split_transform_context(size: usize) -> usize {
    debug_assert!(matches!(size, 8 | 16 | 32));
    (5usize - size.trailing_zeros() as usize).min(2)
}

#[allow(clippy::too_many_arguments)]
fn commit_lossless_luma_leaf(
    scratch: &mut CompressionContext,
    rec_y: &mut [u16],
    stride: usize,
    coded_yh: usize,
    root_row: usize,
    root_col: usize,
    root_size: usize,
    rel_row: usize,
    rel_col: usize,
    size: usize,
    mode: u8,
    neutral: u16,
    max_val: u16,
    coeff_offset: usize,
    node: usize,
    reconstruct: bool,
) -> bool {
    let len = size * size;
    let row = root_row + rel_row;
    let col = root_col + rel_col;
    let ctus_x = stride.div_ceil(64);
    let (corner0, above0, left0) = intra::get_reference_samples(
        rec_y,
        intra::LumaRefGeometry {
            stride,
            block_row: row,
            block_col: col,
            height: coded_yh,
            n: size,
            ctu: 64,
            ctus_x,
            min_pu: size,
            neutral,
        },
    );
    let (corner, above, left) = if intra::should_filter_refs(mode, size) {
        intra::filter_luma_refs(corner0, &above0, &left0, size, max_val.count_ones())
    } else {
        (corner0, above0, left0)
    };
    match mode {
        0 => intra::predict_planar_into(&above, &left, size, &mut scratch.pred),
        1 => intra::predict_dc_into(&above, &left, size, true, &mut scratch.pred),
        _ => intra::predict_angular_into(
            corner,
            &above,
            &left,
            size,
            mode,
            intra_boundary_filter_enabled(scratch.implicit_rdpcm),
            max_val as i32,
            &mut scratch.pred,
            &mut scratch.angular,
        ),
    }
    for (r, residual) in scratch.residual[..len].chunks_exact_mut(size).enumerate() {
        let source = (rel_row + r) * root_size + rel_col;
        let prediction = r * size;
        for (c, dst) in residual.iter_mut().enumerate() {
            *dst = scratch.orig[source + c] as i32 - scratch.pred[prediction + c] as i32;
        }
    }
    forward_lossless_rdpcm_into(
        &scratch.residual[..len],
        size,
        implicit_rdpcm_mode(mode, scratch.implicit_rdpcm),
        &mut scratch.levels,
    );
    // `transform_skip_rotation_enabled_flag` (§8.6.2): the coefficients of an
    // intra 4×4 bypass TB are its residual rotated by 180°, applied after the
    // RDPCM differencing the decoder undoes after un-rotating.
    if size == 4 && scratch.tools.ts_rotation {
        scratch.levels[..len].reverse();
    }
    let log2 = size.trailing_zeros();
    let scan_idx = dct::scan_idx_for(mode, log2, true, false);
    let packed = &mut scratch.tu_tree.y_zz[coeff_offset..coeff_offset + len];
    let nonzero = dct::scan_levels(&scratch.levels, packed, log2, scan_idx);
    scratch.tu_tree.node_y_nz[node] = nonzero;
    scratch.tu_tree.node_y_scan_idx[node] = scan_idx;
    if reconstruct {
        for r in 0..size {
            let source = (rel_row + r) * root_size + rel_col;
            let destination = (row + r) * stride + col;
            rec_y[destination..destination + size]
                .copy_from_slice(&scratch.orig[source..source + size]);
        }
    }
    nonzero
}

#[allow(clippy::too_many_arguments)]
fn choose_lossless_luma_tree(
    scratch: &mut CompressionContext,
    rec_y: &mut [u16],
    stride: usize,
    coded_yh: usize,
    root_row: usize,
    root_col: usize,
    root_size: usize,
    rel_row: usize,
    rel_col: usize,
    size: usize,
    mode: u8,
    neutral: u16,
    max_val: u16,
    coeff_offset: usize,
    node: usize,
    depth: usize,
    base_ctx: &ContextSet,
) -> (f32, ContextSet, bool) {
    let nonzero = commit_lossless_luma_leaf(
        scratch,
        rec_y,
        stride,
        coded_yh,
        root_row,
        root_col,
        root_size,
        rel_row,
        rel_col,
        size,
        mode,
        neutral,
        max_val,
        coeff_offset,
        node,
        // The smallest TU has no split alternative. Reconstruct it now
        // while the prediction and packed levels are already available.
        size == 4,
    );
    let mut unsplit_ctx = base_ctx.clone();
    let mut unsplit_rate = 0.0;
    if size > 4 {
        unsplit_rate +=
            unsplit_ctx.split_transform_flag[split_transform_context(size)].estimate_and_update(0);
    }
    unsplit_rate +=
        unsplit_ctx.cbf_luma[if depth == 0 { 1 } else { 0 }].estimate_and_update(nonzero as u8);
    if nonzero {
        unsplit_rate += estimate_residual_bits(
            &mut unsplit_ctx,
            &scratch.tu_tree.y_zz[coeff_offset..coeff_offset + size * size],
            size.trailing_zeros(),
            true,
            scratch.tu_tree.node_y_scan_idx[node],
            false,
        );
    }
    if size == 4 {
        scratch.tu_tree.split[node] = false;
        return (unsplit_rate, unsplit_ctx, nonzero);
    }

    let mut split_ctx = base_ctx.clone();
    let mut split_rate =
        split_ctx.split_transform_flag[split_transform_context(size)].estimate_and_update(1);
    let child = size / 2;
    let child_len = child * child;
    let mut split_nonzero = false;
    for (quadrant, (dy, dx)) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)]
        .into_iter()
        .enumerate()
    {
        // All child rates are nonnegative. On a tie the unsplit leaf
        // below reconstructs the entire region, including unvisited children.
        if split_rate >= unsplit_rate {
            break;
        }
        let (rate, next_ctx, nz) = choose_lossless_luma_tree(
            scratch,
            rec_y,
            stride,
            coded_yh,
            root_row,
            root_col,
            root_size,
            rel_row + dy * child,
            rel_col + dx * child,
            child,
            mode,
            neutral,
            max_val,
            coeff_offset + quadrant * child_len,
            node * 4 + 1 + quadrant,
            depth + 1,
            &split_ctx,
        );
        split_rate += rate;
        split_ctx = next_ctx;
        split_nonzero |= nz;
    }
    if split_rate < unsplit_rate {
        scratch.tu_tree.split[node] = true;
        scratch.tu_tree.node_y_nz[node] = split_nonzero;
        (split_rate, split_ctx, split_nonzero)
    } else {
        let nonzero = commit_lossless_luma_leaf(
            scratch,
            rec_y,
            stride,
            coded_yh,
            root_row,
            root_col,
            root_size,
            rel_row,
            rel_col,
            size,
            mode,
            neutral,
            max_val,
            coeff_offset,
            node,
            true,
        );
        scratch.tu_tree.split[node] = false;
        (unsplit_rate, unsplit_ctx, nonzero)
    }
}

#[allow(clippy::too_many_arguments)]
fn commit_lossless_chroma_leaf(
    scratch: &mut CompressionContext,
    src_cb: &[u16],
    src_cr: &[u16],
    rec_cb: &mut [u16],
    rec_cr: &mut [u16],
    src_cw: usize,
    src_ch: usize,
    cw_stride: usize,
    coded_ch_h: usize,
    yw_stride: usize,
    coded_yh: usize,
    luma_row: usize,
    luma_col: usize,
    luma_size: usize,
    chroma: crate::fmt::ChromaFormat,
    mode: u8,
    bit_depth: u8,
    max_val: u16,
    node: usize,
    cursor: &mut usize,
) {
    let sub_w = chroma.sub_w();
    let sub_h = chroma.sub_h();
    let side = luma_size / sub_w;
    let len = side * side;
    let stacked = chroma.chroma_tbs_per_cu();
    let ch_row = luma_row / sub_h;
    let ch_col = luma_col / sub_w;
    let scan_idx = dct::scan_idx_for(
        mode,
        side.trailing_zeros(),
        false,
        matches!(chroma, crate::fmt::ChromaFormat::Yuv444),
    );
    scratch.tu_tree.node_chroma_side[node] = side as u8;
    scratch.tu_tree.node_chroma_scan_idx[node] = scan_idx;
    for (t, offset) in scratch.tu_tree.node_chroma_offset[node][..stacked]
        .iter_mut()
        .enumerate()
    {
        *offset = (*cursor + t * len) as u16;
    }

    for component in 0..2 {
        for t in 0..stacked {
            let row = ch_row + t * side;
            let source = if component == 0 { src_cb } else { src_cr };
            let orig = if component == 0 {
                &mut scratch.chroma_orig_cb[..len]
            } else {
                &mut scratch.chroma_orig_cr[..len]
            };
            extract_block_dyn_into(source, src_cw, src_ch, row, ch_col, side, orig);
            let ((bc0, ba, bl), (rc0, ra, rl)) = intra::get_reference_samples_chroma_pair(
                rec_cb,
                rec_cr,
                intra::ChromaRefGeometry {
                    stride: cw_stride,
                    block_row: row,
                    block_col: ch_col,
                    chroma_h: coded_ch_h,
                    n: side,
                    sub_w,
                    sub_h,
                    luma_w: yw_stride,
                    luma_h: coded_yh,
                    luma_ctus_x: yw_stride.div_ceil(64),
                    min_luma_pu: luma_size,
                    cur_luma_row: luma_row + t * side * sub_h,
                    cur_luma_col: luma_col,
                    neutral: 1u16 << (bit_depth - 1),
                },
            );
            // In 4:4:4 (ChromaArrayType == 3) chroma reference samples get the
            // same [1 2 1] smoothing as luma (HEVC §8.4.4.2.3, filterFlag derived
            // when cIdx == 0 || ChromaArrayType == 3). Lossless coding always uses
            // 4:4:4, so a conformant decoder smooths these references; predicting
            // from raw references here would desync chroma reconstruction (the
            // luma leaf already filters — see `should_filter_refs` above).
            let filter = matches!(chroma, crate::fmt::ChromaFormat::Yuv444)
                && side > 4
                && intra::should_filter_refs(mode, side);
            let (corner, above, left) = if component == 0 {
                if filter {
                    let (a, l) = intra::filter_references(bc0, &ba, &bl, side);
                    let cf = ((ba[0] as i32 + 2 * bc0 as i32 + bl[0] as i32 + 2) >> 2) as u16;
                    (cf, a, l)
                } else {
                    (bc0, ba, bl)
                }
            } else if filter {
                let (a, l) = intra::filter_references(rc0, &ra, &rl, side);
                let cf = ((ra[0] as i32 + 2 * rc0 as i32 + rl[0] as i32 + 2) >> 2) as u16;
                (cf, a, l)
            } else {
                (rc0, ra, rl)
            };
            intra::predict_chroma_tb_into(
                mode,
                corner,
                &above,
                &left,
                side,
                max_val as i32,
                &mut scratch.pred,
                &mut scratch.angular,
            );
            let orig = if component == 0 {
                &scratch.chroma_orig_cb[..len]
            } else {
                &scratch.chroma_orig_cr[..len]
            };
            intra::compute_residual_i32_into(
                orig,
                &scratch.pred[..len],
                side,
                &mut scratch.residual,
            );
            forward_lossless_rdpcm_into(
                &scratch.residual[..len],
                side,
                implicit_rdpcm_mode(mode, scratch.implicit_rdpcm),
                &mut scratch.levels,
            );
            // Rotation of intra 4×4 bypass TBs (§8.6.2), chroma included.
            if side == 4 && scratch.tools.ts_rotation {
                scratch.levels[..len].reverse();
            }
            let offset = *cursor + t * len;
            let packed = if component == 0 {
                &mut scratch.tu_tree.cb_zz[offset..offset + len]
            } else {
                &mut scratch.tu_tree.cr_zz[offset..offset + len]
            };
            let nonzero =
                dct::scan_levels(&scratch.levels, packed, side.trailing_zeros(), scan_idx);
            if component == 0 {
                scratch.tu_tree.node_cb_nz[node][t] = nonzero;
            } else {
                scratch.tu_tree.node_cr_nz[node][t] = nonzero;
            }
            let rec = if component == 0 {
                &mut *rec_cb
            } else {
                &mut *rec_cr
            };
            for (src_row, dst_row) in orig
                .chunks_exact(side)
                .zip(rec[row * cw_stride + ch_col..].chunks_mut(cw_stride))
            {
                dst_row[..side].copy_from_slice(src_row);
            }
        }
    }
    *cursor += stacked * len;
}

#[allow(clippy::too_many_arguments)]
fn commit_lossless_chroma_tree(
    scratch: &mut CompressionContext,
    src_cb: &[u16],
    src_cr: &[u16],
    rec_cb: &mut [u16],
    rec_cr: &mut [u16],
    src_cw: usize,
    src_ch: usize,
    cw_stride: usize,
    coded_ch_h: usize,
    yw_stride: usize,
    coded_yh: usize,
    luma_row: usize,
    luma_col: usize,
    size: usize,
    chroma: crate::fmt::ChromaFormat,
    mode: u8,
    bit_depth: u8,
    max_val: u16,
    node: usize,
    cursor: &mut usize,
) {
    if scratch.tu_tree.split[node] {
        let child = size / 2;
        for (quadrant, (dy, dx)) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)]
            .into_iter()
            .enumerate()
        {
            commit_lossless_chroma_tree(
                scratch,
                src_cb,
                src_cr,
                rec_cb,
                rec_cr,
                src_cw,
                src_ch,
                cw_stride,
                coded_ch_h,
                yw_stride,
                coded_yh,
                luma_row + dy * child,
                luma_col + dx * child,
                child,
                chroma,
                mode,
                bit_depth,
                max_val,
                node * 4 + 1 + quadrant,
                cursor,
            );
        }
        if size == 8 && !matches!(chroma, crate::fmt::ChromaFormat::Yuv444) {
            commit_lossless_chroma_leaf(
                scratch, src_cb, src_cr, rec_cb, rec_cr, src_cw, src_ch, cw_stride, coded_ch_h,
                yw_stride, coded_yh, luma_row, luma_col, size, chroma, mode, bit_depth, max_val,
                node, cursor,
            );
        }
    } else if size > 4 || matches!(chroma, crate::fmt::ChromaFormat::Yuv444) {
        commit_lossless_chroma_leaf(
            scratch, src_cb, src_cr, rec_cb, rec_cr, src_cw, src_ch, cw_stride, coded_ch_h,
            yw_stride, coded_yh, luma_row, luma_col, size, chroma, mode, bit_depth, max_val, node,
            cursor,
        );
    }
}

fn aggregate_lossless_chroma(
    tree: &mut TuTreeScratch,
    node: usize,
    size: usize,
    chroma: crate::fmt::ChromaFormat,
) -> ([bool; 2], [bool; 2]) {
    if !tree.split[node] || (size == 8 && !matches!(chroma, crate::fmt::ChromaFormat::Yuv444)) {
        return (tree.node_cb_nz[node], tree.node_cr_nz[node]);
    }
    let mut cb = [false; 2];
    let mut cr = [false; 2];
    for quadrant in 0..4 {
        let (child_cb, child_cr) =
            aggregate_lossless_chroma(tree, node * 4 + 1 + quadrant, size / 2, chroma);
        for t in 0..2 {
            cb[t] |= child_cb[t];
            cr[t] |= child_cr[t];
        }
    }
    if matches!(chroma, crate::fmt::ChromaFormat::Yuv422) && size > 8 {
        cb = [cb[0] || cb[1]; 2];
        cr = [cr[0] || cr[1]; 2];
    }
    tree.node_cb_nz[node] = cb;
    tree.node_cr_nz[node] = cr;
    (cb, cr)
}

/// Per-TB choice between the 4×4 DST and transform skip for a committed luma
/// TB at transform depth 1 (an 8×8 CU's split children and the NxN PUs — the
/// only 4×4 luma TBs this encoder produces).
///
/// On entry `scratch.residual[..16]` holds the raster residual and
/// `scratch.levels` its committed (perceptually weighted) DST RDOQ levels. On
/// return `scratch.levels` holds the winner's levels and `scratch.inverse[..16]`
/// its reconstructed residual. Returns whether skip won and how much it lowers
/// the committed DST's RD cost *in the perceptually weighted metric* the mode
/// decision uses (`weighted_sse`) — negative when skip, chosen on plain SSE,
/// costs more there — and 0 when the DST stays.
///
/// Candidates are priced as residual-domain SSE + λ·(cbf + residual syntax
/// incl. the flag) on clones of `ctx`. Skip is quantized by plain-SSE RDOQ —
/// the perceptual weights are a frequency notion with no meaning for sample-
/// domain coefficients — so it must also beat the DST quantized the same way.
/// Against the perceptual DST alone it wins whenever the weights deliberately
/// dropped high frequencies (higher plain SSE), and on textured captures that
/// spent 2–7% more bytes for no perceptual gain.
fn choose_luma4x4_transform(
    scratch: &mut CompressionContext,
    ctx: &ContextSet,
    tb: LumaTb4x4<'_>,
) -> (bool, f32) {
    use crate::hevc_transform::MAX_TB;
    const N: usize = 4;
    const LEN: usize = N * N;
    let LumaTb4x4 {
        mode,
        qp,
        bit_depth,
        scan,
        scan_idx,
        lambda,
    } = tb;
    // (plain-SSE cost, weighted-SSE cost): the first decides DST vs skip, the
    // second is what the caller's mode decision compares against.
    let rd_cost =
        |levels: &[i16], inverse: &[i32], residual: &[i32], ts: bool, sdh: bool| -> (f32, f32) {
            let mut packed = [0i16; LEN];
            let nonzero = dct::scan_levels(levels, &mut packed, 2, scan_idx);
            let mut rctx = ctx.clone();
            let mut bits = rctx.cbf_luma[0].estimate_and_update(nonzero as u8);
            if nonzero {
                bits += estimate_residual_bits_ts(&mut rctx, &packed, 2, true, scan_idx, sdh, ts);
            }
            let sse: i64 = residual[..LEN]
                .iter()
                .zip(&inverse[..LEN])
                .map(|(&a, &b)| {
                    let d = i64::from(a - b);
                    d * d
                })
                .sum();
            let weighted =
                crate::cost::weighted_sse(N, N, |r, c| residual[r * N + c] - inverse[r * N + c]);
            (sse as f32 + lambda * bits, weighted + lambda * bits)
        };
    // Plain-SSE RDOQ of `scratch.coeff` into `levels`, priced with the
    // contexts (single sig ctx, Rice statistic bank) of the given transform.
    let plain_rdoq = |scratch: &mut CompressionContext, levels: &mut [i16; MAX_TB], ts: bool| {
        let perceptual = scratch.rdoq.perceptual;
        scratch.rdoq.perceptual = false;
        crate::hevc_transform::rdoq_luma_at_depth_with_sign_hiding_into(
            &crate::hevc_transform::RdoqTb {
                coeff: &scratch.coeff,
                n: N,
                qp,
                bit_depth,
                scan,
                scan_idx,
                lambda,
                scaling: scratch.tools.scaling.and_then(|s| s.table(N, true)),
                transform_skip: ts,
            },
            1,
            ctx,
            levels,
            &mut scratch.rdoq,
        );
        scratch.rdoq.perceptual = perceptual;
    };

    // Committed DST (levels already chosen by the caller's RDOQ).
    crate::hevc_transform::run_dequantize(
        scratch.dequantize,
        &scratch.levels,
        N,
        qp,
        bit_depth,
        scratch.tools.scaling.and_then(|s| s.factor(N, true)),
        &mut scratch.dequant,
    );
    crate::hevc_transform::run_inv_transform(
        scratch.inv_transform,
        &scratch.dequant,
        N,
        bit_depth,
        &mut scratch.inverse,
        &mut scratch.transform_tmp,
        true,
    );
    let j_dst = rd_cost(
        &scratch.levels,
        &scratch.inverse,
        &scratch.residual,
        false,
        true,
    );

    // Reference: the DST under the same plain-SSE criterion skip is held to.
    // Its levels and reconstruction are scored only, never committed.
    crate::hevc_transform::run_fwd_transform(
        scratch.fwd_transform,
        &scratch.residual[..LEN],
        N,
        bit_depth,
        &mut scratch.coeff,
        &mut scratch.transform_tmp,
        true,
    );
    let mut levels = [0i16; MAX_TB];
    plain_rdoq(scratch, &mut levels, false);
    let mut dequant = [0i32; MAX_TB];
    let mut inverse = [0i32; MAX_TB];
    crate::hevc_transform::run_dequantize(
        scratch.dequantize,
        &levels,
        N,
        qp,
        bit_depth,
        scratch.tools.scaling.and_then(|s| s.factor(N, true)),
        &mut dequant,
    );
    crate::hevc_transform::run_inv_transform(
        scratch.inv_transform,
        &dequant,
        N,
        bit_depth,
        &mut inverse,
        &mut scratch.transform_tmp,
        true,
    );
    let j_ref = j_dst
        .0
        .min(rd_cost(&levels, &inverse, &scratch.residual, false, true).0);

    // Transform-skip candidate. With `transform_skip_rotation_enabled_flag`
    // the coefficients are the 180°-rotated residual (§8.6.4.2), so the
    // residual enters the coefficient domain rotated and the reconstruction
    // is rotated back. Under implicit RDPCM (modes 10 / 26) the decoder
    // accumulates the residual along the prediction direction, so the TB is
    // quantized closed-loop sample by sample instead of by RDOQ, and its
    // sign hiding is off (§7.3.8.11).
    let rotate = scratch.tools.ts_rotation;
    let j_ts = if let Some(vertical) = lossy_rdpcm_vertical(scratch.tools, mode) {
        crate::hevc_transform::rdpcm_transform_skip_quantize_into(
            &scratch.residual,
            N,
            qp,
            bit_depth,
            scratch.tools.scaling.and_then(|s| s.table(N, true)),
            vertical,
            rotate,
            &mut levels,
            &mut inverse,
        );
        rd_cost(&levels, &inverse, &scratch.residual, true, false)
    } else {
        if rotate {
            let mut rotated = [0i32; LEN];
            for (dst, &src) in rotated.iter_mut().zip(scratch.residual[..LEN].iter().rev()) {
                *dst = src;
            }
            crate::hevc_transform::transform_skip_fwd_into(
                &rotated,
                N,
                bit_depth,
                &mut scratch.coeff,
            );
        } else {
            crate::hevc_transform::transform_skip_fwd_into(
                &scratch.residual,
                N,
                bit_depth,
                &mut scratch.coeff,
            );
        }
        plain_rdoq(scratch, &mut levels, true);
        crate::hevc_transform::run_dequantize(
            scratch.dequantize,
            &levels,
            N,
            qp,
            bit_depth,
            scratch.tools.scaling.and_then(|s| s.factor(N, true)),
            &mut dequant,
        );
        crate::hevc_transform::transform_skip_inv_into(&dequant, N, bit_depth, &mut inverse);
        if rotate {
            inverse[..LEN].reverse();
        }
        rd_cost(&levels, &inverse, &scratch.residual, true, true)
    };

    if j_ts.0 < j_ref {
        scratch.levels[..LEN].copy_from_slice(&levels[..LEN]);
        scratch.inverse[..LEN].copy_from_slice(&inverse[..LEN]);
        (true, j_dst.1 - j_ts.1)
    } else {
        (false, 0.0)
    }
}

/// Quantization parameters of one 4×4 luma TB (see [`choose_luma4x4_transform`]).
#[derive(Clone, Copy)]
struct LumaTb4x4<'a> {
    mode: u8,
    qp: u8,
    bit_depth: u8,
    scan: &'a [(usize, usize)],
    scan_idx: u8,
    lambda: f32,
}

fn commit_split_luma(
    scratch: &mut CompressionContext,
    rec_y: &mut [u16],
    geom: LumaSplitGeom,
    coding: LumaTbCoding,
    ctx: &ContextSet,
) -> (bool, f32) {
    let LumaSplitGeom {
        stride,
        coded_yh,
        block_row,
        block_col,
        parent,
    } = geom;
    let LumaTbCoding {
        mode,
        qp,
        bit_depth,
        max_val,
        neutral,
        lambda,
        lossless,
    } = coding;
    let child = parent / 2;
    let child_len = child * child;
    let log2_child = child.trailing_zeros();
    let scan_idx = dct::scan_idx_for(mode, log2_child, true, false);
    let scan = dct::coeff_scan(log2_child, scan_idx);
    let ctus_x = stride.div_ceil(64);
    let mut residual_ctx = ctx.clone();
    // Price each child while advancing the contexts needed by the next
    // child's RDOQ. Keep the split flag, CBF and residual sums in syntax order.
    let mut rate =
        residual_ctx.split_transform_flag[split_transform_context(parent)].estimate_and_update(1);
    let mut any_nonzero = false;

    // HEVC performs intra prediction per transform block, not once per CU: each
    // child TB is predicted from the reconstructed samples of the TBs decoded
    // before it (in Z-order, including its siblings inside this CU). Reconstruct
    // straight into rec_y so the next child sees the updated neighbors, exactly
    // as the decoder does.
    for (index, (dy, dx)) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)]
        .into_iter()
        .enumerate()
    {
        let row_offset = dy * child;
        let col_offset = dx * child;
        let row = block_row + row_offset;
        let col = block_col + col_offset;

        let (corner0, above0, left0) = intra::get_reference_samples(
            rec_y,
            intra::LumaRefGeometry {
                stride,
                block_row: row,
                block_col: col,
                height: coded_yh,
                n: child,
                ctu: 64,
                ctus_x,
                min_pu: child,
                neutral,
            },
        );
        let (corner, above, left) = if intra::should_filter_refs(mode, child) {
            intra::filter_luma_refs(corner0, &above0, &left0, child, max_val.count_ones())
        } else {
            (corner0, above0, left0)
        };
        match mode {
            0 => intra::predict_planar_into(&above, &left, child, &mut scratch.pred),
            1 => intra::predict_dc_into(&above, &left, child, true, &mut scratch.pred),
            _ => intra::predict_angular_into(
                corner,
                &above,
                &left,
                child,
                mode,
                intra_boundary_filter_enabled(scratch.implicit_rdpcm),
                max_val as i32,
                &mut scratch.pred,
                &mut scratch.angular,
            ),
        }

        // Residual = child original (a quadrant of the parent orig block) − pred.
        for (r, res_row) in scratch.residual[..child_len]
            .chunks_exact_mut(child)
            .enumerate()
        {
            let orig_base = (row_offset + r) * parent + col_offset;
            let pred_base = r * child;
            for (c, dst) in res_row.iter_mut().enumerate() {
                *dst = scratch.orig[orig_base + c] as i32 - scratch.pred[pred_base + c] as i32;
            }
        }

        if lossless {
            forward_lossless_rdpcm_into(
                &scratch.residual[..child_len],
                child,
                implicit_rdpcm_mode(mode, scratch.implicit_rdpcm),
                &mut scratch.levels,
            );
        } else {
            crate::hevc_transform::run_fwd_transform(
                scratch.fwd_transform,
                &scratch.residual[..child_len],
                child,
                bit_depth,
                &mut scratch.coeff,
                &mut scratch.transform_tmp,
                true,
            );
            let tb = crate::hevc_transform::RdoqTb {
                coeff: &scratch.coeff,
                n: child,
                qp,
                bit_depth,
                scan,
                scan_idx,
                lambda,
                scaling: scratch.tools.scaling.and_then(|s| s.table(child, true)),
                transform_skip: false,
            };
            crate::hevc_transform::rdoq_luma_at_depth_with_sign_hiding_into(
                &tb,
                1,
                &residual_ctx,
                &mut scratch.levels,
                &mut scratch.rdoq,
            );
        }
        // Transform skip only exists for 4×4 TBs; the decision also leaves the
        // winner's reconstructed residual in `scratch.inverse`.
        let ts_decided = !lossless && child == 4 && residual_ctx.transform_skip_enabled;
        let transform_skip = ts_decided
            && choose_luma4x4_transform(
                scratch,
                &residual_ctx,
                LumaTb4x4 {
                    mode,
                    qp,
                    bit_depth,
                    scan,
                    scan_idx,
                    lambda,
                },
            )
            .0;

        let rdpcm_tb = transform_skip && lossy_rdpcm_vertical(scratch.tools, mode).is_some();
        let packed_offset = index * child_len;
        let packed = &mut scratch.tu_tree.y_zz[packed_offset..packed_offset + child_len];
        let nonzero = dct::scan_levels(&scratch.levels, packed, log2_child, scan_idx);
        scratch.tu_tree.y_nz[index] = nonzero;
        scratch.tu_tree.y_scan_idx[index] = scan_idx;
        scratch.tu_tree.y_ts[index] = transform_skip;
        scratch.tu_tree.y_rdpcm[index] = rdpcm_tb;
        any_nonzero |= nonzero;
        rate += residual_ctx.cbf_luma[0].estimate_and_update(nonzero as u8);
        if nonzero {
            rate += estimate_residual_bits_ts(
                &mut residual_ctx,
                packed,
                log2_child,
                true,
                scan_idx,
                !lossless && !rdpcm_tb,
                transform_skip,
            );
        }

        // Reconstruct pred + residual directly into the picture so subsequent
        // sibling TBs predict from it.
        let dst_start = row * stride + col;
        if lossless {
            for r in 0..child {
                let orig_base = (row_offset + r) * parent + col_offset;
                let dst_base = dst_start + r * stride;
                rec_y[dst_base..dst_base + child]
                    .copy_from_slice(&scratch.orig[orig_base..orig_base + child]);
            }
        } else {
            if !ts_decided {
                scratch.inverse_residual(child, qp, bit_depth, true, nonzero);
            }
            if residual_ctx.cross_component {
                scratch.ccp_child_luma_res[index * child_len..(index + 1) * child_len]
                    .copy_from_slice(&scratch.inverse[..child_len]);
            }
            for (r, (inv_row, pred_row)) in scratch.inverse[..child_len]
                .chunks_exact(child)
                .zip(scratch.pred[..child_len].chunks_exact(child))
                .enumerate()
            {
                let base = dst_start + r * stride;
                for (dst, (&prediction, &residual)) in rec_y[base..base + child]
                    .iter_mut()
                    .zip(pred_row.iter().zip(inv_row))
                {
                    *dst = (prediction as i32 + residual).clamp(0, max_val as i32) as u16;
                }
            }
        }
    }

    (any_nonzero, rate)
}

#[inline]
fn split_chroma_is_shared(parent_luma: usize, chroma: crate::fmt::ChromaFormat) -> bool {
    let child_luma = parent_luma / 2;
    child_luma / chroma.sub_w() < 4 || child_luma / chroma.sub_h() < 4
}

#[allow(clippy::too_many_arguments)]
fn commit_split_chroma(
    scratch: &mut CompressionContext,
    planes: ChromaPlanes<'_>,
    geom: ChromaSplitGeom,
    coding: ChromaCoding,
    mode: u8,
    chroma_dm: bool,
    ctx_after_luma: &ContextSet,
    lossless: bool,
) {
    let ChromaPlanes {
        src_cb,
        src_cr,
        rec_cb,
        rec_cr,
    } = planes;
    let ChromaSplitGeom {
        src_cw,
        src_ch,
        cw_stride,
        coded_ch_h,
        lu_row,
        lu_col,
        parent_luma,
        yw_stride,
        coded_yh,
    } = geom;
    let ChromaCoding {
        chroma,
        chroma_qp,
        bit_depth,
        max_val,
        lambda,
    } = coding;
    debug_assert!(!chroma.is_monochrome());
    debug_assert!(!split_chroma_is_shared(parent_luma, chroma));

    let sub_w = chroma.sub_w();
    let sub_h = chroma.sub_h();
    let parent_side = parent_luma / sub_w;
    let child_side = parent_side / 2;
    let child_len = child_side * child_side;
    let child_log2 = child_side.trailing_zeros();
    let stacked = chroma.chroma_tbs_per_cu();
    let is_444 = matches!(chroma, crate::fmt::ChromaFormat::Yuv444);
    let scan_idx = dct::scan_idx_for(mode, child_log2, false, is_444);
    let scan = dct::coeff_scan(child_log2, scan_idx);
    let luma_ctus_x = yw_stride.div_ceil(64);
    let ch_row = lu_row / sub_h;
    let ch_col = lu_col / sub_w;
    let mut residual_ctx = ctx_after_luma.clone();
    // Cross-component prediction of each child's chroma from its own
    // reconstructed luma residual (4:4:4, DM chroma, coded luma).
    let ccp = is_444 && !lossless && chroma_dm && ctx_after_luma.cross_component;

    // HEVC predicts each chroma transform block from its own reconstructed
    // neighbors, exactly like luma. Walk every child TB in decode order and
    // reconstruct straight into rec_cb/rec_cr so later siblings see it. Cb and Cr
    // form independent prediction chains, so each component is processed in full.
    for component in 0..2 {
        let source_plane = if component == 0 { src_cb } else { src_cr };
        for child_index in 0..4 {
            let dy = child_index / 2;
            let dx = child_index % 2;
            for stack_index in 0..stacked {
                // One luma child covers `child_side` chroma rows in 4:2:0/4:4:4
                // and two stacked square TBs in 4:2:2. Advancing by parent_side
                // unconditionally skipped a row band for 4:2:0/4:4:4 and made
                // the lower children overrun the reconstruction at picture bottom.
                let child_height = child_side * stacked;
                let c_row = ch_row + dy * child_height + stack_index * child_side;
                let c_col = ch_col + dx * child_side;

                if component == 0 {
                    extract_block_dyn_into(
                        source_plane,
                        src_cw,
                        src_ch,
                        c_row,
                        c_col,
                        child_side,
                        &mut scratch.chroma_orig_cb[..child_len],
                    );
                } else {
                    extract_block_dyn_into(
                        source_plane,
                        src_cw,
                        src_ch,
                        c_row,
                        c_col,
                        child_side,
                        &mut scratch.chroma_orig_cr[..child_len],
                    );
                }

                let ((bc0, ba, bl), (rc0, ra, rl)) = intra::get_reference_samples_chroma_pair(
                    rec_cb,
                    rec_cr,
                    intra::ChromaRefGeometry {
                        stride: cw_stride,
                        block_row: c_row,
                        block_col: c_col,
                        chroma_h: coded_ch_h,
                        n: child_side,
                        sub_w,
                        sub_h,
                        luma_w: yw_stride,
                        luma_h: coded_yh,
                        luma_ctus_x,
                        min_luma_pu: 4,
                        cur_luma_row: c_row * sub_h,
                        cur_luma_col: c_col * sub_w,
                        neutral: 1u16 << (bit_depth - 1),
                    },
                );
                let filter =
                    is_444 && child_side > 4 && intra::should_filter_refs(mode, child_side);
                let (corner, above, left) = if component == 0 {
                    if filter {
                        let (a, l) = intra::filter_references(bc0, &ba, &bl, child_side);
                        let cf = ((ba[0] as i32 + 2 * bc0 as i32 + bl[0] as i32 + 2) >> 2) as u16;
                        (cf, a, l)
                    } else {
                        (bc0, ba, bl)
                    }
                } else if filter {
                    let (a, l) = intra::filter_references(rc0, &ra, &rl, child_side);
                    let cf = ((ra[0] as i32 + 2 * rc0 as i32 + rl[0] as i32 + 2) >> 2) as u16;
                    (cf, a, l)
                } else {
                    (rc0, ra, rl)
                };

                intra::predict_chroma_tb_into(
                    mode,
                    corner,
                    &above,
                    &left,
                    child_side,
                    max_val as i32,
                    &mut scratch.pred,
                    &mut scratch.angular,
                );
                if component == 0 {
                    intra::compute_residual_i32_into(
                        &scratch.chroma_orig_cb[..child_len],
                        &scratch.pred[..child_len],
                        child_side,
                        &mut scratch.residual,
                    );
                } else {
                    intra::compute_residual_i32_into(
                        &scratch.chroma_orig_cr[..child_len],
                        &scratch.pred[..child_len],
                        child_side,
                        &mut scratch.residual,
                    );
                }
                if lossless {
                    forward_lossless_rdpcm_into(
                        &scratch.residual[..child_len],
                        child_side,
                        implicit_rdpcm_mode(mode, scratch.implicit_rdpcm),
                        &mut scratch.levels,
                    );
                } else {
                    let luma_offset = child_index * child_len;
                    let ccp_scale = if ccp && scratch.tu_tree.y_nz[child_index] {
                        predict_cross_component(
                            CcpTb {
                                fwd: scratch.fwd_transform,
                                n: child_side,
                                chroma_qp,
                                bit_depth,
                                scan_idx,
                                lambda,
                                component,
                                scaling: scratch
                                    .tools
                                    .scaling
                                    .and_then(|s| s.table(child_side, false)),
                            },
                            &mut scratch.residual,
                            &scratch.ccp_child_luma_res[luma_offset..luma_offset + child_len],
                            &residual_ctx,
                            &mut scratch.dequant,
                            &mut scratch.coeff,
                            &mut scratch.transform_tmp,
                        )
                    } else {
                        0
                    };
                    scratch.tu_tree.ccp_scale[child_index][component] = ccp_scale;
                    crate::hevc_transform::run_fwd_transform(
                        scratch.fwd_transform,
                        &scratch.residual[..child_len],
                        child_side,
                        bit_depth,
                        &mut scratch.coeff,
                        &mut scratch.transform_tmp,
                        false,
                    );
                    let tb = crate::hevc_transform::RdoqTb {
                        coeff: &scratch.coeff,
                        n: child_side,
                        qp: chroma_qp,
                        bit_depth,
                        scan,
                        scan_idx,
                        lambda,
                        scaling: scratch
                            .tools
                            .scaling
                            .and_then(|s| s.table(child_side, false)),
                        transform_skip: false,
                    };
                    crate::hevc_transform::rdoq_chroma_at_depth_with_sign_hiding_into(
                        &tb,
                        1,
                        &residual_ctx,
                        &mut scratch.levels,
                        &mut scratch.rdoq,
                    );
                }

                let block_index = child_index * stacked + stack_index;
                let packed_offset = block_index * child_len;
                let (packed, flags) = if component == 0 {
                    (&mut scratch.tu_tree.cb_zz, &mut scratch.tu_tree.cb_nz)
                } else {
                    (&mut scratch.tu_tree.cr_zz, &mut scratch.tu_tree.cr_nz)
                };
                let packed = &mut packed[packed_offset..packed_offset + child_len];
                let nonzero = dct::scan_levels(&scratch.levels, packed, child_log2, scan_idx);
                flags[block_index] = nonzero;
                scratch.tu_tree.chroma_scan_idx[block_index] = scan_idx;
                let _ = residual_ctx.cbf_chroma[1].estimate_and_update(nonzero as u8);
                if nonzero {
                    advance_residual_contexts(
                        &mut residual_ctx,
                        packed,
                        child_log2,
                        false,
                        scan_idx,
                        !lossless,
                    );
                }

                let dst_start = c_row * cw_stride + c_col;
                let rec_plane = if component == 0 {
                    &mut rec_cb[..]
                } else {
                    &mut rec_cr[..]
                };
                if lossless {
                    let orig = if component == 0 {
                        &scratch.chroma_orig_cb[..child_len]
                    } else {
                        &scratch.chroma_orig_cr[..child_len]
                    };
                    for (src_row, dst_row) in orig
                        .chunks_exact(child_side)
                        .zip(rec_plane[dst_start..].chunks_mut(cw_stride))
                    {
                        dst_row[..child_side].copy_from_slice(src_row);
                    }
                } else {
                    scratch.inverse_residual(child_side, chroma_qp, bit_depth, false, nonzero);
                    let luma_offset = child_index * child_len;
                    add_cross_component(
                        &mut scratch.inverse[..child_len],
                        &scratch.ccp_child_luma_res[luma_offset..luma_offset + child_len],
                        scratch.tu_tree.ccp_scale[child_index][component],
                    );
                    for (r, (inv_row, pred_row)) in scratch.inverse[..child_len]
                        .chunks_exact(child_side)
                        .zip(scratch.pred[..child_len].chunks_exact(child_side))
                        .enumerate()
                    {
                        let base = dst_start + r * cw_stride;
                        for (dst, (&prediction, &residual)) in rec_plane[base..base + child_side]
                            .iter_mut()
                            .zip(pred_row.iter().zip(inv_row))
                        {
                            *dst = (prediction as i32 + residual).clamp(0, max_val as i32) as u16;
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_chroma_mode(
    opts: ChromaEvalOpts,
    scratch: &mut CompressionContext,
    planes: ChromaPlanes<'_>,
    geom: ChromaSplitGeom,
    coding: ChromaCoding,
    trafo_depth: usize,
    residual_ctx_after_luma: &ContextSet,
    ictx: &IntraModeContexts,
) -> f32 {
    let ChromaEvalOpts {
        candidate,
        estimate_rate,
        winner_rdoq,
        cost_limit,
        ccp_luma,
    } = opts;
    let ccp_luma = ccp_luma.filter(|_| candidate.syntax_idx == CHROMA_DM_SYNTAX_IDX);
    scratch.eval_ccp_scale = [0; 2];
    let ChromaPlanes {
        src_cb,
        src_cr,
        rec_cb,
        rec_cr,
    } = planes;
    let ChromaSplitGeom {
        src_cw,
        src_ch,
        cw_stride,
        coded_ch_h,
        lu_row,
        lu_col,
        parent_luma,
        yw_stride,
        coded_yh,
    } = geom;
    let ChromaCoding {
        chroma,
        chroma_qp,
        bit_depth,
        max_val,
        lambda,
    } = coding;
    let sub_w = chroma.sub_w();
    let sub_h = chroma.sub_h();
    let side = parent_luma / sub_w;
    let stacked = chroma.chroma_tbs_per_cu();
    let block_len = side * side;
    let log2_side = side.trailing_zeros();
    let is_444 = matches!(chroma, crate::fmt::ChromaFormat::Yuv444);
    let scan_idx = dct::scan_idx_for(candidate.pred_mode, log2_side, false, is_444);
    let scan = dct::coeff_scan(log2_side, scan_idx);
    let luma_ctus_x = yw_stride.div_ceil(64);
    let ch_row = lu_row / sub_h;
    let ch_col = lu_col / sub_w;
    let mut distortion = 0.0f32;
    let mut rdoq_ctx = residual_ctx_after_luma.clone();

    for component in 0..2 {
        for stack_index in 0..stacked {
            let sub_ch_row = ch_row + stack_index * side;
            if component == 0 {
                extract_block_dyn_into(
                    src_cb,
                    src_cw,
                    src_ch,
                    sub_ch_row,
                    ch_col,
                    side,
                    &mut scratch.chroma_orig_cb[..block_len],
                );
            } else {
                extract_block_dyn_into(
                    src_cr,
                    src_cw,
                    src_ch,
                    sub_ch_row,
                    ch_col,
                    side,
                    &mut scratch.chroma_orig_cr[..block_len],
                );
            }

            let ((bc0, ba, bl), (rc0, ra, rl)) = intra::get_reference_samples_chroma_pair(
                rec_cb,
                rec_cr,
                intra::ChromaRefGeometry {
                    stride: cw_stride,
                    block_row: sub_ch_row,
                    block_col: ch_col,
                    chroma_h: coded_ch_h,
                    n: side,
                    sub_w,
                    sub_h,
                    luma_w: yw_stride,
                    luma_h: coded_yh,
                    luma_ctus_x,
                    // 4×4 PART_NxN chroma PUs (parent_luma == 4) need 4-sample
                    // decode-order granularity so a PU sees its reconstructed
                    // siblings; larger 2Nx2N chroma stays at the min-CU 8.
                    min_luma_pu: parent_luma.min(8),
                    // 4:2:2 stacks two square TBs; anchor each at its own luma row.
                    cur_luma_row: lu_row + stack_index * side * sub_h,
                    cur_luma_col: lu_col,
                    neutral: 1u16 << (bit_depth - 1),
                },
            );
            let filter = is_444 && side > 4 && intra::should_filter_refs(candidate.pred_mode, side);
            let (baf, blf, bcf) = if filter {
                let (above, left) = intra::filter_references(bc0, &ba, &bl, side);
                let corner = ((ba[0] as i32 + 2 * bc0 as i32 + bl[0] as i32 + 2) >> 2) as u16;
                (above, left, corner)
            } else {
                (ba, bl, bc0)
            };
            let (raf, rlf, rcf) = if filter {
                let (above, left) = intra::filter_references(rc0, &ra, &rl, side);
                let corner = ((ra[0] as i32 + 2 * rc0 as i32 + rl[0] as i32 + 2) >> 2) as u16;
                (above, left, corner)
            } else {
                (ra, rl, rc0)
            };
            let (corner, above, left) = if component == 0 {
                (bcf, &baf[..], &blf[..])
            } else {
                (rcf, &raf[..], &rlf[..])
            };
            intra::predict_chroma_tb_into(
                candidate.pred_mode,
                corner,
                above,
                left,
                side,
                max_val as i32,
                &mut scratch.pred,
                &mut scratch.angular,
            );
            let orig = if component == 0 {
                &scratch.chroma_orig_cb[..block_len]
            } else {
                &scratch.chroma_orig_cr[..block_len]
            };
            intra::compute_residual_i32_into(
                orig,
                &scratch.pred[..block_len],
                side,
                &mut scratch.residual,
            );
            if let Some(offset) = ccp_luma {
                scratch.eval_ccp_scale[component] = predict_cross_component(
                    CcpTb {
                        fwd: scratch.fwd_transform,
                        n: side,
                        chroma_qp,
                        bit_depth,
                        scan_idx,
                        lambda,
                        component,
                        scaling: scratch.tools.scaling.and_then(|s| s.table(side, false)),
                    },
                    &mut scratch.residual,
                    &scratch.ccp_child_luma_res[offset..offset + block_len],
                    &rdoq_ctx,
                    &mut scratch.dequant,
                    &mut scratch.coeff,
                    &mut scratch.transform_tmp,
                );
            }
            crate::hevc_transform::run_fwd_transform(
                scratch.fwd_transform,
                &scratch.residual[..block_len],
                side,
                bit_depth,
                &mut scratch.coeff,
                &mut scratch.transform_tmp,
                false,
            );
            if winner_rdoq {
                let tb = crate::hevc_transform::RdoqTb {
                    coeff: &scratch.coeff,
                    n: side,
                    qp: chroma_qp,
                    bit_depth,
                    scan,
                    scan_idx,
                    lambda,
                    scaling: scratch.tools.scaling.and_then(|s| s.table(side, false)),
                    transform_skip: false,
                };
                crate::hevc_transform::rdoq_chroma_at_depth_with_sign_hiding_into(
                    &tb,
                    trafo_depth,
                    &rdoq_ctx,
                    &mut scratch.levels,
                    &mut scratch.rdoq,
                );
            } else {
                crate::hevc_transform::quantize_with_sign_hiding_into(
                    &scratch.coeff,
                    side,
                    chroma_qp,
                    bit_depth,
                    scan_idx,
                    scratch.tools.scaling.and_then(|s| s.table(side, false)),
                    &mut scratch.levels,
                );
            }

            let tb = &mut scratch.chroma_tbs[stack_index];
            let (packed, nonzero) = if component == 0 {
                (&mut tb.cb_zz, &mut tb.cb_nz)
            } else {
                (&mut tb.cr_zz, &mut tb.cr_nz)
            };
            *nonzero = dct::scan_levels(
                &scratch.levels,
                &mut packed[..block_len],
                log2_side,
                scan_idx,
            );
            if winner_rdoq {
                let _ = rdoq_ctx.cbf_chroma[trafo_depth.min(4)].estimate_and_update(*nonzero as u8);
                if *nonzero {
                    advance_residual_contexts(
                        &mut rdoq_ctx,
                        &packed[..block_len],
                        log2_side,
                        false,
                        scan_idx,
                        true,
                    );
                }
            }

            let coded = *nonzero;
            scratch.inverse_residual(side, chroma_qp, bit_depth, false, coded);
            if let Some(offset) = ccp_luma {
                add_cross_component(
                    &mut scratch.inverse[..block_len],
                    &scratch.ccp_child_luma_res[offset..offset + block_len],
                    scratch.eval_ccp_scale[component],
                );
            }
            intra::reconstruct_into(
                &scratch.pred[..block_len],
                &scratch.inverse[..block_len],
                side,
                max_val,
                &mut scratch.reconstructed,
            );
            if estimate_rate {
                let orig = scratch.chroma_source(component, 0, block_len);
                distortion += block_sse(orig, &scratch.reconstructed[..block_len], side);
                if distortion >= cost_limit {
                    return distortion;
                }
            }
            let rec_plane = if component == 0 {
                &mut rec_cb[..]
            } else {
                &mut rec_cr[..]
            };
            let dst_start = sub_ch_row * cw_stride + ch_col;
            for (src_row, dst_row) in scratch.reconstructed[..block_len]
                .chunks_exact(side)
                .zip(rec_plane[dst_start..].chunks_mut(cw_stride))
            {
                dst_row[..side].copy_from_slice(src_row);
            }
        }
    }

    if !estimate_rate || distortion >= cost_limit {
        return distortion;
    }
    let mut trial_ctx = residual_ctx_after_luma.clone();
    let mut trial_ictx = ictx.clone();
    let mut rate = estimate_chroma_mode_bits(&mut trial_ictx, candidate.syntax_idx);
    for tb in &scratch.chroma_tbs[..stacked] {
        rate += trial_ctx.cbf_chroma[trafo_depth.min(4)].estimate_and_update(tb.cb_nz as u8);
    }
    for tb in &scratch.chroma_tbs[..stacked] {
        rate += trial_ctx.cbf_chroma[trafo_depth.min(4)].estimate_and_update(tb.cr_nz as u8);
    }
    let ccp_bits = |trial_ctx: &mut ContextSet, c: usize| -> f32 {
        if ccp_luma.is_none() {
            return 0.0;
        }
        let mut est = CabacEstimator::default();
        encode_cross_comp_pred(&mut est, trial_ctx, c, scratch.eval_ccp_scale[c]);
        est.bits()
    };
    rate += ccp_bits(&mut trial_ctx, 0);
    for tb in &scratch.chroma_tbs[..stacked] {
        if tb.cb_nz {
            rate += estimate_residual_bits(
                &mut trial_ctx,
                &tb.cb_zz[..block_len],
                log2_side,
                false,
                scan_idx,
                true,
            );
        }
    }
    rate += ccp_bits(&mut trial_ctx, 1);
    for tb in &scratch.chroma_tbs[..stacked] {
        if tb.cr_nz {
            rate += estimate_residual_bits(
                &mut trial_ctx,
                &tb.cr_zz[..block_len],
                log2_side,
                false,
                scan_idx,
                true,
            );
        }
    }
    distortion + lambda * rate
}

struct NxNChroma444<'a> {
    cqo: i8,
    src_cb: &'a [u16],
    src_cr: &'a [u16],
    rec_cb: &'a mut [u16],
    rec_cr: &'a mut [u16],
    src_cw: usize,
    src_ch: usize,
    cw_stride: usize,
    coded_ch_h: usize,
    lu_row: usize,
    lu_col: usize,
    yw_stride: usize,
    coded_yh: usize,
    qp_slice: u8,
    bit_depth: crate::fmt::BitDepth,
    lambda: f32,
    luma_modes: [u8; 4],
    residual_ctx_after_luma: &'a ContextSet,
}

/// 4:4:4 keeps four chroma PUs in an 8×8 PART_NxN CU. Select and reconstruct
/// each 4×4 chroma mode in luma-PU coding order, then retain its winner-only
/// RDOQ coefficients for the inferred split transform tree.
fn encode_nxn_chroma_444<W: CabacWriter>(
    enc: &mut W,
    ictx: &mut IntraModeContexts,
    scratch: &mut CompressionContext,
    job: NxNChroma444<'_>,
) {
    const SIDE: usize = 4;
    const LEN: usize = SIDE * SIDE;

    let NxNChroma444 {
        cqo,
        src_cb,
        src_cr,
        rec_cb,
        rec_cr,
        src_cw,
        src_ch,
        cw_stride,
        coded_ch_h,
        lu_row,
        lu_col,
        yw_stride,
        coded_yh,
        qp_slice,
        bit_depth,
        lambda,
        luma_modes,
        residual_ctx_after_luma,
    } = job;
    let chroma = crate::fmt::ChromaFormat::Yuv444;
    let chroma_qp = chroma_qp_for(qp_slice, chroma, cqo) + bit_depth.qp_bd_offset();
    let chroma_lambda = lambda * chroma_lambda_scale(qp_slice, chroma, cqo);
    let max_val = bit_depth.max_val();
    let neutral = bit_depth.neutral();
    let mut residual_ctx = residual_ctx_after_luma.clone();

    for (child_index, (dy, dx)) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)]
        .into_iter()
        .enumerate()
    {
        let ccp_luma = (residual_ctx_after_luma.cross_component
            && scratch.tu_tree.y_nz[child_index])
            .then_some(child_index * LEN);
        let row = lu_row + dy * SIDE;
        let col = lu_col + dx * SIDE;
        extract_block_dyn_into(
            src_cb,
            src_cw,
            src_ch,
            row,
            col,
            SIDE,
            &mut scratch.chroma_orig_cb[..LEN],
        );
        extract_block_dyn_into(
            src_cr,
            src_cw,
            src_ch,
            row,
            col,
            SIDE,
            &mut scratch.chroma_orig_cr[..LEN],
        );
        let ((bc0, ba, bl), (rc0, ra, rl)) = intra::get_reference_samples_chroma_pair(
            rec_cb,
            rec_cr,
            intra::ChromaRefGeometry {
                stride: cw_stride,
                block_row: row,
                block_col: col,
                chroma_h: coded_ch_h,
                n: SIDE,
                sub_w: 1,
                sub_h: 1,
                luma_w: yw_stride,
                luma_h: coded_yh,
                luma_ctus_x: yw_stride.div_ceil(64),
                min_luma_pu: 4,
                cur_luma_row: row,
                cur_luma_col: col,
                neutral,
            },
        );

        let mut ranked = [ChromaModeCandidate {
            pred_mode: 0,
            syntax_idx: 0,
            cost: f32::MAX,
        }; 5];
        for mut candidate in chroma_mode_candidates(luma_modes[child_index], chroma) {
            let mut cost =
                chroma_lambda.sqrt() * estimated_chroma_mode_bins(candidate.syntax_idx) as f32;
            intra::predict_chroma_tb_into(
                candidate.pred_mode,
                bc0,
                &ba,
                &bl,
                SIDE,
                max_val as i32,
                &mut scratch.pred,
                &mut scratch.angular,
            );
            cost += scratch.satd(&scratch.chroma_orig_cb[..LEN], &scratch.pred[..LEN], SIDE) as f32;
            intra::predict_chroma_tb_into(
                candidate.pred_mode,
                rc0,
                &ra,
                &rl,
                SIDE,
                max_val as i32,
                &mut scratch.pred,
                &mut scratch.angular,
            );
            cost += scratch.satd(&scratch.chroma_orig_cr[..LEN], &scratch.pred[..LEN], SIDE) as f32;
            candidate.cost = cost;
            update_chroma_candidate(&mut ranked, candidate);
        }

        let exact_count = full_rdo_chroma_count(&ranked, chroma);
        let mut best = ranked[0];
        if exact_count > 1 {
            let mut best_cost = f32::MAX;
            for &candidate in &ranked[..exact_count] {
                let cost = evaluate_chroma_mode(
                    ChromaEvalOpts {
                        candidate,
                        estimate_rate: true,
                        winner_rdoq: false,
                        cost_limit: best_cost,
                        ccp_luma,
                    },
                    scratch,
                    ChromaPlanes {
                        src_cb,
                        src_cr,
                        rec_cb: &mut *rec_cb,
                        rec_cr: &mut *rec_cr,
                    },
                    ChromaSplitGeom {
                        src_cw,
                        src_ch,
                        cw_stride,
                        coded_ch_h,
                        lu_row: row,
                        lu_col: col,
                        parent_luma: SIDE,
                        yw_stride,
                        coded_yh,
                    },
                    ChromaCoding {
                        chroma,
                        chroma_qp,
                        bit_depth: bit_depth.bits(),
                        max_val,
                        lambda: chroma_lambda,
                    },
                    1,
                    &residual_ctx,
                    ictx,
                );
                if cost < best_cost {
                    best_cost = cost;
                    best = candidate;
                }
            }
        }
        let _ = evaluate_chroma_mode(
            ChromaEvalOpts {
                candidate: best,
                estimate_rate: false,
                winner_rdoq: true,
                cost_limit: f32::MAX,
                ccp_luma,
            },
            scratch,
            ChromaPlanes {
                src_cb,
                src_cr,
                rec_cb: &mut *rec_cb,
                rec_cr: &mut *rec_cr,
            },
            ChromaSplitGeom {
                src_cw,
                src_ch,
                cw_stride,
                coded_ch_h,
                lu_row: row,
                lu_col: col,
                parent_luma: SIDE,
                yw_stride,
                coded_yh,
            },
            ChromaCoding {
                chroma,
                chroma_qp,
                bit_depth: bit_depth.bits(),
                max_val,
                lambda: chroma_lambda,
            },
            1,
            &residual_ctx,
            ictx,
        );

        let offset = child_index * LEN;
        let (cb_nz, cr_nz) = {
            let tb = &scratch.chroma_tbs[0];
            scratch.tu_tree.cb_zz[offset..offset + LEN].copy_from_slice(&tb.cb_zz[..LEN]);
            scratch.tu_tree.cr_zz[offset..offset + LEN].copy_from_slice(&tb.cr_zz[..LEN]);
            (tb.cb_nz, tb.cr_nz)
        };
        scratch.tu_tree.cb_nz[child_index] = cb_nz;
        scratch.tu_tree.cr_nz[child_index] = cr_nz;
        let scan_idx = dct::scan_idx_for(best.pred_mode, 2, false, true);
        scratch.tu_tree.chroma_scan_idx[child_index] = scan_idx;
        scratch.tu_tree.chroma_dm[child_index] = best.syntax_idx == CHROMA_DM_SYNTAX_IDX;
        scratch.tu_tree.ccp_scale[child_index] = scratch.eval_ccp_scale;
        encode_chroma_mode(enc, ictx, best.syntax_idx);

        let _ = residual_ctx.cbf_chroma[1].estimate_and_update(cb_nz as u8);
        let _ = residual_ctx.cbf_chroma[1].estimate_and_update(cr_nz as u8);
        if cb_nz {
            advance_residual_contexts(
                &mut residual_ctx,
                &scratch.tu_tree.cb_zz[offset..offset + LEN],
                2,
                false,
                scan_idx,
                true,
            );
        }
        if cr_nz {
            advance_residual_contexts(
                &mut residual_ctx,
                &scratch.tu_tree.cr_zz[offset..offset + LEN],
                2,
                false,
                scan_idx,
                true,
            );
        }
    }

    // The real transform-tree syntax is emitted after all prediction modes.
}

#[allow(clippy::too_many_arguments)]
fn encode_cu_nxn<W: CabacWriter>(
    ent: Entropy<'_, W>,
    src: CuSrcPlanes<'_>,
    rec: CuRecPlanes<'_>,
    geom: NxnGeom,
    params: NxnParams,
    mode_map: &mut [u8],
    challenger_cost: f32,
    aq: &mut AqCtuState,
    scratch: &mut CompressionContext,
) -> bool {
    let Entropy { enc, ctx, ictx } = ent;
    let CuSrcPlanes {
        y: src_y,
        cb: src_cb,
        cr: src_cr,
        src_yw,
    } = src;
    let CuRecPlanes {
        y: rec_y,
        cb: rec_cb,
        cr: rec_cr,
    } = rec;
    let NxnGeom {
        lu_row,
        lu_col,
        yw_stride,
        src_yh,
        cw_stride,
        src_cw,
        src_ch,
        coded_yh,
        coded_ch_h,
        mode_stride,
    } = geom;
    let NxnParams {
        qp_slice,
        cqo,
        qp,
        chroma,
        bit_depth,
        lambda,
    } = params;
    const PU: usize = 4;
    const PU_LEN: usize = 16;
    let max_val = bit_depth.max_val();
    let neutral = bit_depth.neutral();
    let mut rdoq_ctx = ctx.clone();
    let mut luma_modes = [0u8; 4];
    // Each PU's MPM list, captured at decision time so the luma mode syntax can
    // be emitted in HEVC order (all four flags, then all four remainders) after
    // every PU has been reconstructed.
    let mut pu_mpm = [[0u8; 3]; 4];
    // Accumulated luma J = SSE + λ·rate across the four PUs; compared against the
    // 2Nx2N luma cost so PART_NxN is committed only when it is actually cheaper.
    // The per-PU loop below touches only rec_y / mode_map / cloned contexts (never
    // the real `enc`/`ctx`/`ictx`), so a losing NxN candidate leaves no bitstream
    // side effects and the 2Nx2N path overwrites its scratch reconstruction.
    let mut nxn_cost = 0.0f32;
    // Each finalist was tested in this PU's SATD pass. Reuse its samples
    // even for modes that entered through the MPM list.
    let mut predictions = [[0u16; PU_LEN]; 35];

    for (pu_index, (dy, dx)) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)]
        .into_iter()
        .enumerate()
    {
        let row = lu_row + dy * PU;
        let col = lu_col + dx * PU;
        extract_block_n_into::<PU>(src_y, src_yw, src_yh, row, col, &mut scratch.orig);

        let internal_left = dx != 0;
        let internal_above = dy != 0;
        let avail_left =
            col > 0 && (internal_left || is_block_decoded(row, col - 1, row, col, 64, yw_stride));
        let above_in_same_ctb = row > 0 && row > (row / 64) * 64;
        let avail_above = row > 0
            && above_in_same_ctb
            && (internal_above || is_block_decoded(row - 1, col, row, col, 64, yw_stride));
        let mode_at = |r: usize, c: usize| mode_map[(r / 4) * mode_stride + c / 4];
        let cand_a = if avail_left { mode_at(row, col - 1) } else { 1 };
        let cand_b = if avail_above {
            mode_at(row - 1, col)
        } else {
            1
        };
        let mpm = mpm_list(cand_a, cand_b);

        let (corner, above, left) = intra::get_reference_samples(
            rec_y,
            intra::LumaRefGeometry {
                stride: yw_stride,
                block_row: row,
                block_col: col,
                height: coded_yh,
                n: PU,
                ctu: 64,
                ctus_x: yw_stride.div_ceil(64),
                min_pu: 4,
                neutral,
            },
        );
        // PART_NxN is gated on `!lossless`, so `disableIntraBoundaryFilter` is
        // always 0 here and the edge filters stay on.
        let predict = |mode: u8, dst: &mut [u16], angular: &mut intra::AngularScratch| match mode {
            0 => intra::predict_planar_into(&above, &left, PU, dst),
            1 => intra::predict_dc_into(&above, &left, PU, true, dst),
            _ => intra::predict_angular_into(
                corner,
                &above,
                &left,
                PU,
                mode,
                true,
                max_val as i32,
                dst,
                angular,
            ),
        };

        // All MPMs participate in this same stable ranking. Only the first
        // four modes reach full RD, including when fourth place is tied.
        let mut rmd = [IntraModeCandidate {
            mode: 0,
            cost: f32::MAX,
        }; 4];
        let mut tested = [false; 35];
        let lambda_mode = lambda.sqrt();
        let mut test_mode = |mode: u8, rmd: &mut [IntraModeCandidate; 4]| {
            let index = mode as usize;
            if tested[index] {
                return;
            }
            tested[index] = true;
            predict(mode, &mut predictions[index], &mut scratch.angular);
            let cost = scratch.satd(&scratch.orig[..PU_LEN], &predictions[index], PU) as f32
                + lambda_mode * estimated_luma_mode_bins(mode, &mpm) as f32;
            update_intra_candidate(rmd, mode, cost);
        };

        // Four 4×4 PUs are reached only behind the conservative NxN gate, but a
        // full 35-direction RMD for each child would still dominate those CUs.
        // Sample the angular space at four-mode intervals, then refine ±1/±2
        // around the best coarse direction and always include every MPM.
        static COARSE_MODES: [u8; 11] = [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34];
        for mode in COARSE_MODES {
            test_mode(mode, &mut rmd);
        }
        let coarse_mode = rmd[0].mode;
        if coarse_mode >= 2 {
            for delta in [-2i16, -1, 1, 2] {
                let mode = coarse_mode as i16 + delta;
                if (2..=34).contains(&mode) {
                    test_mode(mode as u8, &mut rmd);
                }
            }
        }
        for &mode in &mpm {
            test_mode(mode, &mut rmd);
        }

        let mut best_mode = rmd[0].mode;
        let mut best_cost = f32::MAX;
        let mut best_levels = [0i16; PU_LEN];
        // Slow already priced and reconstructed the winning DST. Transform
        // skip can replace it, so only reuse the trial when DST is final.
        let reuse = scratch.rdoq_in_loop && !rdoq_ctx.transform_skip_enabled;
        let mut best_ctx = rdoq_ctx.clone();
        let mut best_inverse = [0i32; PU_LEN];

        for candidate in rmd {
            let mode = candidate.mode;
            let scan_idx = dct::scan_idx_for(mode, 2, true, false);
            let scan = dct::coeff_scan(2, scan_idx);
            let mut trial_ctx = rdoq_ctx.clone();
            let mut trial_ictx = ictx.clone();
            let mut rate = estimate_luma_mode_bits(&mut trial_ictx, mode, &mpm);
            scratch.pred[..PU_LEN].copy_from_slice(&predictions[usize::from(mode)]);
            intra::compute_residual_i32_into(
                &scratch.orig[..PU_LEN],
                &scratch.pred[..PU_LEN],
                PU,
                &mut scratch.residual,
            );
            crate::hevc_transform::run_fwd_transform(
                scratch.fwd_transform,
                &scratch.residual[..PU_LEN],
                PU,
                bit_depth.bits(),
                &mut scratch.coeff,
                &mut scratch.transform_tmp,
                true,
            );
            if scratch.rdoq_in_loop {
                // Speed::Slow: RDOQ each 4×4 PU candidate. NxN's inferred split
                // codes cbf_luma at depth 1, so use the depth-aware entry point.
                let tb = crate::hevc_transform::RdoqTb {
                    coeff: &scratch.coeff,
                    n: PU,
                    qp,
                    bit_depth: bit_depth.bits(),
                    scan,
                    scan_idx,
                    lambda,
                    scaling: scratch.tools.scaling.and_then(|s| s.table(PU, true)),
                    transform_skip: false,
                };
                crate::hevc_transform::rdoq_luma_at_depth_with_sign_hiding_into(
                    &tb,
                    1,
                    &trial_ctx,
                    &mut scratch.levels,
                    &mut scratch.rdoq,
                );
            } else {
                crate::hevc_transform::quantize_with_sign_hiding_into(
                    &scratch.coeff,
                    PU,
                    qp,
                    bit_depth.bits(),
                    scan_idx,
                    scratch.tools.scaling.and_then(|s| s.table(PU, true)),
                    &mut scratch.levels,
                );
            }
            let nonzero =
                dct::scan_levels(&scratch.levels, &mut scratch.scanned[..PU_LEN], 2, scan_idx);
            rate += trial_ctx.cbf_luma[0].estimate_and_update(nonzero as u8);
            if nonzero {
                rate += estimate_residual_bits(
                    &mut trial_ctx,
                    &scratch.scanned[..PU_LEN],
                    2,
                    true,
                    scan_idx,
                    true,
                );
            }
            let rate_cost = lambda * rate;
            if rate_cost >= best_cost {
                continue;
            }
            let cost = scratch.luma_trial_distortion(PU, qp, bit_depth.bits(), max_val, nonzero)
                + rate_cost;
            if cost < best_cost {
                best_cost = cost;
                best_mode = mode;
                core::mem::swap(&mut scratch.pred, &mut scratch.best_pred);
                if scratch.rdoq_in_loop {
                    best_levels.copy_from_slice(&scratch.levels[..PU_LEN]);
                    if reuse {
                        best_ctx = trial_ctx;
                        if nonzero {
                            best_inverse.copy_from_slice(&scratch.inverse[..PU_LEN]);
                        }
                    }
                } else {
                    core::mem::swap(&mut scratch.coeff, &mut scratch.best_coeff);
                }
            }
        }

        // Syntax is emitted after the loop; here only record the decision so the
        // next PU's MPM derivation sees this PU's reconstructed mode.
        mode_map[(row / 4) * mode_stride + col / 4] = best_mode;
        luma_modes[pu_index] = best_mode;
        pu_mpm[pu_index] = mpm;
        nxn_cost += best_cost;
        // Further PU costs are nonnegative unless transform skip can
        // subtract a gain below. Ties already go to 2Nx2N.
        if !rdoq_ctx.transform_skip_enabled && nxn_cost >= challenger_cost {
            return false;
        }

        let scan_idx = dct::scan_idx_for(best_mode, 2, true, false);
        let scan = dct::coeff_scan(2, scan_idx);
        if scratch.rdoq_in_loop {
            // The trial used this PU's depth and pre-residual contexts.
            scratch.levels[..PU_LEN].copy_from_slice(&best_levels);
        } else {
            let tb = crate::hevc_transform::RdoqTb {
                coeff: &scratch.best_coeff,
                n: PU,
                qp,
                bit_depth: bit_depth.bits(),
                scan,
                scan_idx,
                lambda,
                scaling: scratch.tools.scaling.and_then(|s| s.table(PU, true)),
                transform_skip: false,
            };
            crate::hevc_transform::rdoq_luma_at_depth_with_sign_hiding_into(
                &tb,
                1,
                &rdoq_ctx,
                &mut scratch.levels,
                &mut scratch.rdoq,
            );
        }
        let ts_decided = rdoq_ctx.transform_skip_enabled;
        let mut transform_skip = false;
        if ts_decided {
            for (dst, (&o, &p)) in scratch.residual[..PU_LEN].iter_mut().zip(
                scratch.orig[..PU_LEN]
                    .iter()
                    .zip(&scratch.best_pred[..PU_LEN]),
            ) {
                *dst = i32::from(o) - i32::from(p);
            }
            let (ts, gain) = choose_luma4x4_transform(
                scratch,
                &rdoq_ctx,
                LumaTb4x4 {
                    mode: best_mode,
                    qp,
                    bit_depth: bit_depth.bits(),
                    scan,
                    scan_idx,
                    lambda,
                },
            );
            transform_skip = ts;
            // The mode loop priced this PU with the DST in the weighted metric;
            // `gain` is skip's change in that same metric and may be negative
            // (skip wins on plain SSE but loses perceptually).
            nxn_cost -= gain;
        }
        let rdpcm_tb = transform_skip && lossy_rdpcm_vertical(scratch.tools, best_mode).is_some();
        let offset = pu_index * PU_LEN;
        let packed = &mut scratch.tu_tree.y_zz[offset..offset + PU_LEN];
        let nonzero = dct::scan_levels(&scratch.levels, packed, 2, scan_idx);
        scratch.tu_tree.y_nz[pu_index] = nonzero;
        scratch.tu_tree.y_scan_idx[pu_index] = scan_idx;
        scratch.tu_tree.y_ts[pu_index] = transform_skip;
        scratch.tu_tree.y_rdpcm[pu_index] = rdpcm_tb;
        if reuse {
            rdoq_ctx = best_ctx;
            if nonzero {
                scratch.inverse[..PU_LEN].copy_from_slice(&best_inverse);
            } else {
                scratch.inverse[..PU_LEN].fill(0);
            }
        } else {
            let _ = rdoq_ctx.cbf_luma[0].estimate_and_update(nonzero as u8);
            if nonzero {
                advance_residual_contexts_ts(
                    &mut rdoq_ctx,
                    packed,
                    2,
                    true,
                    scan_idx,
                    !rdpcm_tb,
                    transform_skip,
                );
            }

            if !ts_decided {
                scratch.inverse_residual(PU, qp, bit_depth.bits(), true, nonzero);
            }
        }
        if rdoq_ctx.cross_component {
            scratch.ccp_child_luma_res[pu_index * PU_LEN..(pu_index + 1) * PU_LEN]
                .copy_from_slice(&scratch.inverse[..PU_LEN]);
        }
        intra::reconstruct_into(
            &scratch.best_pred[..PU_LEN],
            &scratch.inverse[..PU_LEN],
            PU,
            max_val,
            &mut scratch.reconstructed,
        );
        let dst_start = row * yw_stride + col;
        for (src_row, dst_row) in scratch.reconstructed[..PU_LEN]
            .as_chunks::<PU>()
            .0
            .iter()
            .zip(rec_y[dst_start..].chunks_mut(yw_stride))
        {
            dst_row[..PU].copy_from_slice(src_row);
        }
    }

    // Real RD decision: keep PART_NxN only if its four-PU luma cost beats the
    // 2Nx2N winner. Nothing has been written to the bitstream yet, so bailing out
    // here simply hands control back to the 2Nx2N commit path.
    if nxn_cost >= challenger_cost {
        return false;
    }

    // min-CU intra part_mode: zero means PART_NxN. The root transform split is
    // then inferred by HEVC and is not separately CABAC-coded.
    enc.encode_bin(0, &mut ctx.part_mode[0]);

    // HEVC §7.3.8.5: for PART_NxN all four prev_intra_luma_pred_flag bins are
    // coded first, then all four mpm_idx/rem_intra_luma_pred_mode bins.
    for pu in 0..4 {
        encode_luma_mode_flag(enc, ictx, luma_modes[pu], &pu_mpm[pu]);
    }
    for pu in 0..4 {
        encode_luma_mode_rem(enc, luma_modes[pu], &pu_mpm[pu]);
    }

    let shared_chroma = !chroma.is_monochrome() && split_chroma_is_shared(8, chroma);
    if matches!(chroma, crate::fmt::ChromaFormat::Yuv444) {
        encode_nxn_chroma_444(
            enc,
            ictx,
            scratch,
            NxNChroma444 {
                cqo,
                src_cb,
                src_cr,
                rec_cb,
                rec_cr,
                src_cw,
                src_ch,
                cw_stride,
                coded_ch_h,
                lu_row,
                lu_col,
                yw_stride,
                coded_yh,
                qp_slice,
                bit_depth,
                lambda,
                luma_modes,
                residual_ctx_after_luma: &rdoq_ctx,
            },
        );
    } else if !chroma.is_monochrome() {
        debug_assert!(shared_chroma);
        let chroma_qp = chroma_qp_for(qp_slice, chroma, cqo) + bit_depth.qp_bd_offset();
        let chroma_lambda = lambda * chroma_lambda_scale(qp_slice, chroma, cqo);
        let candidates = chroma_mode_candidates(luma_modes[0], chroma);
        let mut ranked = [ChromaModeCandidate {
            pred_mode: 0,
            syntax_idx: 0,
            cost: f32::MAX,
        }; 5];
        let side = 8 / chroma.sub_w();
        let stacked = chroma.chroma_tbs_per_cu();
        let block_len = side * side;
        let ch_row = lu_row / chroma.sub_h();
        let ch_col = lu_col / chroma.sub_w();

        for mut candidate in candidates {
            let mut cost =
                chroma_lambda.sqrt() * estimated_chroma_mode_bins(candidate.syntax_idx) as f32;
            for stack_index in 0..stacked {
                let sub_ch_row = ch_row + stack_index * side;
                let ((bc0, ba, bl), (rc0, ra, rl)) = intra::get_reference_samples_chroma_pair(
                    rec_cb,
                    rec_cr,
                    intra::ChromaRefGeometry {
                        stride: cw_stride,
                        block_row: sub_ch_row,
                        block_col: ch_col,
                        chroma_h: coded_ch_h,
                        n: side,
                        sub_w: chroma.sub_w(),
                        sub_h: chroma.sub_h(),
                        luma_w: yw_stride,
                        luma_h: coded_yh,
                        luma_ctus_x: yw_stride.div_ceil(64),
                        min_luma_pu: 8,
                        // 4:2:2 stacks two square TBs; anchor each at its own luma row.
                        cur_luma_row: lu_row + stack_index * side * chroma.sub_h(),
                        cur_luma_col: lu_col,
                        neutral,
                    },
                );
                let satd = scratch.satd;
                for component in 0..2 {
                    let (source_plane, corner, above, left, orig) = if component == 0 {
                        (src_cb, bc0, &ba[..], &bl[..], &mut scratch.chroma_orig_cb)
                    } else {
                        (src_cr, rc0, &ra[..], &rl[..], &mut scratch.chroma_orig_cr)
                    };
                    extract_block_dyn_into(
                        source_plane,
                        src_cw,
                        src_ch,
                        sub_ch_row,
                        ch_col,
                        side,
                        &mut orig[..block_len],
                    );
                    intra::predict_chroma_tb_into(
                        candidate.pred_mode,
                        corner,
                        above,
                        left,
                        side,
                        max_val as i32,
                        &mut scratch.pred,
                        &mut scratch.angular,
                    );
                    // SAFETY: the resolver selects only implementations supported by the CPU.
                    cost += unsafe { satd(&orig[..block_len], &scratch.pred[..block_len], side) }
                        as f32;
                }
            }
            candidate.cost = cost;
            update_chroma_candidate(&mut ranked, candidate);
        }

        let exact_count = full_rdo_chroma_count(&ranked, chroma);
        let mut best = ranked[0];
        if exact_count > 1 {
            let mut best_cost = f32::MAX;
            for &candidate in &ranked[..exact_count] {
                let cost = evaluate_chroma_mode(
                    ChromaEvalOpts {
                        candidate,
                        estimate_rate: true,
                        winner_rdoq: false,
                        cost_limit: best_cost,
                        ccp_luma: None,
                    },
                    scratch,
                    ChromaPlanes {
                        src_cb,
                        src_cr,
                        rec_cb: &mut *rec_cb,
                        rec_cr: &mut *rec_cr,
                    },
                    ChromaSplitGeom {
                        src_cw,
                        src_ch,
                        cw_stride,
                        coded_ch_h,
                        lu_row,
                        lu_col,
                        parent_luma: 8,
                        yw_stride,
                        coded_yh,
                    },
                    ChromaCoding {
                        chroma,
                        chroma_qp,
                        bit_depth: bit_depth.bits(),
                        max_val,
                        lambda: chroma_lambda,
                    },
                    0,
                    &rdoq_ctx,
                    ictx,
                );
                if cost < best_cost {
                    best_cost = cost;
                    best = candidate;
                }
            }
        }

        let _ = evaluate_chroma_mode(
            ChromaEvalOpts {
                candidate: best,
                estimate_rate: false,
                winner_rdoq: true,
                cost_limit: f32::MAX,
                ccp_luma: None,
            },
            scratch,
            ChromaPlanes {
                src_cb,
                src_cr,
                rec_cb: &mut *rec_cb,
                rec_cr: &mut *rec_cr,
            },
            ChromaSplitGeom {
                src_cw,
                src_ch,
                cw_stride,
                coded_ch_h,
                lu_row,
                lu_col,
                parent_luma: 8,
                yw_stride,
                coded_yh,
            },
            ChromaCoding {
                chroma,
                chroma_qp,
                bit_depth: bit_depth.bits(),
                max_val,
                lambda: chroma_lambda,
            },
            0,
            &rdoq_ctx,
            ictx,
        );
        let scan_idx = dct::scan_idx_for(best.pred_mode, side.trailing_zeros(), false, false);
        scratch.tu_tree.chroma_scan_idx[..stacked].fill(scan_idx);
        encode_chroma_mode(enc, ictx, best.syntax_idx);
    }

    encode_split_transform_tree(enc, ctx, scratch, 8, chroma, true, shared_chroma, true, aq);
    true
}

#[allow(clippy::too_many_arguments)]
fn encode_split_transform_tree<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    scratch: &CompressionContext,
    parent_luma: usize,
    chroma: crate::fmt::ChromaFormat,
    inferred_root_split: bool,
    shared_chroma: bool,
    sign_data_hiding: bool,
    aq: &mut AqCtuState,
) {
    if !inferred_root_split {
        let split_ctx = split_transform_context(parent_luma);
        enc.encode_bin(1, &mut ctx.split_transform_flag[split_ctx]);
    }

    let child = parent_luma / 2;
    let child_len = child * child;
    let child_log2 = child.trailing_zeros();
    let stacked = chroma.chroma_tbs_per_cu();

    // 4:2:2 represents each rectangular chroma TU as two vertically stacked
    // square TUs. Consequently it has two root CBFs, one for the upper pair of
    // luma children and one for the lower pair. Other chroma formats have one.
    let root_count = if matches!(chroma, crate::fmt::ChromaFormat::Yuv422) && parent_luma == 8 {
        2
    } else {
        1
    };
    let mut root_cb_nz = [false; 2];
    let mut root_cr_nz = [false; 2];
    if !chroma.is_monochrome() {
        if shared_chroma {
            for root_index in 0..root_count {
                root_cb_nz[root_index] = scratch.chroma_tbs[root_index].cb_nz;
                root_cr_nz[root_index] = scratch.chroma_tbs[root_index].cr_nz;
            }
        } else if root_count == 2 {
            for root_index in 0..2 {
                for child_index in root_index * 2..root_index * 2 + 2 {
                    for stack_index in 0..stacked {
                        let index = child_index * stacked + stack_index;
                        root_cb_nz[root_index] |= scratch.tu_tree.cb_nz[index];
                        root_cr_nz[root_index] |= scratch.tu_tree.cr_nz[index];
                    }
                }
            }
        } else {
            root_cb_nz[0] = scratch.tu_tree.cb_nz[..4 * stacked]
                .iter()
                .any(|&nonzero| nonzero);
            root_cr_nz[0] = scratch.tu_tree.cr_nz[..4 * stacked]
                .iter()
                .any(|&nonzero| nonzero);
        }

        for &nonzero in &root_cb_nz[..root_count] {
            encode_cbf_chroma(enc, ctx, nonzero, 0);
        }
        for &nonzero in &root_cr_nz[..root_count] {
            encode_cbf_chroma(enc, ctx, nonzero, 0);
        }
    }

    for child_index in 0..4 {
        // The SPS permits recursion to depth three. This bounded one-level tree
        // deliberately terminates each non-minimum child here.
        if child > 4 {
            let split_ctx = split_transform_context(child);
            enc.encode_bin(0, &mut ctx.split_transform_flag[split_ctx]);
        }

        if !chroma.is_monochrome() && !shared_chroma {
            let root_index = if root_count == 2 { child_index / 2 } else { 0 };
            if root_cb_nz[root_index] {
                for stack_index in 0..stacked {
                    let index = child_index * stacked + stack_index;
                    encode_cbf_chroma(enc, ctx, scratch.tu_tree.cb_nz[index], 1);
                }
            }
            if root_cr_nz[root_index] {
                for stack_index in 0..stacked {
                    let index = child_index * stacked + stack_index;
                    encode_cbf_chroma(enc, ctx, scratch.tu_tree.cr_nz[index], 1);
                }
            }
        }

        let y_nz = scratch.tu_tree.y_nz[child_index];
        encode_cbf_luma(enc, ctx, y_nz, 1);
        let mut cbf_chroma = false;
        if !chroma.is_monochrome() {
            if shared_chroma {
                // The root chroma CBF applies to every child transform unit.
                // Consequently cu_qp_delta is present at the first child even
                // though the shared chroma coefficients themselves are emitted
                // after the fourth luma child.
                cbf_chroma = root_cb_nz[..root_count].iter().any(|&nonzero| nonzero)
                    || root_cr_nz[..root_count].iter().any(|&nonzero| nonzero);
            } else {
                for stack_index in 0..stacked {
                    let index = child_index * stacked + stack_index;
                    cbf_chroma =
                        cbf_chroma || scratch.tu_tree.cb_nz[index] || scratch.tu_tree.cr_nz[index];
                }
            }
        }
        let need_qp = y_nz || cbf_chroma;
        encode_cu_qp_delta_if_needed(enc, ctx, aq, need_qp, cbf_chroma);
        if y_nz {
            let offset = child_index * child_len;
            encode_residual_ts(
                enc,
                ctx,
                &scratch.tu_tree.y_zz[offset..offset + child_len],
                child_log2,
                true,
                scratch.tu_tree.y_scan_idx[child_index],
                sign_data_hiding && !scratch.tu_tree.y_rdpcm[child_index],
                scratch.tu_tree.y_ts[child_index],
            );
        }

        if chroma.is_monochrome() {
            continue;
        }
        if shared_chroma {
            // When four 4x4 luma leaves share the parent chroma TU, HEVC emits
            // chroma once after the last luma leaf.  For 4:2:2 that one chroma
            // unit contains both stacked TBs, in component-major order.
            if child_index != 3 {
                continue;
            }
            let side = parent_luma / chroma.sub_w();
            let len = side * side;
            let log2_side = side.trailing_zeros();
            for stack_index in 0..stacked {
                let tb = &scratch.chroma_tbs[stack_index];
                if tb.cb_nz {
                    encode_residual(
                        enc,
                        ctx,
                        &tb.cb_zz[..len],
                        log2_side,
                        false,
                        scratch.tu_tree.chroma_scan_idx[stack_index],
                        sign_data_hiding,
                    );
                }
            }
            for stack_index in 0..stacked {
                let tb = &scratch.chroma_tbs[stack_index];
                if tb.cr_nz {
                    encode_residual(
                        enc,
                        ctx,
                        &tb.cr_zz[..len],
                        log2_side,
                        false,
                        scratch.tu_tree.chroma_scan_idx[stack_index],
                        sign_data_hiding,
                    );
                }
            }
            continue;
        }

        let side = child / chroma.sub_w();
        let len = side * side;
        let log2_side = side.trailing_zeros();
        let cross_comp = ctx.cross_component && y_nz && scratch.tu_tree.chroma_dm[child_index];
        if cross_comp {
            encode_cross_comp_pred(enc, ctx, 0, scratch.tu_tree.ccp_scale[child_index][0]);
        }
        for stack_index in 0..stacked {
            let index = child_index * stacked + stack_index;
            if scratch.tu_tree.cb_nz[index] {
                let offset = index * len;
                encode_residual(
                    enc,
                    ctx,
                    &scratch.tu_tree.cb_zz[offset..offset + len],
                    log2_side,
                    false,
                    scratch.tu_tree.chroma_scan_idx[index],
                    sign_data_hiding,
                );
            }
        }
        if cross_comp {
            encode_cross_comp_pred(enc, ctx, 1, scratch.tu_tree.ccp_scale[child_index][1]);
        }
        for stack_index in 0..stacked {
            let index = child_index * stacked + stack_index;
            if scratch.tu_tree.cr_nz[index] {
                let offset = index * len;
                encode_residual(
                    enc,
                    ctx,
                    &scratch.tu_tree.cr_zz[offset..offset + len],
                    log2_side,
                    false,
                    scratch.tu_tree.chroma_scan_idx[index],
                    sign_data_hiding,
                );
            }
        }
    }
}

fn encode_lossless_chroma_residuals<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    tree: &TuTreeScratch,
    node: usize,
    chroma: crate::fmt::ChromaFormat,
) {
    let side = tree.node_chroma_side[node] as usize;
    if side == 0 {
        return;
    }
    let len = side * side;
    let log2 = side.trailing_zeros();
    let stacked = chroma.chroma_tbs_per_cu();
    for t in 0..stacked {
        if tree.node_cb_nz[node][t] {
            let offset = tree.node_chroma_offset[node][t] as usize;
            encode_residual(
                enc,
                ctx,
                &tree.cb_zz[offset..offset + len],
                log2,
                false,
                tree.node_chroma_scan_idx[node],
                false,
            );
        }
    }
    for t in 0..stacked {
        if tree.node_cr_nz[node][t] {
            let offset = tree.node_chroma_offset[node][t] as usize;
            encode_residual(
                enc,
                ctx,
                &tree.cr_zz[offset..offset + len],
                log2,
                false,
                tree.node_chroma_scan_idx[node],
                false,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_lossless_transform_node<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    tree: &TuTreeScratch,
    node: usize,
    parent_node: usize,
    size: usize,
    depth: usize,
    quadrant: usize,
    coeff_offset: usize,
    chroma: crate::fmt::ChromaFormat,
    parent_cb: [bool; 2],
    parent_cr: [bool; 2],
) {
    let split = size > 4 && tree.split[node];
    if size > 4 {
        enc.encode_bin(
            split as u8,
            &mut ctx.split_transform_flag[split_transform_context(size)],
        );
    }

    let mut cb = parent_cb;
    let mut cr = parent_cr;
    if !chroma.is_monochrome() && (size > 4 || matches!(chroma, crate::fmt::ChromaFormat::Yuv444)) {
        cb = tree.node_cb_nz[node];
        cr = tree.node_cr_nz[node];
        let stacked = chroma.chroma_tbs_per_cu();
        let signal_second =
            matches!(chroma, crate::fmt::ChromaFormat::Yuv422) && (!split || size == 8);
        for t in 0..stacked {
            if t == 1 && !signal_second {
                cb[1] = cb[0];
                break;
            }
            if depth == 0 || parent_cb[t] {
                encode_cbf_chroma(enc, ctx, cb[t], depth);
            }
        }
        for t in 0..stacked {
            if t == 1 && !signal_second {
                cr[1] = cr[0];
                break;
            }
            if depth == 0 || parent_cr[t] {
                encode_cbf_chroma(enc, ctx, cr[t], depth);
            }
        }
    }

    if split {
        let child = size / 2;
        let child_len = child * child;
        for child_index in 0..4 {
            encode_lossless_transform_node(
                enc,
                ctx,
                tree,
                node * 4 + 1 + child_index,
                node,
                child,
                depth + 1,
                child_index,
                coeff_offset + child_index * child_len,
                chroma,
                cb,
                cr,
            );
        }
        return;
    }

    let y_nz = tree.node_y_nz[node];
    encode_cbf_luma(enc, ctx, y_nz, depth);
    if y_nz {
        encode_residual(
            enc,
            ctx,
            &tree.y_zz[coeff_offset..coeff_offset + size * size],
            size.trailing_zeros(),
            true,
            tree.node_y_scan_idx[node],
            false,
        );
    }
    if chroma.is_monochrome() {
        return;
    }
    if size > 4 || matches!(chroma, crate::fmt::ChromaFormat::Yuv444) {
        encode_lossless_chroma_residuals(enc, ctx, tree, node, chroma);
    } else if quadrant == 3 {
        encode_lossless_chroma_residuals(enc, ctx, tree, parent_node, chroma);
    }
}

fn encode_lossless_transform_tree<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    scratch: &CompressionContext,
    size: usize,
    chroma: crate::fmt::ChromaFormat,
) {
    encode_lossless_transform_node(
        enc,
        ctx,
        &scratch.tu_tree,
        0,
        0,
        size,
        0,
        0,
        0,
        chroma,
        [false; 2],
        [false; 2],
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_cu<W: CabacWriter>(
    ent: Entropy<'_, W>,
    src: &CuSrcPlanes<'_>,
    rec: &mut CuRecPlanes<'_>,
    geo: &CuGeometry,
    par: &CuParams,
    mode_map: &mut [u8],
    aq: &mut AqCtuState,
    scratch: &mut CompressionContext,
) {
    scratch.last_tu_layout = TuLayout::Unsplit;
    // destructure so the rest of the body is unchanged
    let Entropy { enc, ctx, ictx } = ent;
    let CuGeometry {
        lu_row,
        lu_col,
        ch_row,
        ch_col,
        yw_stride,
        src_yh,
        cw_stride,
        src_cw,
        src_ch,
        mode_stride,
    } = *geo;
    let CuSrcPlanes {
        y: src_y,
        cb: src_cb,
        cr: src_cr,
        src_yw,
    } = *src;
    let CuRecPlanes {
        y: rec_y,
        cb: rec_cb,
        cr: rec_cr,
    } = rec;
    let CuParams {
        qp,
        cqo,
        chroma,
        bit_depth,
        lu,
        lambda,
        lossless,
        scc,
        ibc,
    } = *par;
    let neutral: u16 = bit_depth.neutral(); // 128 (8-bit) / 512 (10-bit)
    let max_val: u16 = bit_depth.max_val(); // 255 / 1023
    // HEVC §8.6.1: the decoder dequantizes at Qp' = Qp + QpBdOffset, where
    // QpBdOffset = 6*(bitDepth-8). The signaled slice/PPS QP stays the user QP; the
    // encoder must quantize AND dequantize at this same Qp' so its bitstream matches
    // the decoder's interpretation. Chroma derives its table mapping from the
    // un-offset luma QP, then adds the offset.
    let qp_bd_offset = bit_depth.qp_bd_offset();
    let qp_slice = qp; // user/slice QP (no bd offset)
    let qp = qp_slice + qp_bd_offset; // luma Qp' used for transform quant/dequant
    let n_chroma_tb = chroma.chroma_tbs_per_cu();
    let coded_yh = rec_y.len() / yw_stride;
    let coded_ch_h = if cw_stride > 0 {
        rec_cb.len() / cw_stride.max(1)
    } else {
        0
    };

    const PLANAR: u8 = 0;
    const DC: u8 = 1;
    // MPM candidates from neighbor modes (HEVC §8.4.2): candA = left, candB =
    // above (DC if unavailable or in a different CTB row). Modes come from the
    // per-block mode map written by previously coded CUs.
    let ctb = 64usize;
    let avail_left =
        lu_col > 0 && is_block_decoded(lu_row, lu_col - 1, lu_row, lu_col, ctb, yw_stride);
    let above_in_same_ctb = lu_row > 0 && ((lu_row - 1) >= (lu_row / ctb) * ctb);
    let avail_above = lu_row > 0
        && above_in_same_ctb
        && is_block_decoded(lu_row - 1, lu_col, lu_row, lu_col, ctb, yw_stride);
    let mode_at = |r: usize, c: usize| mode_map[(r / 4) * mode_stride + c / 4];
    let cand_a = if avail_left {
        mode_at(lu_row, lu_col - 1)
    } else {
        DC
    };
    let cand_b = if avail_above {
        mode_at(lu_row - 1, lu_col)
    } else {
        DC
    };
    let mpm = mpm_list(cand_a, cand_b);

    let (yc0, ya, yl) = intra::get_reference_samples(
        rec_y,
        intra::LumaRefGeometry {
            stride: yw_stride,
            block_row: lu_row,
            block_col: lu_col,
            height: coded_yh,
            n: lu,
            ctu: 64,
            ctus_x: yw_stride.div_ceil(64),
            min_pu: 8,
            neutral,
        },
    );

    let num_luma = lu * lu;
    match lu {
        32 => extract_block_n_into::<32>(src_y, src_yw, src_yh, lu_row, lu_col, &mut scratch.orig),
        16 => extract_block_n_into::<16>(src_y, src_yw, src_yh, lu_row, lu_col, &mut scratch.orig),
        _ => extract_block_n_into::<8>(src_y, src_yw, src_yh, lu_row, lu_col, &mut scratch.orig),
    }
    let lambda_mode = lambda.sqrt();
    // The smoothed references depend only on the block, not the mode.
    let (cf, fa, fl) = intra::filter_luma_refs(yc0, &ya, &yl, lu, bit_depth.bits() as u32);
    let boundary_filter = intra_boundary_filter_enabled(scratch.implicit_rdpcm);
    let predict_luma = |mode: u8, pred: &mut [u16], angular: &mut intra::AngularScratch| {
        let (corner, above, left) = if intra::should_filter_refs(mode, lu) {
            (cf, &fa[..], &fl[..])
        } else {
            (yc0, &ya[..], &yl[..])
        };
        match mode {
            PLANAR => intra::predict_planar_into(above, left, lu, pred),
            DC => intra::predict_dc_into(above, left, lu, true, pred),
            _ => intra::predict_angular_into(
                corner,
                above,
                left,
                lu,
                mode,
                boundary_filter,
                max_val as i32,
                pred,
                angular,
            ),
        }
    };

    // The SATD of a 4×4 Hadamard underestimates how much a non-MPM direction
    // really costs once its residual is coded; doubling the mode-signalling
    // term ranks MPMs higher (measured −0.35% ssimulacra2 / −0.26% CVVDP
    // BD-rate, free).
    const RMD_MODE_BITS_WEIGHT: f32 = 2.0;
    const MAX_RMD_MODES: usize = 8;
    let fast_mode_count = if lu == 8 { 8 } else { 3 };
    let mut rmd = [IntraModeCandidate {
        mode: PLANAR,
        cost: f32::MAX,
    }; MAX_RMD_MODES];
    let mut mode_costs = [f32::MAX; 35];
    let mut tested = [false; 35];
    let mut test_mode = |mode: u8| {
        let index = mode as usize;
        if tested[index] {
            return mode_costs[index];
        }
        tested[index] = true;
        let pred = if lu == 8 {
            predict_luma(mode, &mut scratch.pred8[index], &mut scratch.angular);
            &scratch.pred8[index][..]
        } else {
            predict_luma(mode, &mut scratch.pred, &mut scratch.angular);
            &scratch.pred[..num_luma]
        };
        let satd = scratch.satd(&scratch.orig[..num_luma], pred, lu) as f32;
        let cost =
            satd + RMD_MODE_BITS_WEIGHT * lambda_mode * estimated_luma_mode_bins(mode, &mpm) as f32;
        mode_costs[index] = cost;
        // Keep insertion fixed-size. Only the first fast_mode_count
        // entries are used for the subsequent RD search.
        update_intra_candidate(&mut rmd, mode, cost);
        cost
    };

    // The angular SATD surface is locally smooth. Sample it every four modes,
    // then refine the strongest coarse directions by ±1/±2. 8x8 blocks retain
    // one extra direction because their larger RMD shortlist is more sensitive
    // to local texture. Planar, DC, horizontal and vertical are in the coarse
    // set, and every MPM is added explicitly below.
    const COARSE_MODES: [u8; 11] = [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34];
    let refined_directions = if lu == 8 { 3 } else { 2 };
    let mut coarse_directions = [IntraModeCandidate {
        mode: 2,
        cost: f32::MAX,
    }; 3];
    for mode in COARSE_MODES {
        let cost = test_mode(mode);
        if mode >= 2 {
            update_intra_candidate(&mut coarse_directions, mode, cost);
        }
    }
    for candidate in &coarse_directions[..refined_directions] {
        for delta in [-2i16, -1, 1, 2] {
            let mode = candidate.mode as i16 + delta;
            if (2..=34).contains(&mode) {
                test_mode(mode as u8);
            }
        }
    }
    for &mode in &mpm {
        test_mode(mode);
    }
    debug_assert!(mpm.iter().all(|&mode| tested[mode as usize]));
    debug_assert!(
        rmd[..fast_mode_count]
            .iter()
            .all(|candidate| candidate.cost.is_finite())
    );
    debug_assert!(
        tested.iter().filter(|&&was_tested| was_tested).count() <= if lu == 8 { 26 } else { 22 }
    );

    let mut rd_candidates = [IntraModeCandidate {
        mode: PLANAR,
        cost: f32::MAX,
    }; MAX_RD_MODES];
    rd_candidates[..fast_mode_count].copy_from_slice(&rmd[..fast_mode_count]);
    let mut rd_mode_count = fast_mode_count;
    for &mode in &mpm {
        push_sorted_unique_candidate(
            &mut rd_candidates,
            &mut rd_mode_count,
            IntraModeCandidate {
                mode,
                cost: mode_costs[mode as usize],
            },
        );
    }
    if lossless {
        // SATD does not model the second prediction stage introduced by implicit
        // RDPCM. Pure horizontal/vertical can therefore be poor SATD candidates
        // but excellent entropy candidates. Always retain both for exact rate RDO.
        for mode in [10u8, 26] {
            push_sorted_unique_candidate(
                &mut rd_candidates,
                &mut rd_mode_count,
                IntraModeCandidate {
                    mode,
                    cost: mode_costs[mode as usize],
                },
            );
        }
    }
    let mut full_rd_count = if lossless {
        full_rdo_candidate_count(&rd_candidates[..rd_mode_count], lu)
    } else {
        rd_mode_count
    };
    if lossless {
        // Move the two inferred-RDPCM modes into the evaluated prefix without
        // increasing the normal lossy candidate budget.
        for mode in [10u8, 26] {
            if rd_candidates[..full_rd_count]
                .iter()
                .any(|candidate| candidate.mode == mode)
            {
                continue;
            }
            if let Some(index) = rd_candidates[..rd_mode_count]
                .iter()
                .position(|candidate| candidate.mode == mode)
            {
                rd_candidates.swap(full_rd_count, index);
                full_rd_count += 1;
            }
        }
    }
    let luma_log2_ts = lu.trailing_zeros();
    let exact_candidates = scratch.intra_exact_candidates;
    let use_proxy = !lossless && full_rd_count > exact_candidates;
    let mut order: [usize; MAX_RD_MODES] = core::array::from_fn(|i| i);
    if use_proxy {
        // Rank the whole shortlist by a proxy J (transform-domain distortion of
        // the plainly quantized TB + fitted rate) and keep the best few for the
        // exact pass below. Sort indices so each 8×8 finalist still refers
        // to its transform slot. The stable order preserves ties.
        let mut proxy_cost = [f32::MAX; MAX_RD_MODES];
        for (i, candidate) in rd_candidates[..full_rd_count].iter().enumerate() {
            let mode = candidate.mode;
            let pred = if lu == 8 {
                &scratch.pred8[usize::from(mode)][..]
            } else {
                predict_luma(mode, &mut scratch.pred, &mut scratch.angular);
                &scratch.pred[..num_luma]
            };
            intra::compute_residual_i32_into(
                &scratch.orig[..num_luma],
                pred,
                lu,
                &mut scratch.residual,
            );
            crate::hevc_transform::run_fwd_transform(
                scratch.fwd_transform,
                &scratch.residual[..num_luma],
                lu,
                bit_depth.bits(),
                &mut scratch.coeff,
                &mut scratch.transform_tmp,
                false,
            );
            if lu == 8 {
                scratch.coeff8[i].copy_from_slice(&scratch.coeff[..64]);
            }
            let scan_idx = dct::scan_idx_for(mode, luma_log2_ts, true, false);
            let stats = crate::hevc_transform::quantized_tb_stats(
                &scratch.coeff,
                lu,
                qp,
                bit_depth.bits(),
                scan_idx,
                scratch.tools.scaling.and_then(|s| s.table(lu, true)),
            );
            proxy_cost[i] = stats.distortion
                + lambda
                    * (luma_rate_proxy(&stats, lu) + estimated_luma_mode_bins(mode, &mpm) as f32);
        }
        order[..full_rd_count].sort_by(|&a, &b| proxy_cost[a].total_cmp(&proxy_cost[b]));
        full_rd_count = exact_candidates;
    }
    let mut luma_mode = rd_candidates[order[0]].mode;
    let mut best_rd_cost = f32::MAX;
    let mut best_distortion = 0.0;
    let mut best_residual_bits = 0.0;

    for &i in &order[..full_rd_count] {
        let mode = rd_candidates[i].mode;
        let mut trial_ctx = ctx.clone();
        let mut trial_ictx = ictx.clone();
        let mut rate = 0.0f32;

        if lossless {
            rate += trial_ctx.cu_transquant_bypass_flag.estimate_and_update(1);
        }
        if ibc {
            rate += trial_ctx.skip_ctx().estimate_and_update(0);
            rate += trial_ctx.pred_mode_flag.estimate_and_update(1);
        }
        if scc {
            rate += trial_ictx.palette_mode_flag.estimate_and_update(0);
        }
        if lu == 8 {
            rate += trial_ctx.part_mode[0].estimate_and_update(1);
        }
        rate += estimate_luma_mode_bits(&mut trial_ictx, mode, &mpm);

        if lu == 8 {
            scratch.pred[..64].copy_from_slice(&scratch.pred8[usize::from(mode)]);
        } else {
            predict_luma(mode, &mut scratch.pred, &mut scratch.angular);
        }
        if lu != 8 || !use_proxy {
            intra::compute_residual_i32_into(
                &scratch.orig[..num_luma],
                &scratch.pred[..num_luma],
                lu,
                &mut scratch.residual,
            );
        }
        let scan_idx = dct::scan_idx_for(mode, luma_log2_ts, true, false);
        let scan = dct::coeff_scan(luma_log2_ts, scan_idx);
        if lossless {
            forward_lossless_rdpcm_into(
                &scratch.residual[..num_luma],
                lu,
                implicit_rdpcm_mode(mode, scratch.implicit_rdpcm),
                &mut scratch.levels,
            );
        } else {
            if lu == 8 && use_proxy {
                scratch.coeff[..64].copy_from_slice(&scratch.coeff8[i]);
            } else {
                crate::hevc_transform::run_fwd_transform(
                    scratch.fwd_transform,
                    &scratch.residual[..num_luma],
                    lu,
                    bit_depth.bits(),
                    &mut scratch.coeff,
                    &mut scratch.transform_tmp,
                    false,
                );
            }
            if scratch.rdoq_in_loop {
                // Speed::Slow: RDOQ every reconstructed candidate so the mode
                // decision is made on the true coded rate (top-K RDOQ in loop).
                let tb = crate::hevc_transform::RdoqTb {
                    coeff: &scratch.coeff,
                    n: lu,
                    qp,
                    bit_depth: bit_depth.bits(),
                    scan,
                    scan_idx,
                    lambda,
                    scaling: scratch.tools.scaling.and_then(|s| s.table(lu, true)),
                    transform_skip: false,
                };
                // Perceptual RDOQ, matching the weighted decision distortion
                // (with plain-SSE decisions this had to be plain RDOQ).
                crate::hevc_transform::rdoq_luma_with_sign_hiding_into(
                    &tb,
                    &trial_ctx,
                    &mut scratch.levels,
                    &mut scratch.rdoq,
                );
            } else {
                crate::hevc_transform::quantize_with_sign_hiding_into(
                    &scratch.coeff,
                    lu,
                    qp,
                    bit_depth.bits(),
                    scan_idx,
                    scratch.tools.scaling.and_then(|s| s.table(lu, true)),
                    &mut scratch.levels,
                );
            }
        }
        let nonzero = dct::scan_levels(
            &scratch.levels,
            &mut scratch.scanned[..num_luma],
            luma_log2_ts,
            scan_idx,
        );
        rate += trial_ctx.cbf_luma[1].estimate_and_update(nonzero as u8);
        let residual_bits = if nonzero {
            estimate_residual_bits(
                &mut trial_ctx,
                &scratch.scanned[..num_luma],
                luma_log2_ts,
                true,
                scan_idx,
                !lossless,
            )
        } else {
            0.0
        };
        rate += residual_bits;

        let rate_cost = lambda * rate;
        // Distortion is non-negative. Once the complete syntax estimate alone
        // loses to the current winner, inverse transform and reconstruction cannot
        // recover the candidate. This is exact pruning, not a heuristic.
        if rate_cost >= best_rd_cost {
            continue;
        }
        let distortion = if lossless {
            // Transquant bypass plus inverse RDPCM reconstructs the source exactly
            // for every prediction mode, so lossless mode RDO is a pure rate
            // decision. Avoid a redundant reconstruction and full-block SSE pass.
            0.0
        } else {
            scratch.luma_trial_distortion(lu, qp, bit_depth.bits(), max_val, nonzero)
        };
        let cost = distortion + rate_cost;
        if cost < best_rd_cost {
            best_rd_cost = cost;
            luma_mode = mode;
            // The lossless tree generates its own residuals per leaf.
            if lossless {
                continue;
            }
            // Current and best buffers form a two-slot cache. Swapping ownership
            // is constant-time and avoids copying 2–6 KiB every time the winner
            // changes; the old winner is simply overwritten by the next trial.
            core::mem::swap(&mut scratch.pred, &mut scratch.best_pred);
            if scratch.rdoq_in_loop {
                // The unsplit trial uses these exact levels and contexts.
                // Preserve the residual separately from the mode bits so
                // its cost can be added in transform-tree syntax order.
                best_distortion = distortion;
                best_residual_bits = residual_bits;
                if nonzero {
                    core::mem::swap(&mut scratch.inverse, &mut scratch.best_residual);
                }
                core::mem::swap(&mut scratch.levels, &mut scratch.best_levels);
            } else {
                core::mem::swap(&mut scratch.coeff, &mut scratch.best_coeff);
            }
        }
    }

    // PART_NxN is considered for every minimum 8×8 CU, after the regular 2Nx2N
    // winner is known. encode_cu_nxn makes the real rate–distortion decision,
    // committing PART_NxN only when its four-PU luma J beats the 2Nx2N winner
    // (`best_rd_cost`) and otherwise leaving the bitstream untouched so the
    // 2Nx2N path below runs. (A source-statistics gate used to keep Fast off
    // most blocks; it cost −0.69% ssimulacra2 / −0.38% CVVDP BD-rate for ~4%
    // of encode time.)
    // In 4:2:0/4:2:2 the 4×4 chroma TBs cannot split further, so NxN codes the
    // CU's chroma once at the parent level (4:2:2: two stacked 4×4 TBs), exactly
    // like the 2Nx2N split-transform path.
    // cu_transquant_bypass_flag is the CU's first syntax element, and SCC's
    // palette_mode_flag directly follows it. Both precede part_mode, which the
    // PART_NxN path below writes itself, so they are emitted here rather than
    // at the 2Nx2N commit. Lossless never reaches the NxN path, so hoisting the
    // bypass flag leaves its position relative to part_mode unchanged.
    if lossless {
        enc.encode_bin(1, &mut ctx.cu_transquant_bypass_flag);
    }
    encode_inter_mode_flags(enc, ctx, ibc, false);
    if scc {
        enc.encode_bin(0, &mut ictx.palette_mode_flag);
    }

    if lu == 8 && !lossless {
        // The NxN search reuses scratch.orig / best_pred / best_coeff, so snapshot
        // the 2Nx2N winner state and restore it if NxN loses the RD comparison.
        let mut saved_orig = [0u16; 64];
        let mut saved_pred = [0u16; 64];
        let mut saved_coeff = [0i32; 64];
        saved_orig.copy_from_slice(&scratch.orig[..num_luma]);
        saved_pred.copy_from_slice(&scratch.best_pred[..num_luma]);
        saved_coeff.copy_from_slice(&scratch.best_coeff[..num_luma]);
        if encode_cu_nxn(
            Entropy {
                enc: &mut *enc,
                ctx: &mut *ctx,
                ictx: &mut *ictx,
            },
            CuSrcPlanes {
                y: src_y,
                cb: src_cb,
                cr: src_cr,
                src_yw,
            },
            CuRecPlanes {
                y: rec_y,
                cb: rec_cb,
                cr: rec_cr,
            },
            NxnGeom {
                lu_row,
                lu_col,
                yw_stride,
                src_yh,
                cw_stride,
                src_cw,
                src_ch,
                coded_yh,
                coded_ch_h,
                mode_stride,
            },
            NxnParams {
                qp_slice,
                cqo,
                qp,
                chroma,
                bit_depth,
                lambda,
            },
            mode_map,
            best_rd_cost,
            aq,
            scratch,
        ) {
            return;
        }
        scratch.orig[..num_luma].copy_from_slice(&saved_orig);
        scratch.best_pred[..num_luma].copy_from_slice(&saved_pred);
        scratch.best_coeff[..num_luma].copy_from_slice(&saved_coeff);
    }

    // Every supported chroma format uses the same luma quadtree. 4:2:2 maps each
    // rectangular chroma region to two stacked square TBs; transquant-bypass
    // children use direct residuals and inferred RDPCM.
    // Estimator sinks only ever price CU-split trials; the committed CU
    // re-runs this search with the real coder. A lossy trial skips the
    // TU-split alternative: it rarely changes which CU partition wins
    // (measured BD-rate ±0.05%) and is ~20% of encode time.
    let split_allowed = lu > 4 && (W::FULL_SEARCH || lossless);

    // The regular path is PART_2Nx2N. PART_NxN is handled by the dedicated 8×8
    // path below, where four independent 4×4 prediction modes are signaled.
    if lu == 8 {
        enc.encode_bin(1, &mut ctx.part_mode[0]);
    }

    encode_luma_mode(enc, ictx, luma_mode, &mpm);

    // Record this CU's luma mode on the minimum-PU 4×4 grid.
    for br in 0..(lu / 4) {
        let row = (lu_row / 4 + br) * mode_stride + lu_col / 4;
        mode_map[row..row + lu / 4].fill(luma_mode);
    }

    let luma_log2_ts = lu.trailing_zeros();
    let luma_scan_idx = dct::scan_idx_for(luma_mode, luma_log2_ts, true, false);
    // Only lossy coding compares this root TU with a split trial.
    // The recursive lossless search below reconstructs its own winner.
    let y_nz_unsplit = if lossless {
        false
    } else {
        if scratch.rdoq_in_loop {
            // The mode search used the same CBF depth and residual models.
            // Only non-residual syntax has been emitted since the trial.
            core::mem::swap(&mut scratch.levels, &mut scratch.best_levels);
        } else {
            let tb = crate::hevc_transform::RdoqTb {
                coeff: &scratch.best_coeff,
                n: lu,
                qp,
                bit_depth: bit_depth.bits(),
                scan: dct::coeff_scan(luma_log2_ts, luma_scan_idx),
                scan_idx: luma_scan_idx,
                lambda,
                scaling: scratch.tools.scaling.and_then(|s| s.table(lu, true)),
                transform_skip: false,
            };
            crate::hevc_transform::rdoq_luma_with_sign_hiding_into(
                &tb,
                ctx,
                &mut scratch.levels,
                &mut scratch.rdoq,
            );
        }
        let y_nz_unsplit = dct::scan_levels(
            &scratch.levels,
            &mut scratch.scanned[..num_luma],
            luma_log2_ts,
            luma_scan_idx,
        );
        if scratch.rdoq_in_loop && y_nz_unsplit {
            core::mem::swap(&mut scratch.inverse, &mut scratch.best_residual);
        } else {
            scratch.inverse_residual(lu, qp, bit_depth.bits(), true, y_nz_unsplit);
        }
        if ctx.cross_component {
            scratch.ccp_luma_res[..num_luma].copy_from_slice(&scratch.inverse[..num_luma]);
        }
        intra::reconstruct_into(
            &scratch.best_pred[..num_luma],
            &scratch.inverse[..num_luma],
            lu,
            max_val,
            &mut scratch.reconstructed,
        );
        y_nz_unsplit
    };
    // ── Split luma (if allowed): reconstruct into rec_y + tu_tree, cost it ──────
    // commit_split_luma leaves scratch.reconstructed / scratch.scanned untouched,
    // so the unsplit candidate above survives for a possible rollback.
    let (tu_layout, y_nz) = if lossless {
        scratch.tu_tree.split.fill(false);
        scratch.tu_tree.node_y_nz.fill(false);
        scratch.tu_tree.node_y_scan_idx.fill(0);
        let (_, _, nonzero) = choose_lossless_luma_tree(
            scratch, rec_y, yw_stride, coded_yh, lu_row, lu_col, lu, 0, 0, lu, luma_mode, neutral,
            max_val, 0, 0, 0, ctx,
        );
        (TuLayout::Recursive, nonzero)
    } else if split_allowed {
        let d_unsplit = if scratch.rdoq_in_loop {
            best_distortion
        } else {
            block_sse(
                &scratch.orig[..num_luma],
                &scratch.reconstructed[..num_luma],
                lu,
            )
        };
        let r_unsplit = {
            let mut tctx = ctx.clone();
            let mut r =
                tctx.split_transform_flag[split_transform_context(lu)].estimate_and_update(0);
            r += tctx.cbf_luma[1].estimate_and_update(y_nz_unsplit as u8);
            if scratch.rdoq_in_loop {
                r += best_residual_bits;
            } else if y_nz_unsplit {
                r += estimate_residual_bits(
                    &mut tctx,
                    &scratch.scanned[..num_luma],
                    luma_log2_ts,
                    true,
                    luma_scan_idx,
                    true,
                );
            }
            r
        };

        let (y_nz_split, r_split) = commit_split_luma(
            scratch,
            rec_y,
            LumaSplitGeom {
                stride: yw_stride,
                coded_yh,
                block_row: lu_row,
                block_col: lu_col,
                parent: lu,
            },
            LumaTbCoding {
                mode: luma_mode,
                qp,
                bit_depth: bit_depth.bits(),
                max_val,
                neutral,
                lambda,
                lossless,
            },
            ctx,
        );
        let d_split = {
            sse_plane(
                &scratch.orig[..num_luma],
                rec_y,
                lu_row,
                lu_col,
                yw_stride,
                lu,
            )
        };
        if d_split + lambda * r_split < d_unsplit + lambda * r_unsplit {
            (TuLayout::Split, y_nz_split)
        } else {
            // Unsplit wins: restore its reconstruction into the picture. Its
            // coefficients are still in scratch.scanned for the CABAC writer.
            for (src_row, dst_row) in scratch.reconstructed[..num_luma]
                .chunks_exact(lu)
                .zip(rec_y[lu_row * yw_stride + lu_col..].chunks_mut(yw_stride))
            {
                dst_row[..lu].copy_from_slice(src_row);
            }
            (TuLayout::Unsplit, y_nz_unsplit)
        }
    } else {
        for (src_row, dst_row) in scratch.reconstructed[..num_luma]
            .chunks_exact(lu)
            .zip(rec_y[lu_row * yw_stride + lu_col..].chunks_mut(yw_stride))
        {
            dst_row[..lu].copy_from_slice(src_row);
        }
        (TuLayout::Unsplit, y_nz_unsplit)
    };
    scratch.last_tu_layout = tu_layout;
    // HEVC exposes four explicit chroma modes plus DM_CHROMA. As in HM, a
    // duplicate explicit mode is replaced by angular mode 34. All five modes are
    // ranked with prediction SATD and syntax rate. A clearly separated proxy
    // winner is committed directly; only ambiguous blocks run reconstruction +
    // fractional-CABAC RDO against one challenger. The chosen mode alone reaches
    // winner-only RDOQ and the real CABAC coder.
    let chroma_qp = chroma_qp_for(qp_slice, chroma, cqo) + qp_bd_offset;
    let chroma_lambda = lambda * chroma_lambda_scale(qp_slice, chroma, cqo);
    let sub_w = chroma.sub_w();
    let sub_h = chroma.sub_h();
    let luma_ctus_x = yw_stride.div_ceil(64);
    let ctb = lu / sub_w; // chroma TB side: 4 through 32
    let log2_ctb = ctb.trailing_zeros();
    let is_444 = matches!(chroma, crate::fmt::ChromaFormat::Yuv444);
    let n_ch = ctb * ctb;

    let mut chroma_tb_scan_idx = 0u8;
    let mut chroma_is_dm = false;
    let shared_chroma = matches!(tu_layout, TuLayout::Split)
        && !chroma.is_monochrome()
        && split_chroma_is_shared(lu, chroma);
    let split_chroma_tree =
        matches!(tu_layout, TuLayout::Split) && !chroma.is_monochrome() && !shared_chroma;

    if !chroma.is_monochrome() {
        debug_assert!(n_chroma_tb * n_ch <= 1024);
        // Extract each source chroma TB once. Proxy ranking, ambiguous-mode
        // trials and the committed winner all reuse these blocks instead of
        // repeatedly copying/clamping the same source rows.
        for t in 0..n_chroma_tb {
            let sub_ch_row = ch_row + t * ctb;
            let offset = t * n_ch;
            extract_block_dyn_into(
                src_cb,
                src_cw,
                src_ch,
                sub_ch_row,
                ch_col,
                ctb,
                &mut scratch.chroma_orig_cb[offset..offset + n_ch],
            );
            extract_block_dyn_into(
                src_cr,
                src_cw,
                src_ch,
                sub_ch_row,
                ch_col,
                ctb,
                &mut scratch.chroma_orig_cr[offset..offset + n_ch],
            );
        }

        // Seed the upper 4:2:2 TB from the same padded samples used by RDO.
        // Lossy trials replace it before predicting the lower TB. In lossless
        // mode these samples are already the exact reconstruction.
        if n_chroma_tb > 1 {
            for (orig, rec) in [
                (&scratch.chroma_orig_cb, &mut *rec_cb),
                (&scratch.chroma_orig_cr, &mut *rec_cr),
            ] {
                for (src, dst) in orig[..n_ch]
                    .chunks_exact(ctb)
                    .zip(rec[ch_row * cw_stride + ch_col..].chunks_mut(cw_stride))
                {
                    dst[..ctb].copy_from_slice(src);
                }
            }
        }

        let all_candidates = chroma_mode_candidates(luma_mode, chroma);
        let chroma_satd_lambda = chroma_lambda.sqrt();

        // Proxy references are candidate-independent. Gather availability and
        // substitute missing samples once per chroma TB instead of repeating the
        // Morton/decode-order walk for all five modes. For 4:2:2 the source-seeded
        // upper TB gives the lower proxy its candidate-independent top boundary.
        let first_proxy_refs = intra::get_reference_samples_chroma_pair(
            rec_cb,
            rec_cr,
            intra::ChromaRefGeometry {
                stride: cw_stride,
                block_row: ch_row,
                block_col: ch_col,
                chroma_h: coded_ch_h,
                n: ctb,
                sub_w,
                sub_h,
                luma_w: yw_stride,
                luma_h: coded_yh,
                luma_ctus_x,
                min_luma_pu: 8,
                cur_luma_row: lu_row,
                cur_luma_col: lu_col,
                neutral,
            },
        );
        let mut proxy_refs = [first_proxy_refs; 2];
        if n_chroma_tb > 1 {
            proxy_refs[1] = intra::get_reference_samples_chroma_pair(
                rec_cb,
                rec_cr,
                intra::ChromaRefGeometry {
                    stride: cw_stride,
                    block_row: ch_row + ctb,
                    block_col: ch_col,
                    chroma_h: coded_ch_h,
                    n: ctb,
                    sub_w,
                    sub_h,
                    luma_w: yw_stride,
                    luma_h: coded_yh,
                    luma_ctus_x,
                    min_luma_pu: 8,
                    // 4:2:2 lower TB: anchor decode-order at its own luma row so the
                    // reconstructed upper TB counts as an available above-neighbor.
                    cur_luma_row: lu_row + ctb * sub_h,
                    cur_luma_col: lu_col,
                    neutral,
                },
            );
        }

        let mut ranked = [ChromaModeCandidate {
            pred_mode: 0,
            syntax_idx: 0,
            cost: f32::MAX,
        }; 5];
        if lossless {
            // Every mode reconstructs exactly, so SATD is not an RD proxy at all.
            // Evaluate the five legal chroma modes directly by entropy rate; DM is
            // first because its one-bin mode syntax is the most likely early winner.
            for (dst, candidate_index) in ranked.iter_mut().zip([4usize, 0, 3, 1, 2]) {
                *dst = all_candidates[candidate_index];
                dst.cost = 0.0;
            }
        } else {
            // Test DM first so its cheap one-bin syntax establishes a useful top-two
            // cutoff early. A candidate whose partial SATD already exceeds the second
            // best complete proxy can be abandoned safely: all remaining terms are
            // non-negative and only the top two can enter reconstruction RDO.
            for candidate_index in [4usize, 0, 3, 1, 2] {
                let mut candidate = all_candidates[candidate_index];
                let mode = candidate.pred_mode;
                let mut proxy_cost =
                    chroma_satd_lambda * estimated_chroma_mode_bins(candidate.syntax_idx) as f32;
                #[allow(clippy::needless_range_loop)]
                'proxy_tbs: for t in 0..n_chroma_tb {
                    let filt = is_444 && ctb > 4 && intra::should_filter_refs(mode, ctb);
                    let ((bc0, ba, bl), (rc0, ra, rl)) = &proxy_refs[t];
                    let cb_filtered = if filt {
                        Some(intra::filter_references(*bc0, ba, bl, ctb))
                    } else {
                        None
                    };
                    let cr_filtered = if filt {
                        Some(intra::filter_references(*rc0, ra, rl, ctb))
                    } else {
                        None
                    };
                    let bcf = if filt {
                        ((ba[0] as i32 + 2 * (*bc0 as i32) + bl[0] as i32 + 2) >> 2) as u16
                    } else {
                        *bc0
                    };
                    let rcf = if filt {
                        ((ra[0] as i32 + 2 * (*rc0 as i32) + rl[0] as i32 + 2) >> 2) as u16
                    } else {
                        *rc0
                    };
                    let (baf, blf) = match &cb_filtered {
                        Some((above, left)) => (&above[..], &left[..]),
                        None => (&ba[..], &bl[..]),
                    };
                    let (raf, rlf) = match &cr_filtered {
                        Some((above, left)) => (&above[..], &left[..]),
                        None => (&ra[..], &rl[..]),
                    };

                    let source_offset = t * n_ch;
                    for component in 0..2 {
                        let (orig, corner, above, left) = if component == 0 {
                            (
                                &scratch.chroma_orig_cb[source_offset..source_offset + n_ch],
                                bcf,
                                baf,
                                blf,
                            )
                        } else {
                            (
                                &scratch.chroma_orig_cr[source_offset..source_offset + n_ch],
                                rcf,
                                raf,
                                rlf,
                            )
                        };
                        intra::predict_chroma_tb_into(
                            mode,
                            corner,
                            above,
                            left,
                            ctb,
                            max_val as i32,
                            &mut scratch.pred,
                            &mut scratch.angular,
                        );
                        proxy_cost += scratch.satd(orig, &scratch.pred[..n_ch], ctb) as f32;
                        if proxy_cost >= ranked[1].cost {
                            break 'proxy_tbs;
                        }
                    }
                }
                candidate.cost = proxy_cost;
                update_chroma_candidate(&mut ranked, candidate);
            }
        }

        let full_rd_count = if lossless {
            ranked.len()
        } else if !W::FULL_SEARCH {
            // CU-split trials price chroma with the best-ranked mode only; the
            // committed CU makes the full chroma decision.
            1
        } else {
            full_rdo_chroma_count(&ranked, chroma)
        };
        // Chroma uses separate CBF, last-position, significance, level,
        // transform-skip and Rice contexts. Replaying the luma residuals
        // on a clone would leave every model used below unchanged.

        // Cross-component prediction of the unsplit TU's chroma residuals
        // from its reconstructed luma residual (4:4:4, DM chroma, coded luma).
        let ccp_unsplit = is_444
            && !lossless
            && ctx.cross_component
            && y_nz
            && matches!(tu_layout, TuLayout::Unsplit);
        let mut evaluate_chroma = |candidate: ChromaModeCandidate,
                                   estimate_rate: bool,
                                   winner_rdoq: bool,
                                   cost_limit: f32|
         -> f32 {
            let mode = candidate.pred_mode;
            let scan_idx = dct::scan_idx_for(mode, log2_ctb, false, is_444);
            let scan = dct::coeff_scan(log2_ctb, scan_idx);
            let mut distortion = 0.0f32;

            for t in 0..n_chroma_tb {
                let sub_ch_row = ch_row + t * ctb;
                let filt = is_444 && ctb > 4 && intra::should_filter_refs(mode, ctb);
                // In lossless 4:2:2 the source-seeded upper block is the
                // exact reconstruction for every candidate.
                let ((bc0, ba, bl), (rc0, ra, rl)) = if t == 0 || lossless {
                    proxy_refs[t]
                } else {
                    intra::get_reference_samples_chroma_pair(
                        rec_cb,
                        rec_cr,
                        intra::ChromaRefGeometry {
                            stride: cw_stride,
                            block_row: sub_ch_row,
                            block_col: ch_col,
                            chroma_h: coded_ch_h,
                            n: ctb,
                            sub_w,
                            sub_h,
                            luma_w: yw_stride,
                            luma_h: coded_yh,
                            luma_ctus_x,
                            min_luma_pu: 8,
                            // 4:2:2 lower TB (t=1) anchors decode-order at its own luma
                            // row so the reconstructed upper TB is an available neighbor.
                            cur_luma_row: lu_row + t * ctb * sub_h,
                            cur_luma_col: lu_col,
                            neutral,
                        },
                    )
                };
                let (baf, blf, bcf) = if filt {
                    let (above, left) = intra::filter_references(bc0, &ba, &bl, ctb);
                    let corner = ((ba[0] as i32 + 2 * bc0 as i32 + bl[0] as i32 + 2) >> 2) as u16;
                    (above, left, corner)
                } else {
                    (ba, bl, bc0)
                };
                let (raf, rlf, rcf) = if filt {
                    let (above, left) = intra::filter_references(rc0, &ra, &rl, ctb);
                    let corner = ((ra[0] as i32 + 2 * rc0 as i32 + rl[0] as i32 + 2) >> 2) as u16;
                    (above, left, corner)
                } else {
                    (ra, rl, rc0)
                };

                let source_offset = t * n_ch;
                for component in 0..2 {
                    let (orig, rec_plane, corner, above, left) = if component == 0 {
                        (
                            &scratch.chroma_orig_cb[source_offset..source_offset + n_ch],
                            &mut rec_cb[..],
                            bcf,
                            &baf[..],
                            &blf[..],
                        )
                    } else {
                        (
                            &scratch.chroma_orig_cr[source_offset..source_offset + n_ch],
                            &mut rec_cr[..],
                            rcf,
                            &raf[..],
                            &rlf[..],
                        )
                    };

                    intra::predict_chroma_tb_into(
                        mode,
                        corner,
                        above,
                        left,
                        ctb,
                        max_val as i32,
                        &mut scratch.pred,
                        &mut scratch.angular,
                    );
                    intra::compute_residual_i32_into(
                        orig,
                        &scratch.pred[..n_ch],
                        ctb,
                        &mut scratch.residual,
                    );

                    if lossless {
                        forward_lossless_rdpcm_into(
                            &scratch.residual[..n_ch],
                            ctb,
                            implicit_rdpcm_mode(mode, scratch.implicit_rdpcm),
                            &mut scratch.levels,
                        );
                    } else {
                        let ccp_scale =
                            if ccp_unsplit && candidate.syntax_idx == CHROMA_DM_SYNTAX_IDX {
                                predict_cross_component(
                                    CcpTb {
                                        fwd: scratch.fwd_transform,
                                        n: ctb,
                                        chroma_qp,
                                        bit_depth: bit_depth.bits(),
                                        scan_idx,
                                        lambda: chroma_lambda,
                                        component,
                                        scaling: scratch
                                            .tools
                                            .scaling
                                            .and_then(|s| s.table(ctb, false)),
                                    },
                                    &mut scratch.residual,
                                    &scratch.ccp_luma_res,
                                    ctx,
                                    &mut scratch.dequant,
                                    &mut scratch.coeff,
                                    &mut scratch.transform_tmp,
                                )
                            } else {
                                0
                            };
                        scratch.unsplit_ccp_scale[component] = ccp_scale;
                        crate::hevc_transform::run_fwd_transform(
                            scratch.fwd_transform,
                            &scratch.residual[..n_ch],
                            ctb,
                            bit_depth.bits(),
                            &mut scratch.coeff,
                            &mut scratch.transform_tmp,
                            false,
                        );
                        if winner_rdoq {
                            let tb = crate::hevc_transform::RdoqTb {
                                coeff: &scratch.coeff,
                                n: ctb,
                                qp: chroma_qp,
                                bit_depth: bit_depth.bits(),
                                scan,
                                scan_idx,
                                lambda: chroma_lambda,
                                scaling: scratch.tools.scaling.and_then(|s| s.table(ctb, false)),
                                transform_skip: false,
                            };
                            crate::hevc_transform::rdoq_chroma_with_sign_hiding_into(
                                &tb,
                                ctx,
                                &mut scratch.levels,
                                &mut scratch.rdoq,
                            );
                        } else {
                            crate::hevc_transform::quantize_with_sign_hiding_into(
                                &scratch.coeff,
                                ctb,
                                chroma_qp,
                                bit_depth.bits(),
                                scan_idx,
                                scratch.tools.scaling.and_then(|s| s.table(ctb, false)),
                                &mut scratch.levels,
                            );
                        }
                    }

                    let tb = &mut scratch.chroma_tbs[t];
                    let (zigzag, nonzero) = if component == 0 {
                        (&mut tb.cb_zz, &mut tb.cb_nz)
                    } else {
                        (&mut tb.cr_zz, &mut tb.cr_nz)
                    };
                    *nonzero =
                        dct::scan_levels(&scratch.levels, &mut zigzag[..n_ch], log2_ctb, scan_idx);

                    if !lossless {
                        let coded = *nonzero;
                        scratch.inverse_residual(ctb, chroma_qp, bit_depth.bits(), false, coded);
                        add_cross_component(
                            &mut scratch.inverse[..n_ch],
                            &scratch.ccp_luma_res[..n_ch],
                            scratch.unsplit_ccp_scale[component],
                        );
                        intra::reconstruct_into(
                            &scratch.pred[..n_ch],
                            &scratch.inverse[..n_ch],
                            ctb,
                            max_val,
                            &mut scratch.reconstructed,
                        );
                        if estimate_rate {
                            let orig = scratch.chroma_source(component, source_offset, n_ch);
                            distortion += block_sse(orig, &scratch.reconstructed[..n_ch], ctb);
                            if distortion >= cost_limit {
                                return distortion;
                            }
                            // Only a following 4:2:2 TB needs trial pixels.
                            // The winner is reconstructed after ranking.
                            if t + 1 == n_chroma_tb {
                                continue;
                            }
                        }
                        for (src_row, dst_row) in scratch.reconstructed[..n_ch]
                            .chunks_exact(ctb)
                            .zip(rec_plane[sub_ch_row * cw_stride + ch_col..].chunks_mut(cw_stride))
                        {
                            dst_row[..ctb].copy_from_slice(src_row);
                        }
                    }
                }
            }

            if !estimate_rate || distortion >= cost_limit {
                return distortion;
            }

            // Preserve syntax order within the shared Cb/Cr contexts.
            let mut trial_ctx = ctx.clone();
            let mut trial_ictx = ictx.clone();
            let mut rate = estimate_chroma_mode_bits(&mut trial_ictx, candidate.syntax_idx);
            for tb in &scratch.chroma_tbs[..n_chroma_tb] {
                rate += trial_ctx.cbf_chroma[0].estimate_and_update(tb.cb_nz as u8);
            }
            for tb in &scratch.chroma_tbs[..n_chroma_tb] {
                rate += trial_ctx.cbf_chroma[0].estimate_and_update(tb.cr_nz as u8);
            }
            // cbf_luma is candidate-independent and uses a separate context,
            // so omitting it preserves ordering and avoids a constant cost.
            let ccp_coded = ccp_unsplit && candidate.syntax_idx == CHROMA_DM_SYNTAX_IDX;
            let ccp_bits = |trial_ctx: &mut ContextSet, c: usize| {
                let mut est = CabacEstimator::default();
                encode_cross_comp_pred(&mut est, trial_ctx, c, scratch.unsplit_ccp_scale[c]);
                est.bits()
            };
            if ccp_coded {
                rate += ccp_bits(&mut trial_ctx, 0);
            }
            for tb in &scratch.chroma_tbs[..n_chroma_tb] {
                if tb.cb_nz {
                    rate += estimate_residual_bits(
                        &mut trial_ctx,
                        &tb.cb_zz[..n_ch],
                        log2_ctb,
                        false,
                        scan_idx,
                        !lossless,
                    );
                }
            }
            // Cr can only add bits. Ties keep the previous candidate.
            let partial = distortion + chroma_lambda * rate;
            if partial >= cost_limit {
                return partial;
            }
            if ccp_coded {
                rate += ccp_bits(&mut trial_ctx, 1);
            }
            for tb in &scratch.chroma_tbs[..n_chroma_tb] {
                if tb.cr_nz {
                    rate += estimate_residual_bits(
                        &mut trial_ctx,
                        &tb.cr_zz[..n_ch],
                        log2_ctb,
                        false,
                        scan_idx,
                        !lossless,
                    );
                }
            }
            distortion + chroma_lambda * rate
        };

        let best_chroma = if full_rd_count == 1 {
            ranked[0]
        } else {
            let mut winner = ranked[0];
            let mut best_cost = f32::MAX;
            for &candidate in &ranked[..full_rd_count] {
                let cost = evaluate_chroma(candidate, true, false, best_cost);
                if cost < best_cost {
                    best_cost = cost;
                    winner = candidate;
                }
            }
            winner
        };

        // Recursive lossless and split chroma trees generate their
        // own coefficients and reconstruction from the selected mode.
        if !lossless && !split_chroma_tree {
            let _ = evaluate_chroma(best_chroma, false, true, f32::MAX);
        }

        chroma_tb_scan_idx = dct::scan_idx_for(best_chroma.pred_mode, log2_ctb, false, is_444);
        if matches!(tu_layout, TuLayout::Recursive) {
            scratch.tu_tree.node_cb_nz.fill([false; 2]);
            scratch.tu_tree.node_cr_nz.fill([false; 2]);
            scratch.tu_tree.node_chroma_side.fill(0);
            let mut cursor = 0;
            commit_lossless_chroma_tree(
                scratch,
                src_cb,
                src_cr,
                rec_cb,
                rec_cr,
                src_cw,
                src_ch,
                cw_stride,
                coded_ch_h,
                yw_stride,
                coded_yh,
                lu_row,
                lu_col,
                lu,
                chroma,
                best_chroma.pred_mode,
                bit_depth.bits(),
                max_val,
                0,
                &mut cursor,
            );
            debug_assert!(cursor <= 1024);
            let _ = aggregate_lossless_chroma(&mut scratch.tu_tree, 0, lu, chroma);
        } else if shared_chroma {
            scratch.tu_tree.chroma_scan_idx[..n_chroma_tb].fill(chroma_tb_scan_idx);
        } else if split_chroma_tree {
            commit_split_chroma(
                scratch,
                ChromaPlanes {
                    src_cb,
                    src_cr,
                    rec_cb,
                    rec_cr,
                },
                ChromaSplitGeom {
                    src_cw,
                    src_ch,
                    cw_stride,
                    coded_ch_h,
                    lu_row,
                    lu_col,
                    parent_luma: lu,
                    yw_stride,
                    coded_yh,
                },
                ChromaCoding {
                    chroma,
                    chroma_qp,
                    bit_depth: bit_depth.bits(),
                    max_val,
                    lambda: chroma_lambda,
                },
                best_chroma.pred_mode,
                best_chroma.syntax_idx == CHROMA_DM_SYNTAX_IDX,
                ctx,
                lossless,
            );
        }
        encode_chroma_mode(enc, ictx, best_chroma.syntax_idx);
        chroma_is_dm = best_chroma.syntax_idx == CHROMA_DM_SYNTAX_IDX;
    }

    match tu_layout {
        TuLayout::Unsplit => {
            // The root split flag is present for every 8/16/32 PART_2Nx2N CU.
            // The unsplit path codes zero and retains the component-major root-TU syntax.
            let split_ctx = split_transform_context(lu);
            enc.encode_bin(0, &mut ctx.split_transform_flag[split_ctx]);
            for t in &scratch.chroma_tbs[..n_chroma_tb] {
                encode_cbf_chroma(enc, ctx, t.cb_nz, 0);
            }
            for t in &scratch.chroma_tbs[..n_chroma_tb] {
                encode_cbf_chroma(enc, ctx, t.cr_nz, 0);
            }
            encode_cbf_luma(enc, ctx, y_nz, 0);

            let cbf_chroma = scratch.chroma_tbs[..n_chroma_tb]
                .iter()
                .any(|tb| tb.cb_nz || tb.cr_nz);
            let need_qp = y_nz || cbf_chroma;
            encode_cu_qp_delta_if_needed(enc, ctx, aq, need_qp, cbf_chroma);

            if y_nz {
                encode_residual(
                    enc,
                    ctx,
                    &scratch.scanned[..num_luma],
                    luma_log2_ts,
                    true,
                    luma_scan_idx,
                    !lossless,
                );
            }
            let cross_comp = ctx.cross_component && y_nz && chroma_is_dm;
            if cross_comp {
                encode_cross_comp_pred(enc, ctx, 0, scratch.unsplit_ccp_scale[0]);
            }
            for t in &scratch.chroma_tbs[..n_chroma_tb] {
                if t.cb_nz {
                    encode_residual(
                        enc,
                        ctx,
                        &t.cb_zz[..ctb * ctb],
                        log2_ctb,
                        false,
                        chroma_tb_scan_idx,
                        !lossless,
                    );
                }
            }
            if cross_comp {
                encode_cross_comp_pred(enc, ctx, 1, scratch.unsplit_ccp_scale[1]);
            }
            for t in &scratch.chroma_tbs[..n_chroma_tb] {
                if t.cr_nz {
                    encode_residual(
                        enc,
                        ctx,
                        &t.cr_zz[..ctb * ctb],
                        log2_ctb,
                        false,
                        chroma_tb_scan_idx,
                        !lossless,
                    );
                }
            }
        }
        TuLayout::Split => {
            scratch.tu_tree.chroma_dm = [chroma_is_dm; 4];
            encode_split_transform_tree(
                enc,
                ctx,
                scratch,
                lu,
                chroma,
                false,
                shared_chroma,
                !lossless,
                aq,
            )
        }
        TuLayout::Recursive => encode_lossless_transform_tree(enc, ctx, scratch, lu, chroma),
    }
}

/// Encode one intra CU (luma side `lu` = 8, 16, or 32) at (lu_row,lu_col) into the
/// bitstream and reconstruction planes; chroma coords derive via subsampling.
/// Plane geometry of the CU whose luma block starts at (`lu_row`, `lu_col`).
fn cu_geometry(
    strides: PlaneStrides,
    mode_stride: usize,
    lu_row: usize,
    lu_col: usize,
) -> CuGeometry {
    CuGeometry {
        lu_row,
        lu_col,
        ch_row: lu_row / strides.sub_h,
        ch_col: lu_col / strides.sub_w,
        yw_stride: strides.w,
        src_yh: strides.src_yh,
        cw_stride: strides.cw,
        src_cw: strides.src_cw,
        src_ch: strides.src_ch,
        mode_stride,
    }
}

#[allow(clippy::too_many_arguments)]
fn code_one_cu<W: CabacWriter>(
    ent: Entropy<'_, W>,
    yuv: &Yuv,
    rec: CuRecPlanes<'_>,
    pos: CuPos,
    strides: PlaneStrides,
    coding: SliceCoding,
    mode_map: &mut [u8],
    mode_stride: usize,
    aq: &mut AqCtuState,
    scratch: &mut CompressionContext,
    ibc_ctx: Option<IbcCtx<'_>>,
    inter: Option<InterCtx<'_>>,
) {
    let CuRecPlanes {
        y: rec_y,
        cb: rec_cb,
        cr: rec_cr,
    } = rec;
    let CuPos { lu_row, lu_col, lu } = pos;
    let SliceCoding {
        qp,
        cqo,
        lambda,
        lossless,
        scc,
        ibc,
    } = coding;
    let src_yw = strides.src_yw;
    let geo = cu_geometry(strides, mode_stride, lu_row, lu_col);
    let src = CuSrcPlanes {
        y: &yuv.y,
        cb: &yuv.cb,
        cr: &yuv.cr,
        src_yw,
    };
    let mut rec = CuRecPlanes {
        y: rec_y,
        cb: rec_cb,
        cr: rec_cr,
    };
    let par = CuParams {
        qp,
        cqo,
        chroma: yuv.chroma,
        bit_depth: yuv.bit_depth,
        lu,
        lambda,
        lossless,
        scc,
        ibc,
    };
    let Entropy { enc, ctx, ictx } = ent;
    scratch.last_cu_bv = None;
    scratch.last_cu_motion = None;
    if let Some(inter) = &inter {
        ctx.skip_neighbors = inter.skip_neighbors;
    }
    if scc || ibc {
        code_cu_with_screen_content(
            Entropy { enc, ctx, ictx },
            yuv,
            &src,
            &mut rec,
            &geo,
            &par,
            strides,
            mode_map,
            aq,
            scratch,
            ibc_ctx,
            inter,
        );
        return;
    }
    encode_cu(
        Entropy { enc, ctx, ictx },
        &src,
        &mut rec,
        &geo,
        &par,
        mode_map,
        aq,
        scratch,
    );
}

/// Everything the IntraBC search needs beyond the CU geometry the intra path
/// already carries: the source-block hash index, the published motion field,
/// and the coded picture extent block vectors are validated against.
#[derive(Clone, Copy)]
struct IbcCtx<'a> {
    hash: &'a crate::ibc::HashTable,
    bv_map: &'a [crate::ibc::FieldEntry],
    mode_stride: usize,
    coded_w: usize,
    coded_h: usize,
}

/// One evaluated block vector.
#[derive(Clone, Copy)]
struct IbcCandidate {
    bv: (i16, i16),
    /// Index of the AMVP predictor the vector is coded against.
    mvp_idx: u8,
    cost: f32,
}

/// Exp-Golomb order-`k` in bypass bins, the binarization `abs_mvd_minus2` uses.
fn encode_eg_k_bypass<W: CabacWriter>(enc: &mut W, value: u32, k: u32) {
    let prefix = 31 - ((value >> k) + 1).leading_zeros();
    let base = ((1u32 << prefix) - 1) << k;
    for _ in 0..prefix {
        enc.encode_bypass(1);
    }
    enc.encode_bypass(0);
    let suffix = value - base;
    for bit in (0..prefix + k).rev() {
        enc.encode_bypass(((suffix >> bit) & 1) as u8);
    }
}

/// `mvd_coding()` (§7.3.8.9). Components are in integer luma samples here; the
/// decoder rebuilds the quarter-pel vector as `((mvp >> 2) + mvd) * 4` because
/// the reference is the current picture.
fn encode_mvd<W: CabacWriter>(enc: &mut W, ctx: &mut ContextSet, mvd: (i32, i32)) {
    let abs = [mvd.0.unsigned_abs(), mvd.1.unsigned_abs()];
    for a in abs {
        enc.encode_bin(u8::from(a > 0), &mut ctx.abs_mvd_greater01[0]);
    }
    for a in abs {
        if a > 0 {
            enc.encode_bin(u8::from(a > 1), &mut ctx.abs_mvd_greater01[1]);
        }
    }
    for (component, a) in [mvd.0, mvd.1].into_iter().zip(abs) {
        if a == 0 {
            continue;
        }
        if a > 1 {
            encode_eg_k_bypass(enc, a - 2, 1);
        }
        enc.encode_bypass(u8::from(component < 0));
    }
}

/// Write one IntraBC coding unit: the P-slice CU header, PART_2Nx2N, an
/// explicit AMVP block vector, and `rqt_root_cbf = 0` (a pure copy).
fn write_ibc_syntax<W: CabacWriter>(
    ent: Entropy<'_, W>,
    lossless: bool,
    mvd: (i32, i32),
    mvp_idx: u8,
) {
    let Entropy { enc, ctx, ictx: _ } = ent;
    if lossless {
        enc.encode_bin(1, &mut ctx.cu_transquant_bypass_flag);
    }
    encode_inter_mode_flags(enc, ctx, true, true);
    // part_mode: PART_2Nx2N is a single 1 bin (§9.3.3.7).
    enc.encode_bin(1, &mut ctx.part_mode[0]);
    // prediction_unit(): merge_flag = 0, then (ref_idx_l0 is absent with a
    // single active reference) mvd_coding followed by mvp_l0_flag.
    enc.encode_bin(0, &mut ctx.merge_flag);
    encode_mvd(enc, ctx, mvd);
    enc.encode_bin(mvp_idx, &mut ctx.mvp_flag);
    // rqt_root_cbf = 0: no residual, so no transform tree follows.
    enc.encode_bin(0, &mut ctx.rqt_root_cbf);
}

/// Reconstruction SSE of copying the block at `bv` into this CU, measured
/// against the source over luma and co-located chroma — the same definition
/// [`region_sse`] uses, so the result is directly comparable.
#[allow(clippy::too_many_arguments)]
fn ibc_block_sse(
    yuv: &Yuv,
    rec: &CuRecPlanes<'_>,
    strides: PlaneStrides,
    row: usize,
    col: usize,
    size: usize,
    bv: (i16, i16),
    limit: f32,
) -> f32 {
    let src_row = (row as i32 + i32::from(bv.1)) as usize;
    let src_col = (col as i32 + i32::from(bv.0)) as usize;
    let mut sse = 0.0f64;
    for r in 0..size {
        let sy = (row + r).min(strides.src_yh - 1);
        let ref_base = (src_row + r) * strides.w + src_col;
        for c in 0..size {
            let sx = (col + c).min(strides.src_yw - 1);
            let d = f64::from(yuv.y[sy * strides.src_yw + sx]) - f64::from(rec.y[ref_base + c]);
            sse += d * d;
        }
        if sse as f32 > limit {
            return f32::MAX;
        }
    }
    if !rec.cb.is_empty() {
        let cw_s = size / strides.sub_w;
        let ch_s = size / strides.sub_h;
        let dst_r = row / strides.sub_h;
        let dst_c = col / strides.sub_w;
        let ref_r = src_row / strides.sub_h;
        let ref_c = src_col / strides.sub_w;
        let planes: [(&[u16], &[u16]); 2] =
            [(rec.cb, yuv.cb.as_slice()), (rec.cr, yuv.cr.as_slice())];
        for (rec_plane, src_plane) in planes {
            for r in 0..ch_s {
                let sy = (dst_r + r).min(strides.src_ch - 1);
                let ref_base = (ref_r + r) * strides.cw + ref_c;
                for c in 0..cw_s {
                    let sx = (dst_c + c).min(strides.src_cw - 1);
                    let d = f64::from(src_plane[sy * strides.src_cw + sx])
                        - f64::from(rec_plane[ref_base + c]);
                    sse += d * d;
                }
            }
        }
    }
    sse as f32
}

/// Copy the referenced block into the reconstruction planes.
fn ibc_reconstruct(
    rec: &mut CuRecPlanes<'_>,
    strides: PlaneStrides,
    row: usize,
    col: usize,
    size: usize,
    bv: (i16, i16),
) {
    let src_row = (row as i32 + i32::from(bv.1)) as usize;
    let src_col = (col as i32 + i32::from(bv.0)) as usize;
    for r in 0..size {
        let from = (src_row + r) * strides.w + src_col;
        let to = (row + r) * strides.w + col;
        rec.y.copy_within(from..from + size, to);
    }
    if rec.cb.is_empty() {
        return;
    }
    let cw_s = size / strides.sub_w;
    let ch_s = size / strides.sub_h;
    let dst_r = row / strides.sub_h;
    let dst_c = col / strides.sub_w;
    let ref_r = src_row / strides.sub_h;
    let ref_c = src_col / strides.sub_w;
    for r in 0..ch_s {
        let from = (ref_r + r) * strides.cw + ref_c;
        let to = (dst_r + r) * strides.cw + dst_c;
        rec.cb.copy_within(from..from + cw_s, to);
        rec.cr.copy_within(from..from + cw_s, to);
    }
}

/// Search for the best block vector for this CU and return it with its exact
/// RD cost, or `None` when no conforming vector exists.
#[allow(clippy::too_many_arguments)]
fn ibc_search(
    ctx: &ContextSet,
    yuv: &Yuv,
    rec: &CuRecPlanes<'_>,
    geo: &CuGeometry,
    par: &CuParams,
    strides: PlaneStrides,
    ibc: &IbcCtx<'_>,
    bound: f32,
) -> Option<IbcCandidate> {
    let size = par.lu;
    let (row, col) = (geo.lu_row, geo.lu_col);
    let cu = crate::ibc::CuGeom {
        x: col,
        y: row,
        size,
        pic_w: ibc.coded_w,
        pic_h: ibc.coded_h,
        ctb_log2: 6,
    };

    // Availability of a luma position for both the AMVP neighbors and the
    // block-vector source corners is the §6.4.1 z-scan decode-order test.
    let decoded = |x: usize, y: usize| -> bool {
        y < ibc.coded_h && is_block_decoded(y, x, row, col, 64, strides.w)
    };
    let motion_at = |x: usize, y: usize| -> Option<(i16, i16)> {
        crate::ibc::unpack_bv(ibc.bv_map[(y / 4) * ibc.mode_stride + x / 4])
    };
    let mvp = crate::ibc::amvp_predictors(col, row, size, &decoded, &motion_at);

    // Candidates: the two AMVP predictors (free to code), the blocks directly
    // left and above, and every source position whose content hashes equal this
    // CU's. The hash lookup is what finds a glyph repeated across the picture.
    let mut candidates: [(i16, i16); 4 + crate::ibc::MAX_CANDIDATES] =
        [(0, 0); 4 + crate::ibc::MAX_CANDIDATES];
    let mut count = 0usize;
    let push = |bv: (i16, i16), candidates: &mut [(i16, i16)], count: &mut usize| {
        if bv == (0, 0) || candidates[..*count].contains(&bv) || *count == candidates.len() {
            return;
        }
        candidates[*count] = bv;
        *count += 1;
    };
    for pred in mvp {
        push(pred, &mut candidates, &mut count);
    }
    push((-(size as i16), 0), &mut candidates, &mut count);
    push((0, -(size as i16)), &mut candidates, &mut count);
    // The current CU's own source hash was already computed when the table was
    // built, so the lookup is an index rather than a rehash.
    if let Some(hash) = ibc.hash.hash_at(size, col, row) {
        for &(mx, my) in ibc
            .hash
            .matches(size, hash)
            .iter()
            .rev()
            .take(crate::ibc::MAX_CANDIDATES)
        {
            push(
                (
                    (mx as i32 - col as i32) as i16,
                    (my as i32 - row as i32) as i16,
                ),
                &mut candidates,
                &mut count,
            );
        }
    }

    let mut best: Option<IbcCandidate> = None;
    for &bv in &candidates[..count] {
        let (bvx, bvy) = (i32::from(bv.0), i32::from(bv.1));
        if !crate::ibc::parity_ok(bvx, bvy, strides.sub_w, strides.sub_h) {
            continue;
        }
        let Some(area) = crate::ibc::source_area(&cu, bvx, bvy) else {
            continue;
        };
        if !decoded(area.x0, area.y0) || !decoded(area.x1, area.y1) {
            continue;
        }
        // Distortion alone already loses against the incumbent (the intra cost
        // on the first candidate): no rate can rescue it, so the block SSE
        // aborts as soon as it passes that bound.
        let limit = best.map(|b| b.cost).unwrap_or(bound);
        let sse = ibc_block_sse(yuv, rec, strides, row, col, size, bv, limit);
        if sse >= limit {
            continue;
        }
        // A residual-free copy is only lossless when it is exact.
        if par.lossless && sse != 0.0 {
            continue;
        }
        for (mvp_idx, pred) in mvp.iter().enumerate() {
            let mvd = crate::ibc::mvd_for(bv, *pred);
            let mut est = CabacEstimator::default();
            let mut trial_ctx = ctx.clone();
            let mut trial_ictx = IntraModeContexts::init_islice(0);
            write_ibc_syntax(
                Entropy {
                    enc: &mut est,
                    ctx: &mut trial_ctx,
                    ictx: &mut trial_ictx,
                },
                par.lossless,
                mvd,
                mvp_idx as u8,
            );
            let cost = sse + par.lambda * est.bits();
            if best.is_none_or(|b| cost < b.cost) {
                best = Some(IbcCandidate {
                    bv,
                    mvp_idx: mvp_idx as u8,
                    cost,
                });
            }
        }
    }
    best
}

/// Routes palette syntax to a CABAC sink with the normative context selection
/// of §9.3.4.2.1. `cu_qp_delta` reaches the same context set the transform path
/// uses, so a palette CU carrying escapes charges the quantization group's delta
/// exactly once, exactly like a CU carrying residual.
struct PaletteBridge<'a, W: CabacWriter> {
    enc: &'a mut W,
    ctx: &'a mut ContextSet,
    aq: &'a mut AqCtuState,
}

impl<W: CabacWriter> crate::palette::PaletteBitWriter for PaletteBridge<'_, W> {
    fn run_type_flag(&mut self, bin: u8) {
        self.enc
            .encode_bin(bin, &mut self.ctx.palette.run_type_flag);
    }

    fn transpose_flag(&mut self, bin: u8) {
        self.enc
            .encode_bin(bin, &mut self.ctx.palette.transpose_flag);
    }

    fn run_prefix_bin(&mut self, bin_idx: usize, copy_above: bool, bin: u8) {
        match crate::palette::run_prefix_ctx(bin_idx, copy_above) {
            Some(i) => self
                .enc
                .encode_bin(bin, &mut self.ctx.palette.run_prefix[i]),
            None => self.enc.encode_bypass(bin),
        }
    }

    fn run_prefix_index_bin(&mut self, palette_index: u32, bin: u8) {
        let i = crate::palette::index_run_prefix_ctx(palette_index);
        self.enc
            .encode_bin(bin, &mut self.ctx.palette.run_prefix[i]);
    }

    fn bypass(&mut self, bin: u8) {
        self.enc.encode_bypass(bin);
    }

    fn bypass_bits(&mut self, value: u32, n: u32) {
        for i in (0..n).rev() {
            self.enc.encode_bypass(((value >> i) & 1) as u8);
        }
    }

    fn escape_qp_syntax(&mut self) {
        // §7.3.8.13: delta_qp() is present whenever escapes are, including under
        // transquant bypass. chroma_qp_offset() would follow it, but the chroma
        // QP offset list is never enabled with the screen-content tools.
        debug_assert!(!self.aq.chroma.enabled);
        encode_cu_qp_delta(self.enc, self.ctx, self.aq);
    }
}

/// `cu_skip_flag` + `pred_mode_flag`, present in every CU of a P slice
/// (§7.3.8.5), for a CU that is not skipped. `cu_skip_flag`'s context
/// increment counts the skipped left and above neighbors, which the caller
/// keeps in [`ContextSet::skip_neighbors`]; IntraBC pictures have none.
#[inline]
fn encode_inter_mode_flags<W: CabacWriter>(
    enc: &mut W,
    ctx: &mut ContextSet,
    ibc: bool,
    inter: bool,
) {
    if !ibc {
        return;
    }
    enc.encode_bin(0, ctx.skip_ctx());
    // pred_mode_flag: 1 = MODE_INTRA, 0 = MODE_INTER (an IntraBC copy).
    enc.encode_bin(u8::from(!inter), &mut ctx.pred_mode_flag);
}

/// Write one CU's palette syntax: the coding_unit() header prefix followed by
/// palette_coding() (§7.3.8.13).
#[allow(clippy::too_many_arguments)]
fn write_palette_syntax<W: CabacWriter>(
    ent: Entropy<'_, W>,
    aq: &mut AqCtuState,
    cu: &crate::palette::PaletteCu,
    pcfg: &crate::palette::PaletteConfig,
    lossless: bool,
    ibc: bool,
    x0: usize,
    y0: usize,
    runs: &[crate::palette::PaletteRun],
) {
    let Entropy { enc, ctx, ictx } = ent;
    if lossless {
        enc.encode_bin(1, &mut ctx.cu_transquant_bypass_flag);
    }
    encode_inter_mode_flags(enc, ctx, ibc, false);
    enc.encode_bin(1, &mut ictx.palette_mode_flag);
    let mut bridge = PaletteBridge { enc, ctx, aq };
    crate::palette::write_palette_cu(&mut bridge, cu, pcfg, x0, y0, runs);
}

/// Per-CU palette parameters: the component Qp′ values escapes are scaled by,
/// plus the geometry the escape-presence test and reconstruction need.
fn palette_config(
    par: &CuParams,
    bit_depth: crate::fmt::BitDepth,
) -> crate::palette::PaletteConfig {
    let bd = bit_depth.bits();
    let qp_bd_offset = i32::from(bit_depth.qp_bd_offset());
    let qp_luma = i32::from(par.qp) + qp_bd_offset;
    let qp_chroma = i32::from(chroma_qp_for(par.qp, par.chroma, par.cqo)) + qp_bd_offset;
    crate::palette::PaletteConfig {
        num_comps: if par.chroma.is_monochrome() { 1 } else { 3 },
        chroma_idc: par.chroma.idc() as u8,
        sub_w: par.chroma.sub_w(),
        sub_h: par.chroma.sub_h(),
        bd_luma: bd,
        bd_chroma: bd,
        qp: [qp_luma, qp_chroma, qp_chroma],
        lossless: par.lossless,
    }
}

/// Code this CU, choosing between ordinary intra coding and the screen-content
/// modes — palette and IntraBC — by rate–distortion.
///
/// Intra is coded first, straight into the caller's sink: the expensive part of
/// `encode_cu` is the mode search, transform and RDOQ, so trial-encoding it and
/// then encoding it again when it wins doubled the cost of the picture. The
/// sink, contexts and QP state are snapshotted first and rolled back only if a
/// screen-content mode turns out cheaper. Every sink reports the same fractional
/// bit count, so the comparison is exactly the one a pair of trial encodes made.
///
/// Coding intra first also *bounds* the screen-content search: a candidate whose
/// distortion alone already exceeds the intra cost cannot win at any rate, so it
/// never reaches the (much more expensive) rate estimate.
#[allow(clippy::too_many_arguments)]
fn code_cu_with_screen_content<W: CabacWriter>(
    ent: Entropy<'_, W>,
    yuv: &Yuv,
    src: &CuSrcPlanes<'_>,
    rec: &mut CuRecPlanes<'_>,
    geo: &CuGeometry,
    par: &CuParams,
    strides: PlaneStrides,
    mode_map: &mut [u8],
    aq: &mut AqCtuState,
    scratch: &mut CompressionContext,
    ibc_ctx: Option<IbcCtx<'_>>,
    inter: Option<InterCtx<'_>>,
) {
    let Entropy { enc, ctx, ictx } = ent;

    // Video P or B picture, commit pass: code the CU the way its trial
    // decided.
    let slot = decision_slot(geo.lu_row, geo.lu_col, par.lu);
    if W::COMMIT
        && let Some(inter) = &inter
        && let Some((row, col, decision)) = scratch.decisions[slot]
        && (row, col) == (geo.lu_row, geo.lu_col)
    {
        match decision {
            CuDecision::Intra => {
                encode_cu(
                    Entropy { enc, ctx, ictx },
                    src,
                    rec,
                    geo,
                    par,
                    mode_map,
                    aq,
                    scratch,
                );
                return;
            }
            CuDecision::Inter(choice) => {
                if let Some(choice) = revalidate_inter(choice, geo, par.lu, strides, inter) {
                    let entry = commit_inter(
                        enc, ctx, src, rec, geo, par, strides, inter.pics, aq, scratch, choice,
                        false,
                    );
                    set_screen_content_cu_maps(mode_map, geo, par.lu, scratch);
                    scratch.last_cu_motion = Some(entry);
                    return;
                }
            }
        }
    }
    let remember = |scratch: &mut CompressionContext, decision: CuDecision| {
        if !W::COMMIT && inter.is_some() {
            scratch.decisions[slot] = Some((geo.lu_row, geo.lu_col, decision));
        }
    };

    // Video P or B picture: find the best inter coding first. If the best merge
    // candidate leaves no residual the CU is skipped on the spot, and the
    // motion and intra searches — by far the larger cost — never run.
    let inter_trial =
        inter.map(|inter| decide_inter(ctx, yuv, src, rec, geo, par, strides, &inter, aq, scratch));
    let commit = |enc: &mut W,
                  ctx: &mut ContextSet,
                  rec: &mut CuRecPlanes<'_>,
                  aq: &mut AqCtuState,
                  scratch: &mut CompressionContext,
                  mode_map: &mut [u8],
                  trial: InterTrial| {
        let pics = inter.expect("an inter trial implies a reference").pics;
        let entry = commit_inter(
            enc,
            ctx,
            src,
            rec,
            geo,
            par,
            strides,
            pics,
            aq,
            scratch,
            trial.choice,
            trial.prepared,
        );
        set_screen_content_cu_maps(mode_map, geo, par.lu, scratch);
        scratch.last_cu_motion = Some(entry);
    };
    // Likewise where the lookahead found that the previous picture predicts
    // every block under this CU well: intra prediction would not win there,
    // and an intra CU also robs its neighbors of a merge candidate.
    let intra_hopeless = inter.is_some_and(|inter| {
        inter.intra_hint.is_some_and(|hint| {
            !hint.any_at_least(
                geo.lu_row,
                geo.lu_col,
                par.lu,
                inter.shortcuts.intra_threshold,
            )
        })
    });
    if let Some(trial) = inter_trial
        && (trial.residual_free || intra_hopeless)
    {
        remember(scratch, CuDecision::Inter(trial.choice));
        commit(enc, ctx, rec, aq, scratch, mode_map, trial);
        return;
    }

    let snapshot = enc.snapshot();
    let bits_before = enc.coded_bits();
    let saved_ctx = ctx.clone();
    let saved_ictx = ictx.clone();
    let saved_aq = *aq;
    encode_cu(
        Entropy {
            enc: &mut *enc,
            ctx: &mut *ctx,
            ictx: &mut *ictx,
        },
        src,
        rec,
        geo,
        par,
        mode_map,
        aq,
        scratch,
    );
    let intra_cost = region_sse_plain(
        yuv, rec.y, rec.cb, rec.cr, strides, geo.lu_row, geo.lu_col, par.lu,
    ) + par.lambda * (enc.coded_bits() - bits_before);

    if let Some(trial) = inter_trial {
        // The screen-content tools are never combined with video.
        if trial.cost < intra_cost {
            remember(scratch, CuDecision::Inter(trial.choice));
            enc.rollback(snapshot);
            *ctx = saved_ctx;
            *ictx = saved_ictx;
            *aq = saved_aq;
            commit(enc, ctx, rec, aq, scratch, mode_map, trial);
        } else {
            remember(scratch, CuDecision::Intra);
        }
        return;
    }

    // Screen-content syntax would be written from the pre-intra context state,
    // so every rate estimate below starts from the saved contexts.
    let pcfg = palette_config(par, par.bit_depth);
    let block = crate::palette::SourceBlock {
        y: src.y,
        cb: src.cb,
        cr: src.cr,
        yw: src.src_yw,
        yh: geo.src_yh,
        cw: geo.src_cw,
        chh: geo.src_ch,
        x0: geo.lu_col,
        y0: geo.lu_row,
        size: par.lu,
    };

    let ibc_best = ibc_ctx
        .as_ref()
        .and_then(|ibc| ibc_search(&saved_ctx, yuv, rec, geo, par, strides, ibc, intra_cost));
    let mut best_cost = ibc_best.map(|c| c.cost).unwrap_or(intra_cost);

    // The color table does not depend on palette_transpose_flag, which only
    // permutes sample positions, so it is built once.
    let palette_available = par.scc
        && crate::palette::analyze_palette(
            &block,
            &scratch.palette_pred,
            &pcfg,
            &mut scratch.palette_colors,
            &mut scratch.palette_cand,
        );
    // palette_transpose_flag is always signaled 0. It exists to turn vertical
    // structure into long runs under the horizontal traverse scan, but
    // COPY_ABOVE already codes vertical repetition directly, so the transposed
    // candidate never won on any content measured — not even pure one-pixel
    // vertical stripes, where the row above is identical and the whole block
    // collapses into a single COPY_ABOVE run either way. Evaluating it cost a
    // second index assignment and rate estimate per CU for nothing.
    // `write_palette_cu` and `reconstruct` still implement the flag, so this is
    // a search decision, not a missing tool.
    // Lower bound on the palette rate: every signaled entry is coded as raw
    // sample values, one full-depth field per component. When λ times that
    // alone already loses, no index map can rescue the CU and the (per-sample)
    // index assignment is skipped outright.
    let signaled_entry_bits =
        (scratch.palette_cand.num_signaled * pcfg.num_comps) as f32 * f32::from(pcfg.bd_luma);
    let mut palette_wins = false;
    if palette_available
        && par.lambda * signaled_entry_bits < best_cost
        && crate::palette::assign_indices(&block, &pcfg, false, &mut scratch.palette_cand)
        // Distortion alone already loses: no rate estimate can rescue it.
        && scratch.palette_cand.sse < best_cost
    {
        // Planned once against the pre-intra contexts the CU would be written
        // from, so the trial and the committed write code the same runs.
        let rate_model = crate::palette::PaletteRateModel::new(&saved_ctx.palette);
        let base_rate = crate::palette::plan_runs(
            &scratch.palette_cand,
            &rate_model,
            &mut scratch.palette_runs,
        );
        // Lossy: let near-tolerance samples join a neighbouring run, then keep
        // the smoothed map only if the planned J says it pays as a whole.
        if !par.lossless {
            let cand = &mut *scratch.palette_cand;
            let base_indices = cand.indices;
            let base_sse = cand.sse;
            if crate::palette::smooth_indices(
                &block,
                &pcfg,
                par.lambda,
                crate::palette::SMOOTH_BITS_PER_RUN,
                cand,
            ) {
                let rate = crate::palette::plan_runs(cand, &rate_model, &mut scratch.palette_runs);
                if cand.sse + par.lambda * rate >= base_sse + par.lambda * base_rate {
                    cand.indices = base_indices;
                    cand.sse = base_sse;
                    crate::palette::plan_runs(cand, &rate_model, &mut scratch.palette_runs);
                }
            }
        }
        let mut est = CabacEstimator::default();
        let mut trial_ctx = saved_ctx.clone();
        let mut trial_ictx = saved_ictx.clone();
        let mut trial_aq = saved_aq;
        write_palette_syntax(
            Entropy {
                enc: &mut est,
                ctx: &mut trial_ctx,
                ictx: &mut trial_ictx,
            },
            &mut trial_aq,
            &scratch.palette_cand,
            &pcfg,
            par.lossless,
            par.ibc,
            geo.lu_col,
            geo.lu_row,
            &scratch.palette_runs,
        );
        let cost = scratch.palette_cand.sse + par.lambda * est.bits();
        if cost < best_cost {
            best_cost = cost;
            palette_wins = true;
        }
    }

    if best_cost >= intra_cost {
        // The intra CU is already in the bitstream.
        return;
    }
    enc.rollback(snapshot);
    *ctx = saved_ctx;
    *ictx = saved_ictx;
    *aq = saved_aq;

    if palette_wins {
        write_palette_syntax(
            Entropy { enc, ctx, ictx },
            aq,
            &scratch.palette_cand,
            &pcfg,
            par.lossless,
            par.ibc,
            geo.lu_col,
            geo.lu_row,
            &scratch.palette_runs,
        );
        let y_height = rec.y.len() / geo.yw_stride;
        let c_height = rec.cb.len().checked_div(geo.cw_stride).unwrap_or(0);
        crate::palette::reconstruct(
            &scratch.palette_cand,
            &pcfg,
            &mut crate::palette::ReconTarget {
                y: rec.y,
                cb: rec.cb,
                cr: rec.cr,
                y_stride: geo.yw_stride,
                c_stride: geo.cw_stride,
                y_height,
                c_height,
            },
            geo.lu_col,
            geo.lu_row,
        );
        set_screen_content_cu_maps(mode_map, geo, par.lu, scratch);
        // The predictor is slice state: only the pass that actually writes the
        // picture may advance it, or speculative trials would desynchronise it.
        if W::COMMIT {
            let best = &*scratch.palette_cand;
            scratch.palette_pred.update(
                best.palette_entries(),
                best.reuse_flags(),
                crate::palette::MAX_PREDICTOR_SIZE,
            );
        }
        return;
    }

    let candidate = ibc_best.expect("a winning cost implies a palette or IntraBC candidate");
    let ibc = ibc_ctx.as_ref().expect("IntraBC context");
    let mvp = amvp_for_cu(geo, par.lu, strides, ibc);
    let mvd = crate::ibc::mvd_for(candidate.bv, mvp[candidate.mvp_idx as usize]);
    write_ibc_syntax(
        Entropy { enc, ctx, ictx },
        par.lossless,
        mvd,
        candidate.mvp_idx,
    );
    ibc_reconstruct(rec, strides, geo.lu_row, geo.lu_col, par.lu, candidate.bv);
    set_screen_content_cu_maps(mode_map, geo, par.lu, scratch);
    scratch.last_cu_bv = Some(candidate.bv);
}

/// Bookkeeping shared by the palette and IntraBC commits: §8.4.2 gives both
/// kinds of CU INTRA_DC for a neighbor's MPM derivation, and neither has any
/// transform edge beyond its own boundary.
fn set_screen_content_cu_maps(
    mode_map: &mut [u8],
    geo: &CuGeometry,
    size: usize,
    scratch: &mut CompressionContext,
) {
    const DC: u8 = 1;
    for br in 0..(size / 4) {
        let row = (geo.lu_row / 4 + br) * geo.mode_stride + geo.lu_col / 4;
        mode_map[row..row + size / 4].fill(DC);
    }
    scratch.last_tu_layout = TuLayout::Unsplit;
}

/// AMVP predictors for the CU at `geo`, read off the published motion field.
fn amvp_for_cu(
    geo: &CuGeometry,
    size: usize,
    strides: PlaneStrides,
    ibc: &IbcCtx<'_>,
) -> [(i16, i16); 2] {
    let decoded = |x: usize, y: usize| -> bool {
        y < ibc.coded_h && is_block_decoded(y, x, geo.lu_row, geo.lu_col, 64, strides.w)
    };
    let motion_at = |x: usize, y: usize| -> Option<(i16, i16)> {
        crate::ibc::unpack_bv(ibc.bv_map[(y / 4) * ibc.mode_stride + x / 4])
    };
    crate::ibc::amvp_predictors(geo.lu_col, geo.lu_row, size, &decoded, &motion_at)
}

/// Extract an N×N block into reusable storage. Rows that lie fully inside the
/// source are copied as slices; only the right/bottom edge needs scalar clamping.
#[inline]
fn extract_block_n_into<const N: usize>(
    plane: &[u16],
    src_w: usize,
    src_h: usize,
    row: usize,
    col: usize,
    out: &mut [u16],
) {
    debug_assert!(out.len() >= N * N);
    for (r, dst) in out[..N * N].as_chunks_mut::<N>().0.iter_mut().enumerate() {
        let src_row = (row + r).min(src_h - 1);
        let available = src_w.saturating_sub(col).min(N);
        if available != 0 {
            let start = src_row * src_w + col.min(src_w - 1);
            dst[..available].copy_from_slice(&plane[start..start + available]);
            let last = dst[available - 1];
            dst[available..].fill(last);
        } else {
            dst.fill(plane[src_row * src_w + src_w - 1]);
        }
    }
}

/// Runtime-sized variant used by chroma TBs.
#[inline]
fn extract_block_dyn_into(
    plane: &[u16],
    src_w: usize,
    src_h: usize,
    row: usize,
    col: usize,
    n: usize,
    out: &mut [u16],
) {
    debug_assert!(out.len() >= n * n);
    for (r, dst) in out[..n * n].chunks_exact_mut(n).enumerate() {
        let src_row = (row + r).min(src_h - 1);
        let available = src_w.saturating_sub(col).min(n);
        if available != 0 {
            let start = src_row * src_w + col.min(src_w - 1);
            dst[..available].copy_from_slice(&plane[start..start + available]);
            let last = dst[available - 1];
            dst[available..].fill(last);
        } else {
            dst.fill(plane[src_row * src_w + src_w - 1]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn luma_only_yuv(w: usize, h: usize, y: Vec<u16>) -> Yuv {
        Yuv {
            y,
            cb: vec![128; (w / 2) * (h / 2)],
            cr: vec![128; (w / 2) * (h / 2)],
            width: w as u32,
            height: h as u32,
            display_w: w as u32,
            display_h: h as u32,
            chroma: crate::fmt::ChromaFormat::Yuv420,
            bit_depth: crate::fmt::BitDepth::Eight,
        }
    }

    #[test]
    fn empty_residual_uses_prediction_and_clears_cross_component_input() {
        let mut scratch = CompressionContext::new();
        for n in [4, 8, 16, 32] {
            for i in 0..n * n {
                scratch.orig[i] = (i * 19 % 256) as u16;
                scratch.pred[i] = (i * 37 % 256) as u16;
            }
            // Exercise both paths with zero levels and stale reconstruction
            // buffers from the preceding trial.
            let full = scratch.luma_trial_distortion(n, 23, 8, 255, true);
            scratch.reconstructed.fill(17);
            scratch.inverse.fill(81);
            let empty = scratch.luma_trial_distortion(n, 23, 8, 255, false);
            assert_eq!(empty.to_bits(), full.to_bits());
            scratch.inverse_residual(n, 23, 8, true, false);
            assert!(scratch.inverse[..n * n].iter().all(|&v| v == 0));
            assert!(scratch.inverse[n * n..].iter().all(|&v| v == 81));
        }
    }

    #[test]
    fn screen_like_accepts_ui_and_rejects_photographic_noise() {
        let (w, h) = (128usize, 96usize);
        // Flat panels with one-pixel dark strokes: a crude UI/text raster.
        let ui: Vec<u16> = (0..w * h)
            .map(|i| {
                let (r, c) = (i / w, i % w);
                if (r % 12 == 5 && c % 40 < 30) || (c % 9 == 4 && r % 12 < 9) {
                    30
                } else if c < 64 {
                    235
                } else {
                    200
                }
            })
            .collect();
        assert!(screen_like(&luma_only_yuv(w, h, ui)));

        // A smooth ramp with deterministic sensor-like noise.
        let mut state = 0x2545_f491u32;
        let photo: Vec<u16> = (0..w * h)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                ((i % w) as u32 + (i / w) as u32 + state % 24) as u16
            })
            .collect();
        assert!(!screen_like(&luma_only_yuv(w, h, photo)));
    }

    #[test]
    fn transform_skip_flag_is_coded_only_for_4x4_tbs_when_enabled() {
        let mut coeffs = [0i16; 64];
        coeffs[0] = 3;
        coeffs[5] = -1;
        let bits = |enabled: bool, log2: u32| {
            let mut ctx = ContextSet::init_islice(22);
            ctx.transform_skip_enabled = enabled;
            let n = 1usize << (2 * log2);
            estimate_residual_bits(&mut ctx, &coeffs[..n], log2, true, 0, true)
        };
        assert!(bits(true, 2) > bits(false, 2));
        assert_eq!(bits(true, 3), bits(false, 3));
        assert!(!transform_skip_enabled(TRANSFORM_SKIP_MAX_QP, true));
        assert!(!transform_skip_enabled(TRANSFORM_SKIP_MAX_QP + 1, false));
        assert!(transform_skip_enabled(TRANSFORM_SKIP_MAX_QP, false));
    }

    #[test]
    fn cu_qp_delta_uses_truncated_unary_and_sign_bypass() {
        #[derive(Default)]
        struct Trace {
            regular: Vec<u8>,
            bypass: Vec<u8>,
        }
        impl CabacWriter for Trace {
            // Tracing sink: syntax is written once and never rolled back.
            type Snapshot = ();
            fn snapshot(&self) {}
            fn rollback(&mut self, _snapshot: ()) {}
            fn coded_bits(&self) -> f32 {
                0.0
            }

            fn encode_bin(&mut self, bin_val: u8, ctx: &mut crate::cabac::engine::CtxModel) {
                self.regular.push(bin_val);
                ctx.update(bin_val);
            }
            fn encode_bypass(&mut self, bin_val: u8) {
                self.bypass.push(bin_val);
            }
        }

        let mut trace = Trace::default();
        let mut ctx = ContextSet::init_islice(38);
        let mut aq = AqCtuState {
            enabled: true,
            predictor: 38,
            target: 35,
            coded: false,
            chroma: ChromaQpAdj::default(),
        };
        encode_cu_qp_delta(&mut trace, &mut ctx, &mut aq);
        assert_eq!(trace.regular, [1, 1, 1, 0]);
        assert_eq!(trace.bypass, [1]);
        assert!(aq.coded);
    }

    #[test]
    fn shared_chroma_codes_qp_delta_at_first_luma_leaf() {
        struct Trace {
            qp_context: *const crate::cabac::engine::CtxModel,
            regular_bins: usize,
            qp_bin_at: Option<usize>,
        }
        impl CabacWriter for Trace {
            // Tracing sink: syntax is written once and never rolled back.
            type Snapshot = ();
            fn snapshot(&self) {}
            fn rollback(&mut self, _snapshot: ()) {}
            fn coded_bits(&self) -> f32 {
                0.0
            }

            fn encode_bin(&mut self, bin_val: u8, ctx: &mut crate::cabac::engine::CtxModel) {
                if std::ptr::eq(ctx, self.qp_context) && self.qp_bin_at.is_none() {
                    self.qp_bin_at = Some(self.regular_bins);
                }
                self.regular_bins += 1;
                ctx.update(bin_val);
            }
            fn encode_bypass(&mut self, _bin_val: u8) {}
        }

        let mut ctx = ContextSet::init_islice(38);
        let mut trace = Trace {
            qp_context: std::ptr::addr_of!(ctx.cu_qp_delta_abs[0]),
            regular_bins: 0,
            qp_bin_at: None,
        };
        let mut scratch = CompressionContext::new();
        scratch.chroma_tbs[0].cb_nz = true;
        scratch.chroma_tbs[0].cb_zz[0] = 1;
        let mut aq = AqCtuState {
            enabled: true,
            predictor: 38,
            target: 35,
            coded: false,
            chroma: ChromaQpAdj::default(),
        };

        encode_split_transform_tree(
            &mut trace,
            &mut ctx,
            &scratch,
            8,
            crate::fmt::ChromaFormat::Yuv420,
            true,
            true,
            false,
            &mut aq,
        );

        // root cbf_cb, root cbf_cr, then the first child's cbf_luma. The QP
        // delta must immediately follow, before any residual syntax.
        assert_eq!(trace.qp_bin_at, Some(3));
        assert!(aq.coded);
    }

    #[test]
    fn intra_candidate_list_keeps_best_costs_sorted() {
        let mut candidates = [IntraModeCandidate {
            mode: u8::MAX,
            cost: f32::MAX,
        }; 3];
        update_intra_candidate(&mut candidates, 10, 10.0);
        update_intra_candidate(&mut candidates, 20, 4.0);
        update_intra_candidate(&mut candidates, 30, 7.0);
        update_intra_candidate(&mut candidates, 40, 12.0);
        update_intra_candidate(&mut candidates, 50, 5.0);

        assert_eq!(candidates.map(|candidate| candidate.mode), [20, 50, 30]);
        assert!(
            candidates
                .array_windows::<2>()
                .all(|pair| pair[0].cost <= pair[1].cost)
        );
    }

    #[test]
    fn intra_shortlist_preserves_visit_order_across_ties() {
        // Shift a tied pair down together, then tie at the cutoff.
        let mut list = [IntraModeCandidate {
            mode: 0,
            cost: f32::MAX,
        }; 4];
        for (mode, cost) in [
            (10, 2.0),
            (6, 2.0),
            (22, 1.0),
            (14, 3.0),
            (5, 1.0),
            (2, 2.0),
        ] {
            update_intra_candidate(&mut list, mode, cost);
        }
        assert_eq!(list.map(|entry| entry.mode), [22, 5, 10, 6]);
    }

    #[test]
    fn full_rdo_candidate_budget_is_bounded() {
        let close = [
            IntraModeCandidate {
                mode: 0,
                cost: 100.0,
            },
            IntraModeCandidate {
                mode: 1,
                cost: 105.0,
            },
            IntraModeCandidate {
                mode: 2,
                cost: 115.0,
            },
            IntraModeCandidate {
                mode: 3,
                cost: 150.0,
            },
        ];
        assert_eq!(full_rdo_candidate_count(&close, 8), 3);
        assert_eq!(full_rdo_candidate_count(&close, 16), 2);

        let separated = [
            IntraModeCandidate {
                mode: 0,
                cost: 100.0,
            },
            IntraModeCandidate {
                mode: 1,
                cost: 130.0,
            },
            IntraModeCandidate {
                mode: 2,
                cost: 140.0,
            },
        ];
        assert_eq!(full_rdo_candidate_count(&separated, 8), 2);
    }

    #[test]
    fn cu_depth_map_drives_split_context() {
        let stride = 8;
        let mut depths = [0u8; 64];
        fill_cu_depth(&mut depths, 0, 0, 32, 1, stride);
        assert!(depths[..4].iter().all(|&depth| depth == 1));

        fill_cu_depth(&mut depths, 0, 0, 16, 2, stride);
        assert_eq!(split_cu_context(&depths, 0, 16, 1, stride), 1);
        assert_eq!(split_cu_context(&depths, 16, 0, 1, stride), 1);
    }

    #[test]
    fn deblock_map_contains_cu_and_selected_tu_edges() {
        let stride = 16;
        let mut v = vec![0u8; stride * stride];
        let mut h = v.clone();
        mark_deblock_edges(
            &mut v,
            &mut h,
            stride,
            8,
            8,
            16,
            TuLayout::Split,
            &[false; 85],
        );
        // Intra CU and TU edges all carry boundary strength 2.
        assert_eq!(v[(8 / 4) * stride + 8 / 4], 2);
        assert_eq!(h[(8 / 4) * stride + 8 / 4], 2);
        assert_eq!(v[(8 / 4) * stride + 16 / 4], 2);
        assert_eq!(h[(16 / 4) * stride + 8 / 4], 2);
        assert_eq!(v[(8 / 4) * stride + 12 / 4], 0);
    }

    #[test]
    fn deblocking_reduces_actual_reconstruction_sse() {
        let (w, h) = (64usize, 64usize);
        let mut y = vec![0u16; w * h];
        for row in 0..h {
            for col in 0..w {
                // Smooth content with a weak diagonal component makes quantized
                // transform-boundary discontinuities measurable without giving
                // the filter an artificial step edge to erase.
                y[row * w + col] = (48 + (3 * col + 2 * row) / 2).min(255) as u16;
            }
        }
        let yuv = Yuv {
            y: y.clone(),
            cb: vec![128; (w / 2) * (h / 2)],
            cr: vec![128; (w / 2) * (h / 2)],
            width: w as u32,
            height: h as u32,
            display_w: w as u32,
            display_h: h as u32,
            chroma: crate::fmt::ChromaFormat::Yuv420,
            bit_depth: crate::fmt::BitDepth::Eight,
        };
        let pool = crate::pool::ThreadPool::new(0);
        let output = encode_region_substreams(
            &yuv,
            w as u32,
            h as u32,
            38,
            false,
            false,
            1,
            true,
            &pool,
            true,
            crate::Speed::Fast,
            None,
            0,
            false,
            false,
            false,
            true,
            PictureTools::default(),
            None,
            None,
            None,
        );
        let sse = |rec: &[u16]| -> u64 {
            y.iter()
                .zip(rec)
                .map(|(&a, &b)| {
                    let d = i64::from(a) - i64::from(b);
                    (d * d) as u64
                })
                .sum()
        };
        let before = sse(&output.unfiltered_y);
        let after = sse(&output.y);
        assert!(
            after < before,
            "deblock SSE did not improve: {before} -> {after}"
        );
    }

    #[test]
    fn split_444_chroma_at_picture_bottom_does_not_overrun() {
        let (w, h) = (64usize, 64usize);
        let mut seed = 0x9e37_79b9u32;
        let mut plane = || {
            (0..w * h)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 24) as u16
                })
                .collect::<Vec<_>>()
        };
        let yuv = Yuv {
            y: plane(),
            cb: plane(),
            cr: plane(),
            width: w as u32,
            height: h as u32,
            display_w: w as u32,
            display_h: h as u32,
            chroma: crate::fmt::ChromaFormat::Yuv444,
            bit_depth: crate::fmt::BitDepth::Eight,
        };
        let pool = crate::pool::ThreadPool::new(0);
        let output = encode_region_substreams(
            &yuv,
            w as u32,
            h as u32,
            30,
            false,
            false,
            1,
            true,
            &pool,
            true,
            crate::Speed::Fast,
            None,
            0,
            false,
            false,
            false,
            true,
            PictureTools::default(),
            None,
            None,
            None,
        );
        assert_eq!(output.cb.len(), w * h);
        assert_eq!(output.cr.len(), w * h);
    }

    #[test]
    fn luma_mode_bin_estimate_matches_mpm_binarization() {
        let mpm = [0, 1, 26];
        assert_eq!(estimated_luma_mode_bins(0, &mpm), 2);
        assert_eq!(estimated_luma_mode_bins(1, &mpm), 3);
        assert_eq!(estimated_luma_mode_bins(26, &mpm), 3);
        assert_eq!(estimated_luma_mode_bins(17, &mpm), 6);
    }

    #[test]
    fn chroma_candidates_replace_the_dm_duplicate() {
        let modes = chroma_mode_candidates(26, crate::fmt::ChromaFormat::Yuv444);
        assert_eq!(
            modes.map(|candidate| candidate.pred_mode),
            [0, 34, 10, 1, 26]
        );
        assert_eq!(modes.map(|candidate| candidate.syntax_idx), [0, 1, 2, 3, 4]);

        let mapped = chroma_mode_candidates(26, crate::fmt::ChromaFormat::Yuv422);
        assert_eq!(mapped[1].pred_mode, MODE_422_MAP[34]);
        assert_eq!(mapped[4].pred_mode, MODE_422_MAP[26]);
        for i in 0..mapped.len() {
            for j in i + 1..mapped.len() {
                assert_ne!(mapped[i].pred_mode, mapped[j].pred_mode);
            }
        }
    }

    #[test]
    fn chroma_mode_bin_estimate_matches_binarization() {
        assert_eq!(estimated_chroma_mode_bins(CHROMA_DM_SYNTAX_IDX), 1);
        for syntax_idx in 0..CHROMA_DM_SYNTAX_IDX {
            assert_eq!(estimated_chroma_mode_bins(syntax_idx), 3);
        }
    }

    #[test]
    fn chroma_mode_binarization_uses_dm_flag_then_two_bypass_bits() {
        #[derive(Default)]
        struct Recorder {
            regular: Vec<u8>,
            bypass: Vec<u8>,
        }
        impl CabacWriter for Recorder {
            // Tracing sink: syntax is written once and never rolled back.
            type Snapshot = ();
            fn snapshot(&self) {}
            fn rollback(&mut self, _snapshot: ()) {}
            fn coded_bits(&self) -> f32 {
                0.0
            }

            fn encode_bin(&mut self, bin_val: u8, ctx: &mut crate::cabac::engine::CtxModel) {
                self.regular.push(bin_val);
                let _ = ctx.estimate_and_update(bin_val);
            }

            fn encode_bypass(&mut self, bin_val: u8) {
                self.bypass.push(bin_val);
            }
        }

        let mut ictx = IntraModeContexts::init_islice(26);
        let mut dm = Recorder::default();
        encode_chroma_mode(&mut dm, &mut ictx, CHROMA_DM_SYNTAX_IDX);
        assert_eq!(dm.regular, [0]);
        assert!(dm.bypass.is_empty());

        let mut ictx = IntraModeContexts::init_islice(26);
        let mut explicit = Recorder::default();
        encode_chroma_mode(&mut explicit, &mut ictx, 2);
        assert_eq!(explicit.regular, [1]);
        assert_eq!(explicit.bypass, [1, 0]);
    }

    #[test]
    fn chroma_full_rdo_is_only_expanded_for_close_proxy_modes() {
        let make = |first: f32, second: f32| {
            let mut candidates = [ChromaModeCandidate {
                pred_mode: 0,
                syntax_idx: 0,
                cost: f32::MAX,
            }; 5];
            candidates[0].cost = first;
            candidates[1].cost = second;
            candidates
        };

        assert_eq!(
            full_rdo_chroma_count(&make(100.0, 102.0), crate::fmt::ChromaFormat::Yuv420),
            2
        );
        assert_eq!(
            full_rdo_chroma_count(&make(100.0, 104.0), crate::fmt::ChromaFormat::Yuv420),
            1
        );
        assert_eq!(
            full_rdo_chroma_count(&make(100.0, 107.0), crate::fmt::ChromaFormat::Yuv444),
            2
        );
        assert_eq!(
            full_rdo_chroma_count(&make(100.0, 109.0), crate::fmt::ChromaFormat::Yuv444),
            1
        );
    }

    #[test]
    fn chroma_lambda_tracks_the_420_qp_mapping() {
        // With the default pps chroma offset of −3, QpC sits below QpY even
        // before the 4:2:0 table compression, so every scale is 2^(−delta/3)
        // for the resulting delta.

        // qp_y 29 → qPi 26 → QpC 26, delta 3.
        assert_eq!(
            chroma_lambda_scale(29, crate::fmt::ChromaFormat::Yuv420, -3),
            0.5
        );
        // qp_y 43 → qPi 40 → QpC 36 (Table 8-22), delta 7.
        assert_eq!(
            chroma_lambda_scale(43, crate::fmt::ChromaFormat::Yuv420, -3),
            2f32.powf(-7.0 / 3.0)
        );
        // qp_y 51 → qPi 48 → QpC 42, delta 9.
        assert_eq!(
            chroma_lambda_scale(51, crate::fmt::ChromaFormat::Yuv420, -3),
            0.125
        );
        // 4:4:4 has no table: qp_y 43 → QpC 40, delta 3.
        assert_eq!(
            chroma_lambda_scale(43, crate::fmt::ChromaFormat::Yuv444, -3),
            0.5
        );
    }

    #[test]
    fn chroma_qp_offset_follows_the_coded_format_not_the_analysis_copy() {
        use crate::fmt::ChromaFormat;
        // A textured luma-only copy, as the grid path analyses it.
        let (w, h) = (64usize, 64usize);
        let y = (0..w * h).map(|i| ((i * 37) % 256) as u16).collect();
        let luma = luma_only_yuv(w, h, y);
        assert_eq!(
            adaptive_chroma_qp_offset(&luma, ChromaFormat::Yuv444, false),
            3
        );
        assert_eq!(
            adaptive_chroma_qp_offset(&luma, ChromaFormat::Yuv420, false),
            -2
        );
        assert_eq!(
            adaptive_chroma_qp_offset(&luma, ChromaFormat::Yuv422, false),
            -2
        );
        assert_eq!(
            adaptive_chroma_qp_offset(&luma, ChromaFormat::Yuv444, true),
            0
        );
    }

    /// An IntraBC CU must spend exactly the P-slice header the intra path does
    /// (`cu_skip_flag` then `pred_mode_flag`) before diverging on
    /// `pred_mode_flag`'s value; if the two paths spend different numbers of
    /// bins the decoder desynchronises at the first copied block.
    #[test]
    fn intra_and_intrabc_cus_share_the_p_slice_header_prefix() {
        let mut ctx_intra = ContextSet::init_pslice_ext(26, false);
        let mut ctx_ibc = ctx_intra.clone();
        let mut intra = CabacEstimator::default();
        let mut ibc = CabacEstimator::default();
        encode_inter_mode_flags(&mut intra, &mut ctx_intra, true, false);
        encode_inter_mode_flags(&mut ibc, &mut ctx_ibc, true, true);
        // Same two bins, same contexts, only pred_mode_flag's value differs.
        let state = |m: &crate::cabac::engine::CtxModel| (m.p_state_idx(), m.val_mps());
        assert_ne!(
            state(&ctx_intra.pred_mode_flag),
            state(&ctx_ibc.pred_mode_flag),
            "the two paths must drive pred_mode_flag to opposite symbols"
        );
        assert_eq!(
            ctx_intra.cu_skip_flag[0].p_state_idx(),
            ctx_ibc.cu_skip_flag[0].p_state_idx()
        );
        assert!(intra.bits() > 0.0 && ibc.bits() > 0.0);
    }

    /// `abs_mvd_minus2` is Exp-Golomb order 1 in bypass bins. Replay the
    /// decoder's `decode_eg1_bypass` over the written bins.
    #[test]
    fn mvd_remainder_uses_exp_golomb_order_one() {
        struct Bins(Vec<u8>);
        impl CabacWriter for Bins {
            // Tracing sink: syntax is written once and never rolled back.
            type Snapshot = ();
            fn snapshot(&self) {}
            fn rollback(&mut self, _snapshot: ()) {}
            fn coded_bits(&self) -> f32 {
                0.0
            }

            fn encode_bin(&mut self, bin: u8, _ctx: &mut crate::cabac::engine::CtxModel) {
                self.0.push(bin);
            }
            fn encode_bypass(&mut self, bin: u8) {
                self.0.push(bin);
            }
        }
        for value in 0..512u32 {
            let mut sink = Bins(Vec::new());
            encode_eg_k_bypass(&mut sink, value, 1);
            let mut pos = 0usize;
            let mut next = || {
                let b = sink.0.get(pos).copied().unwrap_or(0);
                pos += 1;
                b
            };
            let mut lead = 0u32;
            while next() != 0 {
                lead += 1;
            }
            let total = lead + 1;
            let mut decoded = 0u32;
            for _ in 0..total {
                decoded = (decoded << 1) | u32::from(next());
            }
            let decoded = decoded + (1u32 << total) - 2;
            assert_eq!(decoded, value, "EG1 round-trip for {value}");
        }
    }

    /// A copied CU's edges take their strength from what sits across them; an
    /// intra neighbor keeps strength 2, an identically-displaced copy keeps 0.
    #[test]
    fn intrabc_edges_take_strength_from_the_neighboring_block() {
        let stride = 16usize;
        let mut bv_map = vec![crate::ibc::BV_INTRA; stride * stride];
        // Left of the CU at (8,8): another copy with the same block vector.
        for gy in 2..4 {
            bv_map[gy * stride + 1] = crate::ibc::pack_bv(-16, 0);
        }
        // Above the CU: an intra block (left as BV_INTRA).
        let mut v = vec![0u8; stride * stride];
        let mut h = vec![0u8; stride * stride];
        mark_ibc_edges(&mut v, &mut h, &bv_map, stride, 8, 8, 8, (-16, 0));
        assert_eq!(v[2 * stride + 2], 0, "same block vector on both sides");
        assert_eq!(h[2 * stride + 2], 2, "intra block above");

        // A different block vector on the left is boundary strength 1.
        let mut v = vec![0u8; stride * stride];
        let mut h = vec![0u8; stride * stride];
        mark_ibc_edges(&mut v, &mut h, &bv_map, stride, 8, 8, 8, (-24, 0));
        assert_eq!(v[2 * stride + 2], 1);
    }

    #[test]
    fn screen_content_advertises_the_screen_extended_profile() {
        let mut ptl = BitWriter::new();
        write_profile_tier_level(
            &mut ptl,
            93,
            crate::fmt::ChromaFormat::Yuv444,
            crate::fmt::BitDepth::Eight,
            false,
            true,
            false,
        );
        let ptl = ptl.finish();
        assert_eq!(ptl[0] & 0x1f, 9, "general_profile_idc = Screen-Extended");
        // general_profile_compatibility_flag[9] is bit 9 of the 32-bit field,
        // written MSB-first immediately after the profile_idc byte.
        let compat = u32::from_be_bytes([ptl[1], ptl[2], ptl[3], ptl[4]]);
        assert_eq!(compat, 1 << (31 - 9));
    }

    #[test]
    fn sps_carries_the_scc_extension_only_when_requested() {
        let plain = build_sps(
            64,
            64,
            crate::fmt::ChromaFormat::Yuv420,
            crate::fmt::BitDepth::Eight,
            None,
            false,
            false,
            false,
            true,
            PictureTools::default(),
        );
        let scc = build_sps(
            64,
            64,
            crate::fmt::ChromaFormat::Yuv420,
            crate::fmt::BitDepth::Eight,
            None,
            true,
            false,
            false,
            true,
            PictureTools::default(),
        );
        // 8-bit 4:2:0 lossy needs no range extension, so the SCC stream is the
        // only one carrying an sps_extension at all.
        assert!(scc.data.len() > plain.data.len());
    }

    /// The palette CU's `palette_mode_flag` must sit between
    /// `cu_transquant_bypass_flag` and the palette payload, and the intra path
    /// must spend the same flag with value 0 — otherwise the two paths disagree
    /// on how many bins precede the CU body and the decoder desynchronises.
    #[test]
    fn palette_and_intra_cus_spend_the_same_header_prefix() {
        let mut cu = crate::palette::PaletteCu::new();
        cu.size = 8;
        cu.num_comps = 1;
        cu.palette_size = 1;
        cu.palette[0] = [128, 0, 0];
        cu.pred_size = 0;
        cu.num_signaled = 1;
        cu.escape_present = false;
        let pcfg = crate::palette::PaletteConfig {
            num_comps: 1,
            chroma_idc: 0,
            sub_w: 1,
            sub_h: 1,
            bd_luma: 8,
            bd_chroma: 8,
            qp: [26, 26, 26],
            lossless: false,
        };
        let mut ictx = IntraModeContexts::init_islice(26);
        let before = ictx.palette_mode_flag;
        let mut ctx = ContextSet::init_islice(26);
        let mut aq = AqCtuState {
            enabled: false,
            predictor: 26,
            target: 26,
            coded: false,
            chroma: ChromaQpAdj::default(),
        };
        let mut est = CabacEstimator::default();
        let runs = Vec::new();
        write_palette_syntax(
            Entropy {
                enc: &mut est,
                ctx: &mut ctx,
                ictx: &mut ictx,
            },
            &mut aq,
            &cu,
            &pcfg,
            false,
            false,
            0,
            0,
            &runs,
        );
        // One context-coded palette_mode_flag = 1 was spent, and the palette is
        // a single signaled entry, so the payload is tiny but non-empty.
        assert_ne!(ictx.palette_mode_flag.p_state_idx(), before.p_state_idx());
        assert!(est.bits() > 0.0);
    }

    #[test]
    fn palette_predictor_reset_matches_a_fresh_slice() {
        let mut predictor = crate::palette::PalettePredictor::default();
        predictor.reset(3);
        assert_eq!(predictor.size(), 0);
        predictor.update(&[[1, 2, 3]], &[], crate::palette::MAX_PREDICTOR_SIZE);
        assert_eq!(predictor.size(), 1);
        predictor.reset(3);
        assert_eq!(predictor.size(), 0, "a new slice segment starts empty");
    }

    #[test]
    fn video_uses_monochrome_and_422_range_extension_profiles() {
        use crate::fmt::{BitDepth, ChromaFormat};

        for (chroma, depth, constraints) in [
            (ChromaFormat::Monochrome, BitDepth::Eight, [0xbf, 0xc8]),
            (ChromaFormat::Monochrome, BitDepth::Ten, [0xbd, 0xc8]),
            (ChromaFormat::Yuv422, BitDepth::Eight, [0xbd, 0x08]),
        ] {
            let mut bw = BitWriter::new();
            write_profile_tier_level_seq(&mut bw, 120, chroma, depth, false, false, false, true);
            let profile = bw.finish();
            assert_eq!(profile[0] & 0x1f, 4);
            assert_eq!(profile[5..7], constraints);
        }
    }

    #[test]
    fn lossless_profile_enables_rext() {
        let mut lossy = BitWriter::new();
        write_profile_tier_level(
            &mut lossy,
            93,
            crate::fmt::ChromaFormat::Yuv420,
            crate::fmt::BitDepth::Eight,
            false,
            false,
            false,
        );
        let lossy = lossy.finish();
        assert_eq!(lossy[0] & 0x1f, 3);

        let mut lossless = BitWriter::new();
        write_profile_tier_level(
            &mut lossless,
            93,
            crate::fmt::ChromaFormat::Yuv420,
            crate::fmt::BitDepth::Eight,
            true,
            false,
            false,
        );
        let lossless = lossless.finish();
        assert_eq!(lossless[0] & 0x1f, 4);
        // General RExt tools force the 4:4:4 constraint profile in HM: do not
        // claim max-4:2:2, max-4:2:0 or monochrome merely because the source is
        // 4:2:0. The intra constraint remains set.
        assert_eq!(lossless[5] & 0x01, 0); // max_422chroma_constraint_flag
        assert_eq!(lossless[6] & 0xc0, 0); // max_420 + max_monochrome
        assert_ne!(lossless[6] & 0x20, 0); // intra_constraint_flag
    }

    #[test]
    fn lossless_range_extension_sets_only_implicit_rdpcm() {
        let mut enabled = BitWriter::new();
        write_sps_range_extension(&mut enabled, true, false, false, false);
        assert_eq!(enabled.finish().as_slice(), &[0x20, 0x00]);

        let mut disabled = BitWriter::new();
        write_sps_range_extension(&mut disabled, false, false, false, false);
        assert_eq!(disabled.finish().as_slice(), &[0x00, 0x00]);

        // transform_skip_rotation_enabled_flag and
        // transform_skip_context_enabled_flag are the first two bits.
        let mut ts_tools = BitWriter::new();
        write_sps_range_extension(&mut ts_tools, false, false, true, true);
        assert_eq!(ts_tools.finish().as_slice(), &[0xC0, 0x00]);
    }

    #[test]
    fn rext_residual_tools_follow_profile_and_decoder_support() {
        use crate::fmt::ChromaFormat::{Yuv420, Yuv444};
        let off = (false, false, false);
        // Main-profile streams never pick up a 4:4:4-family tool.
        assert_eq!(rext_residual_tools(Yuv420, false, true, false, true), off);
        assert_eq!(rext_residual_tools(Yuv420, true, false, false, false), off);
        // Lossy 4:4:4 with transform skip: all three.
        assert_eq!(
            rext_residual_tools(Yuv444, false, true, false, true),
            (true, true, true)
        );
        // Lossy 4:4:4 without transform skip: nothing to apply them to.
        assert_eq!(rext_residual_tools(Yuv444, false, false, false, false), off);
        // Lossless 4:4:4: the single context by default on photographic
        // pictures only; the bypass rotation only with the implicit-RDPCM
        // opt-in (ffmpeg does not rotate bypass TBs), where the context then
        // helps every picture; never the lossy RDPCM form.
        assert_eq!(
            rext_residual_tools(Yuv444, true, false, false, false),
            (true, false, false)
        );
        assert_eq!(rext_residual_tools(Yuv444, true, false, false, true), off);
        assert_eq!(
            rext_residual_tools(Yuv444, true, false, true, true),
            (true, true, false)
        );
        // The opt-in switches a 4:2:0 lossless stream to the 4:4:4 profile
        // family, so the tools follow it there too.
        assert_eq!(
            rext_residual_tools(Yuv420, true, false, true, false),
            (true, true, false)
        );
    }

    /// HEVC §8.4.4.2.6 `disableIntraBoundaryFilter`: a transquant-bypass block
    /// in a stream with `implicit_rdpcm_enabled_flag` must not apply the
    /// pure-vertical/horizontal luma boundary filter. Decoders that implement
    /// the rule (Apple ImageIO, libde265) otherwise mis-reconstruct exactly the
    /// first column / row of every mode-26 / mode-10 luma block.
    #[test]
    fn transquant_bypass_disables_the_angular_intra_boundary_filter() {
        assert!(
            intra_boundary_filter_enabled(false),
            "no implicit RDPCM keeps the filter"
        );
        assert!(
            !intra_boundary_filter_enabled(true),
            "implicit RDPCM on transquant bypass drops it"
        );

        // The gated filter rewrites only the boundary column for mode 26.
        const N: usize = 8;
        let corner = 100u16;
        let above = [100u16; 2 * N];
        let left = [40u16; 2 * N];
        let mut scratch = intra::AngularScratch::new();
        let mut filtered = [0u16; N * N];
        let mut plain = [0u16; N * N];
        intra::predict_angular_into(
            corner,
            &above,
            &left,
            N,
            26,
            true,
            255,
            &mut filtered,
            &mut scratch,
        );
        intra::predict_angular_into(
            corner,
            &above,
            &left,
            N,
            26,
            false,
            255,
            &mut plain,
            &mut scratch,
        );
        assert_ne!(filtered[0], plain[0], "boundary column must differ");
        assert_eq!(
            &filtered[1..N],
            &plain[1..N],
            "only the boundary column is touched"
        );
        assert!(
            plain.iter().all(|&s| s == 100),
            "unfiltered mode 26 copies above"
        );
    }

    #[test]
    fn implicit_rdpcm_mode_is_inferred_from_final_intra_mode() {
        assert_eq!(implicit_rdpcm_mode(10, true), ImplicitRdpcm::Horizontal);
        assert_eq!(implicit_rdpcm_mode(26, true), ImplicitRdpcm::Vertical);
        assert_eq!(implicit_rdpcm_mode(0, true), ImplicitRdpcm::Off);
        assert_eq!(implicit_rdpcm_mode(34, true), ImplicitRdpcm::Off);
        // Disabled by configuration: no mode is ever differentially coded.
        assert_eq!(implicit_rdpcm_mode(10, false), ImplicitRdpcm::Off);
        assert_eq!(implicit_rdpcm_mode(26, false), ImplicitRdpcm::Off);
    }

    #[test]
    fn implicit_rdpcm_roundtrips_all_supported_tb_sizes() {
        for n in [4usize, 8, 16, 32] {
            let mut residual = [0i32; 1024];
            for (index, sample) in residual[..n * n].iter_mut().enumerate() {
                let row = index / n;
                let col = index % n;
                *sample = (((row * 977 + col * 613 + row * col * 29) % 8191) as i32) - 4095;
            }

            for mode in [
                ImplicitRdpcm::Off,
                ImplicitRdpcm::Horizontal,
                ImplicitRdpcm::Vertical,
            ] {
                let mut levels = [0i16; 1024];
                let mut decoded = [0i32; 1024];
                forward_lossless_rdpcm_into(&residual, n, mode, &mut levels);
                inverse_lossless_rdpcm_into(&levels, n, mode, &mut decoded);
                assert_eq!(
                    &decoded[..n * n],
                    &residual[..n * n],
                    "roundtrip failed for {n}x{n} {mode:?}"
                );
                assert!(
                    levels[..n * n]
                        .iter()
                        .all(|&level| (-8190..=8190).contains(&(level as i32)))
                );
            }
        }
    }

    #[test]
    fn implicit_rdpcm_differences_the_expected_axis() {
        let residual = [
            1, 3, 6, 10, //
            2, 5, 9, 14, //
            4, 8, 13, 19, //
            7, 12, 18, 25,
        ];
        let mut levels = [0i16; 1024];

        forward_lossless_rdpcm_into(&residual, 4, ImplicitRdpcm::Horizontal, &mut levels);
        assert_eq!(
            &levels[..16],
            &[1, 2, 3, 4, 2, 3, 4, 5, 4, 4, 5, 6, 7, 5, 6, 7]
        );

        forward_lossless_rdpcm_into(&residual, 4, ImplicitRdpcm::Vertical, &mut levels);
        assert_eq!(
            &levels[..16],
            &[1, 3, 6, 10, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6]
        );
    }

    #[test]
    fn split_transform_context_matches_hevc_size_context() {
        assert_eq!(split_transform_context(32), 0);
        assert_eq!(split_transform_context(16), 1);
        assert_eq!(split_transform_context(8), 2);
    }

    #[test]
    fn split_chroma_sharing_stops_below_minimum_tb() {
        use crate::fmt::ChromaFormat::{Yuv420, Yuv422, Yuv444};

        assert!(split_chroma_is_shared(8, Yuv420));
        assert!(split_chroma_is_shared(8, Yuv422));
        assert!(!split_chroma_is_shared(8, Yuv444));
        assert!(!split_chroma_is_shared(16, Yuv420));
    }

    #[test]
    fn bit_writer_basic() {
        let mut bw = BitWriter::new();
        bw.write_bits(0b10110, 5);
        bw.rbsp_trailing_bits();
        assert_eq!(bw.finish()[0], 0b1011_0100);
    }

    #[test]
    fn ue_coding() {
        let mut bw = BitWriter::new();
        bw.write_ue(0); // = 1 → single '1' bit
        bw.rbsp_trailing_bits();
        assert_eq!(bw.finish()[0] >> 7, 1);
    }

    #[test]
    fn vps_starts_with_nalu_header() {
        let vps = build_vps(
            256,
            256,
            crate::fmt::ChromaFormat::Yuv420,
            crate::fmt::BitDepth::Eight,
            false,
            false,
            false,
        );
        assert_eq!(vps.data[0], 0x40, "VPS first byte should be 0x40");
    }

    #[test]
    fn sps_conformance_window() {
        // The coded picture is the next multiple of the 8×8 minimum CB (not of
        // the 64×64 CTB); the conformance window crops it, in chroma units.
        for ((w, h), coded, crop) in [
            ((64, 48), (64, 48), None),
            ((34, 18), (40, 24), Some((3, 3))),
            ((1174, 842), (1176, 848), Some((1, 3))),
        ] {
            let sps = build_sps(
                w,
                h,
                crate::fmt::ChromaFormat::Yuv420,
                crate::fmt::BitDepth::Eight,
                Some(&crate::color::Cicp::srgb()),
                false,
                false,
                false,
                true,
                PictureTools::default(),
            );
            // NAL header (2 bytes), sps_vps_id/max_sub_layers/nesting (1 byte),
            // profile_tier_level with no sub-layers (12 bytes).
            let mut pos = 15 * 8;
            let bit = |p: usize| u32::from((sps.data[p / 8] >> (7 - p % 8)) & 1);
            let mut ue = || {
                let mut zeros = 0;
                while bit(pos) == 0 {
                    zeros += 1;
                    pos += 1;
                }
                pos += 1;
                let mut value = 0u32;
                for _ in 0..zeros {
                    value = (value << 1) | bit(pos);
                    pos += 1;
                }
                (1 << zeros) - 1 + value
            };
            let _sps_id = ue();
            assert_eq!(ue(), 1, "chroma_format_idc");
            assert_eq!((ue(), ue()), coded, "pic size for {w}x{h}");
            let window = bit(pos) == 1;
            pos += 1;
            let crop_got = window.then(|| {
                let mut ue = || {
                    let mut zeros = 0;
                    while bit(pos) == 0 {
                        zeros += 1;
                        pos += 1;
                    }
                    pos += 1;
                    let mut value = 0u32;
                    for _ in 0..zeros {
                        value = (value << 1) | bit(pos);
                        pos += 1;
                    }
                    (1 << zeros) - 1 + value
                };
                let (left, right, top, bottom) = (ue(), ue(), ue(), ue());
                assert_eq!((left, top), (0, 0));
                (right, bottom)
            });
            assert_eq!(crop_got, crop, "conformance window for {w}x{h}");
        }
    }

    #[test]
    fn pps_builds_cleanly() {
        let pps = build_pps(30, false, false);
        assert_eq!(pps.data[0], 0x44, "PPS first byte should be 0x44");
    }
}
