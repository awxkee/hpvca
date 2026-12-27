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

mod aq;
mod deblock;
mod dequant;
mod math;
mod motion;
mod rdoq;
mod satd;
mod transform;
mod weighted_sse;

pub(crate) use aq::{block_log_variances_avx2_fma, ctu_qg_log_variances_avx2_fma};
pub(crate) use deblock::{
    chroma_horizontal_plane_avx2, chroma_horizontal_plane_pair_avx2, chroma_vertical_plane_avx2,
    chroma_vertical_plane_pair_avx2, luma_horizontal_plane_avx2, luma_horizontal_plane_pair_avx2,
    luma_vertical_plane_avx2, luma_vertical_plane_pair_avx2,
};
pub(crate) use dequant::{dequantize_avx2, dequantize_scaled_avx2};
pub(crate) use motion::{
    bi_average_avx2, bi_average_sse41, interpolate_avx2, interpolate_sse41, sad_avx2, sad_sse41,
};
pub(crate) use rdoq::{prepare_rdoq_avx2, sign_group_sse2};
pub(crate) use satd::satd_avx2;
pub(crate) use transform::{fwd_transform_avx2, inv_transform_avx2};
pub(crate) use weighted_sse::{block_sse_avx2_fma, plane_sse_avx2_fma, weighted_sse_avx2_fma};
