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

//! HEVC intra prediction for 4×4 through 32×32 luma/chroma blocks.
//!
//! Implements planar, DC, and all 33 angular modes with decode-order-aware
//! reference substitution and mode/size-dependent reference smoothing.

/// Predict an N×N block using Planar mode (HEVC §8.4.4.2.4).
///
/// `above[0..n]` = row above (above[0] is sample at x=0), `above[n]` = top-right.
/// `left[0..n]`  = column left, `left[n]`  = bottom-left.
///
/// The hot encoder path supplies reusable output storage. Only `n*n` samples are
/// written, so small CUs do not clear or copy the unused tail of a 32×32 buffer.
#[inline]
pub(crate) fn predict_planar_into(above: &[u16], left: &[u16], n: usize, pred: &mut [u16]) {
    debug_assert!(pred.len() >= n * n);
    let top_right = above[n] as i32;
    let bottom_left = left[n] as i32;
    let log2 = n.trailing_zeros();

    for (row, (&left, pred_row)) in left[..n]
        .iter()
        .zip(pred[..n * n].chunks_exact_mut(n))
        .enumerate()
    {
        let lr = left as i32;
        let v_w = (n - 1 - row) as i32;
        let v_b = (row + 1) as i32 * bottom_left;
        for (col, (dst, &top)) in pred_row.iter_mut().zip(&above[..n]).enumerate() {
            let h = (n - 1 - col) as i32 * lr + (col + 1) as i32 * top_right;
            let v = v_w * top as i32 + v_b;
            *dst = ((h + v + n as i32) >> (log2 + 1)) as u16;
        }
    }
}

/// Whether the [1 2 1] reference-smoothing filter applies for this mode/size
/// (HEVC §8.4.4.2.3, luma). DC and 4×4 never filter; otherwise it depends on the
/// mode's angular distance from pure horizontal (10) / vertical (26).
pub(crate) fn should_filter_refs(mode: u8, n: usize) -> bool {
    if mode == DC || n == 4 {
        return false;
    }
    // PLANAR (mode 0) is treated as distance 10 (= min(|0-26|,|0-10|)).
    let dist = if mode == PLANAR {
        10
    } else {
        (mode as i32 - 26).abs().min((mode as i32 - 10).abs())
    };
    let thresh = match n {
        8 => 7,
        16 => 1,
        _ => 0, // 32
    };
    dist > thresh
}

/// intraPredAngle for angular modes 2..=34 (HEVC Table 8-5), indexed by mode.
static INTRA_PRED_ANGLE: [i32; 35] = [
    0, 0, 32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17, -13,
    -9, -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
];
/// invAngle for modes 11..=25 (HEVC Table 8-6), indexed by mode (0 elsewhere).
static INV_ANGLE: [i32; 35] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -4096, -1638, -910, -630, -482, -390, -315, -256, -315, -390,
    -482, -630, -910, -1638, -4096, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

pub(crate) const PLANAR: u8 = 0;
pub(crate) const DC: u8 = 1;

/// Reference line for angular modes that project past the corner.
pub(crate) struct AngularScratch {
    refs: [u16; 64],
}

impl AngularScratch {
    pub(crate) const fn new() -> Self {
        Self { refs: [0; 64] }
    }
}

/// Predict an N×N block with DC mode (HEVC §8.4.4.2.5). `filter_boundary`
/// applies the luma edge smoothing of the top row / left column / corner
/// (skipped for chroma and for n == 32).
#[inline]
pub(crate) fn predict_dc_into(
    above: &[u16],
    left: &[u16],
    n: usize,
    filter_boundary: bool,
    pred: &mut [u16],
) {
    debug_assert!(pred.len() >= n * n);
    let sum = above[..n]
        .iter()
        .zip(&left[..n])
        .fold(0i32, |sum, (&above, &left)| {
            sum + above as i32 + left as i32
        });
    let log2 = n.trailing_zeros();
    let dc = (sum + n as i32) >> (log2 + 1);
    pred[..n * n].fill(dc as u16);
    if filter_boundary && n < 32 {
        // Corner, first row and first column get a 3:1 / 2:1:1 blend with the refs.
        pred[0] = ((left[0] as i32 + 2 * dc + above[0] as i32 + 2) >> 2) as u16;
        for (dst, &above) in pred[1..n].iter_mut().zip(&above[1..n]) {
            *dst = ((above as i32 + 3 * dc + 2) >> 2) as u16;
        }
        for (row, &left) in pred[..n * n].chunks_exact_mut(n).skip(1).zip(&left[1..n]) {
            row[0] = ((left as i32 + 3 * dc + 2) >> 2) as u16;
        }
    }
}

/// Predict an N×N block with an angular mode (2..=34, HEVC §8.4.4.2.6).
/// `corner` = p[-1][-1]; `above`/`left` hold p[x][-1] / p[-1][y] for x,y = 0..2n-1.
/// `filter_boundary` applies the pure-vertical (26) / horizontal (10) luma edge
/// filter (skipped for chroma and n == 32).
///
/// The size dispatch monomorphises the hot loops for every legal HEVC TU size.
/// Positive-angle modes read their main reference directly; only negative-angle
/// modes build the extended reference, and they copy just N positive samples.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_angular_into(
    corner: u16,
    above: &[u16],
    left: &[u16],
    n: usize,
    mode: u8,
    filter_boundary: bool,
    max_val: i32,
    pred: &mut [u16],
    scratch: &mut AngularScratch,
) {
    match n {
        4 => predict_angular_n::<4>(
            corner,
            above,
            left,
            mode,
            filter_boundary,
            max_val,
            pred,
            scratch,
        ),
        8 => predict_angular_n::<8>(
            corner,
            above,
            left,
            mode,
            filter_boundary,
            max_val,
            pred,
            scratch,
        ),
        16 => predict_angular_n::<16>(
            corner,
            above,
            left,
            mode,
            filter_boundary,
            max_val,
            pred,
            scratch,
        ),
        32 => predict_angular_n::<32>(
            corner,
            above,
            left,
            mode,
            filter_boundary,
            max_val,
            pred,
            scratch,
        ),
        _ => panic!("unsupported intra prediction size {n}"),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn predict_angular_n<const N: usize>(
    corner: u16,
    above: &[u16],
    left: &[u16],
    mode: u8,
    filter_boundary: bool,
    max_val: i32,
    pred: &mut [u16],
    scratch: &mut AngularScratch,
) {
    debug_assert!(pred.len() >= N * N);
    let pred = &mut pred[..N * N];
    let angle = INTRA_PRED_ANGLE[mode as usize];
    let vertical = mode >= 18;

    // Pure vertical/horizontal are common MPMs and need neither interpolation
    // nor an extended reference array. Write contiguous rows directly.
    if angle == 0 {
        if vertical {
            for (row, &left) in pred.as_chunks_mut::<N>().0.iter_mut().zip(&left[..N]) {
                row.copy_from_slice(&above[..N]);
                if filter_boundary && N < 32 {
                    let value = above[0] as i32 + ((left as i32 - corner as i32) >> 1);
                    row[0] = value.clamp(0, max_val) as u16;
                }
            }
        } else if filter_boundary && N < 32 {
            for (dst, &above) in pred[..N].iter_mut().zip(&above[..N]) {
                let value = left[0] as i32 + ((above as i32 - corner as i32) >> 1);
                *dst = value.clamp(0, max_val) as u16;
            }
            for (row, &sample) in pred
                .as_chunks_mut::<N>()
                .0
                .iter_mut()
                .skip(1)
                .zip(&left[1..N])
            {
                row.fill(sample);
            }
        } else {
            for (row, &sample) in pred.as_chunks_mut::<N>().0.iter_mut().zip(&left[..N]) {
                row.fill(sample);
            }
        }
    } else {
        let (main, side): (&[u16], &[u16]) = if vertical {
            (above, left)
        } else {
            (left, above)
        };

        let rows = pred.as_chunks_mut::<N>().0;
        if angle == 32 {
            for (offset, row) in rows.iter_mut().enumerate() {
                row.copy_from_slice(&main[offset + 1..offset + N + 1]);
            }
            return;
        }

        // For negative angles, place the corner just before the main edge.
        // The first output sample uses reference 1 + (pos >> 5).
        let (refs, base) = if angle < 0 {
            scratch.refs[N - 1] = corner;
            scratch.refs[N..2 * N].copy_from_slice(&main[..N]);
            let inv = INV_ANGLE[mode as usize];
            let first = 1 + ((N as i32 * angle) >> 5);
            for x in first..0 {
                let index = ((x * inv + 128) >> 8) as usize;
                scratch.refs[(N as i32 - 1 + x) as usize] = side[index - 1];
            }
            (&scratch.refs[..2 * N], N as i32)
        } else {
            (&main[..2 * N], 0)
        };

        if angle == -32 {
            for (y, row) in rows.iter_mut().enumerate() {
                row.copy_from_slice(&refs[N - 1 - y..2 * N - 1 - y]);
            }
            return;
        }

        let project = |outer: usize, dst: &mut [u16; N]| {
            let pos = (outer as i32 + 1) * angle;
            let start = (base + (pos >> 5)) as usize;
            let f = (pos & 31) as u32;
            // With ±32 handled separately, the second sample is always
            // available, even where the fractional weight happens to be zero.
            let samples = &refs[start..start + N + 1];
            for (out, &[a, b]) in dst.iter_mut().zip(samples.array_windows::<2>()) {
                *out = (((32 - f) * a as u32 + f * b as u32 + 16) >> 5) as u16;
            }
        };

        if vertical {
            for (y, row) in rows.iter_mut().enumerate() {
                project(y, row);
            }
        } else {
            // Interpolate contiguous columns, then transpose. This avoids
            // gathering two references and a weight for each horizontal pixel.
            let mut cols = [[0u16; N]; N];
            for (x, col) in cols.iter_mut().enumerate() {
                project(x, col);
            }
            if N <= 8 {
                for (y, row) in rows.iter_mut().enumerate() {
                    *row = core::array::from_fn(|x| cols[x][y]);
                }
                return;
            }
            // For larger blocks keep eight output rows hot and read eight
            // adjacent values from each column at a time.
            for (y, block) in rows.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                for (x, col) in cols.iter().enumerate() {
                    for (r, &value) in block.iter_mut().zip(&col[8 * y..8 * y + 8]) {
                        r[x] = value;
                    }
                }
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_chroma_tb_into(
    mode: u8,
    corner: u16,
    above: &[u16],
    left: &[u16],
    n: usize,
    max_val: i32,
    pred: &mut [u16],
    scratch: &mut AngularScratch,
) {
    match mode {
        PLANAR => predict_planar_into(above, left, n, pred),
        DC => predict_dc_into(above, left, n, false, pred),
        _ => predict_angular_into(corner, above, left, n, mode, false, max_val, pred, scratch),
    }
}

pub(crate) fn filter_luma_refs(
    corner: u16,
    above: &[u16],
    left: &[u16],
    n: usize,
    bits: u32,
) -> (u16, [u16; 65], [u16; 65]) {
    if n == 32 {
        // biIntFlag (§8.4.4.2.3): both edges are near-linear end to end.
        let threshold = 1i32 << (bits - 5);
        let above_linear =
            (corner as i32 + above[63] as i32 - 2 * above[31] as i32).abs() < threshold;
        let left_linear = (corner as i32 + left[63] as i32 - 2 * left[31] as i32).abs() < threshold;
        if above_linear && left_linear {
            // Bilinear interpolation between the corner and each far endpoint;
            // the corner and the endpoints themselves stay unfiltered.
            let mut fa = [0u16; 65];
            let mut fl = [0u16; 65];
            for x in 0..63 {
                let w = (63 - x) as i32;
                fa[x] = ((w * corner as i32 + (x as i32 + 1) * above[63] as i32 + 32) >> 6) as u16;
                fl[x] = ((w * corner as i32 + (x as i32 + 1) * left[63] as i32 + 32) >> 6) as u16;
            }
            fa[63] = above[63];
            fl[63] = left[63];
            fa[64] = above[64];
            fl[64] = left[64];
            return (corner, fa, fl);
        }
    }
    let (fa, fl) = filter_references(corner, above, left, n);
    let fc = ((above[0] as i32 + 2 * corner as i32 + left[0] as i32 + 2) >> 2) as u16;
    (fc, fa, fl)
}

pub(crate) fn filter_references(
    corner: u16,
    above: &[u16],
    left: &[u16],
    n: usize,
) -> ([u16; 65], [u16; 65]) {
    // `above` and `left` have length 2n+1 (indices 0..2n). The HEVC [1 2 1]/4
    // filter (§8.4.4.2.3) is applied to every interior reference sample; only the
    // two extreme endpoints (corner and the farthest above-right / below-left,
    // index 2n) are left unfiltered. predict_planar reads indices 0..=n, so we
    // need filtered values at 0..=n, which requires unfiltered neighbors up to
    // index n+1 — present because we gathered 2n samples.
    let mut fa = [0u16; 65];
    let mut fl = [0u16; 65];
    let ext = 2 * n; // = 2n; derived from n (not array len) so larger buffers are safe
    fa[..=ext].copy_from_slice(&above[..=ext]);
    fl[..=ext].copy_from_slice(&left[..=ext]);
    // above[0] uses the corner as its previous neighbor.
    if ext >= 1 {
        fa[0] = ((corner as i32 + 2 * above[0] as i32 + above[1] as i32 + 2) >> 2) as u16;
    }
    // Filter interior samples 1..=2n-2. The farthest real reference sample, index
    // 2n-1 (HEVC pF[nTbS*2-1][-1]), is left UNFILTERED — it is the only sample the
    // extreme angular modes 2 and 34 read, and filtering it desyncs the encoder's
    // reconstruction from a conformant decoder. (It keeps its raw value from the
    // copy above.)
    for x in 1..ext - 1 {
        fa[x] = ((above[x - 1] as i32 + 2 * above[x] as i32 + above[x + 1] as i32 + 2) >> 2) as u16;
    }
    if ext >= 1 {
        fl[0] = ((corner as i32 + 2 * left[0] as i32 + left[1] as i32 + 2) >> 2) as u16;
    }
    for y in 1..ext - 1 {
        fl[y] = ((left[y - 1] as i32 + 2 * left[y] as i32 + left[y + 1] as i32 + 2) >> 2) as u16;
    }
    (fa, fl)
}

/// Number of decoded samples to the right along the top edge and down the
/// left edge, in luma units. Raster CTU order and the Morton order within a
/// CTU both increase along each axis, so each edge has one available prefix.
#[inline]
fn reference_spans(
    row: usize,
    col: usize,
    width: usize,
    height: usize,
    ctu: usize,
    min_pu: usize,
) -> (usize, usize) {
    debug_assert!(row < height && col < width);
    debug_assert!(ctu.is_power_of_two() && min_pu.is_power_of_two());
    debug_assert!(col.is_multiple_of(min_pu));

    // In Morton order the row bit at each level precedes the column bit.
    // Stepping up changes the row's lowest set bit b from 1 to 0. Columns
    // can therefore advance to the end of the aligned 2b-wide group. When
    // stepping left, the row must instead stay within the b-high group.
    let remaining = |pos: usize, span: usize| span - (pos & (span - 1));
    let above = if row == 0 {
        0
    } else if row.is_multiple_of(ctu) {
        // The entire preceding CTU row has already been decoded.
        width - col
    } else {
        // The lower stacked 4:2:2 block may start inside a minimum PU.
        // Its upper sibling in that same PU is available too.
        let span = (2 * (row & row.wrapping_neg())).max(min_pu);
        remaining(col, span).min(width - col)
    };
    let left = if col == 0 {
        0
    } else {
        // At a CTU boundary only the current CTU row is available.
        let span = (col & col.wrapping_neg()).min(ctu);
        remaining(row, span).min(height - row)
    };
    (above, left)
}

/// HEVC reference substitution scans bottom-left through the corner to
/// top-right. With prefix availability this just extends the last sample of
/// each edge, or the corner when an entire edge is missing.
#[inline]
fn gather_refs(
    plane: &[u16],
    stride: usize,
    row: usize,
    col: usize,
    n: usize,
    available: (usize, usize),
    neutral: u16,
) -> (u16, [u16; 65], [u16; 65]) {
    if available == (0, 0) {
        return (neutral, [neutral; 65], [neutral; 65]);
    }
    let len = 2 * n + 1;
    let top_len = available.0.min(len);
    let left_len = available.1.min(len);
    let mut above = [0u16; 65];
    let mut left = [0u16; 65];
    let base = row * stride + col;
    if top_len != 0 {
        let start = base - stride;
        above[..top_len].copy_from_slice(&plane[start..start + top_len]);
    }
    if left_len != 0 {
        for (i, dst) in left[..left_len].iter_mut().enumerate() {
            *dst = plane[base - 1 + i * stride];
        }
    }
    let corner = if top_len == 0 {
        left[0]
    } else if left_len == 0 {
        above[0]
    } else {
        plane[base - stride - 1]
    };
    let last_top = above[..top_len].last().copied().unwrap_or(corner);
    let last_left = left[..left_len].last().copied().unwrap_or(corner);
    above[top_len..len].fill(last_top);
    left[left_len..len].fill(last_left);
    (corner, above, left)
}

/// Geometry inputs for chroma reference-sample gathering. Bundles the block
/// position, plane extents, subsampling factors and the current luma-block
/// coordinates that drive the decode-order availability test, so the gather
/// function takes two plane slices + this struct instead of 14 loose scalars.
#[derive(Clone, Copy)]
pub(crate) struct ChromaRefGeometry {
    pub(crate) stride: usize,
    pub(crate) block_row: usize,
    pub(crate) block_col: usize,
    pub(crate) chroma_h: usize,
    pub(crate) n: usize,
    pub(crate) sub_w: usize,
    pub(crate) sub_h: usize,
    pub(crate) luma_w: usize,
    pub(crate) luma_h: usize,
    pub(crate) luma_ctus_x: usize,
    /// Minimum luma PU side for decode-order availability. Normal CUs use 8;
    /// 4:4:4 PART_NxN uses 4 for its four chroma PUs.
    pub(crate) min_luma_pu: usize,
    pub(crate) cur_luma_row: usize,
    pub(crate) cur_luma_col: usize,
    pub(crate) neutral: u16,
}

/// Both chroma components share the same luma decode-order boundaries.
#[allow(clippy::type_complexity)]
pub(crate) fn get_reference_samples_chroma_pair(
    plane_cb: &[u16],
    plane_cr: &[u16],
    geo: ChromaRefGeometry,
) -> ((u16, [u16; 65], [u16; 65]), (u16, [u16; 65], [u16; 65])) {
    debug_assert_eq!(geo.luma_ctus_x, geo.luma_w.div_ceil(64));
    debug_assert_eq!(geo.cur_luma_row, geo.block_row * geo.sub_h);
    debug_assert_eq!(geo.cur_luma_col, geo.block_col * geo.sub_w);
    let (above, left) = reference_spans(
        geo.cur_luma_row,
        geo.cur_luma_col,
        geo.luma_w,
        geo.luma_h,
        64,
        geo.min_luma_pu,
    );
    let available = (
        above.div_ceil(geo.sub_w).min(geo.stride - geo.block_col),
        left.div_ceil(geo.sub_h).min(geo.chroma_h - geo.block_row),
    );
    let gather = |plane| {
        gather_refs(
            plane,
            geo.stride,
            geo.block_row,
            geo.block_col,
            geo.n,
            available,
            geo.neutral,
        )
    };
    (gather(plane_cb), gather(plane_cr))
}

/// Geometry inputs for luma reference-sample gathering: block position, plane
/// extents, block/CTU sizes, and the unavailable-sample fill value. Lets the
/// gather function take one plane slice + this struct instead of 9 scalars.
#[derive(Clone, Copy)]
pub(crate) struct LumaRefGeometry {
    pub(crate) stride: usize,
    pub(crate) block_row: usize,
    pub(crate) block_col: usize,
    pub(crate) height: usize,
    pub(crate) n: usize,
    pub(crate) ctu: usize,
    pub(crate) ctus_x: usize,
    /// Minimum prediction-unit side used by the decode-order test. Normal
    /// 2Nx2N CUs use 8; an 8×8 NxN CU uses 4 for its four luma PUs.
    pub(crate) min_pu: usize,
    pub(crate) neutral: u16,
}

pub(crate) fn get_reference_samples(
    plane: &[u16],
    geo: LumaRefGeometry,
) -> (u16, [u16; 65], [u16; 65]) {
    debug_assert_eq!(geo.ctus_x, geo.stride.div_ceil(geo.ctu));
    debug_assert!(geo.block_row.is_multiple_of(geo.min_pu));
    let available = reference_spans(
        geo.block_row,
        geo.block_col,
        geo.stride,
        geo.height,
        geo.ctu,
        geo.min_pu,
    );
    gather_refs(
        plane,
        geo.stride,
        geo.block_row,
        geo.block_col,
        geo.n,
        available,
        geo.neutral,
    )
}

/// Integer residual `orig[i] - pred[i]` as `i32` into reusable storage.
#[inline]
pub(crate) fn compute_residual_i32_into(
    orig: &[u16],
    pred: &[u16],
    n: usize,
    residual: &mut [i32],
) {
    let len = n * n;
    debug_assert!(orig.len() >= len && pred.len() >= len && residual.len() >= len);
    for (dst, (&orig, &pred)) in residual[..len]
        .iter_mut()
        .zip(orig[..len].iter().zip(&pred[..len]))
    {
        *dst = orig as i32 - pred as i32;
    }
}

/// Reconstruct pixels into reusable storage: clamp(pred + residual).
#[inline]
pub(crate) fn reconstruct_into(
    pred: &[u16],
    residual: &[i32],
    n: usize,
    max_val: u16,
    out: &mut [u16],
) {
    let len = n * n;
    debug_assert!(pred.len() >= len && residual.len() >= len && out.len() >= len);
    let max_val = max_val as i32;
    for (dst, (&pred, &residual)) in out[..len]
        .iter_mut()
        .zip(pred[..len].iter().zip(&residual[..len]))
    {
        *dst = (pred as i32 + residual).clamp(0, max_val) as u16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_spans_match_morton_order() {
        // Partial right and bottom CTUs. Check each sample against an
        // independent Z-order walk, including the lower 4:2:2 TB in a PU.
        let (w, h) = (152usize, 136usize);
        for pu in [4usize, 8, 16, 32] {
            let order = |row: usize, col: usize| {
                let mut z = 0;
                let mut side = 64;
                while side > pu {
                    side /= 2;
                    z = 4 * z + 2 * ((row / side) & 1) + ((col / side) & 1);
                }
                (row / 64, col / 64, z)
            };
            for row in (0..h).step_by(pu / 2) {
                for col in (0..w).step_by(pu) {
                    let cur = order(row, col);
                    let (above, left) = reference_spans(row, col, w, h, 64, pu);
                    for x in col..w {
                        assert_eq!(x - col < above, row > 0 && order(row - 1, x) <= cur);
                    }
                    for y in row..h {
                        assert_eq!(y - row < left, col > 0 && order(y, col - 1) < cur);
                    }
                }
            }
        }
    }

    #[test]
    fn chroma_444_nxn_uses_four_sample_decode_order() {
        let mut cb = [0u16; 64 * 64];
        let mut cr = [0u16; 64 * 64];
        cb[3] = 77;
        cr[3] = 91;

        let ((_, _, cb_left), (_, _, cr_left)) = get_reference_samples_chroma_pair(
            &cb,
            &cr,
            ChromaRefGeometry {
                stride: 64,
                block_row: 0,
                block_col: 4,
                chroma_h: 64,
                n: 4,
                sub_w: 1,
                sub_h: 1,
                luma_w: 64,
                luma_h: 64,
                luma_ctus_x: 1,
                min_luma_pu: 4,
                cur_luma_row: 0,
                cur_luma_col: 4,
                neutral: 0,
            },
        );

        assert_eq!(cb_left[0], 77);
        assert_eq!(cr_left[0], 91);
    }

    #[inline]
    pub(crate) fn predict_angular(
        corner: u16,
        above: &[u16],
        left: &[u16],
        n: usize,
        mode: u8,
        filter_boundary: bool,
        max_val: i32,
    ) -> [u16; 1024] {
        let mut pred = [0u16; 1024];
        let mut scratch = AngularScratch::new();
        predict_angular_into(
            corner,
            above,
            left,
            n,
            mode,
            filter_boundary,
            max_val,
            &mut pred,
            &mut scratch,
        );
        pred
    }

    #[test]
    fn angular_modes_match_scalar_projection() {
        let mut scratch = AngularScratch::new();
        let mut pred = [0u16; 1024];
        for max in [255u16, 1023, 4095] {
            let corner = max / 3;
            for n in [4, 8, 16, 32] {
                let above: Vec<_> = (0..2 * n).map(|x| (347 * x as u16 + 13) & max).collect();
                let left: Vec<_> = (0..2 * n).map(|y| (523 * y as u16 + 87) & max).collect();
                for mode in 2..=34 {
                    predict_angular_into(
                        corner,
                        &above,
                        &left,
                        n,
                        mode,
                        false,
                        max as i32,
                        &mut pred[..n * n],
                        &mut scratch,
                    );
                    let (main, side) = if mode >= 18 {
                        (&above, &left)
                    } else {
                        (&left, &above)
                    };
                    let sample = |i: i32| match i {
                        0 => corner,
                        1.. => main[i as usize - 1],
                        _ => side[((i * INV_ANGLE[mode as usize] + 128) >> 8) as usize - 1],
                    } as i32;
                    for y in 0..n {
                        for x in 0..n {
                            let (outer, inner) = if mode >= 18 { (y, x) } else { (x, y) };
                            let pos = (outer as i32 + 1) * INTRA_PRED_ANGLE[mode as usize];
                            let i = inner as i32 + 1 + (pos >> 5);
                            let f = pos & 31;
                            let mut value = sample(i);
                            if f != 0 {
                                value += ((sample(i + 1) - value) * f + 16) >> 5;
                            }
                            assert_eq!(
                                pred[y * n + x],
                                value as u16,
                                "mode {mode}, n={n}, x={x}, y={y}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn angular_mode18_negative_diagonal() {
        // Mode 18 (angle −32, vertical): predSamples[x][y] = ref[x−y], where the
        // negative half of ref is the left column projected via invAngle.
        let mut above = [0u16; 33];
        let mut left = [0u16; 33];
        for i in 0..8 {
            above[i] = (10 * (i + 1)) as u16; // 10,20,30,40,...
            left[i] = (50 + 10 * i) as u16; // 50,60,70,80,...
        }
        let corner = 5;
        let p = predict_angular(corner, &above, &left, 4, 18, false, 255);
        let expect = [
            5, 10, 20, 30, // y=0: ref[x]   = corner, above[0..2]
            50, 5, 10, 20, // y=1: ref[x-1] = left[0], corner, above[0..1]
            60, 50, 5, 10, // y=2
            70, 60, 50, 5, // y=3
        ];
        assert_eq!(&p[..16], &expect, "mode-18 negative diagonal");
    }

    #[test]
    fn planar_and_dc_32_flat_are_flat() {
        let above = [777u16; 65];
        let left = [777u16; 65];
        let planar = predict_planar(&above, &left, 32);
        let dc = predict_dc(&above, &left, 32, false);
        assert!(planar[..1024].iter().all(|&v| v == 777));
        assert!(dc[..1024].iter().all(|&v| v == 777));
    }

    #[test]
    fn dc_of_flat_is_flat() {
        let above = [100u16; 33];
        let left = [100u16; 33];
        let p = predict_dc(&above, &left, 8, false);
        assert!(p[..64].iter().all(|&v| v == 100));
    }

    #[inline]
    pub(crate) fn predict_planar(above: &[u16], left: &[u16], n: usize) -> [u16; 1024] {
        let mut pred = [0u16; 1024];
        predict_planar_into(above, left, n, &mut pred);
        pred
    }

    #[inline]
    pub(crate) fn predict_dc(
        above: &[u16],
        left: &[u16],
        n: usize,
        filter_boundary: bool,
    ) -> [u16; 1024] {
        let mut pred = [0u16; 1024];
        predict_dc_into(above, left, n, filter_boundary, &mut pred);
        pred
    }

    #[test]
    fn dc_value_is_average() {
        let mut above = [0u16; 33];
        let mut left = [0u16; 33];
        for i in 0..8 {
            above[i] = 80;
            left[i] = 120;
        }
        // DC = (8*80 + 8*120 + 8) >> 4 = (640+960+8)>>4 = 1608>>4 = 100
        let p = predict_dc(&above, &left, 8, false);
        assert_eq!(p[63], 100); // interior (unfiltered) sample
    }

    #[test]
    fn vertical_mode_copies_above_row() {
        // Mode 26 (pure vertical), no boundary filter → every row equals the above row.
        let mut above = [0u16; 33];
        let left = [50u16; 33];
        for (i, a) in above.iter_mut().take(8).enumerate() {
            *a = (10 * i) as u16;
        }
        let p = predict_angular(50, &above, &left, 8, 26, false, 255);
        for r in 0..8 {
            for c in 0..8 {
                assert_eq!(p[r * 8 + c], above[c], "row {r} col {c}");
            }
        }
    }

    #[test]
    fn horizontal_mode_copies_left_col() {
        // Mode 10 (pure horizontal), no boundary filter → every col equals left col.
        let above = [50u16; 33];
        let mut left = [0u16; 33];
        for (i, l) in left.iter_mut().take(8).enumerate() {
            *l = (10 * i) as u16;
        }
        let p = predict_angular(50, &above, &left, 8, 10, false, 255);
        for r in 0..8 {
            for c in 0..8 {
                assert_eq!(p[r * 8 + c], left[r], "row {r} col {c}");
            }
        }
    }

    #[test]
    fn angular_45_diagonal_shifts() {
        // Mode 34 has angle +32 (exact 45°): predSamples[y][x] = ref[x+y+2] = above[x+y+1].
        let mut above = [0u16; 33];
        let left = [0u16; 33];
        for (i, a) in above.iter_mut().take(16).enumerate() {
            *a = (i + 1) as u16;
        }
        let p = predict_angular(0, &above, &left, 8, 34, false, 255);
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(p[y * 8 + x], above[x + y + 1], "y{y} x{x}");
            }
        }
    }

    #[test]
    fn ref_filter_decision() {
        assert!(!should_filter_refs(DC, 8)); // DC never
        assert!(!should_filter_refs(0, 4)); // 4x4 never
        assert!(should_filter_refs(PLANAR, 8)); // planar at 8 filters
        assert!(!should_filter_refs(26, 8)); // pure vertical never (dist 0)
        assert!(!should_filter_refs(10, 16)); // pure horizontal never
        assert!(should_filter_refs(2, 8)); // far diagonal at 8 filters
        assert!(should_filter_refs(18, 16)); // 45° diagonal at 16 filters (dist 8 > 1)
    }

    #[test]
    fn planar_corners() {
        let mut above = vec![0u16; 9];
        let mut left = vec![0u16; 9];
        above[8] = 255; // top-right
        left[8] = 255; // bottom-left
        let pred = predict_planar(&above, &left, 8);
        // Bottom-left pixel should be close to bottom-left sample
        // Top-right pixel should be close to top-right sample
        assert!(pred[7] > 100); // top-right area of block
        assert!(pred[8 * 7] > 100); // bottom-left area
    }

    pub(crate) fn compute_residual_i32(orig: &[u16], pred: &[u16], n: usize) -> [i32; 1024] {
        let mut residual = [0i32; 1024];
        compute_residual_i32_into(orig, pred, n, &mut residual);
        residual
    }

    #[test]
    fn residual_zero_when_perfect() {
        let pixels = vec![128u16; 64];
        let pred = vec![128u16; 64];
        let res = compute_residual_i32(&pixels, &pred, 8);
        assert!(res.iter().all(|&r| r == 0));
    }
}
