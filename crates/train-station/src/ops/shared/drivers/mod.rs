//! Tile size, tile walking and the fused unary tile shared by the packed and strided drivers.
//!
//! Also re-exports the tile bodies of `drivers_tile` and the span classes of `span`.

#![allow(clippy::too_many_arguments)]
use crate::ops::shared::bodies::UnaryBody;
pub(crate) use crate::ops::shared::drivers::tile::{packed_binary_tile, packed_unary_tile};
use crate::ops::shared::lane_ops::LaneElement;
use crate::ops::shared::lanes::{LaneMask, Lanes};
pub(crate) use crate::ops::shared::span::SpanClass;
pub(crate) mod boolean;
pub(crate) mod class;
pub(crate) mod compare_f64;
pub(crate) mod compare_half;
pub(crate) mod launch;
pub(crate) mod live;
pub(crate) mod macros;
pub(crate) mod register;
pub(crate) mod run;
pub(crate) mod tile;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) mod x86;
/// L1-resident tile size in bytes per operand: 1024 F32 or 512 F64 elements.
pub(crate) const TILE_BYTES: usize = 4096;

#[derive(Clone, Copy)]
#[repr(C)]
struct RankedLayout<F> {
    callback: F,
    // Preserve the measured invocation layout after retiring the failure slot.
    _layout_padding: usize,
}

/// Keep the ranked callback's measured capacity without carrying failure state.
#[inline(always)]
pub(crate) fn ranked_layout<F: Fn(usize) + Copy>(callback: F) -> impl Fn(usize) + Copy {
    let job = RankedLayout {
        callback,
        _layout_padding: 0,
    };

    move |rank| {
        // Capture the complete layout, including its initialized trailing padding.
        let job = job;
        (job.callback)(rank);
    }
}

/// Elements of `E` in one tile.
pub(crate) const fn tile_elements<E: LaneElement>() -> usize {
    TILE_BYTES / E::BYTES
}

/// Fusion hook: body₁ then body₂ on one packed tile in registers.
/// Each body preserves its own operation rounding before the next body runs.
///
/// # Safety
/// Initialized packed `[0,len)` input and exclusive, disjoint writable output;
/// `len ≤ tile_elements::<f32>()`. CPU/OS support every feature required by `L`.
#[inline(always)]
pub(crate) unsafe fn fuse_unary_tile<B1: UnaryBody, B2: UnaryBody, L: Lanes>(
    body1: B1,
    body2: B2,
    input: *const f32,
    out: *mut f32,
    len: usize,
) {
    debug_assert!(len <= tile_elements::<f32>());
    let mut index = 0;
    let wide_end = len / L::WIDTH * L::WIDTH;
    while index < wide_end {
        // SAFETY: the full vector lies in the initialized input/exclusive output tile.
        unsafe {
            let loaded = L::load(input.add(index));
            body2.apply(body1.apply(loaded)).store(out.add(index));
        }
        index += L::WIDTH;
    }

    let rem = len - index;
    if rem != 0 {
        let active = L::Mask::first_n(rem);
        // SAFETY: masked load and store touch only the active tail lanes.
        unsafe {
            let loaded = L::load_masked(input.add(index), active);
            let value = body2.apply(body1.apply(loaded));
            L::store_masked(value, out.add(index), active);
        }
    }
}

/// Visit `[start, end)` in tiles of `E` elements.
pub(crate) fn walk_tiles<E: LaneElement>(
    start: usize,
    end: usize,
    mut visit: impl FnMut(usize, usize),
) {
    let mut index = start;
    while index < end {
        let tile_end = (index + tile_elements::<E>()).min(end);
        visit(index, tile_end);
        index = tile_end;
    }
}
