//! Factor geometry for the monomorphized sum-to maps.

#![allow(clippy::too_many_arguments)]

use crate::layout::Layout;
use crate::ops::shared::lanes::Lanes;

/// Contiguous factor placement. `code` is the `G` const of [`FactorBody`](super::sum_body::FactorBody).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum FactorPlace {
    RowSame = 0,
    RowInner = 1,
    RowOuter = 2,
    RowSplat = 3,
    PackDest = 4,
    PackShared = 5,
    PackPerDest = 6,
    PackOne = 7,
    Slow = 8,
}

impl FactorPlace {
    #[inline]
    pub(crate) const fn code(self) -> u8 {
        self as u8
    }

    #[inline]
    pub(crate) const fn is_row(self) -> bool {
        (self as u8) < 4
    }

    #[inline]
    pub(crate) const fn is_packed(self) -> bool {
        let code = self as u8;
        code >= 4 && code < 8
    }
}

// `FactorPlace::code` values, decoded by the loads below.
const ROW_SAME: u8 = FactorPlace::RowSame.code();
const ROW_INNER: u8 = FactorPlace::RowInner.code();
const ROW_OUTER: u8 = FactorPlace::RowOuter.code();
const PACK_DEST: u8 = FactorPlace::PackDest.code();
const PACK_SHARED: u8 = FactorPlace::PackShared.code();
const PACK_PER_DEST: u8 = FactorPlace::PackPerDest.code();

pub(crate) fn factor_place(source: &Layout, factor: &Layout, geom: PlaceGeom) -> FactorPlace {
    if !geom.row && !geom.packed {
        return FactorPlace::Slow;
    }

    if factor.numel() == 1 {
        if !factor.byte_offset().is_multiple_of(4) {
            return FactorPlace::Slow;
        }
        return if geom.row {
            FactorPlace::RowSplat
        } else {
            FactorPlace::PackOne
        };
    }

    if !aligned_factor(factor) {
        return FactorPlace::Slow;
    }

    let Some((step, dest)) = factor_varies(source, factor, geom) else {
        return FactorPlace::Slow;
    };

    if geom.row {
        row_place(factor.numel(), source.numel(), geom, step, dest)
    } else {
        pack_place(factor.numel(), source.numel(), geom, step, dest)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PlaceGeom {
    pub row: bool,
    pub packed: bool,
    pub reduced_len: usize,
    pub inner: usize,
    pub per_dest: usize,
    pub destinations: usize,
}

#[inline]
pub(crate) fn factor_f32(pointer: *const u8, layout: &Layout) -> *const f32 {
    pointer.wrapping_add(layout.byte_offset()).cast::<f32>()
}

fn row_place(fac: usize, src: usize, geom: PlaceGeom, step: bool, dest: bool) -> FactorPlace {
    if !step && dest && fac == geom.inner {
        FactorPlace::RowInner
    } else if step && !dest && fac == geom.per_dest {
        FactorPlace::RowOuter
    } else if step && dest && fac == src {
        FactorPlace::RowSame
    } else {
        FactorPlace::Slow
    }
}

fn pack_place(fac: usize, src: usize, geom: PlaceGeom, step: bool, dest: bool) -> FactorPlace {
    if !step && dest && fac == geom.destinations {
        FactorPlace::PackPerDest
    } else if step && !dest && fac == geom.per_dest {
        FactorPlace::PackShared
    } else if step && dest && fac == src {
        FactorPlace::PackDest
    } else {
        FactorPlace::Slow
    }
}

fn aligned_factor(factor: &Layout) -> bool {
    factor.is_contiguous() && factor.element_stride() == 4 && factor.byte_offset().is_multiple_of(4)
}

fn factor_varies(source: &Layout, factor: &Layout, geom: PlaceGeom) -> Option<(bool, bool)> {
    let shape = source.shape();
    let rank = shape.len();
    let frank = factor.rank();

    if frank > rank {
        return None;
    }

    let align = rank - frank;
    let factor_shape = factor.shape();
    let mut step = false;
    let mut dest = false;

    for (axis, source_dim) in shape.iter().copied().enumerate() {
        let factor_dim = if axis < align {
            1
        } else {
            factor_shape[axis - align]
        };
        if factor_dim <= 1 {
            continue;
        }
        if factor_dim != source_dim {
            return None;
        }

        let on_step = if geom.row {
            axis < geom.reduced_len
        } else {
            axis >= rank - geom.reduced_len
        };
        if on_step { step = true } else { dest = true }
    }

    Some((step, dest))
}

/// # Safety
/// `ptr` plus every index this geometry forms is in range and 4-byte aligned.
#[inline(always)]
pub(in crate::ops::shared) unsafe fn row_load<L: Lanes>(
    geom: u8,
    ptr: *const f32,
    step: usize,
    dest: usize,
    inner: usize,
) -> L {
    // SAFETY: the address is an aligned, initialized f32 in this reduction.
    unsafe {
        if geom == ROW_SAME {
            L::load(ptr.add(step * inner + dest))
        } else if geom == ROW_INNER {
            L::load(ptr.add(dest))
        } else if geom == ROW_OUTER {
            L::splat(*ptr.add(step))
        } else {
            L::splat(*ptr)
        }
    }
}

#[inline(always)]
pub(in crate::ops::shared) fn row_load_f32(
    geom: u8,
    ptr: *const f32,
    step: usize,
    dest: usize,
    inner: usize,
) -> f32 {
    // SAFETY: the address is an aligned, initialized f32 in this reduction.
    unsafe {
        if geom == ROW_SAME {
            *ptr.add(step * inner + dest)
        } else if geom == ROW_INNER {
            *ptr.add(dest)
        } else if geom == ROW_OUTER {
            *ptr.add(step)
        } else {
            *ptr
        }
    }
}

/// # Safety
/// `ptr` plus `index` is in range and 4-byte aligned for a contiguous load.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
pub(in crate::ops::shared) unsafe fn pack_load<L: Lanes>(
    geom: u8,
    ptr: *const f32,
    index: usize,
) -> L {
    // SAFETY: the address is an aligned, initialized f32 in this reduction.
    unsafe {
        if geom == PACK_DEST || geom == PACK_SHARED {
            L::load(ptr.add(index))
        } else {
            L::splat(*ptr)
        }
    }
}

#[inline(always)]
pub(in crate::ops::shared) fn pack_load_f32(geom: u8, ptr: *const f32, index: usize) -> f32 {
    // SAFETY: the address is an aligned, initialized f32 in this reduction.
    unsafe {
        if geom == PACK_DEST || geom == PACK_SHARED {
            *ptr.add(index)
        } else {
            *ptr
        }
    }
}

#[inline(always)]
pub(in crate::ops::shared) fn focus_ptr(
    geom: u8,
    ptr: *const f32,
    dest: usize,
    per_dest: usize,
) -> *const f32 {
    // SAFETY: the address is an aligned, initialized f32 in this reduction.
    unsafe {
        if geom == PACK_DEST {
            ptr.add(dest.saturating_mul(per_dest))
        } else if geom == PACK_PER_DEST {
            ptr.add(dest)
        } else {
            ptr
        }
    }
}
