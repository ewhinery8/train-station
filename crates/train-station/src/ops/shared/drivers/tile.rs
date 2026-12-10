//! Packed tile loops over [`LaneOps`]: one body per element type, one loop for both.
//!
//! The loops are `#[inline(always)]` so each `#[target_feature]` wrapper compiles
//! them with its ISA; an unmasked remainder goes through the out-of-line one-lane
//! step of the live drivers. The F32 registers reach them through the blanket
//! [`LaneOps`] impl, which delegates to [`Lanes`](crate::ops::shared::lanes::Lanes).

#![allow(clippy::too_many_arguments)]
use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::drivers::live::{binary_scalar, unary_scalar};
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::lanes::LaneMask;

/// One-lane register of `L`'s element type, for scalar tails.
type Scalar<L> = <<L as LaneOps>::Elem as LaneElement>::Scalar;

/// # Safety
/// Host ISA matches `L`; `[start, end)` is a disjoint packed span of `L::Elem`.
#[inline(always)]
// SAFETY: the caller proved this pointer lies in the exclusive packed span.
pub(crate) unsafe fn packed_binary_tile<B: BinaryBody, L: LaneOps>(
    body: B,
    left: *const L::Elem,
    right: *const L::Elem,
    out: *mut L::Elem,
    start: usize,
    end: usize,
    mask_tail: bool,
) {
    if start >= end {
        return;
    }

    let mut index = start;
    let wide_end = start + (end - start) / L::WIDTH * L::WIDTH;
    while index < wide_end {
        // SAFETY: full vector lies in the packed span.
        unsafe {
            let lhs = L::load(left.add(index));
            let rhs = L::load(right.add(index));
            L::store(L::run_binary(body, lhs, rhs), out.add(index));
        }
        index += L::WIDTH;
    }

    let rem = end - index;
    if rem == 0 {
        return;
    }

    if mask_tail && L::WIDTH > 1 {
        let active = L::Mask::first_n(rem);
        // SAFETY: masked load/store touch only active lanes.
        unsafe {
            let lhs = L::load_masked(left.add(index), active);
            let rhs = L::load_masked(right.add(index), active);
            L::store_masked(L::run_binary(body, lhs, rhs), out.add(index), active);
        }
        return;
    }

    while index < end {
        // SAFETY: scalar tail stays in-span; neither operand is a repeated element.
        unsafe {
            binary_scalar::<B, Scalar<L>, false, false>(body, left, right, out, index);
        }
        index += 1;
    }
}

/// # Safety
/// Host ISA matches `L`; `[start, end)` is a disjoint packed span of `L::Elem`.
#[inline(always)]
// SAFETY: the caller proved this pointer lies in the exclusive packed span.
pub(crate) unsafe fn packed_unary_tile<B: UnaryBody, L: LaneOps>(
    body: B,
    input: *const L::Elem,
    out: *mut L::Elem,
    start: usize,
    end: usize,
    mask_tail: bool,
) {
    if start >= end {
        return;
    }

    let mut index = start;
    let wide_end = start + (end - start) / L::WIDTH * L::WIDTH;
    if B::VECTOR_UNROLL == 2 {
        // SAFETY: the caller proved initialized input and exclusive output spans.
        index = unsafe { apply_unary_pairs::<B, L>(body, input, out, start, end) };
    }

    if B::VECTOR_UNROLL >= 4 {
        let step = L::WIDTH * 4;
        let group_end = start + (end - start) / step * step;
        while index < group_end {
            // SAFETY: all four vectors lie in the initialized input/exclusive output span.
            unsafe {
                apply_unary::<B, L>(body, input, out, index);
                apply_unary::<B, L>(body, input, out, index + L::WIDTH);
                apply_unary::<B, L>(body, input, out, index + L::WIDTH * 2);
                apply_unary::<B, L>(body, input, out, index + L::WIDTH * 3);
            }
            index += step;
        }
    }

    while index < wide_end {
        // SAFETY: the full vector lies in the initialized input/exclusive output span.
        unsafe { apply_unary::<B, L>(body, input, out, index) };
        index += L::WIDTH;
    }

    let rem = end - index;
    if rem == 0 {
        return;
    }

    if mask_tail && L::WIDTH > 1 {
        let active = L::Mask::first_n(rem);
        // SAFETY: only active tail lanes are loaded and stored.
        unsafe {
            let value_in = L::load_masked(input.add(index), active);
            L::store_masked(L::run_unary(body, value_in), out.add(index), active);
        }
        return;
    }

    while index < end {
        // SAFETY: the scalar tail stays within the caller-proved spans; the input is not a
        // repeated element.
        unsafe {
            unary_scalar::<B, Scalar<L>, false>(body, (input, out), index);
        }
        index += 1;
    }
}

/// # Safety
/// `input.add(index)` addresses `L::WIDTH` initialized elements and `out.add(index)` addresses
/// `L::WIDTH` exclusive element slots; the host supports the ISA of `L`.
#[inline(always)]
unsafe fn apply_unary<B: UnaryBody, L: LaneOps>(
    body: B,
    input: *const L::Elem,
    out: *mut L::Elem,
    index: usize,
) {
    // SAFETY: the caller proved this vector lies in initialized input and exclusive output spans.
    unsafe {
        let value_in = L::load(input.add(index));
        L::store(L::run_unary(body, value_in), out.add(index));
    }
}

/// Two-vector unary packed groups; the default single-vector loop stays unchanged.
///
/// # Safety
/// `input` and `out` span the packed range `start..end`: initialized input and exclusive output;
/// the host supports the ISA of `L`.
#[inline(always)]
unsafe fn apply_unary_pairs<B: UnaryBody, L: LaneOps>(
    body: B,
    input: *const L::Elem,
    out: *mut L::Elem,
    start: usize,
    end: usize,
) -> usize {
    let step = L::WIDTH * 2;
    let group_end = start + (end - start) / step * step;
    let mut index = start;
    while index < group_end {
        // SAFETY: the complete group lies within the caller-proved packed span.
        unsafe {
            let left = L::load(input.add(index));
            let right = L::load(input.add(index + L::WIDTH));
            let result = L::run_unary_pair(body, left, right);
            result.0.store(out.add(index));
            result.1.store(out.add(index + L::WIDTH));
        }
        index += step;
    }

    index
}
