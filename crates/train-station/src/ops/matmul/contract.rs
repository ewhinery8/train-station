//! Ascending-K fused multiply-add contraction for the scalar/strided matmul path.

use crate::ops::shared::cpu::{Offsets, StridedAxes, advance_offsets};

use super::kernels::microkernel::GemmElement;

#[derive(Clone, Copy)]
pub(super) struct MatmulPlan {
    pub left: *const u8,
    pub right: *const u8,
    pub out: *mut u8,
    pub rows: usize,
    pub n: usize,
    pub k: usize,
    pub left_row_stride: isize,
    pub left_k_stride: isize,
    pub right_n_stride: isize,
    pub right_k_stride: isize,
    pub out_row_stride: isize,
    pub out_n_stride: isize,
    pub element_stride: usize,
    pub contiguous_k: bool,
    pub batch_rank: usize,
    pub left_prefix: usize,
    pub right_prefix: usize,
    pub left_off: usize,
    pub right_off: usize,
    pub out_off: usize,
}

// SAFETY: ranked partitions write disjoint C tiles; pointers stay in proven spans.
unsafe impl Send for MatmulPlan {}
// SAFETY: ranked partitions write disjoint C tiles; pointers stay in proven spans.
unsafe impl Sync for MatmulPlan {}

/// # Safety
/// `plan` pointers cover the layout-proven `T` starts for each batch; `walk`
/// describes reachable batch starts; K is nonempty.
pub(super) unsafe fn matmul_batches<T: GemmElement>(
    plan: MatmulPlan,
    mut bases: Offsets,
    walk: &mut StridedAxes<'_>,
) {
    if plan.contiguous_k {
        // SAFETY: K strides equal the packed element stride.
        unsafe {
            run_batches::<T, true>(plan, &mut bases, walk);
        }
    } else {
        // SAFETY: K is read with the stored byte strides.
        unsafe {
            run_batches::<T, false>(plan, &mut bases, walk);
        }
    }
}

/// # Safety
/// Same as [`matmul_batches`]. `CONTIG_K` selects the inner contraction.
unsafe fn run_batches<T: GemmElement, const CONTIG_K: bool>(
    plan: MatmulPlan,
    bases: &mut Offsets,
    walk: &mut StridedAxes<'_>,
) {
    let batch_count = walk.shape.iter().copied().product();

    for index in 0..batch_count {
        // SAFETY: `bases` are layout-proven starts for this batch.
        unsafe {
            gemm_at::<T, CONTIG_K>(plan, *bases);
        }

        if index + 1 == batch_count {
            break;
        }
        advance_offsets(bases, walk);
    }
}

/// # Safety
/// `bases` are initialized `T` starts for one batch; dest slots are exclusive.
unsafe fn gemm_at<T: GemmElement, const CONTIG_K: bool>(plan: MatmulPlan, bases: Offsets) {
    // SAFETY: full row range is a proven exclusive dest.
    unsafe {
        gemm_rows::<T, CONTIG_K>(plan, bases, (0, plan.rows));
    }
}

/// # Safety
/// `bases` are initialized `T` starts; `[row0, row1)` is a disjoint exclusive dest.
pub(super) unsafe fn gemm_rows<T: GemmElement, const CONTIG_K: bool>(
    plan: MatmulPlan,
    bases: Offsets,
    rows: (usize, usize),
) {
    let (row0, row1) = rows;
    for row in row0..row1 {
        let left_row = bases
            .left
            .wrapping_add_signed((row as isize).wrapping_mul(plan.left_row_stride));
        let out_row = bases
            .out
            .wrapping_add_signed((row as isize).wrapping_mul(plan.out_row_stride));

        for col in 0..plan.n {
            let right_col = bases
                .right
                .wrapping_add_signed((col as isize).wrapping_mul(plan.right_n_stride));
            let out_el =
                out_row.wrapping_add_signed((col as isize).wrapping_mul(plan.out_n_stride));

            let total = if CONTIG_K {
                // SAFETY: K is packed at `element_stride` on both operands.
                unsafe { contract_contiguous::<T>(plan, left_row, right_col) }
            } else {
                // SAFETY: K is reached by the stored byte strides.
                unsafe { contract_strided::<T>(plan, left_row, right_col) }
            };

            // SAFETY: `out_el` is an exclusive dest slot.
            unsafe {
                plan.out.add(out_el).cast::<T>().write(total.finish());
            }
        }
    }
}

/// # Safety
/// `left_row` and `right_col` are packed `T` starts for `plan.k` elements.
unsafe fn contract_contiguous<T: GemmElement>(
    plan: MatmulPlan,
    left_row: usize,
    right_col: usize,
) -> T {
    // SAFETY: caller established packed K starts inside the live allocations.
    unsafe {
        let mut left = plan.left.add(left_row);
        let mut right = plan.right.add(right_col);
        let mut total = T::ZERO;

        for _ in 0..plan.k {
            let left_value = left.cast::<T>().read();
            let right_value = right.cast::<T>().read();
            total = left_value.mul_add(right_value, total);
            left = left.add(plan.element_stride);
            right = right.add(plan.element_stride);
        }

        total
    }
}

/// # Safety
/// `left_row` and `right_col` are `T` starts; `plan.k` steps stay in-span.
unsafe fn contract_strided<T: GemmElement>(
    plan: MatmulPlan,
    left_row: usize,
    right_col: usize,
) -> T {
    let mut left_off = left_row;
    let mut right_off = right_col;
    let mut total = T::ZERO;

    for _ in 0..plan.k {
        // SAFETY: each offset is a layout-proven initialized `T` start.
        unsafe {
            let left_value = plan.left.add(left_off).cast::<T>().read();
            let right_value = plan.right.add(right_off).cast::<T>().read();
            total = left_value.mul_add(right_value, total);
        }
        left_off = left_off.wrapping_add_signed(plan.left_k_stride);
        right_off = right_off.wrapping_add_signed(plan.right_k_stride);
    }

    total
}
