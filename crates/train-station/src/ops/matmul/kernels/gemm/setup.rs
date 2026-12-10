//! Gemm plan construction from layouts and configuration.

use crate::kernel::{KernelCall, KernelConfiguration, KernelInput, KernelOutput};
use crate::layout::Layout;
use crate::ops::shared::simd::Isa;

use super::{Gemm, Schedule};
use crate::ops::matmul::axes::{MatmulAxes, normalized_axes};
use crate::ops::matmul::kernels::microkernel::GemmElement;

pub(in crate::ops::matmul) fn schedule_from<T: GemmElement>(
    isa: Isa,
    call: &KernelCall<'_>,
) -> Schedule<T> {
    let configuration = call.configuration().unwrap_or(KernelConfiguration::OPAQUE);
    let (mr, nr) = match (configuration.mr(), configuration.nr()) {
        (0, _) | (_, 0) => defaults_for(isa, T::BYTES),
        (mr, nr) => (mr as usize, nr as usize),
    };

    // SIMD schedules keep Nr a multiple of the vector lane width (SSE is scalar).
    debug_assert!(matches!(isa, Isa::Sse) || nr % isa.lane().lanes(T::BYTES) == 0);

    Schedule {
        #[cfg(feature = "validation")]
        native_packing: crate::ops::shared::native_pack::selected(call.cpu_features()),
        micro: T::select(isa, call.cpu_features(), (mr, nr)),
        mr,
        nr,
        mc: (configuration.tile_m() as usize).max(mr),
        nc: (configuration.tile_n() as usize).max(nr),
        kc: (configuration.tile_k() as usize).max(1),
        packing: configuration.packing(),
        partition: configuration.partition(),
    }
}

/// Where a product writes: the scratch matrix its geometry names (`super::transposed`), or
/// the call's output when it names none.
#[inline(always)]
pub(in crate::ops::matmul) fn output_of(gemm: &Gemm, call: &mut KernelCall<'_>) -> *mut u8 {
    if gemm.out.is_null() {
        call.outputs()[0].as_mut_ptr()
    } else {
        gemm.out
    }
}

fn defaults_for(isa: Isa, element_bytes: usize) -> (usize, usize) {
    match (isa, element_bytes) {
        (Isa::Avx512, 8) => (14, 16),
        (Isa::Avx2, 8) => (6, 8),
        (Isa::Avx512, _) => (14, 32),
        (Isa::Avx2, _) => (6, 16),
        (Isa::Sse, _) => (1, 1),
    }
}

pub(in crate::ops::matmul) fn gemm_from(
    left: &KernelInput<'_>,
    right: &KernelInput<'_>,
    output: &KernelOutput<'_>,
) -> Option<Gemm> {
    if output.spec().layout.numel() == 0 {
        return None;
    }

    let axes = normalized_axes(left.spec().layout.shape(), right.spec().layout.shape());
    if axes.k == 0 {
        return None;
    }

    // Built where the caller holds it: the geometry is larger than a few registers.
    let mut gemm = geometry(&axes, (left, right), output);
    if axes.right_batch.is_empty() {
        fold(&mut gemm, left.spec().layout, output.spec().layout);
    }
    Some(gemm)
}

/// Matrix geometry for a nonempty output, including an empty contraction.
///
/// The packed float path treats `K = 0` as a zero fill and does not build a plan.
/// Integer matmul uses this geometry so the same blocked store writes the zeros; its
/// teams share the batch, so its leading axes stay a batch walk.
pub(in crate::ops::matmul) fn gemm_geometry(
    left: KernelInput<'_>,
    right: KernelInput<'_>,
    output: &KernelOutput<'_>,
) -> Gemm {
    let axes = normalized_axes(left.spec().layout.shape(), right.spec().layout.shape());
    geometry(&axes, (&left, &right), output)
}

#[inline(always)]
fn geometry(
    axes: &MatmulAxes<'_>,
    (left, right): (&KernelInput<'_>, &KernelInput<'_>),
    output: &KernelOutput<'_>,
) -> Gemm {
    let out_layout = output.spec().layout;
    let (left_row, left_k) = left_matrix_strides(left.spec().layout, axes.left_vector);
    let (right_n, right_k) = right_matrix_strides(right.spec().layout, axes.right_vector);
    let (out_row, out_n) = out_matrix_strides(out_layout, axes.left_vector, axes.right_vector);

    Gemm {
        epilogue: std::ptr::null(),
        finish_nan: true,
        left: left.as_ptr(),
        right: right.as_ptr(),
        out: std::ptr::null_mut(),
        rows: axes.rows,
        n: axes.n,
        k: axes.k,
        left_row,
        left_k,
        right_n,
        right_k,
        out_row,
        out_n,
        batch_rank: axes.left_batch.len().max(axes.right_batch.len()),
        left_prefix: prefix_len(left.spec().layout.rank(), axes.left_vector),
        right_prefix: prefix_len(right.spec().layout.rank(), axes.right_vector),
        left_off: left.spec().layout.byte_offset(),
        right_off: right.spec().layout.byte_offset(),
        out_off: out_layout.byte_offset(),
        bias: std::ptr::null(),
        bias_stride: 0,
        bias_off: 0,
    }
}

/// Rows of a left operand `[.., L, K]` when its leading axes fold into them, with the
/// bytes between successive rows.
///
/// Beside a right operand without batch extents every leading index of the left operand
/// is one row of one product. The rows are evenly spaced when each leading axis steps
/// over exactly the rows inside it (`stride_B == L * stride_L`, and so on outward); an
/// axis of extent one steps nowhere and is skipped. Expanded and permuted leading axes
/// do not fold, and neither does a product whose output is not row-major.
#[inline]
pub(crate) fn folded_rows(left: &Layout, output: &Layout) -> Option<(usize, isize)> {
    let rank = left.rank();
    if rank < 3 {
        return None;
    }

    let (shape, strides) = (left.shape(), left.byte_strides());
    // One row folds beside any output: no row follows it. Whether a call holds one row is
    // then a matter of its extents alone, as the product of a one-row `linear` requires.
    let single = shape[..rank - 1].iter().all(|&extent| extent == 1);
    if !single && !output.is_contiguous() {
        return None;
    }

    let mut rows = 1usize;
    let mut stride = strides[rank - 2];

    for axis in (0..rank - 1).rev() {
        if shape[axis] == 1 {
            continue;
        }
        if rows == 1 {
            stride = strides[axis];
        } else if strides[axis] != isize::try_from(rows).ok()?.checked_mul(stride)? {
            return None;
        }
        rows = rows.checked_mul(shape[axis])?;
    }

    Some((rows, stride))
}

/// Makes `gemm` one product over the folded rows of `left`; a `gemm` whose rows do not
/// fold keeps its batch walk. The right operand has no batch extents.
#[inline]
pub(in crate::ops::matmul) fn fold(gemm: &mut Gemm, left: &Layout, output: &Layout) {
    let Some((rows, left_row)) = folded_rows(left, output) else {
        return;
    };

    // A row-major output holds a folded row's columns adjacently and the rows in order.
    gemm.rows = rows;
    gemm.left_row = left_row;
    gemm.out_row = (gemm.n * output.element_stride()) as isize;
    gemm.batch_rank = 0;
    gemm.left_prefix = 0;
    gemm.right_prefix = 0;
}

pub(in crate::ops::matmul) fn left_matrix_strides(layout: &Layout, vector: bool) -> (isize, isize) {
    let strides = layout.byte_strides();
    if vector {
        (0, strides[0])
    } else {
        let rank = layout.rank();
        (strides[rank - 2], strides[rank - 1])
    }
}

pub(in crate::ops::matmul) fn right_matrix_strides(
    layout: &Layout,
    vector: bool,
) -> (isize, isize) {
    let strides = layout.byte_strides();
    if vector {
        (0, strides[0])
    } else {
        let rank = layout.rank();
        (strides[rank - 1], strides[rank - 2])
    }
}

pub(in crate::ops::matmul) fn out_matrix_strides(
    layout: &Layout,
    left_vector: bool,
    right_vector: bool,
) -> (isize, isize) {
    let strides = layout.byte_strides();
    match (left_vector, right_vector) {
        (true, true) => (0, 0),
        (true, false) => (0, strides[layout.rank() - 1]),
        (false, true) => (strides[layout.rank() - 1], 0),
        (false, false) => {
            let rank = layout.rank();
            (strides[rank - 2], strides[rank - 1])
        }
    }
}

#[inline]
pub(in crate::ops::matmul) fn prefix_len(rank: usize, vector: bool) -> usize {
    if vector { 0 } else { rank - 2 }
}

/// Leading-batch prefix of a layout used by [`fill_prefix`].
pub(in crate::ops::matmul) struct Prefix<'a> {
    pub(in crate::ops::matmul) layout: &'a Layout,
    pub(in crate::ops::matmul) prefix_len: usize,
}

pub(in crate::ops::matmul) fn fill_prefix(
    prefix: Prefix<'_>,
    dest: &mut [isize],
    out_prefix: &[usize],
) {
    // An unbatched product has no prefix axes to map.
    if dest.is_empty() {
        return;
    }

    let leading = out_prefix.len() - prefix.prefix_len;
    let in_shape = prefix.layout.shape();
    let in_strides = prefix.layout.byte_strides();
    let mapped = &in_shape[..prefix.prefix_len];
    let out_mapped = &out_prefix[leading..];

    if mapped == out_mapped {
        dest[..leading].fill(0);
        dest[leading..].copy_from_slice(&in_strides[..prefix.prefix_len]);
        return;
    }

    for (index, slot) in dest.iter_mut().enumerate() {
        if index < leading {
            *slot = 0;
            continue;
        }

        let in_index = index - leading;
        if in_shape[in_index] == 1 && out_prefix[index] != 1 {
            *slot = 0;
        } else {
            *slot = in_strides[in_index];
        }
    }
}

pub(in crate::ops::matmul) fn offset_at(
    base: usize,
    index: usize,
    axes: (&[usize], &[isize]),
) -> usize {
    let (shape, strides) = axes;
    let mut remaining = index;
    let mut offset = base;

    for dim in (0..shape.len()).rev() {
        let size = shape[dim].max(1);
        let coord = remaining % size;
        remaining /= size;
        offset = offset.wrapping_add_signed((coord as isize).wrapping_mul(strides[dim]));
    }

    offset
}
