//! Scalar CPU loops for matmul. Contiguous-K inner loop beside strided fallback.

use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, IsaLane, KernelCall, KernelConfiguration, KernelInput,
    KernelOutput, MatmulSpec, TileFeed, across_rows, cap_workers, detected_l1, detected_l2,
    detected_l3, hybrid_or_unknown_cores, matmul_candidates,
};
use crate::layout::Layout;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::cpu::{Offsets, StridedAxes};
use crate::ops::shared::simd::Isa;

use super::cpu_team::matmul_cpu_team;
use super::microkernel::GemmElement;
use super::{gemm, gemm::setup::Prefix};
use crate::ops::matmul::axes::{MatmulAxes, normalized_axes};
use crate::ops::matmul::contract::{MatmulPlan, matmul_batches};

#[derive(Clone, Copy)]
pub(in crate::ops::matmul) struct Inputs<'a> {
    pub(in crate::ops::matmul) left: KernelInput<'a>,
    pub(in crate::ops::matmul) right: KernelInput<'a>,
}

pub(in crate::ops::matmul) fn matmul_configs(
    query: ConfigurationQuery<'_>,
    isa: IsaLane,
) -> ConfigurationSet {
    let signature = query.signature();
    if signature
        .inputs
        .first()
        .is_some_and(|input| crate::ops::shared::half_reduce::is_half(input.dtype))
    {
        return super::half::configurations(query, isa);
    }

    let dtype_bytes = signature_dtype_bytes(signature);
    let (jobs, shape, feed) = if signature.inputs.len() == 2 && signature.outputs.len() == 1 {
        let left = signature.inputs[0].layout;
        let right = signature.inputs[1].layout;
        let out = signature.outputs[0].layout;
        (
            matmul_jobs(left, right, out),
            matmul_shape(left, right, out),
            tile_feed(left, right, dtype_bytes),
        )
    } else {
        (0, (1, 0, 0, 0), TileFeed::PerTile)
    };

    let extent = ContractionExtent {
        dtype_bytes,
        jobs,
        shape,
        feed,
    };

    matmul_candidates(contraction_spec(query, isa, extent))
}

/// Per-op half of a contraction `MatmulSpec`: element width, job count and `(batch, rows,
/// columns, k)`.
#[derive(Clone, Copy)]
pub(crate) struct ContractionExtent {
    pub(crate) dtype_bytes: u16,
    pub(crate) jobs: usize,
    pub(crate) shape: (usize, usize, usize, usize),
    pub(crate) feed: TileFeed,
}

/// How the matrices of these layouts reach a register tile.
///
/// A tile reads a left row's K terms and a right K row's columns as adjacent elements. The
/// byte distance between right K rows decides whether live rows collide in L1.
fn tile_feed(left: &Layout, right: &Layout, dtype_bytes: u16) -> TileFeed {
    let axes = normalized_axes(left.shape(), right.shape());
    let bytes = isize::from(dtype_bytes as i16);
    let (_, left_k) = gemm::setup::left_matrix_strides(left, axes.left_vector);
    let (right_n, right_k) = gemm::setup::right_matrix_strides(right, axes.right_vector);

    let (left, right) = (
        axes.k > 1 && left_k != bytes,
        axes.n > 1 && right_n != bytes,
    );
    // A few rows run across a right operand whose columns each hold their K terms
    // adjacently, as the drivers decide from the same strides (`super::whole`).
    if right && right_k == bytes && axes.rows <= across_rows(usize::from(dtype_bytes)) {
        return TileFeed::Across;
    }
    if left || right {
        return TileFeed::Strided { left, right };
    }

    TileFeed::InPlace {
        right_row_bytes: right_k.unsigned_abs() as u64,
    }
}

/// The `MatmulSpec` shared by the matmul and linear configurations: the per-op extent in,
/// hardware and proposal fields from the query.
#[inline(always)]
pub(crate) fn contraction_spec(
    query: ConfigurationQuery<'_>,
    isa: IsaLane,
    extent: ContractionExtent,
) -> MatmulSpec {
    let ContractionExtent {
        dtype_bytes,
        jobs,
        shape: (batch, rows, columns, k),
        feed,
    } = extent;
    let blocked = isa != IsaLane::Scalar;
    MatmulSpec {
        isa: if blocked { isa } else { IsaLane::Scalar },
        jobs,
        worker_limit: cap_workers(query),
        batch,
        rows,
        columns,
        k,
        dtype_bytes,
        blocked,
        l1_bytes: detected_l1(query),
        l2_bytes: detected_l2(query),
        l3_bytes: detected_l3(query),
        hybrid_or_unknown: hybrid_or_unknown_cores(query),
        proposal: query.proposal(),
        feed,
    }
}

/// Element width of the output (or, failing that, the left operand).
fn signature_dtype_bytes(signature: crate::kernel::KernelSignature<'_>) -> u16 {
    signature
        .outputs
        .first()
        .or(signature.inputs.first())
        .map_or(4, |spec| spec.layout.element_stride().max(1) as u16)
}

fn matmul_jobs(left: &Layout, right: &Layout, out: &Layout) -> usize {
    if out.numel() == 0 {
        return 0;
    }

    let (batch, rows, _, _) = matmul_shape(left, right, out);
    batch.saturating_mul(rows.max(1))
}

/// `(batch, rows, columns, k)` of the products the drivers run: one product over every
/// leading index of the left operand when its leading axes fold.
fn matmul_shape(left: &Layout, right: &Layout, out: &Layout) -> (usize, usize, usize, usize) {
    let axes = normalized_axes(left.shape(), right.shape());
    if axes.right_batch.is_empty()
        && out.numel() != 0
        && let Some((rows, _)) = gemm::setup::folded_rows(left, out)
    {
        return (1, rows, axes.n, axes.k);
    }

    let batch_rank = axes.left_batch.len().max(axes.right_batch.len());
    let batch = if batch_rank == 0 || out.rank() < batch_rank {
        1
    } else {
        out.shape()[..batch_rank].iter().copied().product()
    };
    (batch, axes.rows, axes.n, axes.k)
}

pub(in crate::ops::matmul) fn matmul_cpu_configured<T: GemmElement>(
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError> {
    let inputs = call.bound_inputs();
    if let Some(gemm) = gemm::setup::gemm_from(&inputs[0], &inputs[1], &call.outputs()[0])
        && gemm.n == 1
    {
        // The scalar kernel runs the same tree with the scalar leaf.
        return crate::ops::matmul::column::run::<T>(Isa::Sse, call, &gemm);
    }

    let left = call.inputs()[0];
    let right = call.inputs()[1];
    let workers = call
        .configuration()
        .unwrap_or(KernelConfiguration::OPAQUE)
        .workers()
        .max(1) as usize;
    let tile_m = call
        .configuration()
        .map(|configuration| configuration.tile_m() as usize)
        .unwrap_or(1)
        .max(1);

    if workers <= 1 {
        matmul_cpu::<T>(left, right, &mut call.outputs()[0]);
        return Ok(());
    }

    matmul_cpu_team::<T>(call, workers, tile_m)
}

pub(in crate::ops::matmul) fn matmul_cpu<T: GemmElement>(
    left: KernelInput<'_>,
    right: KernelInput<'_>,
    output: &mut KernelOutput<'_>,
) {
    if output.spec().layout.numel() == 0 {
        return;
    }

    let axes = normalized_axes(left.spec().layout.shape(), right.spec().layout.shape());

    if axes.k == 0 {
        zero_packed::<T>(output);
        return;
    }

    let inputs = Inputs { left, right };
    let plan = matmul_plan(inputs, output, &axes);
    matmul_batch::<T>(inputs, output, plan);
}

pub(in crate::ops::matmul) fn zero_packed<T: GemmElement>(output: &mut KernelOutput<'_>) {
    let layout = output.spec().layout;
    let mut out = output.as_mut_ptr().wrapping_add(layout.byte_offset());
    let stride = layout.element_stride();

    for _ in 0..layout.numel() {
        // SAFETY: infer built a packed nonempty dest; realize gave exclusive storage.
        unsafe {
            out.cast::<T>().write(T::ZERO);
            out = out.add(stride);
        }
    }
}

pub(in crate::ops::matmul) fn matmul_plan(
    inputs: Inputs<'_>,
    output: &KernelOutput<'_>,
    axes: &MatmulAxes<'_>,
) -> MatmulPlan {
    let left_layout = inputs.left.spec().layout;
    let right_layout = inputs.right.spec().layout;
    let out_layout = output.spec().layout;
    let (left_row_stride, left_k_stride) =
        gemm::setup::left_matrix_strides(left_layout, axes.left_vector);
    let (right_n_stride, right_k_stride) =
        gemm::setup::right_matrix_strides(right_layout, axes.right_vector);
    let (out_row_stride, out_n_stride) =
        gemm::setup::out_matrix_strides(out_layout, axes.left_vector, axes.right_vector);
    let element_stride = out_layout.element_stride();
    let k_step = element_stride as isize;

    MatmulPlan {
        left: inputs.left.as_ptr(),
        right: inputs.right.as_ptr(),
        out: std::ptr::null_mut(),
        rows: axes.rows,
        n: axes.n,
        k: axes.k,
        left_row_stride,
        left_k_stride,
        right_n_stride,
        right_k_stride,
        out_row_stride,
        out_n_stride,
        element_stride,
        contiguous_k: left_k_stride == k_step && right_k_stride == k_step,
        batch_rank: axes.left_batch.len().max(axes.right_batch.len()),
        left_prefix: gemm::setup::prefix_len(left_layout.rank(), axes.left_vector),
        right_prefix: gemm::setup::prefix_len(right_layout.rank(), axes.right_vector),
        left_off: left_layout.byte_offset(),
        right_off: right_layout.byte_offset(),
        out_off: out_layout.byte_offset(),
    }
}

fn matmul_batch<T: GemmElement>(
    inputs: Inputs<'_>,
    output: &mut KernelOutput<'_>,
    mut plan: MatmulPlan,
) {
    let rank = plan.batch_rank;
    let out_layout = output.spec().layout;
    let shape = &out_layout.shape()[..rank];

    let mut inline_left = [0isize; INLINE_RANK];
    let mut inline_right = [0isize; INLINE_RANK];
    let mut inline_coords = [0usize; INLINE_RANK];
    let (mut heap_left, mut heap_right, mut heap_coords);

    let (left_strides, right_strides, coords) = if rank <= INLINE_RANK {
        (
            &mut inline_left[..rank],
            &mut inline_right[..rank],
            &mut inline_coords[..rank],
        )
    } else {
        heap_left = vec![0; rank];
        heap_right = vec![0; rank];
        heap_coords = vec![0; rank];
        (
            &mut heap_left[..],
            &mut heap_right[..],
            &mut heap_coords[..],
        )
    };

    gemm::setup::fill_prefix(
        Prefix {
            layout: inputs.left.spec().layout,
            prefix_len: plan.left_prefix,
        },
        left_strides,
        shape,
    );
    gemm::setup::fill_prefix(
        Prefix {
            layout: inputs.right.spec().layout,
            prefix_len: plan.right_prefix,
        },
        right_strides,
        shape,
    );

    plan.out = output.as_mut_ptr();
    let bases = Offsets {
        left: plan.left_off,
        right: plan.right_off,
        out: plan.out_off,
    };

    // SAFETY: expanded batch dims use stride 0; offsets stay in proven layout spans.
    unsafe {
        matmul_batches::<T>(
            plan,
            bases,
            &mut StridedAxes {
                shape,
                left_strides,
                right_strides,
                out_strides: &out_layout.byte_strides()[..rank],
                coords,
            },
        );
    }
}

#[inline]
pub(in crate::ops::matmul) fn partition_tiles(
    jobs: usize,
    rank: usize,
    workers: usize,
) -> (usize, usize) {
    // Jobs are already output tiles; snapping their indices to F32 cache lines
    // unbalances teams (38 tiles across four workers used to split 16/3/13/6).
    let size = jobs / workers;
    let remainder = jobs % workers;
    let start = rank * size + rank.min(remainder);
    (start, start + size + usize::from(rank < remainder))
}
