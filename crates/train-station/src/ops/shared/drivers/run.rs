//! Runners that apply a unary or binary body over a kernel call: packed, strided and
//! ISA-dispatched paths. Re-exports the registration helpers of `drivers_register`.

#![allow(clippy::redundant_locals)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::x86::{run_packed_binary, run_packed_unary};
use crate::error::TensorError;
use crate::kernel::{
    KernelCall, KernelConfiguration, KernelOutcome, TailStrategy, partition_contiguous,
};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::cpu::{
    Offsets, StridedAxes, UnaryOffsets, UnaryStridedAxes, advance_offsets, advance_unary_offsets,
    fill_input_strides,
};
use crate::ops::shared::drivers::launch::{run_binary_live, run_unary_live};
use crate::ops::shared::drivers::live::LiveDispatch;
use crate::ops::shared::drivers::{
    SpanClass, packed_binary_tile, packed_unary_tile, ranked_layout, walk_tiles,
};
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::simd::{Isa, PackedRange, PackedUnary};
use crate::ops::shared::span::{binary_plan, unary_plan};

/// Masked vector edge only when the schedule names it; otherwise `F32x1` cleanup.
pub(crate) fn mask_tail(isa: Option<Isa>, tail: TailStrategy) -> bool {
    tail == TailStrategy::MaskedEdge && matches!(isa, Some(Isa::Avx2 | Isa::Avx512))
}

/// [`run_binary_body_of`] for F32.
pub(crate) fn run_binary_body<B: BinaryBody>(
    body: B,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    run_binary_body_of::<B, f32>(body, isa, call)
}

/// Whether the right operand of `call` is a single element: one element, or every extent above
/// one at stride zero (ATen's `TensorIterator::is_scalar` for the divisor).
pub(crate) fn right_is_single_element(call: &KernelCall<'_>) -> bool {
    let layout = call.inputs()[1].spec().layout;
    layout.numel() <= 1
        || layout
            .shape()
            .iter()
            .zip(layout.byte_strides())
            .all(|(&extent, &stride)| extent == 1 || stride == 0)
}

/// Run a binary body over elements of type `E` in the layout class of the call.
pub(crate) fn run_binary_body_of<B: BinaryBody, E: LaneElement>(
    body: B,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    #[cfg(test)]
    crate::runtime::note_numeric_affinity();
    #[cfg(test)]
    let _stage = crate::ops::shared::span::tests::DriverStage::enter();

    let left = call.inputs()[0];
    let right = call.inputs()[1];
    let out = call.outputs()[0].spec().layout;
    let plan = binary_plan(left.spec().layout, right.spec().layout, out);

    match plan.class {
        SpanClass::PackedContiguous => run_binary_packed::<B, E>(body, isa, call),
        SpanClass::GeneralStrided => run_binary_strided::<B, E>(body, call),
        SpanClass::ScalarSplat | SpanClass::RowBroadcast | SpanClass::ContiguousInner => {
            run_binary_live::<B, E>(body, call, LiveDispatch { isa, plan: &plan })
        }
    }
}

fn run_binary_packed<B: BinaryBody, E: LaneElement>(
    body: B,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let left = call.inputs()[0];
    let right = call.inputs()[1];
    let numel = call.outputs()[0].spec().layout.numel();
    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let configuration = call.configuration().unwrap_or(KernelConfiguration::OPAQUE);
    let workers = configuration.workers().max(1) as usize;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let mask = mask_tail(isa, configuration.tail());
    let span = PackedRange::<E>::from_inputs([left, right], &mut call.outputs()[0], (0, numel));

    call.run_ranked(
        workers,
        ranked_layout(|rank| {
            if rank >= workers {
                return;
            }

            let (start, end) = partition_contiguous(numel, rank, workers);

            // Capture the whole Sync range (Rust 2021 disjoint field capture would not be Sync).
            let span = span;
            walk_tiles::<E>(start, end, |tile_start, tile_end| {
                // SAFETY: layout strides address initialized inputs and the exclusive output.
                unsafe {
                    match isa {
                        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                        Some(isa) => run_packed_binary::<B, E>(
                            body, isa, mask, span.left, span.right, span.out, tile_start, tile_end,
                        ),
                        _ => packed_binary_tile::<B, E::Scalar>(
                            body, span.left, span.right, span.out, tile_start, tile_end, false,
                        ),
                    }
                };
            });
        }),
    )?;

    Ok(KernelOutcome::Ready)
}

fn run_binary_strided<B: BinaryBody, E: LaneElement>(
    body: B,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let left = call.inputs()[0];
    let right = call.inputs()[1];
    let destination = call.outputs()[0].spec().layout;
    if destination.numel() == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let left_layout = left.spec().layout;
    let right_layout = right.spec().layout;
    let mut offsets = Offsets {
        left: left_layout.byte_offset(),
        right: right_layout.byte_offset(),
        out: destination.byte_offset(),
    };

    let rank = destination.rank();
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

    fill_input_strides(left_layout, destination.shape(), left_strides);
    fill_input_strides(right_layout, destination.shape(), right_strides);

    let left_base = left.as_ptr();
    let right_base = right.as_ptr();
    let out_base = call.outputs()[0].as_mut_ptr();

    if rank == 2 {
        // SAFETY: broadcast strides address initialized inputs; the output is
        // exclusive packed elements, including each row's final logical element.
        unsafe {
            binary_rows::<B, E>(
                body,
                (left_base, right_base, out_base),
                (destination.shape(), [left_strides, right_strides], offsets),
            );
        }
        return Ok(KernelOutcome::Ready);
    }

    // SAFETY: broadcast strides from validated layouts; exclusive output.
    unsafe {
        let mut walk = StridedAxes {
            shape: destination.shape(),
            left_strides,
            right_strides,
            out_strides: destination.byte_strides(),
            coords,
        };
        for index in 0..destination.numel() {
            let lhs = E::Scalar::load(left_base.add(offsets.left).cast());
            let rhs = E::Scalar::load(right_base.add(offsets.right).cast());
            E::Scalar::run_binary(body, lhs, rhs).store(out_base.add(offsets.out).cast());
            if index + 1 == destination.numel() {
                break;
            }
            advance_offsets(&mut offsets, &mut walk);
        }
    }

    Ok(KernelOutcome::Ready)
}

/// # Safety
/// `geometry` describes initialized input starts and an exclusive packed
/// output. Signed and broadcast strides stay in the validated layout spans.
unsafe fn binary_rows<B: BinaryBody, E: LaneElement>(
    body: B,
    bases: (*const u8, *const u8, *mut u8),
    geometry: (&[usize], [&[isize]; 2], Offsets),
) {
    let (left, right, output) = bases;
    let (shape, [left_strides, right_strides], mut row) = geometry;
    for outer in 0..shape[0] {
        let mut left_offset = row.left;
        let mut right_offset = row.right;
        for inner in 0..shape[1] {
            let index = outer * shape[1] + inner;
            // SAFETY: this row/column is a logical initialized input element
            // and its disjoint packed output slot, including signed/zero strides.
            unsafe {
                let lhs = E::Scalar::load(left.add(left_offset).cast());
                let rhs = E::Scalar::load(right.add(right_offset).cast());
                let value = E::Scalar::run_binary(body, lhs, rhs);
                value.store(output.add(row.out + index * E::BYTES).cast());
            }

            left_offset = left_offset.wrapping_add_signed(left_strides[1]);
            right_offset = right_offset.wrapping_add_signed(right_strides[1]);
        }

        row.left = row.left.wrapping_add_signed(left_strides[0]);
        row.right = row.right.wrapping_add_signed(right_strides[0]);
    }
}

/// [`run_unary_body_of`] for F32.
pub(crate) fn run_unary_body<B: UnaryBody>(
    body: B,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    run_unary_body_of::<B, f32>(body, isa, call)
}

/// Run a unary body over elements of type `E` in the layout class of the call.
pub(crate) fn run_unary_body_of<B: UnaryBody, E: LaneElement>(
    body: B,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    #[cfg(test)]
    crate::runtime::note_numeric_affinity();
    #[cfg(test)]
    let _stage = crate::ops::shared::span::tests::DriverStage::enter();

    let input = call.inputs()[0];
    let out = call.outputs()[0].spec().layout;
    let plan = unary_plan(input.spec().layout, out);

    match plan.class {
        SpanClass::PackedContiguous => run_unary_packed::<B, E>(body, isa, call),
        SpanClass::GeneralStrided => run_unary_strided::<B, E>(body, call),
        SpanClass::ScalarSplat | SpanClass::RowBroadcast | SpanClass::ContiguousInner => {
            run_unary_live::<B, E>(body, call, LiveDispatch { isa, plan: &plan })
        }
    }
}

fn run_unary_packed<B: UnaryBody, E: LaneElement>(
    body: B,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let input = call.inputs()[0];
    let numel = call.outputs()[0].spec().layout.numel();
    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let configuration = call.configuration().unwrap_or(KernelConfiguration::OPAQUE);
    let workers = configuration.workers().max(1) as usize;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let mask = mask_tail(isa, configuration.tail());
    let span = PackedUnary::<E>::from_input(input, &mut call.outputs()[0]);

    call.run_ranked(
        workers,
        ranked_layout(|rank| {
            if rank >= workers {
                return;
            }

            let (start, end) = partition_contiguous(numel, rank, workers);
            let span = span;
            walk_tiles::<E>(start, end, |tile_start, tile_end| {
                // SAFETY: layout strides address initialized inputs and the exclusive output.
                unsafe {
                    match isa {
                        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                        Some(isa) => run_packed_unary::<B, E>(
                            body, isa, mask, span.input, span.out, tile_start, tile_end,
                        ),
                        _ => packed_unary_tile::<B, E::Scalar>(
                            body, span.input, span.out, tile_start, tile_end, false,
                        ),
                    }
                };
            });
        }),
    )?;

    Ok(KernelOutcome::Ready)
}

fn run_unary_strided<B: UnaryBody, E: LaneElement>(
    body: B,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let input = call.inputs()[0];
    let destination = call.outputs()[0].spec().layout;
    if destination.numel() == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let source = input.spec().layout;
    let mut offsets = UnaryOffsets {
        input: source.byte_offset(),
        out: destination.byte_offset(),
    };

    let rank = destination.rank();
    let mut inline_coords = [0usize; INLINE_RANK];
    let mut heap_coords;
    let coords = if rank <= INLINE_RANK {
        &mut inline_coords[..rank]
    } else {
        heap_coords = vec![0; rank];
        &mut heap_coords[..]
    };

    let mut inline_input = [0isize; INLINE_RANK];
    let mut heap_input;
    let input_strides = if rank <= INLINE_RANK {
        fill_input_strides(source, destination.shape(), &mut inline_input[..rank]);
        &inline_input[..rank]
    } else {
        heap_input = vec![0; rank];
        fill_input_strides(source, destination.shape(), &mut heap_input);
        heap_input.as_slice()
    };

    let in_base = input.as_ptr();
    let out_base = call.outputs()[0].as_mut_ptr();

    // SAFETY: layout strides address initialized inputs and the exclusive output.
    unsafe {
        let mut walk = UnaryStridedAxes {
            shape: destination.shape(),
            input_strides,
            out_strides: destination.byte_strides(),
            coords,
        };
        for index in 0..destination.numel() {
            let value_in = E::Scalar::load(in_base.add(offsets.input).cast());
            E::Scalar::run_unary(body, value_in).store(out_base.add(offsets.out).cast());
            if index + 1 == destination.numel() {
                break;
            }
            advance_unary_offsets(&mut offsets, &mut walk);
        }
    }

    Ok(KernelOutcome::Ready)
}

pub(crate) use super::register::{ElementwiseNames, PrioritySlot, isa_lane, register_elementwise};
