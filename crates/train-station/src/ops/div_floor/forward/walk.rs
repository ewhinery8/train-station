//! The broadcast walker shared by the floor operations and the half quotient: one element pair per
//! output slot.

use crate::kernel::{KernelInput, KernelOutput};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::cpu::{
    Offsets, StridedAxes, advance_offsets, fill_input_strides, packed_elementwise,
};
use crate::ops::shared::lane_ops::LaneElement;
use crate::ops::shared::simd::PackedRange;

/// Applies `rule` (the floor remainder or the floor quotient) to each element of `span`.
///
/// # Safety
/// `span` covers initialized `E` inputs and exclusive output slots for `start..end`; view offsets
/// may be unaligned.
#[inline(always)]
pub(in crate::ops) unsafe fn apply_span<E: LaneElement>(
    span: PackedRange<E>,
    rule: impl Fn(E, E) -> E,
) {
    for index in span.start..span.end {
        // SAFETY: the span covers initialized `E` bytes and exclusive output slots.
        unsafe {
            let value = rule(
                span.left.add(index).read_unaligned(),
                span.right.add(index).read_unaligned(),
            );
            span.out.add(index).write_unaligned(value);
        }
    }
}

/// Walks any layout the signature admits, serially: the packed fast path, else the broadcast
/// odometer. A zero-element output neither reads nor writes.
pub(in crate::ops) fn apply_walk<E: LaneElement>(
    [left, right]: [KernelInput<'_>; 2],
    output: &mut KernelOutput<'_>,
    rule: impl Fn(E, E) -> E,
) {
    let left_layout = left.spec().layout;
    let right_layout = right.spec().layout;
    let destination = output.spec().layout;
    let numel = destination.numel();
    if numel == 0 {
        return;
    }

    if packed_elementwise(left_layout, right_layout, destination) {
        let span = PackedRange::<E>::from_inputs([left, right], output, (0, numel));
        // SAFETY: packed inputs cover `numel` initialized elements; the output is exclusive.
        unsafe { apply_span(span, rule) };
        return;
    }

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
    let mut walk = StridedAxes {
        shape: destination.shape(),
        left_strides,
        right_strides,
        out_strides: destination.byte_strides(),
        coords,
    };
    let (left_base, right_base, out_base) = (left.as_ptr(), right.as_ptr(), output.as_mut_ptr());
    let mut offsets = Offsets {
        left: left_layout.byte_offset(),
        right: right_layout.byte_offset(),
        out: destination.byte_offset(),
    };

    for index in 0..numel {
        // SAFETY: the odometer stays on initialized layout-proven element byte spans, including
        // unaligned view offsets; the fresh packed output has no aliases.
        unsafe {
            let value = rule(
                left_base.add(offsets.left).cast::<E>().read_unaligned(),
                right_base.add(offsets.right).cast::<E>().read_unaligned(),
            );
            out_base.add(offsets.out).cast::<E>().write_unaligned(value);
        }
        if index + 1 == numel {
            break;
        }
        advance_offsets(&mut offsets, &mut walk);
    }
}
