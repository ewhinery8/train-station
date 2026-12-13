//! CPU elementwise run loops.

use super::INLINE_RANK;
use super::cpu::{
    Offsets, StridedAxes, UnaryOffsets, UnaryStridedAxes, advance_offsets, advance_unary_offsets,
    fill_input_strides, packed_unary_widths, packed_widths,
};
use crate::kernel::{KernelInput, KernelOutput};

#[derive(Clone, Copy)]
struct BinaryPlan {
    left: *const u8,
    right: *const u8,
    output: *mut u8,
    offsets: Offsets,
    numel: usize,
    in_stride: usize,
    out_stride: usize,
}

#[derive(Clone, Copy)]
struct UnaryPlan {
    input: *const u8,
    output: *mut u8,
    offsets: UnaryOffsets,
    numel: usize,
    in_stride: usize,
    out_stride: usize,
}

/// Mixed-width packed/strided walker. `In` and `Out` match the stride pair.
pub(crate) fn binary_cpu<In: Copy, Out: Copy>(
    inputs: [KernelInput<'_>; 2],
    output: &mut KernelOutput<'_>,
    walk: ([usize; 2], impl Fn(In, In) -> Out),
) {
    #[cfg(test)]
    crate::runtime::note_numeric_affinity();
    let ([in_stride, out_stride], operation) = walk;
    let [left, right] = inputs.map(|input| input.spec().layout);
    let destination = output.spec().layout;

    if destination.numel() == 0 {
        return;
    }

    let plan = BinaryPlan {
        left: inputs[0].as_ptr(),
        right: inputs[1].as_ptr(),
        output: output.as_mut_ptr(),
        offsets: Offsets {
            left: left.byte_offset(),
            right: right.byte_offset(),
            out: destination.byte_offset(),
        },
        numel: destination.numel(),
        in_stride,
        out_stride,
    };

    if packed_widths([left, right, destination], [in_stride, out_stride]) {
        // SAFETY: both inputs are initialized packed `In` of the output shape;
        // destination is exclusive packed `Out`.
        unsafe { binary_packed(plan, operation) };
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

    fill_input_strides(left, destination.shape(), left_strides);
    fill_input_strides(right, destination.shape(), right_strides);

    // SAFETY: broadcast stride 0 maps to initialized input starts; other strides
    // come from validated layouts. The fresh packed output has no aliases.
    unsafe {
        binary_strided(
            plan,
            &mut StridedAxes {
                shape: destination.shape(),
                left_strides,
                right_strides,
                out_strides: destination.byte_strides(),
                coords,
            },
            operation,
        );
    }
}

/// Mixed-width unary walker. `In` and `Out` match the stride pair.
pub(crate) fn unary_cpu<In: Copy, Out: Copy>(
    input: KernelInput<'_>,
    output: &mut KernelOutput<'_>,
    walk: ([usize; 2], impl Fn(In) -> Out),
) {
    #[cfg(test)]
    crate::runtime::note_numeric_affinity();
    let ([in_stride, out_stride], operation) = walk;
    let source = input.spec().layout;
    let destination = output.spec().layout;

    if destination.numel() == 0 {
        return;
    }

    let plan = UnaryPlan {
        input: input.as_ptr(),
        output: output.as_mut_ptr(),
        offsets: UnaryOffsets {
            input: source.byte_offset(),
            out: destination.byte_offset(),
        },
        numel: destination.numel(),
        in_stride,
        out_stride,
    };

    if packed_unary_widths([source, destination], [in_stride, out_stride]) {
        // SAFETY: initialized packed `In` and exclusive packed `Out`, same shape.
        unsafe { unary_packed(plan, operation) };
        return;
    }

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

    // SAFETY: same-shape or broadcast unary; offsets stay in proven layout spans.
    unsafe {
        unary_strided(
            plan,
            &mut UnaryStridedAxes {
                shape: destination.shape(),
                input_strides,
                out_strides: destination.byte_strides(),
                coords,
            },
            operation,
        );
    }
}

/// # Safety
/// Pointers cover `numel` packed initialized `In` inputs and exclusive `Out`
/// elements, starting at `offsets` and separated by the planned strides.
unsafe fn binary_packed<In: Copy, Out: Copy>(plan: BinaryPlan, operation: impl Fn(In, In) -> Out) {
    let mut left = plan.left.wrapping_add(plan.offsets.left);
    let mut right = plan.right.wrapping_add(plan.offsets.right);
    let mut output = plan.output.wrapping_add(plan.offsets.out);

    for _ in 0..plan.numel {
        // SAFETY: each read/write is in-span; final advances are at most one-past.
        unsafe {
            let value = operation(left.cast::<In>().read(), right.cast::<In>().read());
            output.cast::<Out>().write(value);
            left = left.add(plan.in_stride);
            right = right.add(plan.in_stride);
            output = output.add(plan.out_stride);
        }
    }
}

/// # Safety
/// Axes describe reachable initialized `In` inputs and exclusive `Out` slots for
/// `plan.numel` nonempty logical elements, starting at `plan.offsets`.
unsafe fn binary_strided<In: Copy, Out: Copy>(
    plan: BinaryPlan,
    walk: &mut StridedAxes<'_>,
    operation: impl Fn(In, In) -> Out,
) {
    let mut offsets = plan.offsets;

    for index in 0..plan.numel {
        // SAFETY: the odometer stays on layout-proven scalar starts.
        unsafe {
            let value = operation(
                plan.left.add(offsets.left).cast::<In>().read(),
                plan.right.add(offsets.right).cast::<In>().read(),
            );
            plan.output.add(offsets.out).cast::<Out>().write(value);
        }
        if index + 1 == plan.numel {
            break;
        }
        advance_offsets(&mut offsets, walk);
    }
}

/// # Safety
/// Pointers cover `numel` packed initialized `In` inputs and exclusive `Out`
/// elements, starting at `offsets` and separated by the planned strides.
unsafe fn unary_packed<In: Copy, Out: Copy>(plan: UnaryPlan, operation: impl Fn(In) -> Out) {
    let mut input = plan.input.wrapping_add(plan.offsets.input);
    let mut output = plan.output.wrapping_add(plan.offsets.out);

    for _ in 0..plan.numel {
        // SAFETY: each step stays on an initialized `In` and an exclusive dest.
        unsafe {
            output
                .cast::<Out>()
                .write(operation(input.cast::<In>().read()));
            input = input.add(plan.in_stride);
            output = output.add(plan.out_stride);
        }
    }
}

/// # Safety
/// Axes describe reachable initialized `In` starts and exclusive `Out` slots for
/// `plan.numel` nonempty logical elements.
unsafe fn unary_strided<In: Copy, Out: Copy>(
    plan: UnaryPlan,
    walk: &mut UnaryStridedAxes<'_>,
    operation: impl Fn(In) -> Out,
) {
    let mut offsets = plan.offsets;

    for index in 0..plan.numel {
        // SAFETY: the odometer stays on layout-proven scalar starts.
        unsafe {
            plan.output
                .add(offsets.out)
                .cast::<Out>()
                .write(operation(plan.input.add(offsets.input).cast::<In>().read()));
        }
        if index + 1 == plan.numel {
            break;
        }
        advance_unary_offsets(&mut offsets, walk);
    }
}
