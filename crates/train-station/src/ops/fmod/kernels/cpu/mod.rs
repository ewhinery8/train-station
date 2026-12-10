//! F32, F16 and Bf16 CPU walker for broadcast `fmod`. Total: a zero divisor gives NaN,
//! as `fmod(x, 0)` does.

use crate::dtype::{Bf16, F16, Half};
use crate::kernel::{KernelInput, KernelOutput};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::cpu::{
    Offsets, StridedAxes, advance_offsets, fill_input_strides, packed_elementwise,
};

/// The native truncating fmod of one element pair.
///
/// A half widens exactly to F32, takes the F32 `fmod` (exact, so its result is representable in
/// the operand format) and narrows without rounding; ±0 follows the dividend, a zero divisor is
/// NaN, `fmod(x, ±inf)` is `x` and `fmod(±inf, y)` is NaN, as ATen's scalar lane.
pub(in crate::ops::fmod) trait Fmod: Copy {
    fn fmod(self, divisor: Self) -> Self;
}

impl Fmod for f32 {
    #[inline(always)]
    fn fmod(self, divisor: Self) -> Self {
        self % divisor
    }
}

macro_rules! half_fmod {
    ($half:ty) => {
        impl Fmod for $half {
            #[inline(always)]
            fn fmod(self, divisor: Self) -> Self {
                <$half as Half>::narrow(Half::widen(self) % Half::widen(divisor))
            }
        }
    };
}

half_fmod!(F16);
half_fmod!(Bf16);

pub(in crate::ops::fmod) fn fmod_cpu<E: Fmod>(
    left: KernelInput<'_>,
    right: KernelInput<'_>,
    output: &mut KernelOutput<'_>,
) {
    let left_layout = left.spec().layout;
    let right_layout = right.spec().layout;
    let destination = output.spec().layout;

    if destination.numel() == 0 {
        return;
    }

    let plan = Plan {
        left: left.as_ptr(),
        right: right.as_ptr(),
        output: output.as_mut_ptr(),
        offsets: Offsets {
            left: left_layout.byte_offset(),
            right: right_layout.byte_offset(),
            out: destination.byte_offset(),
        },
        numel: destination.numel(),
        stride: destination.element_stride(),
    };

    if packed_elementwise(left_layout, right_layout, destination) {
        // SAFETY: packed F32 inputs cover `numel` initialized elements; output
        // is exclusive with the same native stride. Empty layouts returned above.
        unsafe { packed_fmod::<E>(plan) };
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

    // SAFETY: broadcast stride 0 maps to initialized input starts; other strides
    // come from validated layouts. The fresh packed output has no aliases.
    unsafe {
        strided_fmod::<E>(
            plan,
            &mut StridedAxes {
                shape: destination.shape(),
                left_strides,
                right_strides,
                out_strides: destination.byte_strides(),
                coords,
            },
        );
    }
}

struct Plan {
    left: *const u8,
    right: *const u8,
    output: *mut u8,
    offsets: Offsets,
    numel: usize,
    stride: usize,
}

/// # Safety
/// Pointers cover `numel` packed initialized `E` inputs and exclusive output
/// elements, starting at `offsets` and separated by `stride` bytes.
unsafe fn packed_fmod<E: Fmod>(plan: Plan) {
    let mut left = plan.left.wrapping_add(plan.offsets.left);
    let mut right = plan.right.wrapping_add(plan.offsets.right);
    let mut output = plan.output.wrapping_add(plan.offsets.out);

    for _ in 0..plan.numel {
        // SAFETY: each initialized `E` byte span is in-bounds; output is exclusive. View offsets may be unaligned.
        unsafe {
            let divisor = right.cast::<E>().read_unaligned();
            output
                .cast::<E>()
                .write_unaligned(left.cast::<E>().read_unaligned().fmod(divisor));
            left = left.add(plan.stride);
            right = right.add(plan.stride);
            output = output.add(plan.stride);
        }
    }
}

/// # Safety
/// Axes describe reachable initialized F32 inputs and exclusive output slots for
/// `plan.numel` nonempty logical elements, starting at `plan.offsets`.
unsafe fn strided_fmod<E: Fmod>(plan: Plan, walk: &mut StridedAxes<'_>) {
    let mut offsets = plan.offsets;

    for index in 0..plan.numel {
        // SAFETY: the odometer stays on initialized layout-proven element byte spans, including unaligned view offsets.
        unsafe {
            let divisor = plan.right.add(offsets.right).cast::<E>().read_unaligned();
            plan.output.add(offsets.out).cast::<E>().write_unaligned(
                plan.left
                    .add(offsets.left)
                    .cast::<E>()
                    .read_unaligned()
                    .fmod(divisor),
            );
        }

        if index + 1 == plan.numel {
            break;
        }
        advance_offsets(&mut offsets, walk);
    }
}

#[cfg(all(test, feature = "parallel"))]
mod tests;
