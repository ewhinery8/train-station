//! F16 and Bf16 `fmod` bodies: each element widens exactly, takes the F32 `fmod` and narrows
//! exactly (see [`super::cpu::Fmod`]). Every ISA entry of the operation runs this one body, because
//! `fmod` has no vector instruction and the widen/narrow around it is scalar integer work.

use crate::dtype::{BF16_DTYPE, Bf16, F16, F16_DTYPE};
use crate::error::TensorError;
use crate::kernel::KernelCall;
use crate::ops::shared::cpu::packed_elementwise;
use crate::ops::shared::simd::PackedRange;

use super::cpu::{Fmod, fmod_cpu};

/// Whether a call's operands are a half dtype (the F32 entry points handle everything else).
#[inline(always)]
pub(in crate::ops::fmod) fn is_half(call: &KernelCall<'_>) -> bool {
    let dtype = call.inputs()[0].spec().dtype;
    dtype == F16_DTYPE.identity() || dtype == BF16_DTYPE.identity()
}

/// Runs a half call serially: the span classifier has no vector class for a 2-byte element, so a
/// half call's configurations are the serial strided ones and no team is ever bound.
// Out of line: the F32 entries pay only the dtype test.
#[inline(never)]
pub(in crate::ops::fmod) fn run(call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    if call.inputs()[0].spec().dtype == F16_DTYPE.identity() {
        run_of::<F16>(call)
    } else {
        run_of::<Bf16>(call)
    }
}

fn run_of<E: Fmod>(call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    let left = call.inputs()[0];
    let right = call.inputs()[1];
    let numel = call.outputs()[0].spec().layout.numel();
    let packed = packed_elementwise(
        left.spec().layout,
        right.spec().layout,
        call.outputs()[0].spec().layout,
    );

    if !packed || numel == 0 {
        fmod_cpu::<E>(left, right, &mut call.outputs()[0]);
        return Ok(());
    }

    let span = PackedRange::<E>::from_inputs([left, right], &mut call.outputs()[0], (0, numel));
    // SAFETY: the layouts are packed and equal-shaped, so the span covers initialized inputs and
    // the exclusive output; view offsets may be unaligned.
    unsafe { fmod_span(span) };
    Ok(())
}

/// The native truncating fmod of each element of `span`.
///
/// # Safety
/// `span` covers initialized `E` inputs and exclusive output slots for `start..end`; view offsets
/// may be unaligned.
#[inline(always)]
unsafe fn fmod_span<E: Fmod>(span: PackedRange<E>) {
    for index in span.start..span.end {
        // SAFETY: the span covers initialized bytes and exclusive output slots.
        unsafe {
            span.out.add(index).write_unaligned(
                span.left
                    .add(index)
                    .read_unaligned()
                    .fmod(span.right.add(index).read_unaligned()),
            );
        }
    }
}
