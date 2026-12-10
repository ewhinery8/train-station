//! F16 and Bf16 floor remainder bodies, as ATen's `remainder_kernel` answers them (PyTorch v2.14.0).
//!
//! Each element widens both halves exactly, takes the F32 floor remainder and narrows the result
//! once. The native `fmod` of two halves is exact in F32 (24 >= 2 * 11 + 2 for F16 and the same
//! holds for Bf16) and the correction adds the divisor to the modulus, so the one narrowing is the
//! only rounding; there is no single-element-divisor class as there is for `div_floor`.
//!
//! Every ISA entry of the operation runs this one body, as `fmod` and `div_floor` do: the floor
//! remainder has no vector instruction, and the half widen/narrow around the scalar rule is integer
//! work. A half call is a serial strided call with no team, because the 2-byte element has no
//! vector class.

use crate::dtype::{Bf16, F16, F16_DTYPE, Half};
use crate::error::TensorError;
use crate::kernel::KernelCall;
use crate::ops::div_floor::element::FloorElement;
use crate::ops::div_floor::forward::walk::apply_walk;
use crate::ops::shared::lane_ops::LaneElement;

/// Runs a half call serially.
// Out of line: the F32 entries pay only the dtype test.
#[inline(never)]
pub(in crate::ops::remainder) fn run(call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    if call.inputs()[0].spec().dtype == F16_DTYPE.identity() {
        run_of::<F16>(call)
    } else {
        run_of::<Bf16>(call)
    }
}

fn run_of<H: Half + LaneElement>(call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    let inputs = [call.inputs()[0], call.inputs()[1]];
    apply_walk::<H>(inputs, &mut call.outputs()[0], element::<H>);

    Ok(())
}

/// The F32 floor remainder of the widened operands, narrowed once.
#[inline(always)]
pub(in crate::ops::remainder) fn element<H: Half>(dividend: H, divisor: H) -> H {
    H::narrow(f32::floor_remainder(dividend.widen(), divisor.widen()))
}

#[cfg(test)]
mod tests;
