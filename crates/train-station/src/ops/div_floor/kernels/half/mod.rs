//! F16 and Bf16 `div_floor` bodies, as ATen's `div_floor_kernel` runs them (PyTorch v2.14.0).
//!
//! The divisor's layout selects one of two classes, the one the truncating quotient shares:
//!
//! * A single-element divisor (one element, or every extent above one at stride zero) runs
//!   `c10::div_floor_floating` once in F32 and narrows the result to the half once.
//! * Any other divisor runs the vector body whose every step returns a half: the quotient, the
//!   remainder, the difference, the rebuilt quotient, the decrement, the fraction and the
//!   increment each round to the half before the next step reads it.
//!
//! Every ISA entry of the operation runs this one body, as `fmod` does: there is no vector floor
//! quotient instruction, and the half widen/narrow around the scalar rule is integer work. A half
//! call is a serial strided call with no team, because the 2-byte element has no vector class.

use crate::dtype::{BF16_DTYPE, Bf16, F16, F16_DTYPE, Half};
use crate::error::TensorError;
use crate::kernel::{ConfigurationQuery, ConfigurationSet, IsaLane, KernelCall};
use crate::ops::shared::cpu::direct_serial;
use crate::ops::shared::drivers::run::right_is_single_element;
use crate::ops::shared::lane_ops::LaneElement;

use crate::ops::div_floor::element::FloorElement;
use crate::ops::div_floor::forward::driver::configurations;
use crate::ops::div_floor::forward::walk::apply_walk;

/// Whether a call's operands are a half dtype (the F32 entries handle everything else).
#[inline(always)]
pub(in crate::ops) fn is_half(call: &KernelCall<'_>) -> bool {
    let dtype = call.inputs()[0].spec().dtype;
    dtype == F16_DTYPE.identity() || dtype == BF16_DTYPE.identity()
}

/// The configurations of an F32-family entry: serial for a half call, else the shared driver's.
pub(in crate::ops) fn f32_configurations(
    query: ConfigurationQuery<'_>,
    cleanup_only: bool,
) -> ConfigurationSet {
    let dtype = query.signature().inputs[0].dtype;
    if dtype == F16_DTYPE.identity() || dtype == BF16_DTYPE.identity() {
        return direct_serial(query, IsaLane::Scalar);
    }

    configurations(query, cleanup_only)
}

/// Runs a half call serially in the class of its divisor layout.
// Out of line: the F32 entries pay only the dtype test.
#[inline(never)]
pub(in crate::ops::div_floor) fn run(call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    if call.inputs()[0].spec().dtype == F16_DTYPE.identity() {
        run_of::<F16>(call)
    } else {
        run_of::<Bf16>(call)
    }
}

fn run_of<H: Half + LaneElement>(call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    let inputs = [call.inputs()[0], call.inputs()[1]];
    let single = right_is_single_element(call);
    if single {
        apply_walk::<H>(inputs, &mut call.outputs()[0], single_element::<H>);
    } else {
        apply_walk::<H>(inputs, &mut call.outputs()[0], general::<H>);
    }

    Ok(())
}

/// The single-element class: the F32 floor quotient of the widened operands, narrowed once.
#[inline(always)]
fn single_element<H: Half>(dividend: H, divisor: H) -> H {
    H::narrow(f32::floor_quotient(dividend.widen(), divisor.widen()))
}

/// The general class: `div_floor_floating_vec` over half vectors, rounding every step.
///
/// A half quotient, difference and remainder of two halves round identically through the F32
/// intermediate, since 24 >= 2 * 11 + 2 for F16 and the same holds for Bf16.
#[inline(always)]
fn general<H: Half>(dividend: H, divisor: H) -> H {
    let dividend = dividend.widen();
    let divisor = divisor.widen();
    let round = |value: f32| H::narrow(value).widen();

    let basic = round(dividend / divisor);
    let modulus = round(dividend % divisor);

    // An infinite quotient of a finite dividend would make `a - mod` lose the dividend, so the
    // kernel takes the dividend itself there.
    let source = if basic.is_infinite() && dividend.is_finite() {
        dividend
    } else {
        round(dividend - modulus)
    };
    let mut quotient = round(source / divisor);
    if modulus != 0.0 && ((divisor < 0.0) != (modulus < 0.0)) {
        quotient = round(quotient - 1.0);
    }

    let mut floor = quotient.floor();
    if round(quotient - floor) > 0.5 {
        floor = round(floor + 1.0);
    }
    if quotient == 0.0 {
        floor = 0.0f32.copysign(basic);
    }
    if divisor == 0.0 {
        floor = basic;
    }

    H::narrow(floor)
}

#[cfg(test)]
mod tests;
