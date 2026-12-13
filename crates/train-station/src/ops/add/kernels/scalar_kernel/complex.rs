//! Complex scalar bodies and c10 zero-component division semantics.

use crate::dtype::Complex;
use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome};

pub(super) fn run<const OP: u8, C: Complex>(
    call: &mut KernelCall<'_>,
    scalar: C,
) -> Result<KernelOutcome, TensorError> {
    let (real, imaginary) = scalar.parts();
    if OP == 3 && imaginary == 0.0 && real.is_finite() && real != 0.0 {
        return super::walk(call, scalar, real_quotient::<C>);
    }
    super::walk(call, scalar, value::<OP, C>)
}

fn value<const OP: u8, C: Complex>(left: C, right: C) -> C {
    match OP {
        0 => left + C::from_parts(1.0, 0.0) * right,
        1 => left + C::from_parts(-1.0, 0.0) * right,
        2 => left * right,
        _ => left / right,
    }
}

fn real_quotient<C: Complex>(left: C, right: C) -> C {
    let quotient = left / right;
    let (real, imaginary) = left.parts();
    if real != 0.0 && imaginary != 0.0 {
        return quotient;
    }

    // c10's zero cross terms determine zero signs and NaN classes. Other components keep
    // their existing rounded division, including finite accuracy and overflow behavior.
    let (native_real, native_imaginary) = left.quotient(right).parts();
    let (quotient_real, quotient_imaginary) = quotient.parts();
    C::from_parts(
        if real == 0.0 {
            native_real
        } else {
            quotient_real
        },
        if imaginary == 0.0 {
            native_imaginary
        } else {
            quotient_imaginary
        },
    )
}
