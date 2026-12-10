//! Integer scalar splats keep wrapping arithmetic and never round through a float.

use crate::dtype::BOOL_DTYPE;
use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome, KernelSignature};
use crate::ops::shared::drivers::launch::indexed_failure;
use crate::ops::shared::int::dispatch::IntLane;
use crate::ops::shared::int::engine::IntElement;
use crate::runtime::CPU_DEVICE;

use crate::ops::add::scalar_rhs::{FMOD, REMAINDER, ScalarBits};

pub(super) fn admits<const OP: u8>(signature: KernelSignature<'_>) -> bool {
    let ([input], [output]) = (signature.inputs, signature.outputs) else {
        return false;
    };
    let Some(lane) = IntLane::of(input.dtype) else {
        return false;
    };
    let boolean = input.dtype == BOOL_DTYPE.identity();

    OP != 3
        && (!boolean || OP == 0 || OP == 2)
        && input.dtype == output.dtype
        && input.device == CPU_DEVICE
        && output.device == CPU_DEVICE
        && input.layout.element_stride() == lane.bytes()
        && output.layout.element_stride() == lane.bytes()
        && output.layout.is_contiguous()
        && output.layout.byte_offset() == 0
        && input.shape() == output.shape()
}

pub(super) fn run<const OP: u8>(
    bits: &ScalarBits,
    lane: IntLane,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let boolean = call.inputs()[0].spec().dtype == BOOL_DTYPE.identity();
    macro_rules! run {
        ($element:ty) => {
            execute::<OP, $element>(call, bits.real as $element, boolean)
        };
    }

    match lane {
        IntLane::U8 => run!(u8),
        IntLane::I8 => run!(i8),
        IntLane::U16 => run!(u16),
        IntLane::I16 => run!(i16),
        IntLane::U32 => run!(u32),
        IntLane::I32 => run!(i32),
        IntLane::U64 => run!(u64),
        IntLane::I64 => run!(i64),
        IntLane::U128 => execute::<OP, u128>(
            call,
            u128::from(bits.real) | (u128::from(bits.imag) << 64),
            false,
        ),
        IntLane::I128 => execute::<OP, i128>(
            call,
            (u128::from(bits.real) | (u128::from(bits.imag) << 64)) as i128,
            false,
        ),
    }
}

fn execute<const OP: u8, T: IntElement>(
    call: &mut KernelCall<'_>,
    scalar: T,
    boolean: bool,
) -> Result<KernelOutcome, TensorError> {
    if OP >= REMAINDER && scalar == T::ZERO && call.outputs()[0].spec().layout.numel() != 0 {
        let message = if OP == FMOD {
            "fmod_scalar: division by zero"
        } else {
            "remainder_scalar: division by zero"
        };
        return Err(indexed_failure(message, 0));
    }

    super::walk(call, scalar, |left, right| {
        value::<OP, T>(left, right, boolean)
    })
}

#[inline(always)]
fn value<const OP: u8, T: IntElement>(left: T, right: T, boolean: bool) -> T {
    match OP {
        0 if boolean => left | right,
        0 => left.wrapping_add(right),
        1 => left.wrapping_sub(right),
        2 => left.wrapping_mul(right),
        _ => {
            // A signed -1 always has zero remainder, including the signed minimum.
            if T::SIGNED && right == !T::ZERO {
                return T::ZERO;
            }

            let modulus = left.fmod(right);
            if OP == REMAINDER && modulus != T::ZERO && ((modulus < T::ZERO) != (right < T::ZERO)) {
                modulus.wrapping_add(right)
            } else {
                modulus
            }
        }
    }
}

#[cfg(test)]
mod tests;
