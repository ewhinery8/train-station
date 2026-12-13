//! Complex `logaddexp` VJP: `grad / (1 + exp(other - self)).conj()`, then unbroadcast.

use crate::dtype::{C64, C128, Complex};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{InputGradient, RequestedVjp, SavedOrigin, SavedValue};
use crate::memory::StorageLease;
use crate::ops::shared::adjoint::schedule::{checkout_for, publish_checked};
use crate::ops::shared::canonical::logical_offset;
use crate::ops::shared::complex::math;
use crate::tensor::Tensor;

pub(in crate::ops::logaddexp) fn is_complex(saved: &[SavedValue]) -> bool {
    saved
        .first()
        .is_some_and(|value| crate::ops::shared::complex::dtype(value.dtype()).is_some())
}

pub(in crate::ops::logaddexp) fn pair(
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let seed = cotangents
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "logaddexp cotangent is missing"))?;
    let left = saved_tensor(saved, 0)?;
    let right = saved_tensor(saved, 1)?;
    Ok(vec![
        side((&left, &right, seed), true)?,
        side((&left, &right, seed), false)?,
    ])
}

pub(in crate::ops::logaddexp) fn requested(
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let seed = request
        .cotangents()
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "logaddexp cotangent is missing"))?;
    let left = request
        .saved(SavedOrigin::input(0))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "logaddexp input is missing"))?
        .tensor()?;
    let right = request
        .saved(SavedOrigin::input(1))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "logaddexp input is missing"))?
        .tensor()?;

    let mut gradients = Vec::new();
    for ordinal in request.demand().ordinals() {
        let gradient = side((&left, &right, seed), ordinal == 0)?;
        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient,
        });
    }

    Ok(gradients)
}

fn saved_tensor(saved: &[SavedValue], ordinal: usize) -> Result<Tensor, TensorError> {
    saved
        .iter()
        .find(|value| value.origin() == SavedOrigin::input(ordinal))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "logaddexp input is missing"))?
        .tensor()
}

fn side(operands: (&Tensor, &Tensor, &Tensor), left_side: bool) -> Result<Tensor, TensorError> {
    let (left, right, _) = operands;
    let widened = if left.dtype().identity() == crate::C64_DTYPE.identity() {
        weight::<C64>(operands, left_side)?
    } else {
        weight::<C128>(operands, left_side)?
    };
    let source = if left_side { left } else { right };
    crate::ops::shared::complex::map::sum_to(&widened, source.shape())
}

fn weight<C: Complex>(
    operands: (&Tensor, &Tensor, &Tensor),
    left_side: bool,
) -> Result<Tensor, TensorError> {
    let (left, right, seed) = operands;
    let left = left.expand(seed.shape())?;
    let right = right.expand(seed.shape())?;
    let runtime = seed.value().runtime();
    let mut checked = checkout_for::<C>(runtime, seed.shape(), seed.value().dtype())?;
    let left_lease = crate::execution::Value::realize(left.value())?;
    let right_lease = crate::execution::Value::realize(right.value())?;
    let seed_lease = crate::execution::Value::realize(seed.value())?;

    for index in 0..checked.layout.numel() {
        let self_value = read::<C>(
            if left_side { &left } else { &right },
            if left_side { &left_lease } else { &right_lease },
            index,
        );
        let other = read::<C>(
            if left_side { &right } else { &left },
            if left_side { &right_lease } else { &left_lease },
            index,
        );
        let grad = read::<C>(seed, &seed_lease, index);
        let one = C::from_parts(1.0, 0.0);
        let denominator = (one + math::exp(other - self_value)).conj();

        // SAFETY: `index` addresses the exclusive packed gradient this call publishes.
        unsafe {
            checked
                .allocation
                .as_mut_ptr()
                .cast::<C>()
                .add(index)
                .write(grad.quotient(denominator));
        }
    }

    Ok(publish_checked(runtime, checked))
}

fn read<C: Complex>(tensor: &Tensor, lease: &StorageLease, index: usize) -> C {
    let offset = logical_offset(tensor.layout(), index);
    // SAFETY: `index` is inside the realized tensor, and the offset addresses one element.
    unsafe { lease.as_ptr().add(offset).cast::<C>().read_unaligned() }
}

#[cfg(test)]
mod tests;
