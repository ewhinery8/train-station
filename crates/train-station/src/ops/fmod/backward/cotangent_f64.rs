//! Divisor cotangent of the `F64` truncating fmod: `(-seed) * trunc(left / right)`.

use crate::error::TensorError;
use crate::tensor::Tensor;

/// `(-seed) * trunc(left / right)` at the broadcast shape, from the `F64` truncating quotient
/// (the quotient of `div_trunc`, not `(left - fmod) / right`) and `mul`. A zero divisor,
/// including `-0`, gives the infinite or NaN quotient of `div_trunc`, as in the `F32` kernel.
///
/// The seed is multiplied by the quotient first and the product by `-1`: `-(g * q)` equals
/// `(-g) * q` bit for bit (rounding is symmetric), signed zeros included.
pub(in crate::ops::fmod) fn divisor_cotangent_f64(
    seed: &Tensor,
    left: &Tensor,
    right: &Tensor,
) -> Result<Tensor, TensorError> {
    let quotient = left.div_trunc(right)?;
    seed.mul(&quotient)?.mul(&Tensor::scalar(-1.0f64)?)
}
