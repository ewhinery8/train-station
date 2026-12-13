//! Divisor cotangent of the half truncating fmod: `(-seed) * trunc(left / right)`.

use crate::error::TensorError;
use crate::tensor::Tensor;

/// `(-seed) * trunc(left / right)` for `F16` or `Bf16` operands, as ATen composes `fmod`'s divisor
/// derivative (`-grad * self.div(other, "trunc")`): the half `div_trunc` of the saved operands
/// (broadcast inside the call, so a single-element divisor takes the single-element rounding
/// class), a half product with the seed, and the exact product with a half `-1`. The result has the
/// half dtype and the broadcast shape; a zero divisor gives the infinite or NaN quotient of
/// `div_trunc`.
///
/// The seed is multiplied by the quotient first and the product by `-1`: `-(g * q)` equals
/// `(-g) * q` bit for bit (rounding is symmetric), signed zeros included. The half has no `neg`
/// kernel to negate the seed with.
pub(in crate::ops::fmod) fn divisor_cotangent_half(
    seed: &Tensor,
    left: &Tensor,
    right: &Tensor,
) -> Result<Tensor, TensorError> {
    let quotient = left.div_trunc(right)?;
    let minus_one = Tensor::scalar(-1.0f32)?.cast(seed.dtype())?;
    seed.mul(&quotient)?.mul(&minus_one)
}
