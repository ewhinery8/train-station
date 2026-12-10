//! Dtype rules of the backward pass: the unit seed and the dtype a VJP contribution must have.

use crate::dtype::{F32_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::tensor::Tensor;

/// The unit seed of a rank-0 output of a built-in floating dtype.
pub(super) fn unit_seed(output: &Tensor) -> Result<Tensor, TensorError> {
    let identity = output.dtype().identity();

    let seed = if identity == F32_DTYPE.identity() {
        Tensor::scalar(1.0f32)?
    } else if identity == F64_DTYPE.identity() {
        Tensor::scalar(1.0f64)?
    } else if identity == crate::F16_DTYPE.identity() {
        Tensor::scalar(crate::F16::from_f32(1.0))?
    } else if identity == crate::BF16_DTYPE.identity() {
        Tensor::scalar(crate::Bf16::from_f32(1.0))?
    } else {
        return Err(TensorError::new(
            ErrorKind::Gradient,
            "no unit seed is defined for this floating dtype",
        ));
    };

    if seed.device() == output.device() {
        Ok(seed.detach())
    } else {
        seed.to_device(output.device())
    }
}

#[cfg(test)]
mod tests;
