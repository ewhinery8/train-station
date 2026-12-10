//! Stateless root-mean-square normalization over trailing dimensions.

use crate::ops::shared::normalization::{Normalization, NormalizationKind};
use crate::{Tensor, TensorError};

mod backward;
mod kernels;
mod operation;
#[cfg(test)]
mod tests;

/// Internal value/statistics invocation; the Tensor method returns its value.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) struct RmsNorm(pub(crate) Normalization);

pub(crate) const DTYPES: &[crate::DtypeIdentity] = &[
    crate::F32_DTYPE.identity(),
    crate::F64_DTYPE.identity(),
    crate::F16_DTYPE.identity(),
    crate::BF16_DTYPE.identity(),
    crate::C64_DTYPE.identity(),
    crate::C128_DTYPE.identity(),
];

pub(crate) fn install(builder: &mut crate::RuntimeBuilder) -> Result<(), TensorError> {
    crate::ops::shared::normalization::install::<RmsNorm>(builder, "rms_norm")?;
    crate::ops::layer_norm::kernels::typed::install(builder, "rms_norm")?;
    kernels::complex::install(builder)
}

impl Tensor {
    /// RMS normalization with optional elementwise weights and arithmetic-type epsilon.
    /// F64/C128 use `f64::EPSILON`; F32/C64 and half use `f32::EPSILON`.
    /// Complex normalization uses `mean(x²)`, preserving phase in its inverse root.
    ///
    /// # Errors
    /// Invalid trailing/weight shapes, unsupported dtype/device, or execution failure.
    pub fn rms_norm(
        &self,
        normalized_shape: &[usize],
        weight: Option<&Tensor>,
    ) -> Result<Self, TensorError> {
        let epsilon = if self.dtype().identity() == crate::F64_DTYPE.identity()
            || self.dtype().identity() == crate::C128_DTYPE.identity()
        {
            f64::EPSILON
        } else {
            f64::from(f32::EPSILON)
        };
        self.rms_norm_eps(normalized_shape, weight, epsilon)
    }

    /// RMS normalization with an explicit epsilon.
    /// CPU F16 and BF16 input can use F32 weights. The output and input gradient
    /// retain the input dtype, and the weight gradient uses F32.
    /// Half input VJPs evaluate the F32 reverse chain of square, mean and inverse root,
    /// combining its two input contributions before the final half store.
    ///
    /// # Errors
    /// Invalid trailing/weight shapes, unsupported dtype/device, or execution failure.
    // Keep the named PyTorch-class tensor operands explicit in the public API.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_eps(
        &self,
        normalized_shape: &[usize],
        weight: Option<&Tensor>,
        epsilon: f64,
    ) -> Result<Self, TensorError> {
        let operation = RmsNorm(Normalization::new(
            NormalizationKind::Rms,
            normalized_shape,
            (weight.is_some(), false, epsilon),
        )?);

        let (output, _) = match weight {
            Some(weight) => self.apply_inputs(operation, &[weight])?,
            None => self.apply(operation)?,
        };
        Ok(output)
    }
}
