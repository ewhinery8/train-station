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

pub(crate) const DTYPES: &[crate::dtype::DtypeIdentity] = &[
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
    /// RMS normalization over the trailing `normalized_shape` dimensions, with an optional
    /// elementwise `weight` (`torch.nn.functional.rms_norm`).
    ///
    /// The epsilon is the machine epsilon of the arithmetic type: `f64::EPSILON` for F64 and
    /// C128, `f32::EPSILON` for F32, C64 and half; see [`Self::rms_norm_eps`] to choose it.
    /// Complex input is normalized by `mean(x²)`, which preserves its phase. The weight is an
    /// ordinary tensor and receives its own gradient.
    ///
    /// # Errors
    ///
    /// As [`Self::rms_norm_eps`].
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

    /// RMS normalization with an explicit `epsilon` (`torch.nn.functional.rms_norm`).
    ///
    /// F16 and BF16 input can use an F32 weight. The output and input gradient keep the input
    /// dtype, and the weight gradient uses F32. Half input gradients are computed in F32 and
    /// rounded once.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) if `normalized_shape` is empty, is not a
    /// trailing shape of the input, or a weight does not match it.
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) for an unsupported dtype.
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for a non-CPU tensor.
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
