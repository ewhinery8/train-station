//! Stateless normalization over the input's trailing dimensions.

use crate::ops::shared::normalization::{Normalization, NormalizationKind};
use crate::{Tensor, TensorError};

pub(crate) mod backward;
pub(crate) mod kernels;
mod moments;
pub(crate) mod operation;
mod storage;
#[cfg(test)]
mod tests;
pub(crate) mod vector;

/// Internal value/statistics invocation; the Tensor method returns its value.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) struct LayerNorm(pub(crate) Normalization);

crate::ops::layer_norm::operation::normalization_operation!(LayerNorm);

pub(crate) fn install(builder: &mut crate::RuntimeBuilder) -> Result<(), TensorError> {
    crate::ops::shared::normalization::install::<LayerNorm>(builder, "layer_norm")?;
    crate::ops::layer_norm::kernels::typed::install(builder, "layer_norm")
}

impl Tensor {
    /// Layer normalization over `normalized_shape`, with optional affine operands.
    /// Uses epsilon `1e-5`; parameters and their gradients remain user-owned.
    ///
    /// # Errors
    /// Invalid trailing/affine shapes, unsupported dtype/device, or execution failure.
    // Keep the named PyTorch-class tensor operands explicit in the public API.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm(
        &self,
        normalized_shape: &[usize],
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
    ) -> Result<Self, TensorError> {
        self.layer_norm_eps(normalized_shape, weight, bias, 1e-5)
    }

    /// Layer normalization with an explicit epsilon.
    ///
    /// On CPU, F16 and BF16 input can use F32 affine operands. The output and input
    /// gradient retain the input dtype, and affine gradients use F32. When the input
    /// has rows, backward with F32 bias alone returns a dtype error, as in LibTorch 2.14.
    ///
    /// # Errors
    /// Invalid trailing/affine shapes, unsupported dtype/device, or execution failure.
    // Keep the named PyTorch-class tensor operands explicit in the public API.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm_eps(
        &self,
        normalized_shape: &[usize],
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        epsilon: f64,
    ) -> Result<Self, TensorError> {
        let operation = LayerNorm(Normalization::new(
            NormalizationKind::Layer,
            normalized_shape,
            (weight.is_some(), bias.is_some(), epsilon),
        )?);

        let (output, _) = match (weight, bias) {
            (Some(weight), Some(bias)) => self.apply_inputs(operation, &[weight, bias])?,
            (Some(weight), None) => self.apply_inputs(operation, &[weight])?,
            (None, Some(bias)) => self.apply_inputs(operation, &[bias])?,
            (None, None) => self.apply(operation)?,
        };

        Ok(output)
    }
}
