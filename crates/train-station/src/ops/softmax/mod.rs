//! Stable softmax. Each row is one canonical max-sum; the output shape matches the input.

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::layout::Layout;
use crate::operation::{Operation, OperationIdentity, OperationKey, TensorSpec};
use crate::ops::shared::unary::owner::{
    UnaryMessages, infer_unary_float_integer, install_registered_over,
};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

pub(crate) mod backward;
pub(crate) mod kernels;
pub(crate) mod producer;
pub(crate) mod requested;
pub(crate) mod row;
#[cfg(test)]
mod tests;

pub(crate) use kernels::typed_row::packed_statistics;

pub use kernels::cpu::{
    SoftmaxCpuAvx2Kernel, SoftmaxCpuAvx512Kernel, SoftmaxCpuScalarKernel, SoftmaxCpuSseKernel,
};

/// Softmax along one axis (`torch.softmax`); a negative `dim` counts from the end.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Softmax {
    dim: i64,
}

const SOFTMAX: OperationIdentity = OperationIdentity {
    name: "softmax",
    version: "1.0.0",
};

impl Softmax {
    #[inline]
    /// Softmax along `dim`.
    pub const fn new(dim: isize) -> Self {
        Self { dim: dim as i64 }
    }

    #[inline]
    /// Requested axis, before negative-dimension normalization.
    pub const fn dim(self) -> isize {
        self.dim as isize
    }
}

impl Operation for Softmax {
    const FAILURE: crate::operation::FailureBehavior =
        crate::operation::FailureBehavior::ContentTotal;
    type Attributes = i64;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.dim
    }

    fn infer(
        attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<crate::operation::InferredOutputs, TensorError> {
        let inferred = infer_unary_float_integer(
            UnaryMessages {
                shape: "softmax requires one input",
                dtype: "softmax requires f32, f64, f16 or bf16",
                device: "softmax requires cpu",
            },
            (crate::ops::shared::predicate::REAL_FLOAT_DTYPES, 0),
            inputs,
        )?;

        crate::layout::wrap_dim(*attributes as isize, inputs[0].rank())?;
        Ok(inferred)
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.to_le_bytes()))
    }
}

// Save the published output at its primal precision, as softmax_backward_data does.
// Half products and the row dot are F32 until the final gradient store.
impl Differentiation for Softmax {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::all(1));
    const EDGES: SaveSet = SaveSet::all(1);
    const REQUESTED: Option<crate::gradtrack::RequestedDifferentiation<i64>> =
        Some(crate::gradtrack::RequestedDifferentiation {
            save: requested::save,
            vjp: requested::vjp::<false>,
        });

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let seed = cotangents
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "softmax cotangent is missing"))?;

        let output = saved
            .iter()
            .rev()
            .find_map(|value| value.tensor().ok())
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "softmax output is missing"))?;

        Ok(vec![kernels::cpu::softmax_vjp(seed, &output, *attributes)?])
    }
}

pub(crate) fn install_softmax(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_registered_over::<Softmax>(
        builder,
        (SOFTMAX, crate::ops::shared::predicate::REAL_FLOAT_DTYPES),
        install_kernels,
    )
}

fn install_kernels(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    crate::ops::shared::attr_unary::register_unary_attr(
        builder,
        SOFTMAX,
        crate::ops::shared::attr_unary::UnaryAttrNames {
            scalar: "softmax_cpu_scalar",
            sse: "softmax_cpu_sse",
            avx2: "softmax_cpu_avx2",
            avx512: "softmax_cpu_avx512",
            version: "1.0.0",
        },
        (
            kernels::cpu::SoftmaxCpuScalarKernel,
            kernels::cpu::SoftmaxCpuSseKernel,
            kernels::cpu::SoftmaxCpuAvx2Kernel,
            kernels::cpu::SoftmaxCpuAvx512Kernel,
        ),
    )
}

impl Tensor {
    /// Softmax along `options.dim()`, optionally computed in and returned as a given dtype
    /// (`torch.softmax`).
    ///
    /// # Errors
    ///
    /// As for [`Tensor::softmax`].
    pub fn softmax_with(&self, options: &crate::tensor::AxisOptions) -> Result<Self, TensorError> {
        if let Some(dtype) = options.dtype() {
            let axes = crate::ReduceOptions::new([options.dim()], false);
            return crate::ops::sum::kernels::dtyped::apply::<
                { crate::ops::sum::kernels::dtyped::SOFTMAX },
            >(self, (&axes, dtype), 0.0);
        }

        self.softmax(options.dim())
    }

    /// Numerically stable softmax along `dim` (`torch.softmax`) on F32, F64, F16 and BF16.
    ///
    /// The output has the shape of `self`. Half inputs accumulate in F32 and round once to
    /// their input dtype. A finite singleton axis gives 1. A row containing NaN or `+Inf`,
    /// or one that is all `-Inf`, gives NaN. An empty axis writes no elements.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`] when `dim` is out of range. [`ErrorKind::Dtype`] or
    /// [`ErrorKind::Device`] for an unsupported dtype or device. [`ErrorKind::Shape`] for
    /// an invalid shape.
    ///
    /// # Examples
    ///
    /// ```
    /// use train_station::Tensor;
    ///
    /// let logits = Tensor::from_slice(&[0.0_f32, 0.0])?;
    /// let probabilities = logits.softmax(-1)?;
    /// assert_eq!(probabilities.to_vec::<f32>()?, vec![0.5, 0.5]);
    /// # Ok::<(), train_station::TensorError>(())
    /// ```
    pub fn softmax(&self, dim: isize) -> Result<Self, TensorError> {
        self.apply(Softmax::new(dim))
    }
}
