//! Stable log-softmax. `x - logsumexp` from one canonical max-sum, not `log(softmax)`.

use crate::error::TensorError;
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::layout::Layout;
use crate::operation::{Operation, OperationIdentity, OperationKey, TensorSpec};
use crate::ops::shared::unary::owner::{
    UnaryMessages, infer_unary_float_integer, install_registered_over,
};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

mod backward;
mod statistics;

pub(crate) use backward::from_saved_output;

pub use kernels::cpu::{
    LogSoftmaxCpuAvx2Kernel, LogSoftmaxCpuAvx512Kernel, LogSoftmaxCpuScalarKernel,
    LogSoftmaxCpuSseKernel,
};

/// Log-softmax along one axis (`torch.log_softmax`).
///
/// Applied through [`Tensor::log_softmax`] and [`Tensor::log_softmax_with`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct LogSoftmax {
    dim: i64,
}

const LOG_SOFTMAX: OperationIdentity = OperationIdentity {
    name: "log_softmax",
    version: "1.0.0",
};

impl LogSoftmax {
    #[inline]
    /// Applies log-softmax along axis `dim`; a negative `dim` counts from the last axis.
    pub const fn new(dim: isize) -> Self {
        Self { dim: dim as i64 }
    }

    #[inline]
    /// The requested axis, as given (a negative value is not yet resolved).
    pub const fn dim(self) -> isize {
        self.dim as isize
    }
}

impl Operation for LogSoftmax {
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
                shape: "log_softmax requires one input",
                dtype: "log_softmax requires f32, f64, f16 or bf16",
                device: "log_softmax requires cpu",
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

// F64/half save the published output; half backward widens that rounded output to
// F32, matching log_softmax_backward_data. F32 automatic tracking retains split statistics.
impl Differentiation for LogSoftmax {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::all(1));
    const EDGES: SaveSet = SaveSet::all(1);
    const REQUESTED: Option<crate::gradtrack::RequestedDifferentiation<i64>> =
        Some(crate::gradtrack::RequestedDifferentiation {
            save: crate::ops::softmax::requested::save,
            vjp: crate::ops::softmax::requested::vjp::<true>,
        });

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        backward::log_softmax_vjp(*attributes, saved, cotangents)
    }
}

pub(crate) fn install_log_softmax(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_registered_over::<LogSoftmax>(
        builder,
        (
            LOG_SOFTMAX,
            crate::ops::shared::predicate::REAL_FLOAT_DTYPES,
        ),
        install_kernels,
    )?;
    statistics::install(builder)
}

fn install_kernels(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    crate::ops::shared::attr_unary::register_unary_attr(
        builder,
        LOG_SOFTMAX,
        crate::ops::shared::attr_unary::UnaryAttrNames {
            scalar: "log_softmax_cpu_scalar",
            sse: "log_softmax_cpu_sse",
            avx2: "log_softmax_cpu_avx2",
            avx512: "log_softmax_cpu_avx512",
            version: "1.0.0",
        },
        (
            kernels::cpu::LogSoftmaxCpuScalarKernel,
            kernels::cpu::LogSoftmaxCpuSseKernel,
            kernels::cpu::LogSoftmaxCpuAvx2Kernel,
            kernels::cpu::LogSoftmaxCpuAvx512Kernel,
        ),
    )
}

impl Tensor {
    /// Log-softmax along an axis, with an optional computation and result dtype
    /// (`torch.log_softmax` with `dtype=`).
    ///
    /// Without a dtype in `options` this is [`Self::log_softmax`].
    ///
    /// # Errors
    ///
    /// As [`Self::log_softmax`].
    pub fn log_softmax_with(
        &self,
        options: &crate::tensor::AxisOptions,
    ) -> Result<Self, TensorError> {
        if let Some(dtype) = options.dtype() {
            let axes = crate::ReduceOptions::new([options.dim()], false);
            return crate::ops::sum::kernels::dtyped::apply::<
                { crate::ops::sum::kernels::dtyped::LOG_SOFTMAX },
            >(self, (&axes, dtype), 0.0);
        }

        self.log_softmax(options.dim())
    }

    /// Numerically stable log-softmax along `dim` (`torch.log_softmax`) on F32, F64, F16 and BF16
    /// CPU tensors.
    ///
    /// Half inputs accumulate in F32 and round once to their input dtype. A finite singleton
    /// axis gives 0; a row containing NaN or `+Inf`, or consisting only of `-Inf`, gives NaN.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) if `dim` is outside the rank,
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) for an unsupported dtype and
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for a non-CPU tensor.
    pub fn log_softmax(&self, dim: isize) -> Result<Self, TensorError> {
        if self.dtype().identity() == crate::F32_DTYPE.identity()
            && self.numel() != 0
            && crate::gradtrack::is_highball()
            && self.track().is_some()
            && self.value().runtime().dispatch_mode().is_automatic()
        {
            let (output, _) = self.apply(statistics::LogSoftmaxStatistics::new(dim))?;
            Ok(output)
        } else {
            self.apply(LogSoftmax::new(dim))
        }
    }
}

mod kernels;
#[cfg(test)]
mod tests;
