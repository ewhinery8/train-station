//! Out-of-place batch matrix product. Matches `torch.bmm`, not `matmul` or `linear`.

use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::matmul::MATMUL_DTYPES;
use crate::ops::shared::broadcast::real_float_dtype;
use crate::ops::shared::predicate::CPU_DEVICES;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};
use crate::tensor::Tensor;

mod backward;
mod kernels;
#[cfg(test)]
mod tests;

/// Batch matrix product of two rank-3 tensors with equal batch (`torch.bmm`).
///
/// `[B,M,K] @ [B,K,N] → [B,M,N]`. Unequal batches, including `[1,M,K] @ [B,K,N]`
/// when `B ≠ 1`, are [`ErrorKind::Shape`]. Not `matmul` and not `linear`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Bmm;

/// CPU scalar kernel for [`Bmm`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct BmmCpuScalarKernel;

pub use kernels::cpu::{BmmCpuAvx2Kernel, BmmCpuAvx512Kernel, BmmCpuSseKernel};

const BMM: OperationIdentity = OperationIdentity {
    name: "bmm",
    version: "1.0.0",
};

const KERNEL_VERSION: &str = "1.0.0";

impl Operation for Bmm {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = Bmm;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        self
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let [left, right] = inputs else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "bmm requires two inputs",
            ));
        };

        let dtype = if let Some(dtype) = crate::ops::shared::complex::dtype(left.dtype) {
            dtype
        } else if let Some(dtype) = crate::ops::matmul::integer_contraction_dtype(left.dtype) {
            dtype
        } else {
            real_float_dtype(left.dtype).ok_or_else(|| {
                TensorError::new(ErrorKind::Dtype, "bmm requires a real floating dtype")
            })?
        };

        if right.dtype != left.dtype {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "bmm requires operands of one dtype",
            ));
        }
        if left.device != CPU_DEVICE || right.device != CPU_DEVICE {
            return Err(TensorError::new(ErrorKind::Device, "bmm requires cpu"));
        }

        let axes = bmm_axes(left.shape(), right.shape())?;
        let shape = [axes.batch, axes.rows, axes.n];
        let layout = Layout::from_shape(&shape, dtype.element_stride())?;

        Ok(InferredOutputs::one(TensorSpec::new(
            dtype.identity(),
            layout,
            CPU_DEVICE,
        )))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([0u8]))
    }
}

// SAFETY: real float CPU only; supports admits the rank-3 equal-batch signatures infer
// produces, including empty batch and empty K; dest is fully initialized.
unsafe impl Kernel for BmmCpuScalarKernel {
    type Attributes = Bmm;

    fn supports(&self, _attributes: &Bmm, signature: KernelSignature<'_>) -> bool {
        bmm_signature(signature)
    }

    fn configurations(&self, _attributes: &Bmm, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        crate::ops::matmul::contraction_configs(query, IsaLane::Scalar)
    }

    fn run(
        &self,
        _attributes: &Bmm,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        crate::ops::matmul::run_bmm_packed(crate::ops::shared::simd::Isa::Sse, &mut call)?;
        Ok(KernelOutcome::Ready)
    }
}

pub(crate) fn install_bmm(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<Bmm>(OperationSpec {
        identity: BMM,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(MATMUL_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Inclusive { min: 3, max: 3 },
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;

    builder.register_kernel(
        KernelSpec {
            operation: BMM,
            identity: KernelIdentity {
                name: "bmm_cpu_scalar",
                version: KERNEL_VERSION,
            },
            priority: DEFAULT_KERNEL_PRIORITY,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        BmmCpuScalarKernel,
    )?;

    kernels::cpu::install(builder)?;
    kernels::int::install(builder)?;
    kernels::complex::install(builder)?;
    builder.register_differentiation::<Bmm>()
}

impl Tensor {
    /// Batch matrix product (`torch.bmm`). Both operands are rank 3 with the same batch.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] if an operand is not rank 3, the batch sizes differ (`bmm` does not
    /// broadcast) or the contraction extents differ; [`ErrorKind::Dtype`] if the dtypes differ or
    /// are not supported; [`ErrorKind::Device`] for a non-CPU operand.
    pub fn bmm(&self, other: &Tensor) -> Result<Self, TensorError> {
        self.apply_inputs(Bmm, &[other])
    }
}

pub(super) struct BmmAxes {
    pub batch: usize,
    pub rows: usize,
    pub n: usize,
}

/// Rank-3 equal-batch contraction. Unequal batch is [`ErrorKind::Shape`].
pub(super) fn bmm_axes(left: &[usize], right: &[usize]) -> Result<BmmAxes, TensorError> {
    if left.len() != 3 || right.len() != 3 {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "bmm requires rank-3 operands",
        ));
    }
    if left[0] != right[0] {
        return Err(TensorError::new(ErrorKind::Shape, "bmm batch sizes differ"));
    }
    if left[2] != right[1] {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "bmm contraction dimensions differ",
        ));
    }

    Ok(BmmAxes {
        batch: left[0],
        rows: left[1],
        n: right[2],
    })
}

fn bmm_signature(signature: KernelSignature<'_>) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;
    let Some(dtype) = inputs.first().and_then(|spec| real_float_dtype(spec.dtype)) else {
        return false;
    };

    inputs.len() == 2
        && outputs.len() == 1
        && inputs.iter().chain(outputs.iter()).all(|spec| {
            spec.dtype == dtype.identity()
                && spec.device == CPU_DEVICE
                && spec.layout.element_stride() == dtype.element_stride()
        })
        && outputs[0].layout.is_contiguous()
        && outputs[0].layout.byte_offset() == 0
        && bmm_output_equals(inputs[0].shape(), inputs[1].shape(), outputs[0].shape())
}

fn bmm_output_equals(left: &[usize], right: &[usize], out: &[usize]) -> bool {
    let Ok(axes) = bmm_axes(left, right) else {
        return false;
    };

    out == [axes.batch, axes.rows, axes.n]
}
