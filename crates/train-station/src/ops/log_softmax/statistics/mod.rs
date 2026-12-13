//! Compact log-normalizer output for the tracked Tensor method.

use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, IsaLane, Kernel, KernelCall,
    KernelOutcome, KernelSignature, LiveSpan, cap_workers, elementwise_candidates,
    signature_access,
};
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint, TensorSpec,
};
use crate::ops::{
    shared::attr_unary::{UnaryAttrNames, register_unary_attr},
    shared::axis_rows::reduced_axis,
    shared::predicate::{CPU_DEVICES, F32_DTYPES},
    shared::simd::Isa,
};
use crate::tensor::Layout;
use crate::{RuntimeBuilder, Tensor, TensorError};

/// Log-softmax and an invocation-owned `(max, log(sum))` row table.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct LogSoftmaxStatistics(i64);

const IDENTITY: OperationIdentity = OperationIdentity {
    name: "log_softmax_statistics",
    version: "1.0.0",
};

impl LogSoftmaxStatistics {
    #[inline]
    pub(super) const fn new(dim: isize) -> Self {
        Self(dim as i64)
    }
}

impl Operation for LogSoftmaxStatistics {
    const FAILURE: crate::operation::FailureBehavior =
        crate::operation::FailureBehavior::ContentTotal;
    type Attributes = i64;
    type Output = (Tensor, Tensor);

    #[inline]
    fn attributes(&self) -> &i64 {
        &self.0
    }

    fn infer(dim: &i64, inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        let InferredOutputs::One(output) = super::LogSoftmax::infer(dim, inputs)? else {
            unreachable!();
        };
        let axis = reduced_axis(inputs[0].shape(), *dim as isize)?;
        let statistics = TensorSpec::new(
            output.dtype,
            Layout::from_shape(&[axis.rows, 2], 4)?,
            output.device,
        );

        Ok(InferredOutputs::two(output, statistics))
    }

    fn key(dim: &i64) -> Option<OperationKey> {
        Some(OperationKey::new(dim.to_le_bytes()))
    }
}

impl Differentiation for LogSoftmaxStatistics {
    const SAVE: SaveRequirements =
        SaveRequirements::new(SaveSet::all(1), SaveSet::from_bits(2, 0b10));
    const EDGES: SaveSet = SaveSet::all(1);

    fn vjp(
        dim: &i64,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        super::backward::statistics_vjp(*dim, saved, cotangents)
    }
}

/// Canonical row statistics with a packed lane body and a strided scalar fallback.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct StatisticsKernel(Option<Isa>);

// SAFETY: inference proves the input axis and both output shapes; supports checks
// F32 CPU storage, packed exclusive destinations, and the complete output arity.
unsafe impl Kernel for StatisticsKernel {
    type Attributes = i64;

    fn supports(&self, dim: &i64, signature: KernelSignature<'_>) -> bool {
        Isa::optional_available(self.0)
            && signature.inputs.len() == 1
            && signature.outputs.len() == 2
            && signature
                .inputs
                .iter()
                .chain(signature.outputs)
                .all(|spec| {
                    spec.dtype == crate::F32_DTYPE.identity()
                        && spec.device == crate::runtime::CPU_DEVICE
                })
            && signature.outputs.iter().all(|spec| {
                spec.layout.is_contiguous()
                    && spec.layout.byte_offset() == 0
                    && spec.layout.element_stride() == 4
            })
            && signature.outputs[0].shape() == signature.inputs[0].shape()
            && reduced_axis(signature.inputs[0].shape(), *dim as isize)
                .is_ok_and(|axis| signature.outputs[1].shape() == [axis.rows, 2])
    }

    fn configurations(&self, dim: &i64, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        let signature = query.signature();
        let rows = reduced_axis(signature.inputs[0].shape(), *dim as isize)
            .expect("inference checked the axis")
            .rows;
        let count = signature.outputs[0].layout.numel();
        let (logical_bytes, cache_bytes, _) = signature_access(signature);

        elementwise_candidates(ElementwiseSpec {
            isa: self.0.map_or(IsaLane::Scalar, Isa::lane),
            span: if signature.inputs[0].layout.is_contiguous() {
                LiveSpan::Packed
            } else {
                LiveSpan::General
            },
            numel: count,
            worker_limit: cap_workers(query)
                .min(rows.min(u32::MAX as usize) as u32)
                .max(1),
            flops_per_element: 8,
            logical_bytes,
            issued_bytes: (count as u64)
                .saturating_mul(16)
                .saturating_add((rows as u64).saturating_mul(8)),
            cache_bytes,
            dtype_bytes: 4,
            proposal: query.proposal(),
        })
    }

    fn run(&self, dim: &i64, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        super::kernels::cpu::run_log_softmax(dim, self.0, &mut call)
    }
}

pub(super) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<LogSoftmaxStatistics>(OperationSpec {
        identity: IDENTITY,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(F32_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: LogSoftmaxStatistics::FAILURE,
        input_arity: Arity::Exact(1),
        aliases: &[OutputAlias::Fresh, OutputAlias::Fresh],
    })?;
    register_unary_attr(
        builder,
        IDENTITY,
        UnaryAttrNames {
            scalar: "log_softmax_statistics_cpu_scalar",
            sse: "log_softmax_statistics_cpu_sse",
            avx2: "log_softmax_statistics_cpu_avx2",
            avx512: "log_softmax_statistics_cpu_avx512",
            version: "1.0.0",
        },
        (
            StatisticsKernel(None),
            StatisticsKernel(Some(Isa::Sse)),
            StatisticsKernel(Some(Isa::Avx2)),
            StatisticsKernel(Some(Isa::Avx512)),
        ),
    )?;
    builder.register_differentiation::<LogSoftmaxStatistics>()
}

#[cfg(test)]
mod tests;
