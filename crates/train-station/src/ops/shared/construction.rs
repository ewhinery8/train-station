//! Zero-input CPU construction through ordinary deferred dispatch and admission.

use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::dtype::{Dtype, NumericKind};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec, LiveSpan, cap_workers,
    elementwise_candidates, partition_contiguous,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, Operation, OperationDomain, OperationIdentity,
    OperationKey, OperationSpec, OutputAlias, RankConstraint,
};
use crate::runtime::{
    BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder, default_runtime,
};
use crate::tensor::Tensor;

pub(crate) fn invalid(message: &'static str) -> TensorError {
    TensorError::new(ErrorKind::Shape, message)
}

pub(crate) fn apply<O: Construct>(operation: O) -> Result<Tensor, TensorError> {
    crate::operation::apply_in_runtime(operation, &[], &default_runtime()?)
}

/// Constructor kernels write only their admitted exclusive partition. Permutations opt out
/// of partitioning because the shuffle has cross-element dependencies.
pub(crate) trait Construct: Operation<Output = Tensor> + Send + Sync {
    const ID: OperationIdentity;
    const KERNEL: &'static str;
    const SERIAL: bool = false;
    fn flops(_attributes: &Self::Attributes) -> u64 {
        0
    }

    fn layout(attributes: &Self::Attributes) -> (&[usize], &'static Dtype);
    fn key(attributes: &Self::Attributes) -> OperationKey;
    /// # Safety
    /// `output` is exclusive packed output; `[range.0, range.1)` is in bounds. Attributes
    /// passed inference. All initialized output remains unpublished until every rank joins.
    unsafe fn write(
        attributes: &Self::Attributes,
        output: *mut u8,
        range: (usize, usize),
    ) -> Result<(), TensorError>;
}

struct ConstructionKernel<O>(PhantomData<O>);
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Destination(*mut u8);
// SAFETY: disjoint partitions are exclusively written; the admitted team joins before return.
unsafe impl Sync for Destination {}
impl Destination {
    #[inline]
    fn ptr(&self) -> *mut u8 {
        self.0
    }
}

// SAFETY: supports checks the complete packed output signature. Each partition initializes
// every element before Ready; any error prevents publication. Randperm uses one partition.
unsafe impl<O: Construct> Kernel for ConstructionKernel<O> {
    type Attributes = O::Attributes;
    fn supports(&self, attributes: &Self::Attributes, signature: KernelSignature<'_>) -> bool {
        let [output] = signature.outputs else {
            return false;
        };
        let (shape, dtype) = O::layout(attributes);
        signature.inputs.is_empty()
            && output.device == CPU_DEVICE
            && output.dtype == dtype.identity()
            && output.shape() == shape
            && output.layout.is_contiguous()
            && output.layout.byte_offset() == 0
            && output.layout.element_stride() == dtype.element_stride()
    }

    fn configurations(
        &self,
        attributes: &Self::Attributes,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        let output = query.signature().outputs[0];
        let count = output.layout.numel();
        let width = output.layout.element_stride();
        let bytes = (count as u64).saturating_mul(width as u64);

        elementwise_candidates(ElementwiseSpec {
            isa: IsaLane::Scalar,
            span: LiveSpan::Packed,
            numel: count,
            worker_limit: if O::SERIAL { 1 } else { cap_workers(query) },
            flops_per_element: O::flops(attributes),
            logical_bytes: bytes,
            issued_bytes: bytes,
            cache_bytes: bytes,
            dtype_bytes: width as u16,
            proposal: query.proposal(),
        })
    }

    fn run(
        &self,
        attributes: &Self::Attributes,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        #[cfg(test)]
        crate::runtime::note_numeric_affinity();
        let count = call.outputs()[0].spec().layout.numel();
        let output = Destination(call.outputs()[0].as_mut_ptr());
        let workers = call.configuration().map_or(1, |config| config.workers()) as usize;
        let failed = AtomicBool::new(false);

        call.run_ranked(workers, |rank| {
            let range = partition_contiguous(count, rank, workers);
            // SAFETY: the bound team owns disjoint packed output ranges and joins here.
            if unsafe { O::write(attributes, output.ptr(), range) }.is_err() {
                failed.store(true, Ordering::Relaxed);
            }
        })?;

        if failed.load(Ordering::Relaxed) {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "random sampling retry budget exhausted",
            ));
        }

        Ok(KernelOutcome::Ready)
    }
}

pub(crate) fn install<O: Construct>(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<O>(OperationSpec {
        identity: O::ID,
        domain: OperationDomain {
            dtypes: DtypeDomain::Any,
            devices: DeviceDomain::OneOf(&[CPU_DEVICE]),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: O::FAILURE,
        input_arity: Arity::Exact(0),
        aliases: &[OutputAlias::Fresh],
    })?;

    builder.register_kernel(
        KernelSpec {
            operation: O::ID,
            identity: KernelIdentity {
                name: O::KERNEL,
                version: O::ID.version,
            },
            priority: 0,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        ConstructionKernel::<O>(PhantomData),
    )
}

pub(crate) fn target(dtype: &'static Dtype) -> Result<NumericKind, TensorError> {
    NumericKind::from_identity(dtype.identity())
        .filter(|kind| {
            kind.dtype() == dtype
                && !matches!(
                    kind,
                    NumericKind::Bool | NumericKind::C64 | NumericKind::C128
                )
        })
        .ok_or_else(|| {
            TensorError::new(
                ErrorKind::Dtype,
                "range requires a built-in real or integer dtype",
            )
        })
}

pub(crate) fn inferred(
    shape: &[usize],
    dtype: &'static Dtype,
) -> Result<crate::operation::InferredOutputs, TensorError> {
    Ok(crate::operation::InferredOutputs::one(
        crate::operation::TensorSpec::new(
            dtype.identity(),
            Layout::from_shape(shape, dtype.element_stride())?,
            CPU_DEVICE,
        ),
    ))
}

/// Shared boilerplate for a zero-input operation whose checked attributes carry its shape.
macro_rules! construction_operation {
    ($op:ident, $attrs:ty, $failure:ident) => {
        impl crate::operation::Operation for $op {
            const FAILURE: crate::operation::FailureBehavior =
                crate::operation::FailureBehavior::$failure;
            type Attributes = $attrs;
            type Output = crate::Tensor;
            #[inline]
            fn attributes(&self) -> &Self::Attributes {
                &self.0
            }

            fn infer(
                attributes: &Self::Attributes,
                inputs: &[crate::operation::TensorSpec<&crate::tensor::Layout>],
            ) -> Result<crate::operation::InferredOutputs, crate::TensorError> {
                if !inputs.is_empty() {
                    return Err(crate::ops::shared::construction::invalid(
                        "construction requires zero inputs",
                    ));
                }
                let (shape, dtype) =
                    <Self as crate::ops::shared::construction::Construct>::layout(attributes);
                crate::ops::shared::construction::inferred(shape, dtype)
            }

            fn key(attributes: &Self::Attributes) -> Option<crate::operation::OperationKey> {
                Some(<Self as crate::ops::shared::construction::Construct>::key(
                    attributes,
                ))
            }
        }
    };
}

pub(crate) use construction_operation;
