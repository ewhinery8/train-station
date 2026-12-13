//! Native empty attention boundary; mask data and its gradient are unused.

use super::{Attention, AttentionOptions, MaskKind};
use crate::execution::Value;
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedInputs, RequestedVjp,
    SaveKind, SaveRequirements, SaveSet, SavedOrigin, SavedOriginKind, SavedValue,
};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec, LiveSpan, cap_workers,
    elementwise_candidates, signature_access,
};
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint, TensorSpec,
    shape::attention_shape_buffer,
};
use crate::ops::{
    shared::adjoint::schedule::{RowWork, checkout_f32, for_rows, publish_checked},
    shared::canonical::{BLOCK, reduce_blocks, strided_block},
    shared::row_walk::{SyncOut, for_output_rows},
    shared::span::ReadSpan,
};
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity};
use crate::tensor::Layout;
use crate::{ErrorKind, F32_DTYPE, RuntimeBuilder, Tensor, TensorError};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct EmptyAttention;
const IDENTITY: OperationIdentity = OperationIdentity {
    name: "scaled_dot_product_attention_empty",
    version: "1.0.0",
};

pub(super) fn validate_boundary(
    query: &Tensor,
    (key, value, mask): (&Tensor, &Tensor, Option<&Tensor>),
    options: AttentionOptions,
) -> Result<(), TensorError> {
    let runtime = query.value().runtime();

    if [&key, &value]
        .into_iter()
        .any(|tensor| !runtime.same_owner(tensor.value().runtime()))
        || mask.is_some_and(|mask| !runtime.same_owner(mask.value().runtime()))
    {
        return Err(TensorError::new(
            ErrorKind::Execution,
            "attention operands use different runtimes; create them inside the same `runtime.enter(|| ...)` call",
        ));
    }

    fn spec(tensor: &Tensor) -> TensorSpec<&Layout> {
        TensorSpec::new(
            tensor.dtype().identity(),
            tensor.layout(),
            tensor.device().identity(),
        )
    }

    let query_spec = spec(query);
    let inputs = [
        query_spec,
        spec(key),
        spec(value),
        mask.map_or(query_spec, spec),
    ];

    let attributes = Attention {
        options: options.packed(),
        mask: mask.map_or(MaskKind::None, |mask| {
            if mask.dtype().identity() == crate::BOOL_DTYPE.identity() {
                MaskKind::Bool
            } else {
                MaskKind::Float
            }
        }),
    };

    super::shape::header(attributes, &inputs[..3 + usize::from(mask.is_some())])
}

impl Operation for EmptyAttention {
    const FAILURE: crate::operation::FailureBehavior =
        crate::operation::FailureBehavior::ContentTotal;
    type Attributes = ();
    type Output = Tensor;
    #[inline]
    fn attributes(&self) -> &() {
        &()
    }

    fn infer(_: &(), inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        super::shape::header(
            Attention {
                options: AttentionOptions::new().packed(),
                mask: MaskKind::None,
            },
            inputs,
        )?;

        let query = inputs[0].shape();
        if inputs[2].layout.numel() != 0 && query[query.len() - 2] != 0 {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "empty attention requires an empty value or query sequence",
            ));
        }

        let shape =
            attention_shape_buffer((query, inputs[1].shape(), inputs[2].shape()), None, false)?;

        Ok(InferredOutputs::one(TensorSpec::new(
            F32_DTYPE.identity(),
            Layout::from_shape(shape.as_slice(), 4)?,
            CPU_DEVICE,
        )))
    }

    fn key(_: &()) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Differentiation for EmptyAttention {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(3), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(3);
    const REQUESTED: Option<RequestedDifferentiation<()>> = Some(RequestedDifferentiation {
        save: |_, demand, origin| {
            if origin.kind() == SavedOriginKind::Input && demand.contains(origin.ordinal()) {
                SaveKind::Layout
            } else {
                SaveKind::None
            }
        },
        vjp: |_, request| requested(request),
    });
    fn vjp(
        _: &(),
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let request = RequestedVjp::new(
            RequestedInputs::from_ordinals(&[0, 1, 2]),
            saved,
            cotangents,
        );
        Ok(requested(request)?
            .into_iter()
            .map(|gradient| gradient.gradient)
            .collect())
    }
}

fn requested(request: RequestedVjp<'_>) -> Result<Vec<InputGradient>, TensorError> {
    let seed = request.cotangents().first().ok_or_else(|| {
        TensorError::new(ErrorKind::Gradient, "empty attention cotangent is missing")
    })?;

    let lease = Value::realize(seed.value())?;
    let read = ReadSpan::<f32>::new(lease.as_ptr(), seed.layout());
    let total = reduce_blocks((0, seed.numel().div_ceil(BLOCK)), |block| {
        strided_block(seed.numel(), block, |index| read.get(index))
    });
    let contribution = super::stack::finish(total * 0.0);

    let runtime = seed.value().runtime();
    let mut gradients = Vec::with_capacity(request.demand().len());

    for ordinal in request.demand().ordinals() {
        let input = request.saved(SavedOrigin::input(ordinal)).ok_or_else(|| {
            TensorError::new(
                ErrorKind::Gradient,
                "empty attention input metadata is missing",
            )
        })?;

        let mut checked = checkout_f32(runtime, input.layout().shape(), seed.value().dtype())?;
        let output = SyncOut::new(checked.allocation.as_mut_ptr());
        let count = checked.layout.numel();

        for_rows(
            RowWork {
                runtime,
                jobs: count,
                elements: count,
                bytes: (count as u64).saturating_mul(4),
                flops_per_element: 0,
                kernel_name: "attention_empty_vjp_cpu_scalar",
            },
            |index| output.store(0, index, contribution),
        )?;

        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient: publish_checked(runtime, checked),
        });
    }

    Ok(gradients)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct EmptyKernel;
// SAFETY: the source/output metadata is checked; the constant value initializes
// every output and ranked stores join before the leases can retire.
unsafe impl Kernel for EmptyKernel {
    type Attributes = ();
    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        let inputs = signature.inputs;
        let outputs = signature.outputs;

        if inputs.len() != 3
            || outputs.len() != 1
            || inputs.iter().any(|spec| {
                spec.rank() < 2 || spec.dtype != F32_DTYPE.identity() || spec.device != CPU_DEVICE
            })
            || (inputs[2].layout.numel() != 0 && inputs[0].shape()[inputs[0].rank() - 2] != 0)
        {
            return false;
        }

        let Ok(shape) = attention_shape_buffer(
            (inputs[0].shape(), inputs[1].shape(), inputs[2].shape()),
            None,
            false,
        ) else {
            return false;
        };

        outputs[0].dtype == F32_DTYPE.identity()
            && outputs[0].device == CPU_DEVICE
            && outputs[0].layout.is_contiguous()
            && outputs[0].layout.byte_offset() == 0
            && outputs[0].layout.element_stride() == 4
            && outputs[0].shape() == shape.as_slice()
    }

    fn configurations(&self, _: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        let (logical_bytes, cache_bytes, issued_bytes) = signature_access(query.signature());
        elementwise_candidates(ElementwiseSpec {
            isa: IsaLane::Scalar,
            span: LiveSpan::Packed,
            numel: query.signature().outputs[0].layout.numel(),
            worker_limit: cap_workers(query),
            flops_per_element: 0,
            logical_bytes,
            issued_bytes,
            cache_bytes,
            dtype_bytes: 4,
            proposal: query.proposal(),
        })
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let count = call.outputs()[0].spec().layout.numel();
        if count == 0 {
            return Ok(KernelOutcome::Ready);
        }

        let mut totals = [0.0f32; 3];
        for (ordinal, input) in call.inputs().iter().enumerate() {
            let count = input.spec().layout.numel();
            let read = ReadSpan::<f32>::new(input.as_ptr(), input.spec().layout);
            totals[ordinal] = reduce_blocks((0, count.div_ceil(BLOCK)), |block| {
                strided_block(count, block, |index| read.get(index))
            });
        }
        let value = super::stack::finish(0.0 + ((totals[0] + totals[1]) + totals[2]) * 0.0);
        let output = SyncOut::new(call.outputs()[0].as_mut_ptr());
        for_output_rows(&call, count, |index| output.store(0, index, value))?;

        Ok(KernelOutcome::Ready)
    }
}

pub(super) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<EmptyAttention>(OperationSpec {
        identity: IDENTITY,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(crate::ops::shared::predicate::F32_DTYPES),
            devices: DeviceDomain::OneOf(crate::ops::shared::predicate::CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: EmptyAttention::FAILURE,
        input_arity: Arity::Exact(3),
        aliases: &[OutputAlias::Fresh],
    })?;

    builder.register_kernel(
        KernelSpec {
            operation: IDENTITY,
            identity: KernelIdentity {
                name: "attention_empty_cpu_scalar",
                version: "1.0.0",
            },
            priority: crate::kernel::DEFAULT_KERNEL_PRIORITY,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        EmptyKernel,
    )?;

    builder.register_differentiation::<EmptyAttention>()
}
