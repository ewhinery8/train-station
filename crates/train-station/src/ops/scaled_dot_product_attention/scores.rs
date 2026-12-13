//! Attention-specific masks and all-masked rows around the shared softmax kernel.

use std::ops::Add;

use super::MaskKind;
use super::shape::{Mask, Source};
use crate::dtype::{DtypeIdentity, Element};
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedVjp, SaveKind,
    SaveRequirements, SaveSet, SavedValue,
};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec, LiveSpan, cap_workers,
    elementwise_candidates, signature_access,
};
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint, TensorSpec,
};
use crate::ops::{
    shared::attr_unary::{UnaryAttrNames, register_unary_attr},
    shared::predicate::CPU_DEVICES,
    shared::row_walk::for_output_rows,
    shared::span::ReadSpan,
    shared::unary::owner::install_registered_over,
    softmax::{
        Softmax, SoftmaxCpuAvx2Kernel, SoftmaxCpuAvx512Kernel, SoftmaxCpuScalarKernel,
        SoftmaxCpuSseKernel,
    },
};
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity};
use crate::tensor::Layout;
use crate::{BOOL_DTYPE, ErrorKind, F32_DTYPE, F64_DTYPE, RuntimeBuilder, Tensor, TensorError};

const DTYPES: &[DtypeIdentity] = &[F32_DTYPE.identity(), F64_DTYPE.identity()];
const MASK_DTYPES: &[DtypeIdentity] = &[
    F32_DTYPE.identity(),
    F64_DTYPE.identity(),
    BOOL_DTYPE.identity(),
];
const SAFE: OperationIdentity = OperationIdentity {
    name: "attention_safe_softmax",
    version: "1.0.0",
};
const MASK: OperationIdentity = OperationIdentity {
    name: "attention_mask_scores",
    version: "1.0.0",
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct SafeSoftmax;

impl Operation for SafeSoftmax {
    const FAILURE: crate::operation::FailureBehavior =
        crate::operation::FailureBehavior::ContentTotal;
    type Attributes = ();
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &() {
        &()
    }

    fn infer(_: &(), inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        if inputs.len() != 1 || inputs[0].rank() < 2 || !DTYPES.contains(&inputs[0].dtype) {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "attention softmax requires F32/F64 matrix scores",
            ));
        }
        Softmax::infer(&-1, inputs)
    }

    fn key(_: &()) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Differentiation for SafeSoftmax {
    // In half attention this output is F32, so no rounded probabilities are saved.
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(1), SaveSet::all(1));
    const EDGES: SaveSet = SaveSet::all(1);
    const REQUESTED: Option<RequestedDifferentiation<()>> = Some(RequestedDifferentiation {
        save: |_, demand, origin| crate::ops::softmax::requested::save(&-1, demand, origin),
        vjp: |_, request| crate::ops::softmax::requested::vjp::<false>(&-1, request),
    });

    fn vjp(_: &(), saved: &[SavedValue], seeds: &[Tensor]) -> Result<Vec<Tensor>, TensorError> {
        // Softmax's legacy rule reads the saved output and shares its requested VJP.
        <Softmax as Differentiation>::vjp(&-1, saved, seeds)
    }
}

#[derive(Clone, Copy, Debug)]
struct SafeKernel<K>(K);

// SAFETY: the shared softmax kernel establishes the input and exclusive dense output
// spans. Postprocessing reads only valid input rows and overwrites initialized output.
unsafe impl<K: Kernel<Attributes = i64>> Kernel for SafeKernel<K> {
    type Attributes = ();

    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        signature
            .inputs
            .first()
            .is_some_and(|input| input.rank() >= 2 && DTYPES.contains(&input.dtype))
            && self.0.supports(&-1, signature)
    }

    fn configurations(&self, _: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        self.0.configurations(&-1, query)
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        // KernelCall is consumed by the underlying runner, so use its raw spans to
        // perform the exceptional-row overwrite after the ranked softmax has joined.
        let input = call.inputs()[0];
        let output = call.outputs()[0].as_mut_ptr();
        self.0.run(&-1, call)?.wait()?;

        if input.spec().layout.numel() != 0 {
            if input.spec().dtype == F64_DTYPE.identity() {
                zero_masked::<f64>(input.as_ptr(), input.spec().layout, output);
            } else {
                zero_masked::<f32>(input.as_ptr(), input.spec().layout, output);
            }
        }

        Ok(KernelOutcome::Ready)
    }
}

trait Score: Element + Add<Output = Self> + PartialEq {
    const ZERO: Self;
    const NEG_INFINITY: Self;
}

impl Score for f32 {
    const ZERO: Self = 0.0;
    const NEG_INFINITY: Self = f32::NEG_INFINITY;
}

impl Score for f64 {
    const ZERO: Self = 0.0;
    const NEG_INFINITY: Self = f64::NEG_INFINITY;
}

fn zero_masked<S: Score>(source: *const u8, layout: &Layout, destination: *mut u8) {
    let read = ReadSpan::<S>::new(source, layout);
    let columns = layout.shape()[layout.rank() - 1];

    for row in 0..layout.numel() / columns {
        if (0..columns).all(|column| read.get(row * columns + column) == S::NEG_INFINITY) {
            for column in 0..columns {
                // SAFETY: shared softmax proved this exclusive dense output row.
                unsafe {
                    destination
                        .cast::<S>()
                        .add(row * columns + column)
                        .write(S::ZERO)
                };
            }
        }
    }
}

/// Adds a causal or Boolean bias without materializing an additive mask tensor.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct MaskScores(pub(super) bool);

impl Operation for MaskScores {
    const FAILURE: crate::operation::FailureBehavior =
        crate::operation::FailureBehavior::ContentTotal;
    type Attributes = bool;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &bool {
        &self.0
    }

    fn infer(
        causal: &bool,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        if !mask_inputs(*causal, inputs) {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "attention Boolean mask must broadcast to F32/F64 scores",
            ));
        }

        Ok(InferredOutputs::one(TensorSpec::new(
            inputs[0].dtype,
            Layout::from_shape(inputs[0].shape(), inputs[0].layout.element_stride())?,
            CPU_DEVICE,
        )))
    }

    fn key(causal: &bool) -> Option<OperationKey> {
        Some(OperationKey::new([u8::from(*causal)]))
    }
}

impl Differentiation for MaskScores {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::none(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::from_bits(2, 1);
    const REQUESTED: Option<RequestedDifferentiation<bool>> = Some(RequestedDifferentiation {
        save: |_, _, _| SaveKind::None,
        vjp: |_, request| mask_vjp(request),
    });

    fn vjp(causal: &bool, _: &[SavedValue], seeds: &[Tensor]) -> Result<Vec<Tensor>, TensorError> {
        let seed = seeds.first().ok_or_else(|| {
            TensorError::new(ErrorKind::Gradient, "attention mask cotangent is missing")
        })?;
        let mut gradients = vec![seed.clone()];

        if !causal {
            gradients.push(seed.value().runtime().enter(|| Tensor::zeros(&[]))?);
        }

        Ok(gradients)
    }
}

fn mask_vjp(request: RequestedVjp<'_>) -> Result<Vec<InputGradient>, TensorError> {
    if !request.demand().contains(0) {
        return Ok(Vec::new());
    }
    let seed = request.cotangents().first().ok_or_else(|| {
        TensorError::new(ErrorKind::Gradient, "attention mask cotangent is missing")
    })?;
    Ok(vec![InputGradient {
        input_ordinal: 0,
        gradient: seed.clone(),
    }])
}

fn mask_inputs(causal: bool, inputs: &[TensorSpec<&Layout>]) -> bool {
    if inputs.len() != if causal { 1 } else { 2 } {
        return false;
    }

    let scores = inputs[0];
    if scores.rank() < 2
        || !DTYPES.contains(&scores.dtype)
        || scores.device != CPU_DEVICE
        || scores.layout.element_stride()
            != if scores.dtype == F64_DTYPE.identity() {
                8
            } else {
                4
            }
    {
        return false;
    }

    causal
        || (inputs[1].dtype == BOOL_DTYPE.identity()
            && inputs[1].device == CPU_DEVICE
            && inputs[1].layout.element_stride() == 1
            && inputs[1].rank() <= scores.rank()
            && inputs[1]
                .shape()
                .iter()
                .rev()
                .zip(scores.shape().iter().rev())
                .all(|(&mask, &score)| mask == 1 || mask == score))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct MaskKernel;

// SAFETY: supports establishes valid Boolean broadcasting and exclusive dense output.
// Joined row partitions cover each output element exactly once.
unsafe impl Kernel for MaskKernel {
    type Attributes = bool;

    fn supports(&self, causal: &bool, signature: KernelSignature<'_>) -> bool {
        mask_inputs(*causal, signature.inputs)
            && signature.outputs.len() == 1
            && signature.outputs[0].dtype == signature.inputs[0].dtype
            && signature.outputs[0].device == CPU_DEVICE
            && signature.outputs[0].shape() == signature.inputs[0].shape()
            && signature.outputs[0].layout.is_contiguous()
            && signature.outputs[0].layout.byte_offset() == 0
            && signature.outputs[0].layout.element_stride()
                == signature.inputs[0].layout.element_stride()
    }

    fn configurations(&self, _: &bool, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        let (logical_bytes, cache_bytes, issued_bytes) = signature_access(query.signature());
        elementwise_candidates(ElementwiseSpec {
            isa: IsaLane::Scalar,
            span: LiveSpan::Packed,
            numel: query.signature().outputs[0].layout.numel(),
            worker_limit: cap_workers(query),
            flops_per_element: 1,
            logical_bytes,
            issued_bytes,
            cache_bytes,
            dtype_bytes: query.signature().outputs[0].layout.element_stride() as u16,
            proposal: query.proposal(),
        })
    }

    fn run(&self, causal: &bool, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        if call.inputs()[0].spec().dtype == F64_DTYPE.identity() {
            mask_rows::<f64>(*causal, &mut call)?;
        } else {
            mask_rows::<f32>(*causal, &mut call)?;
        }

        Ok(KernelOutcome::Ready)
    }
}

#[derive(Debug)]
struct Output<S>(*mut S);
// SAFETY: the exclusive output lease survives the joined call; ranks own disjoint rows.
unsafe impl<S: Send> Sync for Output<S> {}

impl<S> Output<S> {
    fn write(&self, index: usize, value: S) {
        // SAFETY: the caller owns this logical element in the validated dense output.
        unsafe { self.0.add(index).write(value) };
    }
}

fn mask_rows<S: Score>(causal: bool, call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    let input = call.inputs()[0];
    let layout = input.spec().layout;
    if layout.numel() == 0 {
        return Ok(());
    }

    let shape = layout.shape();
    let columns = shape[layout.rank() - 1];
    let queries = shape[layout.rank() - 2];
    let source = ReadSpan::<S>::new(input.as_ptr(), layout);
    let mask = call.inputs().get(1).map(|input| Mask {
        source: Source {
            pointer: input.as_ptr(),
            layout: input.spec().layout,
        },
        kind: MaskKind::Bool,
    });
    let output = Output(call.outputs()[0].as_mut_ptr().cast::<S>());

    for_output_rows(call, layout.numel() / columns, |row| {
        let query = row % queries;
        let mask_row = mask.map(|mask| mask.row(&shape[..shape.len() - 2], (row / queries, query)));

        for column in 0..columns {
            let excluded = if causal {
                column > query
            } else {
                mask.expect("Boolean mask input")
                    .additive(mask_row.expect("Boolean mask row"), column)
                    != 0.0
            };

            let value = source.get(row * columns + column)
                + if excluded { S::NEG_INFINITY } else { S::ZERO };
            output.write(row * columns + column, value);
        }
    })
}

pub(super) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_registered_over::<SafeSoftmax>(builder, (SAFE, DTYPES), |builder| {
        register_unary_attr(
            builder,
            SAFE,
            UnaryAttrNames {
                scalar: "attention_softmax_cpu_scalar",
                sse: "attention_softmax_cpu_sse",
                avx2: "attention_softmax_cpu_avx2",
                avx512: "attention_softmax_cpu_avx512",
                version: "1.0.0",
            },
            (
                SafeKernel(SoftmaxCpuScalarKernel),
                SafeKernel(SoftmaxCpuSseKernel),
                SafeKernel(SoftmaxCpuAvx2Kernel),
                SafeKernel(SoftmaxCpuAvx512Kernel),
            ),
        )
    })?;

    builder.register_operation::<MaskScores>(OperationSpec {
        identity: MASK,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(MASK_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: MaskScores::FAILURE,
        input_arity: Arity::AtLeast(1),
        aliases: &[OutputAlias::Fresh],
    })?;

    builder.register_kernel(
        KernelSpec {
            operation: MASK,
            identity: KernelIdentity {
                name: "attention_mask_scores_cpu_scalar",
                version: "1.0.0",
            },
            priority: crate::kernel::DEFAULT_KERNEL_PRIORITY,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        MaskKernel,
    )?;

    builder.register_differentiation::<MaskScores>()
}
