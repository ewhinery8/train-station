//! F64 and half normalization signatures and scalar/force-only vector registration.

use crate::kernel::{
    ConfigurationIdentity, ConfigurationParts, ConfigurationQuery, ConfigurationSet,
    ElementwiseSpec, IsaLane, Kernel, KernelCall, KernelConfiguration, KernelOutcome,
    KernelSignature, LiveSpan, PackingChoice, PartitionMode, ResourceRequirements, TailStrategy,
    Traversal, WorkFacts, cap_workers, elementwise_candidates, signature_access,
};
use crate::operation::shape::normalization_shape;
use crate::operation::{InferredOutputs, OperationIdentity, TensorSpec};
use crate::ops::shared::broadcast::real_float_dtype;
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::normalization::Normalization;
use crate::ops::shared::simd::Isa;
use crate::{
    BF16_DTYPE, CPU_DEVICE, ErrorKind, F16_DTYPE, F32_DTYPE, F64_DTYPE, Layout, RuntimeBuilder,
    TensorError,
};

pub(crate) fn infer(
    attributes: &Normalization,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    if inputs
        .first()
        .is_none_or(|input| input.dtype == F32_DTYPE.identity())
    {
        return crate::ops::shared::normalization::infer(attributes, inputs);
    }

    if inputs.len() != 1 + usize::from(attributes.weight) + usize::from(attributes.bias) {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "normalization operand arity does not match its affine options",
        ));
    }

    let input = inputs[0];
    let dtype = real_float_dtype(input.dtype).ok_or_else(|| {
        TensorError::new(
            ErrorKind::Dtype,
            "normalization requires real floating operands",
        )
    })?;

    if !affine_dtypes_match(inputs) {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "normalization requires matching dtypes or half input with F32 affine operands",
        ));
    }

    if inputs.iter().any(|operand| operand.device != CPU_DEVICE) {
        return Err(TensorError::new(
            ErrorKind::Device,
            "normalization requires CPU operands",
        ));
    }

    normalization_shape(
        input.shape(),
        attributes.shape.as_slice(),
        inputs[1..].iter().map(|input| input.shape()),
    )?;

    let rows = if input.layout.numel() == 0 {
        0
    } else {
        input.layout.numel() / attributes.extent
    };

    Ok(InferredOutputs::two(
        TensorSpec::new(
            input.dtype,
            Layout::from_shape(input.shape(), dtype.element_stride())?,
            CPU_DEVICE,
        ),
        TensorSpec::new(
            F64_DTYPE.identity(),
            Layout::from_shape(&[rows, 2], 8)?,
            CPU_DEVICE,
        ),
    ))
}

fn affine_dtypes_match(inputs: &[TensorSpec<&Layout>]) -> bool {
    let input = inputs[0].dtype;
    let Some(affine) = inputs.get(1).map(|operand| operand.dtype) else {
        return true;
    };
    (affine == input
        || (affine == F32_DTYPE.identity()
            && (input == F16_DTYPE.identity() || input == BF16_DTYPE.identity())))
        && inputs[1..].iter().all(|operand| operand.dtype == affine)
}

/// Forward reads the activation twice, each affine operand once per row, then writes the output.
fn issued_bytes(signature: KernelSignature<'_>) -> u64 {
    let input = signature.inputs[0].layout;
    let affine_bytes: u64 = signature.inputs[1..]
        .iter()
        .map(|operand| operand.layout.element_stride() as u64)
        .sum();

    (input.numel() as u64)
        .saturating_mul(3 * input.element_stride() as u64 + affine_bytes)
        .saturating_add((signature.outputs[1].shape()[0] as u64).saturating_mul(16))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct TypedNormalizationKernel(Option<Isa>);

// SAFETY: supports checks every native dtype, shape and dense output layout; the
// runner initializes disjoint rows and joins before publishing either output.
unsafe impl Kernel for TypedNormalizationKernel {
    type Attributes = Normalization;

    fn supports(&self, attributes: &Normalization, signature: KernelSignature<'_>) -> bool {
        if signature
            .inputs
            .first()
            .is_none_or(|input| input.dtype == F32_DTYPE.identity())
        {
            return false;
        }

        let inputs = signature.inputs;
        let outputs = signature.outputs;
        let Some(dtype) = real_float_dtype(inputs[0].dtype) else {
            return false;
        };

        Isa::optional_available(self.0)
            && inputs.len() == 1 + usize::from(attributes.weight) + usize::from(attributes.bias)
            && outputs.len() == 2
            && affine_dtypes_match(inputs)
            && inputs.iter().all(|input| input.device == CPU_DEVICE)
            && normalization_shape(
                inputs[0].shape(),
                attributes.shape.as_slice(),
                inputs[1..].iter().map(|input| input.shape()),
            )
            .is_ok()
            && outputs[0].dtype == dtype.identity()
            && outputs[0].shape() == inputs[0].shape()
            && outputs[0].layout.element_stride() == dtype.element_stride()
            && outputs[1].dtype == F64_DTYPE.identity()
            && outputs[1].rank() == 2
            && outputs[1].shape()[1] == 2
            && outputs[1].layout.element_stride() == 8
            && outputs.iter().all(|output| {
                output.device == CPU_DEVICE
                    && output.layout.is_contiguous()
                    && output.layout.byte_offset() == 0
            })
            && outputs[1].shape()[0].checked_mul(attributes.extent)
                == Some(inputs[0].layout.numel())
            && (inputs[0].layout.numel() != 0 || outputs[1].shape()[0] == 0)
    }

    fn configurations(&self, _: &Normalization, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        if let Some(isa) = self.0 {
            return vector_configuration(isa, query);
        }

        let signature = query.signature();
        let count = signature.inputs[0].layout.numel();
        let rows = signature.outputs[1].shape()[0];
        let width = signature.outputs[0].layout.element_stride() as u64;
        let (logical_bytes, cache_bytes, _) = signature_access(signature);

        elementwise_candidates(ElementwiseSpec {
            isa: IsaLane::Scalar,
            span: if signature
                .inputs
                .iter()
                .all(|input| input.layout.is_contiguous())
            {
                LiveSpan::Packed
            } else {
                LiveSpan::General
            },
            numel: count.max(rows),
            worker_limit: cap_workers(query)
                .min(rows.min(u32::MAX as usize) as u32)
                .max(1),
            flops_per_element: 32,
            logical_bytes,
            issued_bytes: issued_bytes(signature),
            cache_bytes,
            dtype_bytes: width as u16,
            proposal: query.proposal(),
        })
    }

    fn run(
        &self,
        attributes: &Normalization,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        crate::ops::layer_norm::kernels::cpu::run(attributes, self.0, &mut call)
    }
}

fn vector_configuration(isa: Isa, query: ConfigurationQuery<'_>) -> ConfigurationSet {
    let signature = query.signature();
    let count = signature.inputs[0].layout.numel() as u64;
    let storage_bytes = signature.inputs[0].layout.element_stride() as u64;
    let arithmetic_bytes = if storage_bytes == 8 { 8 } else { 4 };
    let lane = isa.lane();
    let width = lane.lanes(arithmetic_bytes as usize) as u16;
    let (logical, cache, _) = signature_access(signature);

    let configuration = KernelConfiguration::try_new(ConfigurationParts {
        identity: ConfigurationIdentity::new("typed-vector-serial", "1.0.0"),
        resources: ResourceRequirements::new(1),
        isa: lane,
        tail: TailStrategy::ScalarCleanup,
        packing: PackingChoice::Direct,
        traversal: Traversal::StridedDirect,
        replay: true,
        tiles: (0, width, 0),
        mr: 0,
        nr: 0,
        partition: PartitionMode::Static,
        work: WorkFacts::analytical(
            (
                count.saturating_mul(32),
                logical,
                issued_bytes(signature),
                cache,
            ),
            (arithmetic_bytes as u16, width, width),
            false,
        ),
    })
    .expect("fixed typed vector schedule")
    .for_force();

    let mut result = ConfigurationSet::EMPTY;
    let _ = result.push(configuration);
    result
}

pub(crate) fn install(builder: &mut RuntimeBuilder, name: &'static str) -> Result<(), TensorError> {
    let names = if name == "layer_norm" {
        [
            "layer_norm_cpu_typed",
            "layer_norm_cpu_typed_sse",
            "layer_norm_cpu_typed_avx2",
            "layer_norm_cpu_typed_avx512",
        ]
    } else {
        [
            "rms_norm_cpu_typed",
            "rms_norm_cpu_typed_sse",
            "rms_norm_cpu_typed_avx2",
            "rms_norm_cpu_typed_avx512",
        ]
    };

    for (identity, isa) in
        names
            .into_iter()
            .zip([None, Some(Isa::Sse), Some(Isa::Avx2), Some(Isa::Avx512)])
    {
        register_cpu_kernel(
            builder,
            OperationIdentity {
                name,
                version: "1.0.0",
            },
            (identity, "1.0.0"),
            (isa, PrioritySlot::F64),
            TypedNormalizationKernel(isa),
        )?;
    }
    Ok(())
}
