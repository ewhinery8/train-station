//! Shared metadata, registration and derivative declaration for normalization ops.

use super::simd::{Isa, SpecialistReg, register_specialist};
use super::small::Small;
use crate::gradtrack::{Differentiation, RequestedInputs, SaveKind, SavedOrigin, SavedOriginKind};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, Kernel, KernelCall, KernelIdentity,
    KernelOutcome, KernelSignature, KernelSpec, LiveSpan, cap_workers, elementwise_candidates,
    signature_access,
};
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, InferredOutputs, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint, TensorSpec,
    shape::normalization_shape,
};
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity};
use crate::tensor::Layout;
use crate::{ErrorKind, F32_DTYPE, F64_DTYPE, RuntimeBuilder, TensorError};
pub(crate) mod backward;
pub(super) mod cpu;
mod vjp_rows;

/// The two stateless normalization formulae; no user model state.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum NormalizationKind {
    Layer,
    Rms,
}

/// Immutable normalized extent and affine presence; epsilon is keyed by exact bits.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Normalization {
    pub kind: NormalizationKind,
    pub shape: Small<usize, 2>,
    pub extent: usize,
    pub weight: bool,
    pub bias: bool,
    epsilon_bits: u64,
}

impl Normalization {
    pub(crate) fn new(
        kind: NormalizationKind,
        shape: &[usize],
        (weight, bias, epsilon): (bool, bool, f64),
    ) -> Result<Self, TensorError> {
        if shape.is_empty() {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "normalization requires a nonempty normalized shape",
            ));
        }

        let extent = if shape.contains(&0) {
            0
        } else {
            shape
                .iter()
                .try_fold(1usize, |size, &axis| size.checked_mul(axis))
                .ok_or_else(|| TensorError::new(ErrorKind::Shape, "normalized extent overflowed"))?
        };

        let mut normalized_shape = Small::filled(shape.len(), 0);
        normalized_shape.as_mut_slice().copy_from_slice(shape);

        Ok(Self {
            kind,
            shape: normalized_shape,
            extent,
            weight,
            bias,
            epsilon_bits: epsilon.to_bits(),
        })
    }

    #[inline]
    pub(crate) const fn epsilon(&self) -> f64 {
        f64::from_bits(self.epsilon_bits)
    }

    pub(crate) fn key(&self) -> OperationKey {
        let mut bytes = Small::<u8, { 11 + 8 * 2 }>::filled(11 + 8 * self.shape.len(), 0);
        let output = bytes.as_mut_slice();

        output[..3].copy_from_slice(&[self.kind as u8, self.weight as u8, self.bias as u8]);
        output[3..11].copy_from_slice(&self.epsilon_bits.to_le_bytes());

        for (index, axis) in self.shape.as_slice().iter().enumerate() {
            output[11 + index * 8..11 + (index + 1) * 8]
                .copy_from_slice(&(*axis as u64).to_le_bytes());
        }

        OperationKey::new(bytes.as_slice())
    }
}

pub(crate) fn infer(
    attributes: &Normalization,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    if inputs.len() != 1 + usize::from(attributes.weight) + usize::from(attributes.bias) {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "normalization operand arity does not match its affine options",
        ));
    }
    if inputs
        .iter()
        .any(|input| input.dtype != F32_DTYPE.identity())
    {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "normalization requires f32 operands",
        ));
    }
    if inputs.iter().any(|input| input.device != CPU_DEVICE) {
        return Err(TensorError::new(
            ErrorKind::Device,
            "normalization requires CPU operands",
        ));
    }

    let input = inputs[0];
    normalization_shape(
        input.shape(),
        attributes.shape.as_slice(),
        inputs[1..].iter().map(|input| input.shape()),
    )?;

    // No public element or derivative consumes a normalizer for an empty
    // value. Keep auxiliary storage empty, including unrepresentable prefixes.
    let rows = if input.layout.numel() == 0 {
        0
    } else {
        input.layout.numel() / attributes.extent
    };

    Ok(InferredOutputs::two(
        TensorSpec::new(
            F32_DTYPE.identity(),
            Layout::from_shape(input.shape(), 4)?,
            CPU_DEVICE,
        ),
        TensorSpec::new(
            F64_DTYPE.identity(),
            Layout::from_shape(&[rows, 2], 8)?,
            CPU_DEVICE,
        ),
    ))
}

pub(crate) fn save(
    attributes: &Normalization,
    demand: RequestedInputs<'_>,
    origin: SavedOrigin,
) -> SaveKind {
    let normalized = demand.contains(0) || (attributes.weight && demand.contains(1));

    match (origin.kind(), origin.ordinal()) {
        (SavedOriginKind::Input, 0) if normalized => SaveKind::Tensor,
        (SavedOriginKind::Input, 1) if attributes.weight && demand.contains(0) => SaveKind::Tensor,
        // Bias-only backward dispatch also needs the untracked bias dtype.
        (SavedOriginKind::Input, 1) if attributes.bias && !attributes.weight => SaveKind::Layout,
        (SavedOriginKind::Output, 1) if normalized => SaveKind::Tensor,
        _ => SaveKind::None,
    }
}

/// One runtime-guarded normalization kernel. Wide SIMD is used for packed publication.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct NormalizationKernel(Option<Isa>);

// SAFETY: supports validates the source/parameter/output metadata; the runner
// joins disjoint row writes before publishing fully initialized value/statistics leases.
unsafe impl Kernel for NormalizationKernel {
    type Attributes = Normalization;

    fn supports(&self, attributes: &Normalization, signature: KernelSignature<'_>) -> bool {
        let inputs = signature.inputs;
        let outputs = signature.outputs;
        inputs.len() == 1 + usize::from(attributes.weight) + usize::from(attributes.bias)
            && outputs.len() == 2
            && inputs
                .iter()
                .all(|input| input.dtype == F32_DTYPE.identity() && input.device == CPU_DEVICE)
            && normalization_shape(
                inputs[0].shape(),
                attributes.shape.as_slice(),
                inputs[1..].iter().map(|input| input.shape()),
            )
            .is_ok()
            && outputs[0].dtype == F32_DTYPE.identity()
            && outputs[0].shape() == inputs[0].shape()
            && outputs[1].dtype == F64_DTYPE.identity()
            && outputs[1].rank() == 2
            && outputs[1].shape()[1] == 2
            && outputs.iter().all(|output| {
                output.device == CPU_DEVICE
                    && output.layout.is_contiguous()
                    && output.layout.byte_offset() == 0
            })
            && outputs[0].layout.element_stride() == 4
            && outputs[1].layout.element_stride() == 8
            && outputs[1].shape()[0].checked_mul(attributes.extent)
                == Some(inputs[0].layout.numel())
            && (inputs[0].layout.numel() != 0 || outputs[1].shape()[0] == 0)
            && self.0.is_none_or(|isa| {
                isa.host_available()
                    && inputs.iter().all(|input| {
                        input.layout.is_contiguous() && input.layout.element_stride() == 4
                    })
            })
    }

    fn configurations(
        &self,
        attributes: &Normalization,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        let signature = query.signature();
        let count = signature.inputs[0].layout.numel();
        let rows = signature.outputs[1].shape()[0];
        let (logical_bytes, cache_bytes, _) = signature_access(signature);

        elementwise_candidates(ElementwiseSpec {
            isa: super::drivers::run::isa_lane(self.0),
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
            issued_bytes: (count as u64)
                .saturating_mul(
                    12 + 4 * (u64::from(attributes.weight) + u64::from(attributes.bias)),
                )
                .saturating_add((rows as u64).saturating_mul(16)),
            cache_bytes,
            dtype_bytes: 4,
            proposal: query.proposal(),
        })
    }

    fn run(
        &self,
        attributes: &Normalization,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        self::cpu::run(attributes, self.0, &mut call)
    }
}

pub(crate) fn install<O: Differentiation<Attributes = Normalization>>(
    builder: &mut RuntimeBuilder,
    name: &'static str,
) -> Result<(), TensorError> {
    let identity = OperationIdentity {
        name,
        version: "1.0.0",
    };

    builder.register_operation::<O>(OperationSpec {
        identity,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(if name == "rms_norm" {
                crate::ops::rms_norm::DTYPES
            } else {
                super::predicate::REAL_FLOAT_DTYPES
            }),
            devices: DeviceDomain::OneOf(super::predicate::CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: O::FAILURE,
        input_arity: Arity::AtLeast(1),
        aliases: &[OutputAlias::Fresh, OutputAlias::Fresh],
    })?;

    let names = if name == "layer_norm" {
        [
            "layer_norm_cpu_scalar",
            "layer_norm_cpu_sse",
            "layer_norm_cpu_avx2",
            "layer_norm_cpu_avx512",
        ]
    } else {
        [
            "rms_norm_cpu_scalar",
            "rms_norm_cpu_sse",
            "rms_norm_cpu_avx2",
            "rms_norm_cpu_avx512",
        ]
    };
    for (ordinal, isa) in [None, Some(Isa::Sse), Some(Isa::Avx2), Some(Isa::Avx512)]
        .into_iter()
        .enumerate()
    {
        let spec = KernelSpec {
            operation: identity,
            identity: KernelIdentity {
                name: names[ordinal],
                version: "1.0.0",
            },
            priority: isa
                .map(Isa::priority)
                .unwrap_or(crate::kernel::DEFAULT_KERNEL_PRIORITY),
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        };

        match isa {
            None => builder.register_kernel(spec, NormalizationKernel(None))?,
            Some(isa) => register_specialist(
                builder,
                SpecialistReg {
                    spec,
                    kernel: NormalizationKernel(Some(isa)),
                    feature: isa.feature(),
                },
            )?,
        }
    }

    builder.register_differentiation::<O>()
}
