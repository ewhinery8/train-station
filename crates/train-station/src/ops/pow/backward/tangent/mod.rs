//! `y = a^b` tangents on borrowed spans. Vector lane bodies, no libm.
//!
//! Base: exact `0` when `b == 0`; otherwise a wide `b * a^(b-1)` factor.
//! Its F32 overflow class is established before the seed. Finite factors and
//! finite seeds retain wide precision until one final cast; exceptional seeds
//! keep the F32 factor/seed class route.
//!
//! Exponent: ordinary finite positive inputs recompute wide power and logarithm
//! before one Float cast. Finite zero seeds keep the mathematical product sign.
//! Exceptional inputs/seeds retain saved-result classes; the zero-base mask
//! keeps finite seed signs and returns +0 for nonfinite seeds. Negative bases
//! produce NaN without a libm logarithm. Generic boundary admission is tested
//! separately; a still-straddling enclosure remains experimental, not certified.

mod run;

use crate::dtype::F32_DTYPE;
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, ElementwiseSpec, IsaLane,
    Kernel, KernelCall, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec, LiveSpan,
    cap_workers, elementwise_candidates, signature_access,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::shared::predicate::{CPU_DEVICES, F32_DTYPES, unit_attrs};
use crate::ops::shared::simd::{Isa, SpecialistReg, register_specialist};
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};
use crate::tensor::Tensor;

/// Base and exponent tangents at the cotangent's shape.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::pow) struct PowTangents;

const TANGENT_VERSION: &str = "1.0.0";

/// Scalar CPU tangent kernel.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::pow) struct PowTangentsCpuScalarKernel;

/// SSE2 packed tangent kernel.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::pow) struct PowTangentsCpuSseKernel;

/// AVX2 packed tangent kernel.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::pow) struct PowTangentsCpuAvx2Kernel;

/// AVX-512 packed tangent kernel.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::pow) struct PowTangentsCpuAvx512Kernel;

const TANGENTS: OperationIdentity = OperationIdentity {
    name: "pow_tangents",
    version: "1.0.0",
};

impl Operation for PowTangents {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = ();
    type Output = (Tensor, Tensor);

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        unit_attrs()
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let [seed, base, exponent, result] = inputs else {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "pow tangents require four inputs",
            ));
        };

        if [seed, base, exponent, result]
            .into_iter()
            .any(|spec| spec.dtype != F32_DTYPE.identity())
        {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "pow tangents require f32",
            ));
        }

        if [seed, base, exponent, result]
            .into_iter()
            .any(|spec| spec.device != CPU_DEVICE)
        {
            return Err(TensorError::new(
                ErrorKind::Device,
                "pow tangents require cpu",
            ));
        }

        if base.shape() != seed.shape()
            || exponent.shape() != seed.shape()
            || result.shape() != seed.shape()
        {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "pow tangent inputs must share the cotangent shape",
            ));
        }

        let layout = Layout::from_shape(seed.shape(), F32_DTYPE.element_stride())?;
        let spec = TensorSpec::new(F32_DTYPE.identity(), layout, CPU_DEVICE);

        Ok(InferredOutputs::two(spec.clone(), spec))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

pub(in crate::ops::pow) fn pow_tangents(
    seed: &Tensor,
    operands: [&Tensor; 3],
) -> Result<(Tensor, Tensor), TensorError> {
    let [base, exponent, result] = operands;
    let base = base.expand(seed.shape())?;
    let exponent = exponent.expand(seed.shape())?;

    seed.apply_inputs(PowTangents, &[&base, &exponent, result])
}

fn tangent_supports(signature: KernelSignature<'_>) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;
    inputs.len() == 4
        && outputs.len() == 2
        && inputs
            .iter()
            .chain(outputs.iter())
            .all(|spec| spec.dtype == F32_DTYPE.identity() && spec.device == CPU_DEVICE)
        && outputs.iter().all(|spec| {
            spec.layout.is_contiguous()
                && spec.layout.byte_offset() == 0
                && spec.layout.element_stride() == F32_DTYPE.element_stride()
                && spec.shape() == outputs[0].shape()
        })
        && inputs.iter().all(|spec| spec.shape() == outputs[0].shape())
}

fn tangent_configurations(lane: IsaLane, query: ConfigurationQuery<'_>) -> ConfigurationSet {
    let signature = query.signature();
    let packed = signature.outputs.len() == 2
        && signature.inputs.iter().all(|spec| {
            spec.layout.is_contiguous()
                && spec.layout.shape() == signature.outputs[0].shape()
                && spec.layout.element_stride() == F32_DTYPE.element_stride()
        });
    let numel = signature
        .outputs
        .first()
        .map(|spec| spec.layout.numel())
        .unwrap_or(0);
    let (logical_bytes, cache_bytes, issued_bytes) = signature_access(signature);

    elementwise_candidates(ElementwiseSpec {
        isa: lane,
        span: if packed {
            LiveSpan::Packed
        } else {
            LiveSpan::General
        },
        numel,
        worker_limit: cap_workers(query),
        flops_per_element: 1,
        logical_bytes,
        issued_bytes,
        cache_bytes,
        dtype_bytes: 4,
        proposal: query.proposal(),
    })
}

macro_rules! impl_tangent_kernel {
    ($ty:ident, $isa:expr, $lane:expr) => {
        // SAFETY: F32 CPU only; supports admits four equal shapes and two fresh
        // packed outputs. Every output element is written.
        unsafe impl Kernel for $ty {
            type Attributes = ();

            fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
                let ok = tangent_supports(signature);
                Isa::optional_available($isa) && ok
            }

            fn configurations(
                &self,
                _attributes: &(),
                query: ConfigurationQuery<'_>,
            ) -> ConfigurationSet {
                tangent_configurations($lane, query)
            }

            fn run(
                &self,
                _attributes: &(),
                mut call: KernelCall<'_>,
            ) -> Result<KernelOutcome, TensorError> {
                run::execute($isa, &mut call)?;
                Ok(KernelOutcome::Ready)
            }
        }
    };
}

impl_tangent_kernel!(
    PowTangentsCpuScalarKernel,
    Option::<Isa>::None,
    IsaLane::Scalar
);
impl_tangent_kernel!(PowTangentsCpuSseKernel, Some(Isa::Sse), IsaLane::Sse);
impl_tangent_kernel!(PowTangentsCpuAvx2Kernel, Some(Isa::Avx2), IsaLane::Avx2);
impl_tangent_kernel!(
    PowTangentsCpuAvx512Kernel,
    Some(Isa::Avx512),
    IsaLane::Avx512
);

pub(in crate::ops::pow) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<PowTangents>(OperationSpec {
        identity: TANGENTS,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(F32_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(4),
        aliases: &[OutputAlias::Fresh, OutputAlias::Fresh],
    })?;

    register_tangent(
        builder,
        None,
        "pow_tangents_cpu_scalar",
        PowTangentsCpuScalarKernel,
    )?;
    register_tangent(
        builder,
        Some(Isa::Avx512),
        "pow_tangents_cpu_avx512",
        PowTangentsCpuAvx512Kernel,
    )?;
    register_tangent(
        builder,
        Some(Isa::Avx2),
        "pow_tangents_cpu_avx2",
        PowTangentsCpuAvx2Kernel,
    )?;
    register_tangent(
        builder,
        Some(Isa::Sse),
        "pow_tangents_cpu_sse",
        PowTangentsCpuSseKernel,
    )
}

#[allow(clippy::too_many_arguments)]
fn register_tangent<K: Kernel<Attributes = ()>>(
    builder: &mut RuntimeBuilder,
    isa: Option<Isa>,
    name: &'static str,
    kernel: K,
) -> Result<(), TensorError> {
    let spec = KernelSpec {
        operation: TANGENTS,
        identity: KernelIdentity {
            name,
            version: TANGENT_VERSION,
        },
        priority: isa.map(Isa::priority).unwrap_or(DEFAULT_KERNEL_PRIORITY),
        provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
    };

    match isa {
        None => builder.register_kernel(spec, kernel),
        Some(isa) => register_specialist(
            builder,
            SpecialistReg {
                spec,
                kernel,
                feature: isa.feature(),
            },
        ),
    }
}
