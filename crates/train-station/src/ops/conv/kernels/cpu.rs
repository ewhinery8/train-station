//! Shared implicit-GEMM driver and guarded ISA registrations.

use super::gemm::execute;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, OperationDomain,
    OperationIdentity, OperationSpec, OutputAlias, RankConstraint,
};
use crate::ops::{
    conv::backward::ConvGradient,
    shared::simd::{Isa, SpecialistReg, register_specialist},
};
use crate::runtime::{BuiltinCpuProvider, ProviderIdentity};
use crate::{RuntimeBuilder, TensorError};
use {
    super::pack::Bias, super::pack::Kind, super::pack::Operand, super::pack::Task,
    crate::ops::conv::Conv, crate::ops::conv::configuration, crate::ops::conv::shape::Geometry,
};

/// Portable or guarded packed real floating-point convolution kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ConvCpuKernel<const D: usize> {
    isa: Isa,
}

impl<const D: usize> ConvCpuKernel<D> {
    /// Portable ascending-K scalar kernel.
    #[inline]
    pub const fn scalar() -> Self {
        Self { isa: Isa::Sse }
    }

    /// Packed AVX2+FMA kernel, eligible only on a host with both features.
    #[inline]
    pub const fn avx2() -> Self {
        Self { isa: Isa::Avx2 }
    }

    /// Packed AVX-512+FMA kernel, eligible only on a host with both features.
    #[inline]
    pub const fn avx512() -> Self {
        Self { isa: Isa::Avx512 }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct GradientCpuKernel<const D: usize> {
    isa: Isa,
}

pub(in crate::ops::conv) fn signature<const D: usize>(
    (geo, kind, arity): (Geometry, Kind, usize),
    signature: KernelSignature<'_>,
) -> bool {
    let ordinals = match kind {
        Kind::Forward => [1, 2],
        Kind::Input => [0, 2],
        Kind::Weight => [1, 0],
    };
    signature.inputs.len() == arity
        && signature.outputs.len() == 1
        && signature
            .inputs
            .iter()
            .chain(signature.outputs)
            .all(|spec| {
                FLOAT_DTYPES.contains(&spec.dtype)
                    && spec.dtype == signature.inputs[0].dtype
                    && spec.layout.element_stride()
                        == if spec.dtype == crate::C128_DTYPE.identity() {
                            16
                        } else if spec.dtype == crate::C64_DTYPE.identity()
                            || spec.dtype == crate::F64_DTYPE.identity()
                        {
                            8
                        } else if spec.dtype == crate::F32_DTYPE.identity() {
                            4
                        } else {
                            2
                        }
                    && spec.device == crate::runtime::CPU_DEVICE
            })
        && signature
            .inputs
            .iter()
            .take(2)
            .zip(ordinals)
            .all(|(spec, ordinal)| {
                let (shape, rank) = geo.logical::<D>(ordinal);
                spec.shape() == &shape[..rank]
            })
        && (arity != 3 || signature.inputs[2].shape() == [geo.weight[0]])
        && super::pack::valid_output::<D>(geo, kind, signature.outputs[0].layout)
}
// SAFETY: inference proves the live matching real CPU operands and output geometry. The
// driver initializes every output before publication and gates optional ISAs.
unsafe impl<const D: usize> Kernel for ConvCpuKernel<D> {
    type Attributes = Conv<D>;
    fn supports(&self, attributes: &Conv<D>, spec: KernelSignature<'_>) -> bool {
        (self.isa == Isa::Sse || self.isa.host_available())
            && !super::complex::is_complex(spec.inputs.first().map(|input| input.dtype))
            && signature::<D>(
                (
                    attributes.geometry,
                    Kind::Forward,
                    2 + usize::from(attributes.bias),
                ),
                spec,
            )
    }

    fn configurations(
        &self,
        attributes: &Conv<D>,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        configuration::configurations(
            (attributes.geometry, Kind::Forward, attributes.bias),
            query,
            if self.isa == Isa::Sse {
                crate::kernel::IsaLane::Scalar
            } else {
                self.isa.lane()
            },
        )
    }

    fn run(
        &self,
        attributes: &Conv<D>,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        if call.inputs()[0].spec().dtype != crate::F32_DTYPE.identity() {
            super::typed::execute::<D>(
                self.isa,
                (attributes.geometry, Kind::Forward, attributes.bias),
                &mut call,
            )?;
            return Ok(KernelOutcome::Ready);
        }

        let task = Task {
            geometry: attributes.geometry,
            kind: Kind::Forward,
            left: Operand::new::<D>(call.inputs()[0], false),
            right: Operand::new::<D>(call.inputs()[1], true),
            bias: attributes.bias.then(|| Bias::new(call.inputs()[2])),
        };

        execute(self.isa, task, &mut call)?;
        Ok(KernelOutcome::Ready)
    }
}
// SAFETY: gradient inference proves the opposite operand and cotangent layouts;
// each output tile has one writer and all accesses complete before return.
unsafe impl<const D: usize> Kernel for GradientCpuKernel<D> {
    type Attributes = ConvGradient<D>;
    fn supports(&self, attributes: &ConvGradient<D>, spec: KernelSignature<'_>) -> bool {
        (self.isa == Isa::Sse || self.isa.host_available())
            && !super::complex::is_complex(spec.inputs.first().map(|input| input.dtype))
            && signature::<D>((attributes.geometry, attributes.kind, 2), spec)
    }

    fn configurations(
        &self,
        attributes: &ConvGradient<D>,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        configuration::configurations(
            (attributes.geometry, attributes.kind, false),
            query,
            if self.isa == Isa::Sse {
                crate::kernel::IsaLane::Scalar
            } else {
                self.isa.lane()
            },
        )
    }

    fn run(
        &self,
        attributes: &ConvGradient<D>,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        if call.inputs()[0].spec().dtype != crate::F32_DTYPE.identity() {
            super::typed::execute::<D>(
                self.isa,
                (attributes.geometry, attributes.kind, false),
                &mut call,
            )?;
            return Ok(KernelOutcome::Ready);
        }

        let task = Task {
            geometry: attributes.geometry,
            kind: attributes.kind,
            left: Operand::new::<D>(call.inputs()[0], false),
            right: Operand::new::<D>(call.inputs()[1], attributes.kind == Kind::Input),
            bias: None,
        };

        execute(self.isa, task, &mut call)?;
        Ok(KernelOutcome::Ready)
    }
}

pub(in crate::ops::conv) fn identity<const D: usize>(gradient: bool) -> OperationIdentity {
    OperationIdentity {
        name: match (D, gradient) {
            (1, false) => "conv1d",
            (2, false) => "conv2d",
            (1, true) => "conv1d_adjoint",
            _ => "conv2d_adjoint",
        },
        version: "1.0.0",
    }
}

pub(in crate::ops::conv) const FLOAT_DTYPES: &[crate::dtype::DtypeIdentity] = &[
    crate::F32_DTYPE.identity(),
    crate::F64_DTYPE.identity(),
    crate::F16_DTYPE.identity(),
    crate::BF16_DTYPE.identity(),
    crate::C64_DTYPE.identity(),
    crate::C128_DTYPE.identity(),
];

/// Floating dtypes plus the integer dtypes in ATen's `AT_DISPATCH_ALL_TYPES` slow convolution.
pub(in crate::ops::conv) const DTYPES: &[crate::dtype::DtypeIdentity] = &[
    crate::F32_DTYPE.identity(),
    crate::F64_DTYPE.identity(),
    crate::F16_DTYPE.identity(),
    crate::BF16_DTYPE.identity(),
    crate::C64_DTYPE.identity(),
    crate::C128_DTYPE.identity(),
    crate::I8_DTYPE.identity(),
    crate::U8_DTYPE.identity(),
    crate::I16_DTYPE.identity(),
    crate::I32_DTYPE.identity(),
    crate::I64_DTYPE.identity(),
];
fn operation_spec<const D: usize>(gradient: bool) -> OperationSpec {
    OperationSpec {
        identity: identity::<D>(gradient),
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(if gradient { FLOAT_DTYPES } else { DTYPES }),
            devices: DeviceDomain::OneOf(&[crate::runtime::CPU_DEVICE]),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: if gradient {
            Arity::Exact(2)
        } else {
            Arity::AtLeast(2)
        },
        aliases: &[OutputAlias::Fresh],
    }
}

pub(in crate::ops::conv) fn install<const D: usize>(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    builder.register_operation::<Conv<D>>(operation_spec::<D>(false))?;
    builder.register_operation::<ConvGradient<D>>(operation_spec::<D>(true))?;

    for isa in [Isa::Sse, Isa::Avx2, Isa::Avx512] {
        let scalar = isa == Isa::Sse;
        let feature = if isa == Isa::Avx2 {
            crate::kernel::KernelFeature::new("fma")
        } else {
            isa.feature()
        };

        let forward = KernelSpec {
            operation: identity::<D>(false),
            identity: KernelIdentity {
                name: match (D, isa) {
                    (1, Isa::Avx2) => "conv1d_cpu_avx2",
                    (1, Isa::Avx512) => "conv1d_cpu_avx512",
                    (1, _) => "conv1d_cpu_scalar",
                    (2, Isa::Avx2) => "conv2d_cpu_avx2",
                    (2, Isa::Avx512) => "conv2d_cpu_avx512",
                    _ => "conv2d_cpu_scalar",
                },
                version: "1.0.0",
            },
            priority: if scalar {
                DEFAULT_KERNEL_PRIORITY
            } else {
                isa.priority()
            },
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        };
        let gradient = KernelSpec {
            operation: identity::<D>(true),
            identity: KernelIdentity {
                name: match (D, isa) {
                    (1, Isa::Avx2) => "conv1d_adjoint_cpu_avx2",
                    (1, Isa::Avx512) => "conv1d_adjoint_cpu_avx512",
                    (1, _) => "conv1d_adjoint_cpu_scalar",
                    (2, Isa::Avx2) => "conv2d_adjoint_cpu_avx2",
                    (2, Isa::Avx512) => "conv2d_adjoint_cpu_avx512",
                    _ => "conv2d_adjoint_cpu_scalar",
                },
                version: "1.0.0",
            },
            ..forward
        };

        if scalar {
            builder.register_kernel(forward, ConvCpuKernel::<D> { isa })?;
            builder.register_kernel(gradient, GradientCpuKernel::<D> { isa })?;
        } else {
            register_specialist(
                builder,
                SpecialistReg {
                    spec: forward,
                    feature,
                    kernel: ConvCpuKernel::<D> { isa },
                },
            )?;
            register_specialist(
                builder,
                SpecialistReg {
                    spec: gradient,
                    feature,
                    kernel: GradientCpuKernel::<D> { isa },
                },
            )?;
        }
    }

    builder.register_differentiation::<Conv<D>>()?;
    super::complex::install::<D>(builder)?;
    super::int::install::<D>(builder)
}
