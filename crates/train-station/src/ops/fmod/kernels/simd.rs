//! AVX-512 / AVX2 / SSE entries for broadcast fmod. The fmod is the native scalar `fmod`
//! per element (there is no vector `fmod` instruction), so each entry runs the shared loop under
//! its own target features. No zero-divisor check is needed because `fmod(x, 0)` is NaN, as in
//! PyTorch.

use crate::error::TensorError;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::kernel::partition_contiguous;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelConfiguration, KernelIdentity,
    KernelOutcome, KernelSignature, KernelSpec,
};
use crate::operation::OperationIdentity;
use crate::ops::shared::cpu::{direct_serial, elementwise_configs, packed_elementwise};
use crate::ops::shared::simd::{Isa, SpecialistReg, register_specialist};
use crate::runtime::{BuiltinCpuProvider, ProviderIdentity, RuntimeBuilder};

use crate::ops::fmod::FmodCpuScalarKernel;

/// AVX-512 entry with native scalar fmod and unaligned accesses.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct FmodCpuAvx512Kernel;

/// AVX2 entry with native scalar fmod; preferred by the ISA policy.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct FmodCpuAvx2Kernel;

/// SSE2 entry with native scalar fmod when wider ISAs are unavailable.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct FmodCpuSseKernel;

const FMOD: OperationIdentity = OperationIdentity {
    name: "fmod",
    version: "1.0.0",
};

macro_rules! impl_fmod_isa {
    ($ty:ident, $isa:expr) => {
        // SAFETY: same layout/alias contract as the scalar kernel; ISA gated in
        // `supports`; packed path uses unaligned loads and the native fmod
        // per element; strided calls the scalar walker. Unsupported hosts never
        // execute target ops.
        unsafe impl Kernel for $ty {
            type Attributes = ();

            fn supports(&self, attributes: &(), signature: KernelSignature<'_>) -> bool {
                $isa.host_available() && FmodCpuScalarKernel.supports(attributes, signature)
            }

            fn configurations(
                &self,
                _attributes: &(),
                query: ConfigurationQuery<'_>,
            ) -> ConfigurationSet {
                let signature = query.signature();
                if packed_elementwise(
                    signature.inputs[0].layout,
                    signature.inputs[1].layout,
                    signature.outputs[0].layout,
                ) {
                    elementwise_configs(query, crate::kernel::IsaLane::Scalar).scalar_cleanup_only()
                } else {
                    direct_serial(query, crate::kernel::IsaLane::Scalar)
                }
            }

            fn run(
                &self,
                _attributes: &(),
                mut call: KernelCall<'_>,
            ) -> Result<KernelOutcome, TensorError> {
                run_fmod($isa, &mut call)?;
                Ok(KernelOutcome::Ready)
            }
        }
    };
}

impl_fmod_isa!(FmodCpuAvx512Kernel, Isa::Avx512);
impl_fmod_isa!(FmodCpuAvx2Kernel, Isa::Avx2);
impl_fmod_isa!(FmodCpuSseKernel, Isa::Sse);

fn run_fmod(isa: Isa, call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    let left = call.inputs()[0];
    let right = call.inputs()[1];

    if super::half::is_half(call) {
        return super::half::run(call);
    }

    let packed = packed_elementwise(
        left.spec().layout,
        right.spec().layout,
        call.outputs()[0].spec().layout,
    );

    if !packed {
        super::cpu::fmod_cpu::<f32>(left, right, &mut call.outputs()[0]);
        return Ok(());
    }

    let workers = call
        .configuration()
        .unwrap_or(KernelConfiguration::OPAQUE)
        .workers()
        .max(1) as usize;
    let numel = call.outputs()[0].spec().layout.numel();

    if numel == 0 {
        return Ok(());
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let span = crate::ops::shared::simd::PackedF32Range::from_inputs(
            [left, right],
            &mut call.outputs()[0],
            (0, numel),
        );

        call.run_ranked(workers, |rank| {
            if rank >= workers {
                return;
            }

            let part = partition_contiguous(numel, rank, workers);
            let mut span = span;
            span.start = part.0;
            span.end = part.1;

            // SAFETY: supports proved host ISA; partition is a disjoint packed F32 span.
            unsafe {
                match isa {
                    Isa::Sse => x86::sse(span),
                    Isa::Avx2 => x86::avx2(span),
                    Isa::Avx512 => x86::avx512(span),
                }
            }
        })
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = (isa, workers);
        unreachable!("x86 specialists are ineligible on this target");
    }
}

pub(in crate::ops::fmod) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    register(builder, Isa::Avx512, FmodCpuAvx512Kernel)?;
    register(builder, Isa::Avx2, FmodCpuAvx2Kernel)?;
    register(builder, Isa::Sse, FmodCpuSseKernel)
}

fn register(
    builder: &mut RuntimeBuilder,
    isa: Isa,
    kernel: impl Kernel<Attributes = ()>,
) -> Result<(), TensorError> {
    register_specialist(
        builder,
        SpecialistReg {
            spec: KernelSpec {
                operation: FMOD,
                identity: KernelIdentity {
                    name: match isa {
                        Isa::Avx512 => "fmod_cpu_avx512",
                        Isa::Avx2 => "fmod_cpu_avx2",
                        Isa::Sse => "fmod_cpu_sse",
                    },
                    version: "1.0.0",
                },
                priority: isa.priority(),
                provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
            },
            kernel,
            feature: isa.feature(),
        },
    )
}

/// The native truncating fmod of each element of `span`.
///
/// # Safety
/// `span` covers initialized `F32` inputs and exclusive output slots for `start..end`; view
/// offsets may be unaligned.
#[inline(always)]
pub(in crate::ops::fmod) unsafe fn fmod_span(span: crate::ops::shared::simd::PackedF32Range) {
    for index in span.start..span.end {
        // SAFETY: the span covers initialized F32 bytes and exclusive output slots.
        unsafe {
            span.out.add(index).write_unaligned(
                span.left.add(index).read_unaligned() % span.right.add(index).read_unaligned(),
            );
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    use super::fmod_span;
    use crate::ops::shared::simd::PackedF32Range;

    /// # Safety
    /// The host supports SSE2; inputs and output are equally shaped packed F32.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse(span: PackedF32Range) {
        // SAFETY: the caller's span covers initialized inputs and exclusive output slots.
        unsafe { fmod_span(span) }
    }

    /// # Safety
    /// The host supports AVX2; inputs and output are equally shaped packed F32.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn avx2(span: PackedF32Range) {
        // SAFETY: the caller's span covers initialized inputs and exclusive output slots.
        unsafe { fmod_span(span) }
    }

    /// # Safety
    /// The host supports AVX-512F; inputs and output are equally shaped packed F32.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn avx512(span: PackedF32Range) {
        // SAFETY: the caller's span covers initialized inputs and exclusive output slots.
        unsafe { fmod_span(span) }
    }
}
