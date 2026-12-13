//! AVX-512 / AVX2 / SSE2 entries for the F64 truncating fmod. The fmod is the native
//! scalar `fmod` per element (there is no vector `fmod` instruction), so each entry runs the shared
//! loop under its own target features. No zero-divisor check is needed because `fmod(x, 0)` is NaN,
//! as in PyTorch.

use crate::error::TensorError;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::kernel::partition_contiguous;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelConfiguration, KernelIdentity,
    KernelOutcome, KernelSignature, KernelSpec,
};
use crate::ops::shared::cpu::{direct_serial, elementwise_configs, packed_elementwise};
use crate::ops::shared::drivers::run::PrioritySlot;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::simd::PackedRange;
use crate::ops::shared::simd::{Isa, SpecialistReg, register_specialist};
use crate::runtime::{BuiltinCpuProvider, ProviderIdentity, RuntimeBuilder};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::f64::fmod_span;
use super::f64::{fmod_cpu_f64, supports_f64};
use crate::ops::fmod::FMOD;

/// AVX-512 entry with native scalar fmod and unaligned accesses, on `F64`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct FmodF64CpuAvx512Kernel;

/// AVX2 entry with native scalar fmod, on `F64`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct FmodF64CpuAvx2Kernel;

/// SSE2 entry with native scalar fmod, on `F64`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct FmodF64CpuSseKernel;

macro_rules! impl_fmod_f64_isa {
    ($ty:ident, $isa:expr) => {
        // SAFETY: same layout/alias contract as the scalar kernel; ISA gated in `supports`; the
        // packed path uses unaligned accesses and the native fmod per element; strided calls
        // the scalar walker. Unsupported hosts never execute target ops.
        unsafe impl Kernel for $ty {
            type Attributes = ();

            fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
                $isa.host_available() && supports_f64(signature)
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
                run_fmod_f64($isa, &mut call)?;
                Ok(KernelOutcome::Ready)
            }
        }
    };
}

impl_fmod_f64_isa!(FmodF64CpuAvx512Kernel, Isa::Avx512);
impl_fmod_f64_isa!(FmodF64CpuAvx2Kernel, Isa::Avx2);
impl_fmod_f64_isa!(FmodF64CpuSseKernel, Isa::Sse);

fn run_fmod_f64(isa: Isa, call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    let left = call.inputs()[0];
    let right = call.inputs()[1];
    let packed = packed_elementwise(
        left.spec().layout,
        right.spec().layout,
        call.outputs()[0].spec().layout,
    );

    if !packed {
        fmod_cpu_f64(left, right, &mut call.outputs()[0]);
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
        let span =
            PackedRange::<f64>::from_inputs([left, right], &mut call.outputs()[0], (0, numel));

        call.run_ranked(workers, |rank| {
            if rank >= workers {
                return;
            }

            let part = partition_contiguous(numel, rank, workers);
            let mut span = span;
            span.start = part.0;
            span.end = part.1;

            // SAFETY: supports proved host ISA; the partition is a disjoint packed F64 span.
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
    register(builder, Isa::Avx512, FmodF64CpuAvx512Kernel)?;
    register(builder, Isa::Avx2, FmodF64CpuAvx2Kernel)?;
    register(builder, Isa::Sse, FmodF64CpuSseKernel)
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
                        Isa::Avx512 => "fmod_f64_cpu_avx512",
                        Isa::Avx2 => "fmod_f64_cpu_avx2",
                        Isa::Sse => "fmod_f64_cpu_sse",
                    },
                    version: "1.0.0",
                },
                priority: PrioritySlot::F64.priority(Some(isa)),
                provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
            },
            kernel,
            feature: isa.feature(),
        },
    )
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    use super::{PackedRange, fmod_span};

    /// # Safety
    /// The host supports SSE2; inputs and output are equally shaped packed F64.
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse(span: PackedRange<f64>) {
        // SAFETY: the caller's span covers initialized inputs and exclusive output slots.
        unsafe { fmod_span(span) }
    }

    /// # Safety
    /// The host supports AVX2; inputs and output are equally shaped packed F64.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn avx2(span: PackedRange<f64>) {
        // SAFETY: the caller's span covers initialized inputs and exclusive output slots.
        unsafe { fmod_span(span) }
    }

    /// # Safety
    /// The host supports AVX-512F; inputs and output are equally shaped packed F64.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn avx512(span: PackedRange<f64>) {
        // SAFETY: the caller's span covers initialized inputs and exclusive output slots.
        unsafe { fmod_span(span) }
    }
}
