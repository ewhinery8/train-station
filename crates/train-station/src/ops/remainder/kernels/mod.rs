//! CPU kernels of the floor remainder: scalar and SSE2/AVX2/AVX-512 entries for `F32` and `F64`,
//! the `F32` entries also running a same-half pair.
//!
//! There is no vector floor remainder instruction, so every entry applies the scalar rule per
//! element under its own target features, as `fmod` does. The packed path partitions across the
//! bound team; any other layout takes the serial broadcast walker. A half call runs the one
//! out-of-line half body of [`self::half`] serially on every F32-family entry, so the F32 hot
//! path pays only a dtype test.

use crate::dtype::{BF16_DTYPE, Bf16, F16, F16_DTYPE, F32_DTYPE};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
};
use crate::ops::shared::drivers::run::PrioritySlot;
use crate::ops::shared::predicate::supports_binary;
use crate::ops::shared::simd::{Isa, SpecialistReg, register_specialist};
use crate::runtime::{BuiltinCpuProvider, ProviderIdentity, RuntimeBuilder};

use super::REMAINDER;
use crate::ops::div_floor::element::FloorElement;
use crate::ops::div_floor::forward::{driver, driver::run_rule};
use crate::ops::div_floor::kernels::half as div_floor_half;
pub(super) mod half;
pub(super) mod int;

/// The `F32` entries: matching `F32` operands, or a same-half pair the half body runs.
mod f32_family {
    use super::{
        BF16_DTYPE, Bf16, ConfigurationQuery, ConfigurationSet, F16, F16_DTYPE, F32_DTYPE,
        FloorElement, Isa, KernelCall, KernelOutcome, KernelSignature, TensorError, div_floor_half,
        half, run_rule, supports_binary,
    };

    pub(super) fn supports(signature: KernelSignature<'_>) -> bool {
        // One dtype dispatch on the first input, so an F64 or integer call pays one test.
        let Some(first) = signature.inputs.first() else {
            return false;
        };
        if first.dtype == F32_DTYPE.identity() {
            supports_binary::<f32>(signature)
        } else if first.dtype == F16_DTYPE.identity() {
            supports_binary::<F16>(signature)
        } else if first.dtype == BF16_DTYPE.identity() {
            supports_binary::<Bf16>(signature)
        } else {
            false
        }
    }

    pub(super) fn configurations(
        query: ConfigurationQuery<'_>,
        cleanup_only: bool,
    ) -> ConfigurationSet {
        div_floor_half::f32_configurations(query, cleanup_only)
    }

    pub(super) fn run(
        call: &mut KernelCall<'_>,
        isa: Option<Isa>,
    ) -> Result<KernelOutcome, TensorError> {
        if div_floor_half::is_half(call) {
            half::run(call)?;
            return Ok(KernelOutcome::Ready);
        }

        run_rule::<f32, _>(call, isa, <f32 as FloorElement>::floor_remainder)
    }
}

/// The `F64` entries.
mod f64_family {
    use super::{
        ConfigurationQuery, ConfigurationSet, FloorElement, Isa, KernelCall, KernelOutcome,
        KernelSignature, TensorError, driver, run_rule, supports_binary,
    };

    pub(super) fn supports(signature: KernelSignature<'_>) -> bool {
        supports_binary::<f64>(signature)
    }

    pub(super) fn configurations(
        query: ConfigurationQuery<'_>,
        cleanup_only: bool,
    ) -> ConfigurationSet {
        driver::configurations(query, cleanup_only)
    }

    pub(super) fn run(
        call: &mut KernelCall<'_>,
        isa: Option<Isa>,
    ) -> Result<KernelOutcome, TensorError> {
        run_rule::<f64, _>(call, isa, <f64 as FloorElement>::floor_remainder)
    }
}

macro_rules! scalar_kernel {
    ($ty:ident, $family:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;

        // SAFETY: CPU only; `supports` admits matching broadcast signatures with a fresh packed
        // output; every output element is written; empty layouts neither read nor write.
        unsafe impl Kernel for $ty {
            type Attributes = ();

            fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
                $family::supports(signature)
            }

            fn configurations(
                &self,
                _attributes: &(),
                query: ConfigurationQuery<'_>,
            ) -> ConfigurationSet {
                $family::configurations(query, false)
            }

            fn run(
                &self,
                _attributes: &(),
                mut call: KernelCall<'_>,
            ) -> Result<KernelOutcome, TensorError> {
                $family::run(&mut call, None)
            }
        }
    };
}

macro_rules! isa_kernel {
    ($ty:ident, $family:ident, $isa:expr, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $ty;

        // SAFETY: as the scalar kernel; the host ISA is proved in `supports`, so unsupported
        // hosts never execute target features.
        unsafe impl Kernel for $ty {
            type Attributes = ();

            fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
                $isa.host_available() && $family::supports(signature)
            }

            fn configurations(
                &self,
                _attributes: &(),
                query: ConfigurationQuery<'_>,
            ) -> ConfigurationSet {
                $family::configurations(query, true)
            }

            fn run(
                &self,
                _attributes: &(),
                mut call: KernelCall<'_>,
            ) -> Result<KernelOutcome, TensorError> {
                $family::run(&mut call, Some($isa))
            }
        }
    };
}

scalar_kernel!(
    RemainderCpuScalarKernel,
    f32_family,
    "CPU scalar kernel for [`super::Remainder`] on `F32` and same-half pairs."
);
scalar_kernel!(
    RemainderF64CpuScalarKernel,
    f64_family,
    "CPU scalar kernel for [`super::Remainder`] on `F64`."
);
isa_kernel!(
    RemainderCpuAvx512Kernel,
    f32_family,
    Isa::Avx512,
    "AVX-512 entry of [`super::Remainder`] on `F32` and same-half pairs with the scalar rule per element."
);
isa_kernel!(
    RemainderCpuAvx2Kernel,
    f32_family,
    Isa::Avx2,
    "AVX2 entry of [`super::Remainder`] on `F32` and same-half pairs with the scalar rule per element."
);
isa_kernel!(
    RemainderCpuSseKernel,
    f32_family,
    Isa::Sse,
    "SSE2 entry of [`super::Remainder`] on `F32` and same-half pairs with the scalar rule per element."
);
isa_kernel!(
    RemainderF64CpuAvx512Kernel,
    f64_family,
    Isa::Avx512,
    "AVX-512 entry of [`super::Remainder`] on `F64` with the scalar rule per element."
);
isa_kernel!(
    RemainderF64CpuAvx2Kernel,
    f64_family,
    Isa::Avx2,
    "AVX2 entry of [`super::Remainder`] on `F64` with the scalar rule per element."
);
isa_kernel!(
    RemainderF64CpuSseKernel,
    f64_family,
    Isa::Sse,
    "SSE2 entry of [`super::Remainder`] on `F64` with the scalar rule per element."
);

pub(super) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    let f32_priority = |isa: Isa| PrioritySlot::F32.priority(Some(isa));
    let f64_priority = |isa: Isa| PrioritySlot::F64.priority(Some(isa));

    builder.register_kernel(
        kernel_spec("remainder_cpu_scalar", DEFAULT_KERNEL_PRIORITY),
        RemainderCpuScalarKernel,
    )?;
    builder.register_kernel(
        kernel_spec("remainder_f64_cpu_scalar", PrioritySlot::F64.priority(None)),
        RemainderF64CpuScalarKernel,
    )?;

    let avx512 = Isa::Avx512;
    let avx2 = Isa::Avx2;
    let sse = Isa::Sse;
    register_isa(
        builder,
        (
            avx512,
            kernel_spec("remainder_cpu_avx512", f32_priority(avx512)),
        ),
        RemainderCpuAvx512Kernel,
    )?;
    register_isa(
        builder,
        (avx2, kernel_spec("remainder_cpu_avx2", f32_priority(avx2))),
        RemainderCpuAvx2Kernel,
    )?;
    register_isa(
        builder,
        (sse, kernel_spec("remainder_cpu_sse", f32_priority(sse))),
        RemainderCpuSseKernel,
    )?;
    register_isa(
        builder,
        (
            avx512,
            kernel_spec("remainder_f64_cpu_avx512", f64_priority(avx512)),
        ),
        RemainderF64CpuAvx512Kernel,
    )?;
    register_isa(
        builder,
        (
            avx2,
            kernel_spec("remainder_f64_cpu_avx2", f64_priority(avx2)),
        ),
        RemainderF64CpuAvx2Kernel,
    )?;
    register_isa(
        builder,
        (sse, kernel_spec("remainder_f64_cpu_sse", f64_priority(sse))),
        RemainderF64CpuSseKernel,
    )
}

fn kernel_spec(name: &'static str, priority: i32) -> KernelSpec {
    KernelSpec {
        operation: REMAINDER,
        identity: KernelIdentity {
            name,
            version: "1.0.0",
        },
        priority,
        provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
    }
}

fn register_isa(
    builder: &mut RuntimeBuilder,
    (isa, spec): (Isa, KernelSpec),
    kernel: impl Kernel<Attributes = ()>,
) -> Result<(), TensorError> {
    register_specialist(
        builder,
        SpecialistReg {
            spec,
            kernel,
            feature: isa.feature(),
        },
    )
}
