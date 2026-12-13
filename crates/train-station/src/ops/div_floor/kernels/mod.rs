//! CPU kernels of the floor quotient: scalar and SSE2/AVX2/AVX-512 entries for `F32` and `F64`.
//!
//! There is no vector floor quotient instruction, so every entry applies the scalar rule per
//! element under its own target features, as `fmod` does. The packed path partitions across the
//! bound team; any other layout takes the serial broadcast walker.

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

use super::DIV_FLOOR;
use super::element::FloorElement;
use super::forward::{driver, driver::run_rule};
pub(in crate::ops) mod half;
pub(super) mod int;

/// The `F32` entries: matching `F32` operands, or a same-half pair the half bodies run.
mod f32_family {
    use super::{
        BF16_DTYPE, Bf16, ConfigurationQuery, ConfigurationSet, F16, F16_DTYPE, F32_DTYPE,
        FloorElement, Isa, KernelCall, KernelOutcome, KernelSignature, TensorError, half, run_rule,
        supports_binary,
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
        half::f32_configurations(query, cleanup_only)
    }

    pub(super) fn run(
        call: &mut KernelCall<'_>,
        isa: Option<Isa>,
    ) -> Result<KernelOutcome, TensorError> {
        if half::is_half(call) {
            half::run(call)?;
            return Ok(KernelOutcome::Ready);
        }

        run_rule::<f32, _>(call, isa, <f32 as FloorElement>::floor_quotient)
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
        run_rule::<f64, _>(call, isa, <f64 as FloorElement>::floor_quotient)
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
    DivFloorCpuScalarKernel,
    f32_family,
    "CPU scalar kernel for [`super::DivFloor`] on `F32`."
);
scalar_kernel!(
    DivFloorF64CpuScalarKernel,
    f64_family,
    "CPU scalar kernel for [`super::DivFloor`] on `F64`."
);
isa_kernel!(
    DivFloorCpuAvx512Kernel,
    f32_family,
    Isa::Avx512,
    "AVX-512 entry of [`super::DivFloor`] on `F32` with the scalar rule per element."
);
isa_kernel!(
    DivFloorCpuAvx2Kernel,
    f32_family,
    Isa::Avx2,
    "AVX2 entry of [`super::DivFloor`] on `F32` with the scalar rule per element."
);
isa_kernel!(
    DivFloorCpuSseKernel,
    f32_family,
    Isa::Sse,
    "SSE2 entry of [`super::DivFloor`] on `F32` with the scalar rule per element."
);
isa_kernel!(
    DivFloorF64CpuAvx512Kernel,
    f64_family,
    Isa::Avx512,
    "AVX-512 entry of [`super::DivFloor`] on `F64` with the scalar rule per element."
);
isa_kernel!(
    DivFloorF64CpuAvx2Kernel,
    f64_family,
    Isa::Avx2,
    "AVX2 entry of [`super::DivFloor`] on `F64` with the scalar rule per element."
);
isa_kernel!(
    DivFloorF64CpuSseKernel,
    f64_family,
    Isa::Sse,
    "SSE2 entry of [`super::DivFloor`] on `F64` with the scalar rule per element."
);

pub(super) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    let f32_priority = |isa: Isa| PrioritySlot::F32.priority(Some(isa));
    let f64_priority = |isa: Isa| PrioritySlot::F64.priority(Some(isa));

    builder.register_kernel(
        kernel_spec("div_floor_cpu_scalar", DEFAULT_KERNEL_PRIORITY),
        DivFloorCpuScalarKernel,
    )?;
    builder.register_kernel(
        kernel_spec("div_floor_f64_cpu_scalar", PrioritySlot::F64.priority(None)),
        DivFloorF64CpuScalarKernel,
    )?;

    let avx512 = Isa::Avx512;
    let avx2 = Isa::Avx2;
    let sse = Isa::Sse;
    register_isa(
        builder,
        (
            avx512,
            kernel_spec("div_floor_cpu_avx512", f32_priority(avx512)),
        ),
        DivFloorCpuAvx512Kernel,
    )?;
    register_isa(
        builder,
        (avx2, kernel_spec("div_floor_cpu_avx2", f32_priority(avx2))),
        DivFloorCpuAvx2Kernel,
    )?;
    register_isa(
        builder,
        (sse, kernel_spec("div_floor_cpu_sse", f32_priority(sse))),
        DivFloorCpuSseKernel,
    )?;
    register_isa(
        builder,
        (
            avx512,
            kernel_spec("div_floor_f64_cpu_avx512", f64_priority(avx512)),
        ),
        DivFloorF64CpuAvx512Kernel,
    )?;
    register_isa(
        builder,
        (
            avx2,
            kernel_spec("div_floor_f64_cpu_avx2", f64_priority(avx2)),
        ),
        DivFloorF64CpuAvx2Kernel,
    )?;
    register_isa(
        builder,
        (sse, kernel_spec("div_floor_f64_cpu_sse", f64_priority(sse))),
        DivFloorF64CpuSseKernel,
    )
}

fn kernel_spec(name: &'static str, priority: i32) -> KernelSpec {
    KernelSpec {
        operation: DIV_FLOOR,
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
