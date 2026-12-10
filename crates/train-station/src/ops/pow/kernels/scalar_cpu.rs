//! `pow_scalar` ISA kernels with exponent attributes.

use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, IsaLane, Kernel, KernelCall, KernelOutcome,
    KernelSignature,
};
use crate::operation::OperationIdentity;
use crate::ops::shared::cpu::unary_configs;
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::drivers::run::run_unary_body;
use crate::ops::shared::predicate::supports_unary_f32;
use crate::ops::shared::simd::Isa;
use crate::runtime::RuntimeBuilder;
use crate::tensor::ScalarRhs;

use crate::ops::pow::body::{
    PowCube, PowFillOne, PowHalf, PowIdentity, PowNegHalf, PowReciprocal, PowReciprocalSquare,
    PowScalarBody, PowScalarPairedBody, PowSquare, PowThreeHalves,
};

const POW_SCALAR: OperationIdentity = OperationIdentity {
    name: "pow_scalar",
    version: "1.0.0",
};

/// CPU scalar kernel for [`crate::ops::pow::PowScalar`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct PowScalarCpuScalarKernel;

/// AVX-512 packed F32 tensor-scalar pow.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct PowScalarCpuAvx512Kernel;

/// AVX2 packed F32 tensor-scalar pow.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct PowScalarCpuAvx2Kernel;

/// SSE2 packed F32 tensor-scalar pow.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct PowScalarCpuSseKernel;

macro_rules! impl_pow_scalar {
    ($ty:ident, $isa:expr) => {
        // SAFETY: unary F32 layout gated in supports; exclusive outputs.
        unsafe impl Kernel for $ty {
            type Attributes = ScalarRhs;

            fn supports(&self, _attributes: &ScalarRhs, signature: KernelSignature<'_>) -> bool {
                let ok = supports_unary_f32(signature);
                Isa::optional_available($isa) && ok
            }

            fn configurations(
                &self,
                _attributes: &ScalarRhs,
                query: ConfigurationQuery<'_>,
            ) -> ConfigurationSet {
                let lane = match $isa {
                    Some(Isa::Avx512) => IsaLane::Avx512,
                    Some(Isa::Avx2) => IsaLane::Avx2,
                    Some(Isa::Sse) => IsaLane::Sse,
                    None => IsaLane::Scalar,
                };
                unary_configs(query, lane)
            }

            fn run(
                &self,
                attributes: &ScalarRhs,
                mut call: KernelCall<'_>,
            ) -> Result<KernelOutcome, TensorError> {
                dispatch_pow_scalar(attributes.real_f32(), $isa, &mut call)
            }
        }
    };
}

fn dispatch_pow_scalar(
    exponent: f32,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    if exponent == 0.0 {
        return run_unary_body(PowFillOne, isa, call);
    }
    if exponent == 1.0 {
        return run_unary_body(PowIdentity, isa, call);
    }
    if exponent == 1.5 {
        return run_unary_body(PowThreeHalves, isa, call);
    }
    if exponent == 2.0 {
        return run_unary_body(PowSquare, isa, call);
    }
    if exponent == 3.0 {
        return run_unary_body(PowCube, isa, call);
    }
    if exponent == -1.0 {
        return run_unary_body(PowReciprocal, isa, call);
    }
    if exponent == -2.0 {
        return run_unary_body(PowReciprocalSquare, isa, call);
    }
    if exponent == 0.5 {
        return run_unary_body(PowHalf, isa, call);
    }
    if exponent == -0.5 {
        return run_unary_body(PowNegHalf, isa, call);
    }
    if isa == Some(Isa::Avx2) {
        return run_unary_body(PowScalarPairedBody { exponent }, isa, call);
    }
    run_unary_body(PowScalarBody { exponent }, isa, call)
}

impl_pow_scalar!(PowScalarCpuScalarKernel, Option::<Isa>::None);
impl_pow_scalar!(PowScalarCpuSseKernel, Some(Isa::Sse));
impl_pow_scalar!(PowScalarCpuAvx2Kernel, Some(Isa::Avx2));
impl_pow_scalar!(PowScalarCpuAvx512Kernel, Some(Isa::Avx512));

pub(in crate::ops::pow) fn install_pow_scalar(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    register_cpu_kernel(
        builder,
        POW_SCALAR,
        ("pow_scalar_cpu_scalar", "1.0.0"),
        (None, PrioritySlot::F32),
        PowScalarCpuScalarKernel,
    )?;
    register_cpu_kernel(
        builder,
        POW_SCALAR,
        ("pow_scalar_cpu_avx512", "1.0.0"),
        (Some(Isa::Avx512), PrioritySlot::F32),
        PowScalarCpuAvx512Kernel,
    )?;
    register_cpu_kernel(
        builder,
        POW_SCALAR,
        ("pow_scalar_cpu_avx2", "1.0.0"),
        (Some(Isa::Avx2), PrioritySlot::F32),
        PowScalarCpuAvx2Kernel,
    )?;
    register_cpu_kernel(
        builder,
        POW_SCALAR,
        ("pow_scalar_cpu_sse", "1.0.0"),
        (Some(Isa::Sse), PrioritySlot::F32),
        PowScalarCpuSseKernel,
    )
}
