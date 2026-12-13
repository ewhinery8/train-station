//! Attribute power kernels for F64 and the two half formats.

use crate::dtype::{BF16_DTYPE, Bf16, F16, F16_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{KernelCall, KernelOutcome, KernelSignature};
use crate::ops::shared::attr_unary::{UnaryAttrNames, register_unary_attr_in};
use crate::ops::shared::drivers::register::PrioritySlot;
use crate::ops::shared::drivers::run::run_unary_body_of;
use crate::ops::shared::predicate::{supports_unary_f64, supports_unary_half};
use crate::ops::shared::simd::Isa;
use crate::runtime::RuntimeBuilder;
use crate::tensor::ScalarRhs;

use super::dtyped::ScalarBody;

crate::unary_attr_kernels_with!(
    ScalarRhs,
    run,
    supports,
    PowScalarFloatCpuScalarKernel,
    PowScalarFloatCpuSseKernel,
    PowScalarFloatCpuAvx2Kernel,
    PowScalarFloatCpuAvx512Kernel
);

fn supports(signature: KernelSignature<'_>) -> bool {
    supports_unary_f64(signature)
        || (supports_unary_half(signature)
            && signature.inputs[0].dtype != crate::dtype::F32_DTYPE.identity())
}

fn run(
    exponent: &ScalarRhs,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let exponent = exponent.real_f64();
    let dtype = call.inputs()[0].spec().dtype;

    if dtype == F64_DTYPE.identity() {
        return run_unary_body_of::<_, f64>(
            ScalarBody {
                exponent,
                half_root_specialization: false,
            },
            isa,
            call,
        );
    }

    let rounded = if dtype == F16_DTYPE.identity() {
        F16::from_f32(exponent as f32).to_f32()
    } else {
        Bf16::from_f32(exponent as f32).to_f32()
    };

    let body = ScalarBody {
        exponent: f64::from(rounded),
        half_root_specialization: root_specialization(
            dtype == BF16_DTYPE.identity(),
            exponent,
            rounded,
        ),
    };

    if dtype == F16_DTYPE.identity() {
        run_unary_body_of::<_, F16>(body, isa, call)
    } else {
        run_unary_body_of::<_, Bf16>(body, isa, call)
    }
}

/// ATen chooses root/reciprocal shortcuts before converting the BF16 scalar exponent.
pub(in crate::ops::pow) fn root_specialization(
    is_bfloat: bool,
    original: f64,
    rounded: f32,
) -> bool {
    is_bfloat && (!matches!(rounded, 0.5 | -0.5 | -1.0) || original == f64::from(rounded))
}

pub(in crate::ops::pow) fn check_exponent(
    dtype: crate::dtype::DtypeIdentity,
    exponent: f64,
) -> Result<(), TensorError> {
    let limit = if dtype == F16_DTYPE.identity() {
        65504.0
    } else if dtype == BF16_DTYPE.identity() {
        f64::from(f32::from_bits(0x7f7f_0000))
    } else {
        return Ok(());
    };

    if exponent.is_finite() && exponent.abs() > limit {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "pow_scalar exponent cannot be converted to the tensor's float format without overflow",
        ));
    }

    Ok(())
}

pub(in crate::ops::pow) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    register_unary_attr_in(
        builder,
        crate::ops::pow::POW_SCALAR,
        UnaryAttrNames {
            scalar: "pow_scalar_float_cpu_scalar",
            sse: "pow_scalar_float_cpu_sse",
            avx2: "pow_scalar_float_cpu_avx2",
            avx512: "pow_scalar_float_cpu_avx512",
            version: "1.0.0",
        },
        PrioritySlot::F64,
        (
            PowScalarFloatCpuScalarKernel,
            PowScalarFloatCpuSseKernel,
            PowScalarFloatCpuAvx2Kernel,
            PowScalarFloatCpuAvx512Kernel,
        ),
    )
}
