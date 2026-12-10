//! Built-in CPU provider registration.

use crate::error::TensorError;
use crate::ops::install::{
    install_abs, install_acos, install_acosh, install_add, install_addcdiv, install_addcmul,
    install_all, install_any, install_argmax, install_argmin, install_asin, install_asinh,
    install_atan, install_atan2, install_atanh, install_attention, install_bmm, install_cast,
    install_clamp, install_compact, install_concatenate, install_construction, install_conv,
    install_copy, install_cos, install_cosh, install_cross_entropy, install_cumprod,
    install_cumsum, install_div, install_div_floor, install_eq, install_erf, install_erfc,
    install_exp, install_exp2, install_expm1, install_fill, install_fmod, install_gather_mask,
    install_ge, install_gelu, install_gt, install_index, install_integer_family, install_isfinite,
    install_isinf, install_isnan, install_le, install_leaky_relu, install_lerp, install_linear,
    install_log, install_log_softmax, install_log1p, install_log2, install_log10,
    install_logaddexp, install_logical_and, install_logical_not, install_logical_or,
    install_logsumexp, install_lt, install_matmul, install_max, install_maximum, install_mean,
    install_min, install_minimum, install_mul, install_ne, install_neg, install_norm,
    install_normalization, install_numeric_dtypes, install_pow, install_product,
    install_reciprocal, install_relu, install_remainder, install_rsqrt, install_scatter_family,
    install_sigmoid, install_sign, install_silu, install_sin, install_sinh, install_softmax,
    install_sqrt, install_square, install_stack, install_std, install_sub, install_sum,
    install_tan, install_tanh, install_var, install_where_cond,
};
use crate::ops::shared::complex;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, Provider, RuntimeBuilder};

impl Provider for BuiltinCpuProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        let operation_start = builder.operations.len();
        install_numeric_dtypes(builder)?;
        builder.register_device(CPU_DEVICE)?;
        install_copy(builder)?;
        install_cast(builder)?;
        complex::map::install(builder)?;
        install_stack(builder)?;
        install_concatenate(builder)?;
        install_compact(builder)?;
        install_index(builder)?;
        install_gather_mask(builder)?;
        install_scatter_family(builder)?;
        install_add(builder)?;
        install_addcmul(builder)?;
        install_addcdiv(builder)?;
        install_lerp(builder)?;
        install_mul(builder)?;
        install_sub(builder)?;
        install_div(builder)?;
        install_pow(builder)?;
        install_fmod(builder)?;
        install_div_floor(builder)?;
        install_remainder(builder)?;
        install_square(builder)?;
        install_exp(builder)?;
        install_exp2(builder)?;
        install_expm1(builder)?;
        install_log(builder)?;
        install_log2(builder)?;
        install_log10(builder)?;
        install_log1p(builder)?;
        install_sqrt(builder)?;
        install_rsqrt(builder)?;
        install_reciprocal(builder)?;
        install_abs(builder)?;
        install_neg(builder)?;
        install_sign(builder)?;
        install_sin(builder)?;
        install_cos(builder)?;
        install_tan(builder)?;
        install_asin(builder)?;
        install_acos(builder)?;
        install_atan(builder)?;
        install_atan2(builder)?;
        install_sinh(builder)?;
        install_cosh(builder)?;
        install_tanh(builder)?;
        install_asinh(builder)?;
        install_acosh(builder)?;
        install_atanh(builder)?;
        install_erf(builder)?;
        install_erfc(builder)?;
        install_relu(builder)?;
        install_leaky_relu(builder)?;
        install_sigmoid(builder)?;
        install_silu(builder)?;
        install_gelu(builder)?;
        install_softmax(builder)?;
        install_clamp(builder)?;
        install_where_cond(builder)?;
        install_sum(builder)?;
        install_product(builder)?;
        install_mean(builder)?;
        install_norm(builder)?;
        install_var(builder)?;
        install_std(builder)?;
        install_logsumexp(builder)?;
        install_log_softmax(builder)?;
        install_normalization(builder)?;
        install_cross_entropy(builder)?;
        install_attention(builder)?;
        install_cumsum(builder)?;
        install_cumprod(builder)?;
        install_min(builder)?;
        install_max(builder)?;
        install_argmin(builder)?;
        install_argmax(builder)?;
        install_any(builder)?;
        install_all(builder)?;
        install_matmul(builder)?;
        install_bmm(builder)?;
        install_linear(builder)?;
        install_conv(builder)?;
        install_fill(builder)?;
        install_construction(builder)?;
        install_eq(builder)?;
        install_ne(builder)?;
        install_lt(builder)?;
        install_le(builder)?;
        install_gt(builder)?;
        install_ge(builder)?;
        install_logical_and(builder)?;
        install_logical_or(builder)?;
        install_logical_not(builder)?;
        install_logaddexp(builder)?;
        install_maximum(builder)?;
        install_minimum(builder)?;
        install_isfinite(builder)?;
        install_isnan(builder)?;
        install_isinf(builder)?;
        install_integer_family(builder)?;

        builder.builtin_operation_start = operation_start;
        builder.builtin_complete = true;
        builder.builtin_operation_count = builder.operations.len();

        Ok(())
    }
}
