//! Builtin operation installers and cohesive family registration.

use crate::dtype::{NumericKind, promote};
use crate::error::TensorError;
use crate::runtime::RuntimeBuilder;

use super::{
    arange, gather, index_select, layer_norm, linspace, masked_fill, masked_scatter, masked_select,
    normal, randint, randperm, rms_norm, scatter, scatter_add, uniform,
};

pub(crate) use super::abs::install_abs;
pub(crate) use super::acos::install_acos;
pub(crate) use super::acosh::install_acosh;
pub(crate) use super::add::install_add;
pub(crate) use super::add::install_add_int;
pub(crate) use super::addcdiv::install_addcdiv;
pub(crate) use super::addcmul::install_addcmul;
pub(crate) use super::all::install_all;
pub(crate) use super::any::install_any;
pub(crate) use super::argmax::install_argmax;
pub(crate) use super::argmin::install_argmin;
pub(crate) use super::asin::install_asin;
pub(crate) use super::asinh::install_asinh;
pub(crate) use super::atan::install_atan;
pub(crate) use super::atan2::install_atan2;
pub(crate) use super::atanh::install_atanh;
pub(crate) use super::bitwise_and::install_bitwise_and;
pub(crate) use super::bitwise_not::install_bitwise_not;
pub(crate) use super::bitwise_or::install_bitwise_or;
pub(crate) use super::bitwise_xor::install_bitwise_xor;
pub(crate) use super::bmm::install_bmm;
pub(crate) use super::cast::install_cast;
pub(crate) use super::clamp::install_clamp;
pub(crate) use super::compact::install_compact;
pub(crate) use super::concatenate::install_concatenate;
pub(crate) use super::conv::install_conv;
pub(crate) use super::copy::install_copy;
pub(crate) use super::cos::install_cos;
pub(crate) use super::cosh::install_cosh;
pub(crate) use super::cross_entropy::install as install_cross_entropy;
pub(crate) use super::cumprod::install_cumprod;
pub(crate) use super::cumsum::install_cumsum;
pub(crate) use super::div::install_div;
pub(crate) use super::div::install_div_int;
pub(crate) use super::div_floor::install_div_floor;
pub(crate) use super::div_trunc::install_div_trunc;
pub(crate) use super::eq::install_eq;
pub(crate) use super::eq::install_eq_int;
pub(crate) use super::erf::install_erf;
pub(crate) use super::erfc::install_erfc;
pub(crate) use super::exp::install_exp;
pub(crate) use super::exp2::install_exp2;
pub(crate) use super::expm1::install_expm1;
pub(crate) use super::fill::install_fill;
pub(crate) use super::fmod::install_fmod;
pub(crate) use super::fmod::install_fmod_int;
pub(crate) use super::ge::install_ge;
pub(crate) use super::ge::install_ge_int;
pub(crate) use super::gelu::install_gelu;
pub(crate) use super::gt::install_gt;
pub(crate) use super::gt::install_gt_int;
pub(crate) use super::index::install_index;
pub(crate) use super::int_install::install_integer_family;
pub(crate) use super::isfinite::install_isfinite;
pub(crate) use super::isinf::install_isinf;
pub(crate) use super::isnan::install_isnan;
pub(crate) use super::le::install_le;
pub(crate) use super::le::install_le_int;
pub(crate) use super::leaky_relu::install_leaky_relu;
pub(crate) use super::lerp::install_lerp;
pub(crate) use super::linear::install_linear;
pub(crate) use super::log::install_log;
pub(crate) use super::log_softmax::install_log_softmax;
pub(crate) use super::log1p::install_log1p;
pub(crate) use super::log2::install_log2;
pub(crate) use super::log10::install_log10;
pub(crate) use super::logaddexp::install_logaddexp;
pub(crate) use super::logical_and::install_logical_and;
pub(crate) use super::logical_not::install_logical_not;
pub(crate) use super::logical_or::install_logical_or;
pub(crate) use super::logsumexp::install_logsumexp;
pub(crate) use super::lt::install_lt;
pub(crate) use super::lt::install_lt_int;
pub(crate) use super::matmul::install_matmul;
pub(crate) use super::max::install_max;
pub(crate) use super::maximum::install_maximum;
pub(crate) use super::mean::install_mean;
pub(crate) use super::min::install_min;
pub(crate) use super::minimum::install_minimum;
pub(crate) use super::mul::install_mul;
pub(crate) use super::mul::install_mul_int;
pub(crate) use super::ne::install_ne;
pub(crate) use super::ne::install_ne_int;
pub(crate) use super::neg::install_neg;
pub(crate) use super::norm::install_norm;
pub(crate) use super::pow::install_pow;
pub(crate) use super::product::install_product;
pub(crate) use super::reciprocal::install_reciprocal;
pub(crate) use super::relu::install_relu;
pub(crate) use super::remainder::install_remainder;
pub(crate) use super::remainder::install_remainder_int;
pub(crate) use super::rsqrt::install_rsqrt;
pub(crate) use super::scaled_dot_product_attention::install as install_attention;
pub(crate) use super::shift_left::install_shift_left;
pub(crate) use super::shift_right::install_shift_right;
pub(crate) use super::sigmoid::install_sigmoid;
pub(crate) use super::sign::install_sign;
pub(crate) use super::silu::install_silu;
pub(crate) use super::sin::install_sin;
pub(crate) use super::sinh::install_sinh;
pub(crate) use super::softmax::install_softmax;
pub(crate) use super::sqrt::install_sqrt;
pub(crate) use super::square::install_square;
pub(crate) use super::stack::install_stack;
pub(crate) use super::std_dev::install_std;
pub(crate) use super::sub::install_sub;
pub(crate) use super::sub::install_sub_int;
pub(crate) use super::sum::install_sum;
pub(crate) use super::tan::install_tan;
pub(crate) use super::tanh::install_tanh;
pub(crate) use super::var::install_var;
pub(crate) use super::where_cond::install_where_cond;

/// Registers the thirteen built-in dtypes in catalog order, then every promotion pair
/// [`promote`] defines among them.
///
/// The F32/F64 pair belongs to the F32/F64 cast install, which owns its two casts.
pub(crate) fn install_numeric_dtypes(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    for kind in NumericKind::REGISTRATION {
        builder.register_dtype(*kind.dtype())?;
    }

    for (index, first) in NumericKind::ALL.into_iter().enumerate() {
        for second in NumericKind::ALL[index + 1..].iter().copied() {
            let pair_is_float = first == NumericKind::F32 && second == NumericKind::F64;
            if let Some(result) = promote(first, second)
                && !pair_is_float
            {
                builder.register_promotion(
                    (first.dtype().identity(), second.dtype().identity()),
                    result.dtype().identity(),
                )?;
            }
        }
    }

    Ok(())
}

/// Installs `gather`, `index_select`, `masked_select` and `masked_fill_`.
pub(crate) fn install_gather_mask(
    builder: &mut crate::runtime::RuntimeBuilder,
) -> Result<(), crate::error::TensorError> {
    gather::install_gather(builder)?;
    index_select::install_index_select(builder)?;
    masked_select::install_masked_select(builder)?;
    masked_fill::install_masked_fill(builder)
}

/// Installs `scatter`, `scatter_add` and `masked_scatter_`.
pub(crate) fn install_scatter_family(
    builder: &mut crate::runtime::RuntimeBuilder,
) -> Result<(), crate::error::TensorError> {
    scatter::install_scatter(builder)?;
    scatter_add::install_scatter_add(builder)?;
    masked_scatter::install_masked_scatter(builder)
}

/// Installs `layer_norm` and `rms_norm`.
pub(crate) fn install_normalization(
    builder: &mut crate::RuntimeBuilder,
) -> Result<(), crate::TensorError> {
    layer_norm::install(builder)?;
    rms_norm::install(builder)
}

/// Installs the constructors `arange`, `linspace`, `uniform`, `normal`, `randint` and `randperm`.
pub(crate) fn install_construction(
    builder: &mut crate::RuntimeBuilder,
) -> Result<(), crate::TensorError> {
    arange::install_arange(builder)?;
    linspace::install_linspace(builder)?;
    uniform::install_uniform(builder)?;
    normal::install_normal(builder)?;
    randint::install_randint(builder)?;
    randperm::install_randperm(builder)
}
