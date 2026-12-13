//! F64 mathematical formulas for shipped ops. Never calls crate kernels or LibTorch.

use crate::correctness::oracle::ddouble::{abs_dot_dd, dot_dd, sum_dd};
use crate::correctness::oracle::eval_broadcast::{MatmulGeometry, map_broadcast, pair, widen};
use crate::correctness::oracle::types::{
    SignedZeroRule, is_convolution_family, is_training_family,
};

/// Relative enclosure of one glibc F64 libm call (x86_64 `libm-test-ulps` lists ≤ 2 ULP
/// for exp/exp2/expm1/log/log2/log10/log1p/pow; `1/sqrt` is two correctly rounded steps).
const LIBM_ENCLOSURE: f64 = 8.0 * f64::EPSILON;

/// Oracle evaluation of one shipped family on logical F32 inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct OracleValues {
    /// Elementwise / reduction outputs in F64 (or 0.0/1.0 for bool class).
    pub values: Vec<f64>,
    /// Absolute-term sums for bound-ratio denominators (same length as values when used).
    pub abs_sums: Vec<f64>,
    /// Per-output canonical depths (`canonical_sum_depth` or `contraction_depth`).
    pub depths: Vec<u64>,
    /// Enclosure half-width; 0 when the estimate is exact for the verdict.
    pub uncertainty: Vec<f64>,
    pub exactness: &'static str,
    pub signed_zeros: SignedZeroRule,
    pub bool_bytes: Option<Vec<u8>>,
}

/// Evaluate the mathematical formula for `family` on broadcast-aligned F32 inputs.
pub fn evaluate_forward(
    family: &str,
    inputs: &[Vec<f32>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> Option<OracleValues> {
    let mut oracle = evaluate_forward_f64(family, &widen(inputs), shapes, attributes)?;
    if family == "gelu" && attributes.first().copied() != Some(1) {
        for (index, &input) in inputs.first().into_iter().flatten().enumerate() {
            if let Some(rounded) = super::eval_act::tiny_activation_rounding(family, input) {
                // A certified F32 target, not a quantized F64/finite-difference estimate.
                oracle.values[index] = f64::from(rounded);
                oracle.uncertainty[index] = 0.0;
            }
        }
    }

    Some(oracle)
}

/// As [`evaluate_forward`] for a case whose index or source dtype the F32 logical
/// form cannot carry: the exact integers and dtypes ride in `typed`.
pub fn evaluate_forward_typed(
    family: &str,
    inputs: &[Vec<f32>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
    typed: &super::eval_select::TypedInputs,
) -> Option<OracleValues> {
    if super::eval_select::handles(family) {
        return super::eval_select::forward(family, &widen(inputs), shapes, attributes, typed);
    }
    evaluate_forward(family, inputs, shapes, attributes)
}

/// Same formulas on F64 points (finite-difference perturbations stay in F64).
pub fn evaluate_forward_f64(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> Option<OracleValues> {
    const EXACT: &str = "f32_embeds_in_f64_exact";

    Some(match family {
        "add" => binary_arith(inputs, shapes, |left, right| left + right, EXACT),
        "sub" => binary_arith(inputs, shapes, |left, right| left - right, EXACT),
        "mul" => binary_arith(inputs, shapes, |left, right| left * right, EXACT),
        "div" => binary_arith(inputs, shapes, |left, right| left / right, EXACT),
        "addcmul" | "addcdiv" if attributes.is_empty() => {
            super::eval_ternary::forward(family, inputs, shapes)?
        }
        // The seed contract is lerp.Scalar with the exactly representable weight 0.5.
        "lerp" => binary_arith(
            inputs,
            shapes,
            |start, end| end - 0.5 * (end - start),
            "f32_half_weight_lerp_in_f64",
        ),
        "square" => unary(inputs, |value| value * value, "f32_mul_exact_in_f64"),
        "copy" => copy_values(inputs),
        "fill" => fill_values(inputs, attributes),
        "pow" => binary_arith(inputs, shapes, pow_f64, "f64_pow_estimate"),
        "pow_scalar" => {
            let exponent = attribute_f32(attributes);
            unary_estimate(inputs, |value| pow_f64(value, exponent), "f64_pow_estimate")
        }
        // fmod of two F32 values is exactly representable (F64 `%` is exact fmod).
        "fmod" => binary_arith(inputs, shapes, fmod_f64, "f32_fmod_exact_in_f64"),
        "sum" => sum_values(inputs),
        "sum_dims" | "product" | "mean" | "min" | "max" => {
            super::eval_reduce::reduce_values(family, inputs, shapes, attributes)
        }
        "argmin" | "argmax" | "any" | "all" => {
            super::eval_reduce::exact_reduction(family, inputs, shapes, attributes)
        }
        "matmul" => matmul_values(inputs, shapes)?,
        "bmm" => super::eval_projection::bmm_values(inputs, shapes)?,
        "linear" => super::eval_projection::linear_values(inputs, shapes)?,
        family if is_convolution_family(family) => {
            super::eval_conv::forward(family, inputs, shapes, attributes)?
        }
        family if is_training_family(family) => {
            super::eval_training::forward(family, (inputs, shapes), attributes)?
        }
        _ => return forward_pointwise_f64(family, inputs, shapes, attributes),
    })
}

/// Comparison, logical and pointwise families of [`evaluate_forward_f64`].
fn forward_pointwise_f64(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> Option<OracleValues> {
    Some(match family {
        "eq" => from_bools(map_broadcast(inputs, shapes, |left, right| left == right)),
        "ne" => from_bools(map_broadcast(inputs, shapes, |left, right| left != right)),
        "lt" => from_bools(map_broadcast(inputs, shapes, |left, right| left < right)),
        "le" => from_bools(map_broadcast(inputs, shapes, |left, right| left <= right)),
        "gt" => from_bools(map_broadcast(inputs, shapes, |left, right| left > right)),
        "ge" => from_bools(map_broadcast(inputs, shapes, |left, right| left >= right)),
        "logical_and" => from_bools(map_broadcast(inputs, shapes, |left, right| {
            left != 0.0 && right != 0.0
        })),
        "logical_or" => from_bools(map_broadcast(inputs, shapes, |left, right| {
            left != 0.0 || right != 0.0
        })),
        "logical_not" => from_bools(first(inputs).iter().map(|value| *value == 0.0).collect()),
        "exp" => unary_estimate(inputs, f64::exp, "f64_exp_estimate"),
        "exp2" => exp2_values(inputs),
        "expm1" => unary_estimate(inputs, f64::exp_m1, "f64_expm1_estimate"),
        "log" => unary_estimate(inputs, f64::ln, "f64_log_estimate"),
        "log2" => unary_estimate(inputs, f64::log2, "f64_log2_estimate"),
        "log10" => unary_estimate(inputs, f64::log10, "f64_log10_estimate"),
        "log1p" => unary_estimate(inputs, f64::ln_1p, "f64_log1p_estimate"),
        "sqrt" => unary(inputs, f64::sqrt, "f64_sqrt_exact_in_f32_domain"),
        "rsqrt" => unary_estimate(inputs, |value| 1.0 / value.sqrt(), "f64_rsqrt_estimate"),
        "reciprocal" => unary(inputs, |value| 1.0 / value, "f32_div_exact_in_f64"),
        "abs" => unary(inputs, f64::abs, "f32_abs_exact"),
        "neg" => unary(inputs, |value| -value, "f32_neg_exact"),
        // torch.sign (v2.14 `sign_kernel`): `(0 < x) - (x < 0)`, so NaN and ±0 give +0.
        "sign" => unary(inputs, sign_f64, "f32_sign_exact"),
        "sin" => unary_estimate(inputs, f64::sin, "f64_sin_estimate"),
        "cos" => unary_estimate(inputs, f64::cos, "f64_cos_estimate"),
        "tan" => unary_estimate(inputs, f64::tan, "f64_tan_estimate"),
        "asin" => unary_estimate(inputs, f64::asin, "f64_asin_estimate"),
        "acos" => unary_estimate(inputs, f64::acos, "f64_acos_estimate"),
        "atan" => unary_estimate(inputs, f64::atan, "f64_atan_estimate"),
        "atan2" => binary_arith(inputs, shapes, f64::atan2, "f64_atan2_estimate"),
        "logaddexp" => logaddexp_values(inputs, shapes),
        "maximum" => binary_arith(inputs, shapes, maximum_f64, "f32_maximum_exact"),
        "minimum" => binary_arith(inputs, shapes, minimum_f64, "f32_minimum_exact"),
        "isfinite" => from_bools(
            first(inputs)
                .iter()
                .map(|value| value.is_finite())
                .collect(),
        ),
        "isnan" => from_bools(first(inputs).iter().map(|value| value.is_nan()).collect()),
        "isinf" => from_bools(
            first(inputs)
                .iter()
                .map(|value| value.is_infinite())
                .collect(),
        ),
        "sinh" => unary_estimate(inputs, f64::sinh, "f64_sinh_estimate"),
        "cosh" => unary_estimate(inputs, f64::cosh, "f64_cosh_estimate"),
        "tanh" => unary_estimate(inputs, f64::tanh, "f64_tanh_estimate"),
        "asinh" => unary_estimate(inputs, f64::asinh, "f64_asinh_estimate"),
        "acosh" => unary_estimate(inputs, f64::acosh, "f64_acosh_estimate"),
        "atanh" => unary_estimate(inputs, f64::atanh, "f64_atanh_estimate"),
        "erf" => unary_estimate(inputs, libm_erf, "f64_erf_estimate"),
        "erfc" => unary_estimate(inputs, libm_erfc, "f64_erfc_estimate"),
        "relu" => unary(inputs, super::eval_act::relu_f64, "relu_exact"),
        "leaky_relu" => {
            let slope = attribute_f32(attributes);
            unary(
                inputs,
                move |value| super::eval_act::leaky_f64(value, slope),
                "leaky_relu_exact",
            )
        }
        "sigmoid" => unary_estimate(inputs, super::eval_act::sigmoid_f64, "f64_sigmoid_estimate"),
        "silu" => unary_estimate(inputs, super::eval_act::silu_f64, "f64_silu_estimate"),
        _ => return forward_structured_f64(family, inputs, shapes, attributes),
    })
}

/// Normalization, composition and indexing families of [`evaluate_forward_f64`]; anything else
/// is a logical-form select family.
fn forward_structured_f64(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> Option<OracleValues> {
    Some(match family {
        "gelu" => super::eval_act::gelu_values(inputs, attributes),
        "clamp" => super::eval_act::clamp_values(inputs, attributes),
        "softmax" => super::eval_act::softmax_values(inputs, shapes, attributes),
        "norm" | "var" | "std" | "logsumexp" | "log_softmax" | "cumsum" | "cumprod" => {
            super::eval_stats::stats_values(family, inputs, shapes, attributes)
        }
        "where_cond" => super::eval_act::where_values(inputs, shapes),
        "stack" => super::eval_compose::stack_values(inputs, shapes, attributes)?,
        "concatenate" => super::eval_compose::concatenate_values(inputs, shapes, attributes)?,
        "select" => super::eval_compose::select_values(inputs, shapes, attributes)?,
        "unfold" => super::eval_compose::unfold_values(inputs, shapes, attributes)?,
        "compact" => super::eval_compose::compact_values(inputs)?,
        "index" => super::eval_index::index_values(inputs, shapes, attributes)?,
        "set_index" => super::eval_index::set_index_values(inputs, shapes, attributes)?,
        _ => return super::eval_select::forward_f32_logical(family, inputs, shapes, attributes),
    })
}

pub(crate) fn libm_erf(x: f64) -> f64 {
    // SAFETY: glibc `erf` is the f64 oracle, not a vector kernel.
    unsafe extern "C" {
        fn erf(x: f64) -> f64;
    }
    // SAFETY: `x` is an oracle sample owned by this evaluation.
    unsafe { erf(x) }
}

pub(crate) fn libm_erfc(x: f64) -> f64 {
    // SAFETY: glibc `erfc` is the f64 oracle, not a vector kernel.
    unsafe extern "C" {
        fn erfc(x: f64) -> f64;
    }
    // SAFETY: `x` is an oracle sample owned by this evaluation.
    unsafe { erfc(x) }
}

fn logaddexp_values(inputs: &[Vec<f64>], shapes: &[Vec<usize>]) -> OracleValues {
    let pairs = map_broadcast(inputs, shapes, super::logaddexp_ref::logaddexp_certified);
    let mut values = Vec::with_capacity(pairs.len());
    let mut uncertainty = Vec::with_capacity(pairs.len());

    for (value, band) in pairs {
        values.push(value);
        uncertainty.push(band);
    }

    elementwise(values, uncertainty, "f64_logaddexp_estimate")
}

fn maximum_f64(left: f64, right: f64) -> f64 {
    if left.is_nan() || right.is_nan() {
        f64::NAN
    } else if right > left {
        right
    } else {
        left
    }
}

fn minimum_f64(left: f64, right: f64) -> f64 {
    if left.is_nan() || right.is_nan() {
        f64::NAN
    } else if right < left {
        right
    } else {
        left
    }
}

pub(super) fn first(inputs: &[Vec<f64>]) -> &[f64] {
    inputs.first().map(Vec::as_slice).unwrap_or(&[])
}

pub(super) fn attribute_f32(attributes: &[u8]) -> f64 {
    match attributes {
        [first_byte, second_byte, third_byte, fourth_byte, ..] => {
            f32::from_le_bytes([*first_byte, *second_byte, *third_byte, *fourth_byte]) as f64
        }
        _ => 0.0,
    }
}

fn elementwise(values: Vec<f64>, uncertainty: Vec<f64>, exactness: &'static str) -> OracleValues {
    OracleValues {
        values,
        abs_sums: Vec::new(),
        depths: Vec::new(),
        uncertainty,
        exactness,
        signed_zeros: SignedZeroRule::Exact,
        bool_bytes: None,
    }
}

pub(super) fn exact(values: Vec<f64>, exactness: &'static str) -> OracleValues {
    let uncertainty = vec![0.0; values.len()];
    elementwise(values, uncertainty, exactness)
}

pub(super) fn estimate(values: Vec<f64>, exactness: &'static str) -> OracleValues {
    let uncertainty = values
        .iter()
        .map(|value| {
            if value.is_finite() {
                value.abs() * LIBM_ENCLOSURE
            } else {
                0.0
            }
        })
        .collect();
    elementwise(values, uncertainty, exactness)
}

pub(super) fn unary(
    inputs: &[Vec<f64>],
    op: impl Fn(f64) -> f64,
    exactness: &'static str,
) -> OracleValues {
    exact(
        first(inputs).iter().map(|value| op(*value)).collect(),
        exactness,
    )
}

pub(super) fn unary_estimate(
    inputs: &[Vec<f64>],
    op: impl Fn(f64) -> f64,
    exactness: &'static str,
) -> OracleValues {
    estimate(
        first(inputs).iter().map(|value| op(*value)).collect(),
        exactness,
    )
}

/// Integer `exp2` whose F64 result matches the IEEE power of two has error 0.
///
/// The blanket libm enclosure straddles the f32 tie at `2^-150`. An exact
/// encoding is a tighter certificate, so ties-to-even can score that input.
fn exp2_values(inputs: &[Vec<f64>]) -> OracleValues {
    let inputs = first(inputs);
    let values: Vec<f64> = inputs.iter().copied().map(f64::exp2).collect();
    let uncertainty = values
        .iter()
        .zip(inputs)
        .map(|(value, input)| {
            if exp2_integer_exact(*input, *value) {
                0.0
            } else if value.is_finite() {
                value.abs() * LIBM_ENCLOSURE
            } else {
                0.0
            }
        })
        .collect();

    elementwise(values, uncertainty, "f64_exp2_estimate")
}

fn exp2_integer_exact(input: f64, value: f64) -> bool {
    if input.fract() != 0.0 || !(-1022.0..=1023.0).contains(&input) || !value.is_finite() {
        return false;
    }

    let exponent = (input as i64) + 1023;
    value.to_bits() == (exponent as u64) << 52
}

fn binary_arith(
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    op: impl Fn(f64, f64) -> f64,
    exactness: &'static str,
) -> OracleValues {
    let values = map_broadcast(inputs, shapes, op);
    if exactness.contains("estimate") {
        estimate(values, exactness)
    } else {
        exact(values, exactness)
    }
}

fn copy_values(inputs: &[Vec<f64>]) -> OracleValues {
    // Functional copy: destination is overwritten by the source operand when present.
    let (dest, source) = pair(inputs);
    let values = if inputs.len() >= 2 { source } else { dest };
    exact(values.to_vec(), "identity_exact")
}

fn fill_values(inputs: &[Vec<f64>], attributes: &[u8]) -> OracleValues {
    let fill = attribute_f32(attributes);
    exact(vec![fill; first(inputs).len()], "attribute_constant_exact")
}

fn sign_f64(value: f64) -> f64 {
    if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else {
        0.0
    }
}

pub(super) fn pow_f64(base: f64, exponent: f64) -> f64 {
    // C99 / `pow_lanes` prologue. Odd integers exist only below 2^53; an `as i64`
    // of a larger magnitude saturates and would flip the sign of an even power.
    let unit = exponent == 0.0 || base == 1.0 || (base == -1.0 && exponent.is_infinite());
    if unit {
        return 1.0;
    }
    if base.is_nan() || exponent.is_nan() {
        return f64::NAN;
    }

    let odd = exponent.abs() < 9_007_199_254_740_992.0
        && exponent.fract() == 0.0
        && (exponent as i64) & 1 != 0;

    if base == 0.0 {
        return if exponent < 0.0 {
            if base.is_sign_negative() && odd {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        } else if base.is_sign_negative() && odd {
            -0.0
        } else {
            0.0
        };
    }
    if base.is_finite() && base < 0.0 && exponent.is_finite() && exponent.fract() != 0.0 {
        return f64::NAN;
    }

    let magnitude = base.abs().powf(exponent);
    if base.is_sign_negative() && odd {
        -magnitude
    } else {
        magnitude
    }
}

fn fmod_f64(left: f64, right: f64) -> f64 {
    if right == 0.0 {
        return f64::NAN;
    }
    left % right
}

fn sum_values(inputs: &[Vec<f64>]) -> OracleValues {
    let input = first(inputs);
    let acc = sum_dd(input);
    let abs_sum: f64 = input.iter().map(|value| value.abs()).sum();
    // Double-double residual is a conservative enclosure for the estimate.
    let uncertainty = acc.lo().abs() + (input.len() as f64) * f64::EPSILON * abs_sum.max(1.0);

    OracleValues {
        values: vec![acc.value()],
        abs_sums: vec![abs_sum],
        depths: vec![train_station::canonical_sum_depth(input.len())],
        uncertainty: vec![uncertainty],
        exactness: "double_double_sum_enclosure",
        signed_zeros: SignedZeroRule::Exact,
        bool_bytes: None,
    }
}

/// Rank-polymorphic `torch.matmul` with batch broadcasting; one double-double dot per output.
fn matmul_values(inputs: &[Vec<f64>], shapes: &[Vec<usize>]) -> Option<OracleValues> {
    let geometry = MatmulGeometry::new(shapes)?;
    let (left_input, right_input) = pair(inputs);

    if !geometry.fits(left_input.len(), right_input.len()) {
        return None;
    }

    let (rows, k, n) = (geometry.rows, geometry.depth, geometry.columns);
    let count = geometry.batch_count() * rows * n;
    let mut values = Vec::with_capacity(count);
    let mut abs_sums = Vec::with_capacity(count);
    let mut uncertainty = Vec::with_capacity(count);
    let mut left = vec![0.0f64; k];
    let mut right = vec![0.0f64; k];

    for batch in 0..geometry.batch_count() {
        let (a_offset, b_offset) = geometry.offsets(batch);
        for i in 0..rows {
            left.copy_from_slice(&left_input[a_offset + i * k..a_offset + (i + 1) * k]);
            for j in 0..n {
                for (term, slot) in right.iter_mut().enumerate() {
                    *slot = right_input[b_offset + term * n + j];
                }
                let dot = dot_dd(&left, &right);
                let abs = abs_dot_dd(&left, &right).value();
                values.push(dot.value());
                abs_sums.push(abs);
                uncertainty.push(dot.lo().abs() + (k as f64) * f64::EPSILON * abs.max(1.0));
            }
        }
    }

    Some(OracleValues {
        values,
        abs_sums,
        depths: vec![train_station::contraction_depth(k); count],
        uncertainty,
        exactness: "double_double_dot_enclosure",
        signed_zeros: SignedZeroRule::Exact,
        bool_bytes: None,
    })
}

fn from_bools(bools: Vec<bool>) -> OracleValues {
    let bytes: Vec<u8> = bools.iter().map(|value| u8::from(*value)).collect();
    let values: Vec<f64> = bools
        .iter()
        .map(|value| if *value { 1.0 } else { 0.0 })
        .collect();

    OracleValues {
        signed_zeros: SignedZeroRule::Ignore,
        bool_bytes: Some(bytes),
        ..exact(values, "boolean_exact")
    }
}
