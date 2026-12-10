use crate::correctness::{
    CheckStatus, ComparisonMetrics, ComparisonOutcome, ComparisonPolicy, InfinityPolicy, NanPolicy,
    SignedZeroPolicy, UnusedGradientPolicy,
};
use crate::worker::{EncodedTensor, GradSlot};

pub fn compare_structure(
    candidate: &[EncodedTensor],
    reference: &[EncodedTensor],
) -> ComparisonOutcome {
    if candidate.len() != reference.len() {
        return fail("output arity mismatch");
    }
    for (left, right) in candidate.iter().zip(reference) {
        if left.shape() != right.shape() {
            return fail("shape mismatch");
        }
        if left.bytes().len() != right.bytes().len() {
            return fail("value length mismatch");
        }
    }

    pass()
}

/// Per-operation forward/VJP comparison policy. Declared before observing results.
///
/// Bool predicates stay exact. Arithmetic families that document IEEE NaN/Inf
/// (add/mul/sub/div/pow/fmod/square/sum/matmul and the step-27 unaries) use
/// [`ComparisonPolicy::F32_IEEE`].
/// Copy/fill keep strict finite [`ComparisonPolicy::F32`].
pub(crate) fn value_policy(family: &str) -> ComparisonPolicy {
    match family {
        "sum_f64"
        | "matmul_f64"
        | "bmm_f64"
        | "linear_f64"
        | "norm_f64"
        | "logsumexp_f64"
        | "softmax_f64"
        | "log_softmax_f64"
        | "layer_norm_f64"
        | "rms_norm_f64"
        | "cross_entropy_f64"
        | "scaled_dot_product_attention_f64" => ComparisonPolicy::F64_REDUCTION,
        "exp_f64" | "exp2_f64" | "expm1_f64" | "log_f64" | "log2_f64" | "log10_f64"
        | "log1p_f64" | "sqrt_f64" | "rsqrt_f64" | "reciprocal_f64" | "sin_f64" | "cos_f64"
        | "tan_f64" | "asin_f64" | "acos_f64" | "atan_f64" | "sinh_f64" | "cosh_f64"
        | "tanh_f64" | "asinh_f64" | "acosh_f64" | "atanh_f64" | "erf_f64" | "erfc_f64"
        | "sigmoid_f64" | "silu_f64" | "gelu_f64" | "atan2_f64" | "logaddexp_f64" => {
            ComparisonPolicy::F64_MATH
        }
        family if super::dtype_f64::is_f64_family(family) => ComparisonPolicy::F64_EXACT,
        family if super::dtype_int::promoted::base(family).is_some() => {
            value_policy(super::dtype_int::promoted::base(family).expect("a promoted family"))
        }
        family if super::dtype_int::is_int_family(family) => ComparisonPolicy::I64,
        "eq" | "ne" | "lt" | "le" | "gt" | "ge" | "logical_and" | "logical_or" | "logical_not"
        | "any" | "all" | "isfinite" | "isnan" | "isinf" => ComparisonPolicy::BOOL,
        "argmin" | "argmax" => ComparisonPolicy::I64,
        // Pure copies: bit-exact finite values and signed zeros, matching NaN and infinity.
        "stack" | "concatenate" | "compact" => ComparisonPolicy::F64_EXACT,
        "layer_norm" | "rms_norm" | "cross_entropy" | "scaled_dot_product_attention" => {
            ComparisonPolicy::F32_IEEE
        }
        "add" | "mul" | "sub" | "div" | "lerp" | "addcmul" | "addcdiv" | "pow" | "pow_scalar"
        | "fmod" | "square" | "sum" | "matmul" | "bmm" | "linear" | "exp" | "exp2" | "expm1"
        | "log" | "log2" | "log10" | "log1p" | "sqrt" | "rsqrt" | "reciprocal" | "abs" | "neg"
        | "sign" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "atan2" | "sinh" | "cosh"
        | "tanh" | "asinh" | "acosh" | "atanh" | "erf" | "erfc" | "relu" | "leaky_relu"
        | "sigmoid" | "silu" | "gelu" | "clamp" | "softmax" | "where_cond" | "sum_dims"
        | "product" | "mean" | "min" | "max" | "logaddexp" | "maximum" | "minimum" | "norm"
        | "var" | "std" | "logsumexp" | "log_softmax" | "cumsum" | "cumprod" | "gather"
        | "index_select" | "masked_select" | "masked_fill" | "scatter" | "scatter_add"
        | "masked_scatter" | "conv1d" | "conv2d" => ComparisonPolicy::F32_IEEE,
        _ => ComparisonPolicy::F32,
    }
}

/// Gradient slots (input ordinals) whose routing a workspace divergence changes:
/// `scatter` sends a destination's cotangent to its last writer only, where ATen
/// gathers it to every duplicate, so the source slot is judged by the gradient
/// oracle alone.
pub(crate) fn divergent_slots(family: &str) -> &'static [usize] {
    match family {
        "scatter" => &[2],
        _ => &[],
    }
}

/// Pow and norm VJPs declare IEEE results at nonfinite inputs, norms and seeds, and so do the
/// VJPs of the unary domain operations and of `fmod` at and beyond their domain boundary
/// (`log` at 0 has the derivative `g / 0`); other VJPs keep strict F32.
pub(crate) fn vjp_policy(family: &str) -> ComparisonPolicy {
    match family {
        "layer_norm" | "rms_norm" | "cross_entropy" | "scaled_dot_product_attention" => {
            ComparisonPolicy::F32_IEEE
        }
        // Nonfinite cotangents and operands of the arithmetic and softmax VJPs.
        "add" | "sub" | "mul" | "div" | "min" | "max" | "maximum" | "minimum" | "softmax"
        | "log_softmax" | "pow" | "pow_scalar" | "norm" | "gather" | "index_select"
        | "masked_select" | "masked_fill" | "scatter" | "scatter_add" | "masked_scatter"
        | "conv1d" | "conv2d" | "fmod" | "log" | "log2" | "log10" | "log1p" | "sqrt" | "rsqrt"
        | "reciprocal" | "asin" | "acos" | "acosh" | "atanh" => ComparisonPolicy::F32_IEEE,
        // `where_cond` routes the cotangent to one operand unchanged, so a nonfinite cotangent
        // reaches the selected gradient as is.
        "where_cond" => ComparisonPolicy::F32_IEEE,
        // Scalar `clamp` passes the cotangent unchanged inside the open interval and gives `+0`
        // elsewhere, so a nonfinite cotangent reaches the gradient as is.
        "clamp" => ComparisonPolicy::F32_IEEE,
        // `mean` scales the cotangent by `1 / n`, so a nonfinite cotangent reaches every element
        // of its lane as is.
        "mean" => ComparisonPolicy::F32_IEEE,
        // `linear` multiplies the cotangent by the weight and the input, so a nonfinite
        // cotangent or operand reaches the gradients through products and sums.
        "linear" => ComparisonPolicy::F32_IEEE,
        // `var` at `n <= correction` is an infinite or NaN gradient by `var_backward`, and a
        // nonfinite cotangent reaches its lane scaled.
        "var" => ComparisonPolicy::F32_IEEE,
        // `std_backward` hands `var_backward` the cotangent `seed / (2 * std)`: an infinite or NaN
        // `std` at `n <= correction` gives signed zeros or NaN, and a nonfinite seed reaches its
        // lane scaled.
        "std" => ComparisonPolicy::F32_IEEE,
        _ => ComparisonPolicy::F32,
    }
}

/// Floating comparison with a policy fixed before observing results.
///
/// [`ComparisonPolicy::BOOL`] compares packed `0`/`1` bytes exactly. Torch bool
/// is the same one-byte encoding; this is not unmodified F32 Torch equivalence.
pub fn compare_values(
    candidate: &[EncodedTensor],
    reference: &[EncodedTensor],
    policy: ComparisonPolicy,
) -> ComparisonOutcome {
    let structure = compare_structure(candidate, reference);

    if structure.status != CheckStatus::Pass {
        return structure;
    }
    if policy.id() == ComparisonPolicy::BOOL.id()
        || policy.id() == ComparisonPolicy::I64.id()
        || unit_width(candidate)
    {
        return compare_exact_bytes(candidate, reference);
    }

    let mut max_abs: f64 = 0.0;
    let mut max_rel: f64 = 0.0;
    let mut sum_sq: f64 = 0.0;
    let mut mismatches = 0u64;
    let mut count = 0u64;

    for (left, right) in candidate.iter().zip(reference) {
        let left_vals = f32_values(left.bytes());
        let right_vals = f32_values(right.bytes());

        if left_vals.len() != right_vals.len() {
            return fail("decoded length mismatch");
        }

        for (cand, refer) in left_vals.iter().zip(&right_vals) {
            if let Some(reason) = nonfinite(*cand, *refer, policy) {
                return fail(reason);
            }

            // Class/sign checks above must pass before matching nonfinite pairs
            // are excluded from finite error metrics and their RMS denominator.
            if !cand.is_finite() {
                continue;
            }

            count += 1;
            let abs = (*cand as f64 - *refer as f64).abs();
            let rel = abs / (*refer as f64).abs().max(policy.relative_floor);
            max_abs = max_abs.max(abs);
            max_rel = max_rel.max(rel);
            sum_sq += abs * abs;

            let tol = policy.atol + policy.rtol * (*refer as f64).abs();
            if abs > tol {
                mismatches += 1;
            }
        }
    }

    let rms = if count == 0 {
        0.0
    } else {
        (sum_sq / count as f64).sqrt()
    };

    let metrics = ComparisonMetrics {
        max_abs,
        max_rel,
        rms,
        mismatches,
    };

    if mismatches == 0 {
        ComparisonOutcome {
            status: CheckStatus::Pass,
            reason: None,
            metrics: Some(metrics),
        }
    } else {
        ComparisonOutcome {
            status: CheckStatus::Fail,
            reason: Some("value mismatch".to_string()),
            metrics: Some(metrics),
        }
    }
}

/// Compares gradient slots. Unused stays distinct from zero under the default policy.
pub fn compare_grads(
    candidate: &[GradSlot],
    reference: &[GradSlot],
    policy: ComparisonPolicy,
) -> ComparisonOutcome {
    if candidate.len() != reference.len() {
        return fail("gradient arity mismatch");
    }

    let mut defined_c = Vec::new();
    let mut defined_r = Vec::new();

    for (left, right) in candidate.iter().zip(reference) {
        match (left, right, policy.unused_gradient_policy) {
            (GradSlot::Unused, GradSlot::Unused, _) => {}
            (GradSlot::Defined(left), GradSlot::Defined(right), _) => {
                defined_c.push(left.clone());
                defined_r.push(right.clone());
            }
            (GradSlot::Unused, GradSlot::Defined(right), UnusedGradientPolicy::Distinguish) => {
                if is_all_zero(right) {
                    return fail("unused gradient is distinct from zero");
                }
                return fail("unused versus defined gradient");
            }
            (GradSlot::Defined(left), GradSlot::Unused, UnusedGradientPolicy::Distinguish) => {
                if is_all_zero(left) {
                    return fail("unused gradient is distinct from zero");
                }
                return fail("unused versus defined gradient");
            }
            _ => return fail("unused versus defined gradient"),
        }
    }

    if defined_c.is_empty() {
        return pass();
    }

    compare_values(&defined_c, &defined_r, policy)
}

fn unit_width(tensors: &[EncodedTensor]) -> bool {
    tensors.iter().any(|tensor| {
        let numel = numel_of(tensor);
        numel > 0 && tensor.bytes().len() == numel
    }) && tensors.iter().all(|tensor| {
        let numel = numel_of(tensor);
        numel == 0 || tensor.bytes().len() == numel
    })
}

fn numel_of(tensor: &EncodedTensor) -> usize {
    tensor
        .shape()
        .iter()
        .try_fold(1u64, |acc, dim| acc.checked_mul(*dim))
        .unwrap_or(0) as usize
}

fn compare_exact_bytes(
    candidate: &[EncodedTensor],
    reference: &[EncodedTensor],
) -> ComparisonOutcome {
    let mut mismatches = 0u64;
    let mut count = 0u64;

    for (left, right) in candidate.iter().zip(reference) {
        for (cand, refer) in left.bytes().iter().zip(right.bytes()) {
            count += 1;
            if cand != refer {
                mismatches += 1;
            }
        }
    }

    let rms = if count == 0 {
        0.0
    } else {
        (mismatches as f64 / count as f64).sqrt()
    };
    let miss = if mismatches == 0 { 0.0 } else { 1.0 };
    let metrics = ComparisonMetrics {
        max_abs: miss,
        max_rel: miss,
        rms,
        mismatches,
    };

    if mismatches == 0 {
        ComparisonOutcome {
            status: CheckStatus::Pass,
            reason: None,
            metrics: Some(metrics),
        }
    } else {
        ComparisonOutcome {
            status: CheckStatus::Fail,
            reason: Some("value mismatch".to_string()),
            metrics: Some(metrics),
        }
    }
}

pub(crate) fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);

    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    bytes
}

pub(crate) fn f32_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

pub(crate) fn is_all_zero(tensor: &EncodedTensor) -> bool {
    f32_values(tensor.bytes()).iter().all(|value| *value == 0.0)
}

fn nonfinite(cand: f32, refer: f32, policy: ComparisonPolicy) -> Option<&'static str> {
    if cand.is_nan() || refer.is_nan() {
        return match policy.nan_policy {
            NanPolicy::Reject => Some("nan rejected"),
            NanPolicy::MatchingLocations if cand.is_nan() && refer.is_nan() => None,
            NanPolicy::MatchingLocations => Some("nan locations differ"),
        };
    }

    if cand.is_infinite() || refer.is_infinite() {
        return match policy.infinity_policy {
            InfinityPolicy::Reject => Some("infinity rejected"),
            InfinityPolicy::MatchingSigns
                if cand.is_infinite() && refer.is_infinite() && cand.signum() == refer.signum() =>
            {
                None
            }
            InfinityPolicy::MatchingSigns => Some("infinity signs differ"),
        };
    }

    if policy.signed_zero_policy == SignedZeroPolicy::Exact
        && cand == 0.0
        && refer == 0.0
        && cand.signum() != refer.signum()
    {
        return Some("signed zero mismatch");
    }

    None
}

fn pass() -> ComparisonOutcome {
    ComparisonOutcome {
        status: CheckStatus::Pass,
        reason: None,
        metrics: None,
    }
}

fn fail(reason: &'static str) -> ComparisonOutcome {
    ComparisonOutcome {
        status: CheckStatus::Fail,
        reason: Some(reason.to_string()),
        metrics: None,
    }
}

/// Same raw pair criterion as compare_values; no independent tolerance.
pub(crate) fn pair_mismatch(candidate: f32, reference: f32, policy: ComparisonPolicy) -> bool {
    if nonfinite(candidate, reference, policy).is_some() {
        return true;
    }

    candidate.is_finite()
        && (f64::from(candidate) - f64::from(reference)).abs()
            > policy.atol + policy.rtol * f64::from(reference).abs()
}

#[cfg(test)]
mod tests;
