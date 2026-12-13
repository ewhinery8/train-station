//! Expected F64 results from double-double arithmetic, one `Target` per output element.
//!
//! This is an evaluation path independent of the candidate: finite elementwise results
//! come from error-free transforms (`two_sum`, `two_prod`) and double-double division,
//! reductions and dots from an exact double-double accumulation, never from the F32
//! kernels, the F64 SIMD bodies or the canonical tree. Non-finite operands follow the
//! IEEE class rules, evaluated once on the hardware (inf and NaN arithmetic is exact).

use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::eval_broadcast::for_each_broadcast;

pub(super) mod activation;
pub(crate) mod attention;
pub(crate) mod cross_entropy;
pub(in crate::correctness::oracle) mod logsumexp;
pub(in crate::correctness::oracle) mod moment;
pub(in crate::correctness::oracle) mod norm;
pub(crate) mod normalization;
mod pointwise;
pub(in crate::correctness) mod pointwise_reference;
pub(crate) mod pow;
mod projection;
mod reduction;
mod root_trig_inverse;
pub(in crate::correctness::oracle) mod softmax;
#[cfg(test)]
mod tests;

pub(crate) use self::reduction::{matmul_targets, sum_target};
pub(crate) use self::root_trig_inverse::{
    ROOT_TRIG_DEPTH, inverse_hyper_targets, root_trig_targets,
};

/// One operand in logical row-major order, widened exactly to F64.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct WideOperand {
    pub shape: Vec<usize>,
    pub values: Vec<f64>,
    /// True when the operand is stored as F64 (false: stored as F32, widened exactly).
    pub wide: bool,
}

/// What the candidate element must satisfy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Target {
    /// Bit-exact F64 (a NaN target accepts any NaN: payloads are judged by invariance).
    Bits(u64),
    /// Bit-exact F32 equal to the round-to-nearest-even narrowing of this F64 value.
    Narrow(f64),
    /// Within `gamma64_depth * abs_sum + gamma32_f32_depth * abs_sum` of the exact value:
    /// `depth` roundings in F64 and `f32_depth` roundings in F32 (a narrowing counts one).
    Bounded {
        exact: DoubleDouble,
        abs_sum: f64,
        depth: u64,
        f32_depth: u64,
    },
    /// A non-finite class with a sign for infinities.
    Class(NonFinite),
}

impl Target {
    /// Exact value, absolute total, reduction depth and F32 flag of a finite target.
    pub(crate) fn parts(&self) -> Option<(DoubleDouble, f64, u64, u64)> {
        match *self {
            Self::Bits(bits) => {
                let value = f64::from_bits(bits);
                value
                    .is_finite()
                    .then(|| (DoubleDouble::from_f64(value), value.abs(), 0, 0))
            }
            Self::Narrow(value) => value
                .is_finite()
                .then(|| (DoubleDouble::from_f64(value), value.abs(), 0, 1)),
            Self::Bounded {
                exact,
                abs_sum,
                depth,
                f32_depth,
            } => Some((exact, abs_sum, depth, f32_depth)),
            Self::Class(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum NonFinite {
    Nan,
    PosInf,
    NegInf,
}

pub(crate) fn non_finite(value: f64) -> Option<NonFinite> {
    if value.is_nan() {
        Some(NonFinite::Nan)
    } else if value == f64::INFINITY {
        Some(NonFinite::PosInf)
    } else if value == f64::NEG_INFINITY {
        Some(NonFinite::NegInf)
    } else {
        None
    }
}

/// A binary elementwise operation of the F64 seed set.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum BinaryKind {
    Add,
    Sub,
    Mul,
    Div,
}

impl BinaryKind {
    pub(crate) fn of(family: &str) -> Option<Self> {
        match family {
            "add_f64" => Some(Self::Add),
            "sub_f64" => Some(Self::Sub),
            "mul_f64" => Some(Self::Mul),
            "div_f64" => Some(Self::Div),
            _ => None,
        }
    }

    /// Hardware class of the result when any operand is non-finite (exact for inf and NaN).
    fn hardware(self, left: f64, right: f64) -> f64 {
        match self {
            Self::Add => left + right,
            Self::Sub => left - right,
            Self::Mul => left * right,
            Self::Div => left / right,
        }
    }

    /// The correctly rounded result of finite operands, from exact transforms.
    pub(crate) fn finite(self, left: f64, right: f64) -> f64 {
        match self {
            Self::Add => DoubleDouble::two_sum(left, right).hi(),
            Self::Sub => DoubleDouble::two_sum(left, -right).hi(),
            Self::Mul => DoubleDouble::two_prod(left, right).hi(),
            Self::Div => {
                if left == 0.0 || right.is_infinite() {
                    // A zero numerator or an infinite divisor gives a zero with the xor sign.
                    return if left.is_sign_negative() != right.is_sign_negative() {
                        -0.0
                    } else {
                        0.0
                    };
                }

                DoubleDouble::from_f64(left).div_f64(right).value()
            }
        }
    }
}

/// Targets for an elementwise binary operation with broadcasting.
pub(crate) fn binary_targets(kind: BinaryKind, operands: &[WideOperand]) -> Vec<Target> {
    let shapes: Vec<Vec<usize>> = operands.iter().map(|op| op.shape.clone()).collect();
    let (left, right) = (&operands[0].values, &operands[1].values);
    let mut targets = Vec::new();

    for_each_broadcast(&shapes, |_, li, ri| {
        let (left_value, right_value) = (left[li], right[ri]);
        let hardware = kind.hardware(left_value, right_value);

        // Overflow and every non-finite operand rule is a class (inf and NaN arithmetic is
        // exact on the hardware); anything else is the rounding of the exact result.
        targets.push(match non_finite(hardware) {
            Some(class) => Target::Class(class),
            None => Target::Bits(kind.finite(left_value, right_value).to_bits()),
        });
    });
    targets
}

/// The index of a rank-zero F64 operand against a dimensioned F32 one. ATen's `result_type` keeps
/// the F32 dtype of the dimensioned operand, so the call rounds the scalar to F32 and computes
/// in F32 (the output and the scalar's gradient are scored with F32 arithmetic).
pub(crate) fn narrowed_scalar(operands: &[WideOperand]) -> Option<usize> {
    let [left, right] = operands else {
        return None;
    };
    let scalar = |operand: &WideOperand| operand.wide && operand.shape.is_empty();
    let vector = |operand: &WideOperand| !operand.wide && !operand.shape.is_empty();

    if scalar(left) && vector(right) {
        Some(0)
    } else if vector(left) && scalar(right) {
        Some(1)
    } else {
        None
    }
}

/// The operands as the F32 computation sees them: the scalar rounded to F32 (to nearest even,
/// overflow to infinity), still flagged as stored in F64 so its gradient keeps that dtype.
pub(crate) fn rounded_to_f32(operands: &[WideOperand], scalar: usize) -> Vec<WideOperand> {
    let mut seen = operands.to_vec();

    for value in &mut seen[scalar].values {
        *value = f64::from(*value as f32);
    }

    seen
}

/// Targets for `x * x`.
pub(crate) fn square_targets(operand: &WideOperand) -> Vec<Target> {
    operand
        .values
        .iter()
        .map(|&x| match non_finite(x * x) {
            Some(class) => Target::Class(class),
            None => Target::Bits(DoubleDouble::two_prod(x, x).hi().to_bits()),
        })
        .collect()
}

/// The value of `abs`, `neg` or `sign` (the family names `abs_f64`, `neg_f64`, `sign_f64`) at
/// `x`: the sign bit cleared, flipped, or `-1`, `+0` or `1` (zero for both zeros and NaN).
pub(crate) fn sign_class_value(family: &str, x: f64) -> Option<f64> {
    match family {
        "abs_f64" => Some(x.abs()),
        "neg_f64" => Some(-x),
        "sign_f64" => Some(if x > 0.0 {
            1.0
        } else if x < 0.0 {
            -1.0
        } else {
            0.0
        }),
        _ => None,
    }
}

/// Rounding allowance of the F64 exponential family in units of `u = 2^-53`: the host libm
/// reference (below one ulp) plus the candidate's own error (measured within two ulp of it).
pub(crate) const EXP_DEPTH: u64 = 8;

/// The host libm value of `exp_f64`, `exp2_f64` or `expm1_f64` at `x`: a reference that shares
/// nothing with the candidate's wide lanes (the F32 families are scored the same way).
pub(crate) fn exp_family_value(family: &str, x: f64) -> Option<f64> {
    match family {
        "exp_f64" => Some(x.exp()),
        "exp2_f64" => Some(x.exp2()),
        "expm1_f64" => Some(x.exp_m1()),
        _ => None,
    }
}

/// Targets of the exponential family: a non-finite class (overflow, `-inf`, NaN) is exact, `+-0`
/// gives the exact `1` or the signed zero of `expm1`, and every other value is bounded by
/// `EXP_DEPTH` roundings of its magnitude (never less than the smallest normal, so subnormal and
/// underflowing results keep their absolute floor).
pub(crate) fn exp_targets(family: &str, operand: &WideOperand) -> Vec<Target> {
    operand
        .values
        .iter()
        .filter_map(|&x| exp_family_value(family, x).map(|y| (x, y)))
        .map(|(x, y)| match non_finite(y) {
            Some(class) => Target::Class(class),
            None if x == 0.0 => Target::Bits(y.to_bits()),
            None => Target::Bounded {
                exact: DoubleDouble::from_f64(y),
                abs_sum: y.abs().max(f64::MIN_POSITIVE),
                depth: EXP_DEPTH,
                f32_depth: 0,
            },
        })
        .collect()
}

/// Rounding allowance of the F64 logarithm family in units of `u = 2^-53`: the host libm reference
/// (below one ulp) plus the candidate's own error (measured within four ulp of it).
pub(crate) const LOG_DEPTH: u64 = 14;

/// The host libm value of `log_f64`, `log2_f64`, `log10_f64` or `log1p_f64` at `x`: a reference
/// that shares nothing with the candidate's wide lanes.
pub(crate) fn log_family_value(family: &str, x: f64) -> Option<f64> {
    match family {
        "log_f64" => Some(x.ln()),
        "log2_f64" => Some(x.log2()),
        "log10_f64" => Some(x.log10()),
        "log1p_f64" => Some(x.ln_1p()),
        _ => None,
    }
}

/// Targets of the logarithm family: a non-finite class (`-inf` at the pole, NaN outside the
/// domain, `+inf`) is exact, an exact zero result (`log(1)`, `log1p(+-0)`) is its bit pattern, and
/// every other value is bounded by `LOG_DEPTH` roundings of its magnitude (never less than the
/// smallest normal, which only matters for `log1p` of a tiny argument).
pub(crate) fn log_targets(family: &str, operand: &WideOperand) -> Vec<Target> {
    operand
        .values
        .iter()
        .filter_map(|&x| log_family_value(family, x))
        .map(|y| match non_finite(y) {
            Some(class) => Target::Class(class),
            None if y == 0.0 => Target::Bits(y.to_bits()),
            None => Target::Bounded {
                exact: DoubleDouble::from_f64(y),
                abs_sum: y.abs().max(f64::MIN_POSITIVE),
                depth: LOG_DEPTH,
                f32_depth: 0,
            },
        })
        .collect()
}

/// Targets of `cast` F32 -> F64: the exact widening (a NaN target accepts any NaN).
pub(crate) fn widen_targets(operand: &WideOperand) -> Vec<Target> {
    operand
        .values
        .iter()
        .map(|&x| match non_finite(x) {
            Some(class) => Target::Class(class),
            None => Target::Bits(x.to_bits()),
        })
        .collect()
}

/// Targets of `cast` F64 -> F32: round to nearest even with overflow to infinity.
pub(crate) fn narrow_targets(operand: &WideOperand) -> Vec<Target> {
    operand.values.iter().map(|&x| Target::Narrow(x)).collect()
}

/// Expected output elements of one F64 family, in logical row-major order.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ForwardTargets {
    pub targets: Vec<Target>,
    /// The output stores F32 (a narrowing cast).
    pub narrow: bool,
}

/// [`forward_targets`] for a case whose attributes select the form (`gelu` approximation,
/// `leaky_relu` slope, `clamp` bounds).
pub(crate) fn forward_targets_with(
    family: &str,
    operands: &[WideOperand],
    attributes: &[u8],
) -> Option<ForwardTargets> {
    if family == "scaled_dot_product_attention_f64" {
        return attention::forward(operands, attributes);
    }
    if family == "cross_entropy_f64" {
        return cross_entropy::forward(operands, attributes);
    }
    if matches!(family, "layer_norm_f64" | "rms_norm_f64") {
        return normalization::forward(family, operands, attributes);
    }
    if matches!(family, "softmax_f64" | "log_softmax_f64") {
        return softmax::forward(family, operands, attributes);
    }
    if family == "logsumexp_f64" {
        return logsumexp::forward(operands, attributes);
    }
    if family == "norm_f64" {
        return norm::forward(operands, attributes);
    }
    if matches!(family, "var_f64" | "std_f64") {
        return moment::forward(family, operands, attributes);
    }
    if matches!(family, "pow_f64" | "pow_scalar_f64") {
        return pow::targets(family, operands, attributes);
    }

    if family == "leaky_relu_f64" && attributes.len() == 8 {
        let slope = activation::wide_slope(attributes)?;
        return (operands.len() == 1).then(|| ForwardTargets {
            targets: operands[0]
                .values
                .iter()
                .map(|&value| {
                    activation::exact_target(if value > 0.0 { value } else { value * slope })
                })
                .collect(),
            narrow: false,
        });
    }

    if super::f64_attr::is_attribute_family(family) {
        return (operands.len() == 1).then(|| {
            let mut targets = super::f64_attr::attribute_targets(family, &operands[0], attributes);

            if family == "gelu_f64" {
                for (target, &input) in targets.iter_mut().zip(&operands[0].values) {
                    // A nonzero mathematical tail can underflow in the host expression.
                    // Keep its existing 16-rounding allowance instead of declaring exact zero.
                    if matches!(*target, Target::Bits(bits) if f64::from_bits(bits) == 0.0)
                        && input != 0.0
                        && input.abs() < f64::MIN_POSITIVE
                    {
                        let Target::Bits(bits) = *target else {
                            unreachable!()
                        };
                        *target = Target::Bounded {
                            exact: DoubleDouble::from_f64(f64::from_bits(bits)),
                            abs_sum: f64::MIN_POSITIVE,
                            depth: ROOT_TRIG_DEPTH,
                            f32_depth: 0,
                        };
                    }
                }
            }

            ForwardTargets {
                targets,
                narrow: false,
            }
        });
    }

    forward_targets(family, operands)
}

/// Targets of one forward call, or `None` for a family or operand set this oracle does not cover.
pub(crate) fn forward_targets(family: &str, operands: &[WideOperand]) -> Option<ForwardTargets> {
    if matches!(
        family,
        "atan2_f64" | "logaddexp_f64" | "maximum_f64" | "minimum_f64"
    ) {
        return pointwise::targets(family, operands);
    }
    if family == "pow_f64" {
        return pow::targets(family, operands, &[]);
    }

    let wide = |targets| {
        Some(ForwardTargets {
            targets,
            narrow: false,
        })
    };

    if let Some(kind) = BinaryKind::of(family) {
        if let Some(scalar) = narrowed_scalar(operands) {
            // The F32 result of F32 operands: the F64 result is exact for the rows' operands
            // (a double rounding of a quotient of 24-bit values is innocuous), so the target is
            // its single narrowing.
            let targets = binary_targets(kind, &rounded_to_f32(operands, scalar))
                .into_iter()
                .map(|target| match target {
                    Target::Bits(bits) => Target::Narrow(f64::from_bits(bits)),
                    other => other,
                })
                .collect();

            return Some(ForwardTargets {
                targets,
                narrow: true,
            });
        }

        return (operands.len() == 2)
            .then(|| binary_targets(kind, operands))
            .and_then(wide);
    }

    match family {
        "abs_f64" | "neg_f64" | "sign_f64" => (operands.len() == 1)
            .then(|| {
                operands[0]
                    .values
                    .iter()
                    .filter_map(|&x| sign_class_value(family, x))
                    .map(|value| Target::Bits(value.to_bits()))
                    .collect()
            })
            .and_then(wide),
        "exp_f64" | "exp2_f64" | "expm1_f64" => (operands.len() == 1)
            .then(|| exp_targets(family, &operands[0]))
            .and_then(wide),
        "log_f64" | "log2_f64" | "log10_f64" | "log1p_f64" => (operands.len() == 1)
            .then(|| log_targets(family, &operands[0]))
            .and_then(wide),
        "sqrt_f64" | "rsqrt_f64" | "reciprocal_f64" | "sin_f64" | "cos_f64" | "tan_f64" => {
            (operands.len() == 1)
                .then(|| root_trig_targets(family, &operands[0]))
                .and_then(wide)
        }
        "asin_f64" | "acos_f64" | "atan_f64" | "sinh_f64" | "cosh_f64" | "tanh_f64"
        | "asinh_f64" | "acosh_f64" | "atanh_f64" => (operands.len() == 1)
            .then(|| inverse_hyper_targets(family, &operands[0]))
            .and_then(wide),
        "erf_f64" | "erfc_f64" | "sigmoid_f64" | "silu_f64" | "relu_f64" => (operands.len() == 1)
            .then(|| super::f64_activation::activation_targets(family, &operands[0]))
            .and_then(wide),
        "square_f64" => (operands.len() == 1)
            .then(|| square_targets(&operands[0]))
            .and_then(wide),
        "sum_f64" => (operands.len() == 1)
            .then(|| vec![sum_target(&operands[0])])
            .and_then(wide),
        "matmul_f64" | "bmm_f64" => (operands.len() == 2)
            .then(|| matmul_targets(operands))
            .flatten()
            .and_then(wide),
        "linear_f64" => projection::targets(operands).and_then(wide),
        "copy_f64" => (operands.len() == 2)
            .then(|| widen_targets(&operands[1]))
            .and_then(wide),
        "cast_f32_to_f64" => (operands.len() == 1)
            .then(|| widen_targets(&operands[0]))
            .and_then(wide),
        "cast_f64_to_f32" => (operands.len() == 1).then(|| ForwardTargets {
            targets: narrow_targets(&operands[0]),
            narrow: true,
        }),
        _ => None,
    }
}
