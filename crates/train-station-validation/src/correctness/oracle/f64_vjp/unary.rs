//! Gradient targets of the elementwise unary families (sign class, exponential, logarithm, root,
//! trigonometric, inverse and hyperbolic), formed with the host functions.

use super::SlotTargets;
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::f64_targets::{
    EXP_DEPTH, LOG_DEPTH, ROOT_TRIG_DEPTH, Target, WideOperand, non_finite, sign_class_value,
};

pub(super) fn square_vjp(operand: &WideOperand, seed: &[f64]) -> Vec<SlotTargets> {
    let targets = operand
        .values
        .iter()
        .zip(seed)
        .map(|(&x, &seed_value)| {
            let product = DoubleDouble::two_prod(x, seed_value);
            let exact = product.scale(2.0);

            Target::Bounded {
                exact,
                abs_sum: exact.value().abs(),
                depth: 3,
                f32_depth: u64::from(!operand.wide),
            }
        })
        .collect();

    vec![SlotTargets {
        targets,
        narrow: !operand.wide,
    }]
}

pub(super) fn sign_class_vjp(
    family: &str,
    operand: &WideOperand,
    seed: &[f64],
) -> Vec<SlotTargets> {
    let targets = operand
        .values
        .iter()
        .zip(seed)
        .map(|(&x, &seed_value)| {
            let gradient = match family {
                "abs_f64" => seed_value * sign_class_value("sign_f64", x).unwrap_or(0.0),
                "neg_f64" => -seed_value,
                _ => 0.0,
            };

            Target::Bits(gradient.to_bits())
        })
        .collect();

    vec![SlotTargets {
        targets,
        narrow: false,
    }]
}

/// Gradient targets of the exponential family. The derivative is `exp(x)`, `exp2(x) * ln 2` or
/// (`expm1`) `exp(x)` taken through the saved output as `result + 1`, so its magnitude bounds the
/// rounding: `|seed| * (|result| + 1)` for `expm1`, whose `result + 1` cancels for very negative
/// `x`, and `|seed * derivative|` otherwise. A non-finite product is a class.
pub(super) fn exp_vjp(family: &str, operand: &WideOperand, seed: &[f64]) -> Vec<SlotTargets> {
    let targets = operand
        .values
        .iter()
        .zip(seed)
        .map(|(&x, &seed_value)| {
            let (derivative, scale) = match family {
                "exp2_f64" => {
                    let y = x.exp2() * std::f64::consts::LN_2;
                    (y, y.abs())
                }
                "expm1_f64" => (x.exp(), x.exp_m1().abs() + 1.0),
                _ => (x.exp(), x.exp()),
            };
            let product = seed_value * derivative;

            match non_finite(product) {
                Some(class) => Target::Class(class),
                None => Target::Bounded {
                    exact: DoubleDouble::two_prod(seed_value, derivative),
                    abs_sum: (seed_value.abs() * scale).max(f64::MIN_POSITIVE),
                    depth: EXP_DEPTH + 4,
                    f32_depth: 0,
                },
            }
        })
        .collect();

    vec![SlotTargets {
        targets,
        narrow: false,
    }]
}

/// Gradient targets of the logarithm family: the quotient `seed / x`, `seed / (x * ln 2)`,
/// `seed / (x * ln 10)` or `seed / (x + 1)` as the library and LibTorch form it (the F64 constants
/// are the correctly rounded `ln 2` and `ln 10`). The host quotient is within one rounding of the
/// real one and the divisor's own rounding adds one more, so the bound is `LOG_DEPTH` roundings of
/// its magnitude plus the divisions; a non-finite quotient (the pole, an infinite or NaN argument)
/// is a class. The domain does not limit the gradient: a negative argument has a finite one.
pub(super) fn log_vjp(family: &str, operand: &WideOperand, seed: &[f64]) -> Vec<SlotTargets> {
    let targets = operand
        .values
        .iter()
        .zip(seed)
        .map(|(&x, &seed_value)| {
            let divisor = match family {
                "log2_f64" => x * std::f64::consts::LN_2,
                "log10_f64" => x * std::f64::consts::LN_10,
                "log1p_f64" => 1.0 + x,
                _ => x,
            };
            let quotient = seed_value / divisor;

            match non_finite(quotient) {
                Some(class) => Target::Class(class),
                None => Target::Bounded {
                    exact: DoubleDouble::from_f64(quotient),
                    abs_sum: quotient.abs().max(f64::MIN_POSITIVE),
                    depth: LOG_DEPTH,
                    f32_depth: 0,
                },
            }
        })
        .collect();

    vec![SlotTargets {
        targets,
        narrow: false,
    }]
}

/// Gradient targets of the root and trigonometric family, formed as the library forms them: `sqrt`
/// `seed / (2 sqrt x)`, `rsqrt` `(-0.5 seed / |x|) / sqrt x`, `reciprocal` `-(seed / x) / x`, `sin`
/// `seed cos x`, `cos` `seed (-sin x)` and `tan` `seed (1 + tan^2 x)` with the host functions. The
/// quotient and product forms keep the sign of a zero and the class of a pole, an infinite or NaN
/// argument; every other value is bounded by `ROOT_TRIG_DEPTH` roundings of its magnitude plus the
/// extra operations of the form (the library saves `y` for `sqrt` and `tan`, so its error enters
/// the gradient too). The rows hold no argument where ATen's overflow branch of `rsqrt` and
/// `reciprocal` replaces the accurate form (`core` binaries `unary_root_trig*` pin those).
pub(super) fn root_trig_vjp(family: &str, operand: &WideOperand, seed: &[f64]) -> Vec<SlotTargets> {
    let targets = operand
        .values
        .iter()
        .zip(seed)
        .map(|(&x, &seed_value)| {
            let (value, scale) = match family {
                "sqrt_f64" => (
                    seed_value / (2.0 * x.sqrt()),
                    seed_value.abs() / (2.0 * x.sqrt().abs()),
                ),
                "rsqrt_f64" => (
                    (-0.5 * seed_value) / x.abs() / x.sqrt(),
                    (0.5 * seed_value.abs()) / x.abs() / x.sqrt().abs(),
                ),
                "reciprocal_f64" => (-(seed_value / x) / x, (seed_value / x).abs() / x.abs()),
                "sin_f64" => (seed_value * x.cos(), seed_value.abs() * x.cos().abs()),
                "cos_f64" => (seed_value * -x.sin(), seed_value.abs() * x.sin().abs()),
                _ => {
                    let y = x.tan();
                    let factor = 1.0 + y * y;
                    (seed_value * factor, seed_value.abs() * factor)
                }
            };

            gradient_target(value, scale)
        })
        .collect();

    vec![SlotTargets {
        targets,
        narrow: false,
    }]
}

/// The target of one root, trigonometric, inverse or hyperbolic gradient: a class or an exact
/// zero as its bits, any other value within `ROOT_TRIG_DEPTH + 8` roundings of `scale` (the
/// magnitude of the terms the form combines).
pub(in crate::correctness::oracle) fn gradient_target(value: f64, scale: f64) -> Target {
    match non_finite(value) {
        Some(class) => Target::Class(class),
        None if value == 0.0 => Target::Bits(value.to_bits()),
        None => Target::Bounded {
            exact: DoubleDouble::from_f64(value),
            abs_sum: scale.max(f64::MIN_POSITIVE),
            depth: ROOT_TRIG_DEPTH + 8,
            f32_depth: 0,
        },
    }
}

/// Gradient targets of the inverse and hyperbolic family, formed as the library forms them, with
/// the host functions: `asin` `seed / sqrt((1 - x)(1 + x))`, `acos` its negation, `atan`
/// `seed / (1 + x^2)`, `sinh` `seed cosh x`, `cosh` `seed sinh x`, `tanh` `seed sech^2 x` as
/// `4d / (1 + d)^2` with `d = e^(-2|x|)` (`1 - y^2` of the saved output cancels), `asinh`
/// `seed / sqrt(1 + x^2)`, `acosh` `seed / sqrt((|x| - 1)(|x| + 1))` and `atanh`
/// `seed / ((1 - x)(1 + x))`. A pole, a zero of the denominator and an argument outside the
/// domain keep their class and sign. The rows hold no argument past `1e150` or past the
/// exponential's range, where ATen's `x * x` overflows (`core` binaries pin those).
pub(super) fn inverse_hyper_vjp(
    family: &str,
    operand: &WideOperand,
    seed: &[f64],
) -> Vec<SlotTargets> {
    let targets = operand
        .values
        .iter()
        .zip(seed)
        .map(|(&x, &seed_value)| {
            let (value, scale) = match family {
                "asin_f64" => {
                    let gradient = seed_value / ((1.0 - x) * (1.0 + x)).sqrt();
                    (gradient, gradient.abs())
                }
                "acos_f64" => {
                    let gradient = -seed_value / ((1.0 - x) * (1.0 + x)).sqrt();
                    (gradient, gradient.abs())
                }
                "atan_f64" => {
                    let gradient = seed_value / (1.0 + x * x);
                    (gradient, gradient.abs())
                }
                "sinh_f64" => (seed_value * x.cosh(), (seed_value * x.cosh()).abs()),
                "cosh_f64" => (seed_value * x.sinh(), (seed_value * x.sinh()).abs()),
                "tanh_f64" => {
                    let decay = (-2.0 * x.abs()).exp();
                    let gradient = seed_value * (4.0 * decay / ((1.0 + decay) * (1.0 + decay)));
                    (gradient, gradient.abs())
                }
                "asinh_f64" => {
                    let gradient = seed_value / (1.0 + x * x).sqrt();
                    (gradient, gradient.abs())
                }
                "acosh_f64" => {
                    let ax = x.abs();
                    let gradient = seed_value / ((ax - 1.0) * (ax + 1.0)).sqrt();
                    (gradient, gradient.abs())
                }
                _ => {
                    let gradient = seed_value / ((1.0 - x) * (1.0 + x));
                    (gradient, gradient.abs())
                }
            };

            gradient_target(value, scale)
        })
        .collect();

    vec![SlotTargets {
        targets,
        narrow: false,
    }]
}
