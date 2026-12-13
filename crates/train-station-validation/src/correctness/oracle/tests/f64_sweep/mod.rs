//! Sampled-domain accuracy gate of the F64 unary families.
//!
//! F64 has no exhaustive run (`2^64` inputs), so this gate samples every binade and adds boundary
//! values: signed zeros, subnormals, smallest normal, square underflow/overflow thresholds, largest
//! finite, infinities and NaNs. References are independent of candidate lane bodies: exact integer
//! roots and reciprocal quotients, `ddouble.rs` error-free products, sign-class references and
//! transcendental enclosures. Each result must satisfy its `F64_UNARY_ULP_BOUNDS` limit against
//! the correctly rounded reference or BOTH rounded endpoints of an uncertain enclosure.
//! Gradients use the `f64_vjp` targets or propagate independent exponential enclosures
//! through the saved-output formula; logarithms use independent IEEE arithmetic on the saved input.
//! Inverse-trig and hyperbolic gradients check preserved IEEE branches and mathematical
//! double-double derivatives on smooth points; ATen's staged roundings have their own parity gate.
//! This gate certifies mathematical accuracy, not equality with LibTorch.

use train_station::{BackwardOptions, Runtime, Tensor};

use super::super::ddouble::DoubleDouble;
use super::super::f64_score::{TargetScore, score_targets, ulp_f64};
use super::super::f64_targets::{NonFinite, WideOperand, non_finite};
use super::super::f64_vjp::vjp_targets;
use crate::correctness::oracle::tests::test_support::Random;

mod activation_tests;
mod activations;
mod exponential;
mod exponential_tests;
mod hyperbolic;
mod hyperbolic_tests;
mod inverse_trigonometric;
mod inverse_trigonometric_tests;
mod logarithm;
mod logarithm_tests;
mod pow_tests;
mod root;
mod tests;
mod trig_reduction;
mod trigonometric;
mod trigonometric_tests;

/// `(family, largest ULP distance of the forward result from the correctly rounded value)`.
/// Single IEEE operations and sign-class operations are exact; the sampled `rsqrt` maximum is
/// one ULP because its rounded root is divided into one. Independent exponential enclosures
/// give sampled maxima 1/1/2 ULP for exp/exp2/expm1; independent logarithm enclosures give
/// 2/2/2/3 for log/log2/log10/log1p. These are sampled-domain gates, not full-domain proofs.
/// Independent full-range trig enclosures bound the sampled sin/cos/tan results by 1/1/3 ULP.
/// Independent inverse-trig enclosures bound sampled asin/acos/atan by 1/1/1 ULP.
/// Independent hyperbolic enclosures bound sinh/cosh/tanh/asinh/acosh/atanh by 2/1/2/4/2/3 ULP.
/// Independent activation enclosures give sampled maxima 1/2/2 for erf/erfc/sigmoid;
/// SiLU gives 2 ULP, and the comparison/blend families are exact. GELU's dense sweep gives
/// 28/1230 ULP for Erf/Tanh; the latter amplifies ordinary argument rounding in its tail.
/// Its existing term-scaled rounding gate also remains. These are sampled bounds.
pub(in super::super) const F64_UNARY_ULP_BOUNDS: [(&str, u32); 33] = [
    ("sqrt_f64", 0),
    ("square_f64", 0),
    ("abs_f64", 0),
    ("neg_f64", 0),
    ("sign_f64", 0),
    ("reciprocal_f64", 0),
    ("rsqrt_f64", 1),
    ("exp_f64", 1),
    ("exp2_f64", 1),
    ("expm1_f64", 2),
    ("log_f64", 2),
    ("log2_f64", 2),
    ("log10_f64", 2),
    ("log1p_f64", 3),
    ("sin_f64", 1),
    ("cos_f64", 1),
    ("tan_f64", 3),
    ("asin_f64", 1),
    ("acos_f64", 1),
    ("atan_f64", 1),
    ("sinh_f64", 2),
    ("cosh_f64", 1),
    ("tanh_f64", 2),
    ("asinh_f64", 4),
    ("acosh_f64", 2),
    ("atanh_f64", 3),
    ("erf_f64", 1),
    ("erfc_f64", 2),
    ("sigmoid_f64", 2),
    ("silu_f64", 2),
    ("relu_f64", 0),
    ("leaky_relu_f64", 0),
    ("gelu_f64", 1230),
];

/// Mantissa values per binade: the stride of one exponent field's `2^52` bit patterns.
const MANTISSA_COUNT: u64 = 1 << 52;

/// Exponent fields of the finite values (`0` holds the subnormals, `0x7ff` is Inf and NaN).
const FINITE_EXPONENT_FIELDS: u64 = 0x7ff;

/// Seed of the reproducible jitter that lets the sweep reach every low mantissa bit.
const SWEEP_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

pub(in super::super) fn ulp_bound(family: &str) -> Option<u32> {
    F64_UNARY_ULP_BOUNDS
        .iter()
        .find(|(name, _)| *name == family)
        .map(|(_, bound)| *bound)
}

/// `per_binade` mantissas in every binade, both signs: the mantissas are evenly spaced by
/// `2^52 / per_binade` with a random offset inside each stride, so the sweep is dense in log
/// magnitude and still exercises the low bits. `per_binade` is a power of two.
pub(in super::super) fn log_spaced_values(per_binade: u64) -> Vec<f64> {
    let stride = MANTISSA_COUNT / per_binade;
    let mut random = Random(SWEEP_SEED);
    let mut values = Vec::with_capacity((FINITE_EXPONENT_FIELDS * per_binade * 2) as usize);

    for exponent_field in 0..FINITE_EXPONENT_FIELDS {
        for sample in 0..per_binade {
            let mantissa = sample * stride + random.next() % stride;
            let magnitude = f64::from_bits(exponent_field << 52 | mantissa);

            values.push(magnitude);
            values.push(-magnitude);
        }
    }

    values
}

/// The bits where a unary result changes class: the subnormal ends, the smallest normal, one, the
/// squares' underflow (`2^-511`, `2^-538`) and overflow (`sqrt(MAX)`) thresholds and the largest
/// finite value, each with its neighbors and both signs, plus zeros, infinities and NaNs.
pub(in super::super) fn boundary_values() -> Vec<f64> {
    let anchors = [
        f64::from_bits(1),
        f64::from_bits((1 << 52) - 1),
        f64::MIN_POSITIVE,
        1.0,
        2.0,
        2.0f64.powi(-511),
        2.0f64.powi(-538),
        f64::from_bits(1 << 50), // 2^-1024: reciprocal overflow boundary.
        f64::MAX.sqrt(),
        f64::MAX,
    ];
    let mut values = vec![
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::from_bits(0x7ff0_0000_0000_0001),
        f64::from_bits(0xfff8_0000_0000_0000),
    ];

    for anchor in anchors {
        for bits in [anchor.to_bits() - 1, anchor.to_bits(), anchor.to_bits() + 1] {
            values.push(f64::from_bits(bits));
            values.push(-f64::from_bits(bits));
        }
    }

    values
}

/// What the result of one input must be.
enum Expected {
    /// A non-finite result (overflow, a negative root, NaN in).
    Class(NonFinite),
    /// The exact result; its `value()` is the correctly rounded F64.
    Value(DoubleDouble),
    /// Extreme rounded values of an enclosure; neither endpoint alone is certified exact.
    Enclosure([f64; 2]),
}

fn expected(family: &str, x: f64) -> Expected {
    match family {
        "sqrt_f64" => expected_root(x),
        "square_f64" => expected_square(x),
        "abs_f64" => expected_value(x.abs()),
        "neg_f64" => expected_value(-x),
        "sign_f64" => expected_value(if x > 0.0 {
            1.0
        } else if x < 0.0 {
            -1.0
        } else {
            0.0
        }),
        "reciprocal_f64" | "rsqrt_f64" => expected_reciprocal(family, x),
        "exp_f64" | "exp2_f64" | "expm1_f64" => {
            Expected::Enclosure(exponential::enclosure(family, x))
        }
        "log_f64" | "log2_f64" | "log10_f64" | "log1p_f64" => {
            Expected::Enclosure(logarithm::enclosure(family, x))
        }
        "sin_f64" | "cos_f64" | "tan_f64" => {
            Expected::Enclosure(trigonometric::enclosure(family, x))
        }
        "asin_f64" | "acos_f64" | "atan_f64" => {
            Expected::Enclosure(inverse_trigonometric::enclosure(family, x))
        }
        "sinh_f64" | "cosh_f64" | "tanh_f64" | "asinh_f64" | "acosh_f64" | "atanh_f64" => {
            Expected::Enclosure(hyperbolic::enclosure(family, x))
        }
        "erf_f64" | "erfc_f64" | "sigmoid_f64" | "silu_f64" | "relu_f64" | "leaky_relu_f64" => {
            Expected::Enclosure(activations::enclosure(family, x))
        }
        _ => panic!("no F64 sweep reference for {family}"),
    }
}

fn expected_value(value: f64) -> Expected {
    match non_finite(value) {
        Some(class) => Expected::Class(class),
        None => Expected::Value(DoubleDouble::from_f64(value)),
    }
}

fn expected_reciprocal(family: &str, x: f64) -> Expected {
    if x.is_nan() || (family == "rsqrt_f64" && x < 0.0) {
        return Expected::Class(NonFinite::Nan);
    }

    let value = if x == 0.0 {
        f64::INFINITY.copysign(x)
    } else if x.is_infinite() {
        0.0f64.copysign(x)
    } else if family == "rsqrt_f64" {
        root::reciprocal_root(x)
    } else {
        root::reciprocal(x.abs()).copysign(x)
    };

    expected_value(value)
}

fn expected_root(x: f64) -> Expected {
    if x.is_nan() || x < 0.0 {
        return Expected::Class(NonFinite::Nan);
    }

    if x == 0.0 {
        // A zero keeps its sign: `sqrt(-0)` is `-0`.
        return Expected::Value(DoubleDouble::from_f64(x));
    }

    if x == f64::INFINITY {
        return Expected::Class(NonFinite::PosInf);
    }

    Expected::Value(DoubleDouble::from_f64(correctly_rounded_root(x)))
}

/// The correctly rounded root of a finite positive `x`, by integer arithmetic. Double-double is
/// not enough here: an input with an all-ones mantissa puts its root within `2^-109` (relative) of
/// a rounding midpoint, below the `2^-104` that two words resolve.
fn correctly_rounded_root(x: f64) -> f64 {
    let bits = x.to_bits();
    let exponent_field = (bits >> 52) as i32;
    let fraction = bits & (MANTISSA_COUNT - 1);

    // `x = significand * 2^exponent`, then normalized so the significand's top bit is set.
    let (mut significand, mut exponent) = if exponent_field == 0 {
        (fraction, -1074)
    } else {
        (fraction | MANTISSA_COUNT, exponent_field - 1075)
    };
    let leading_zeros = significand.leading_zeros();
    significand <<= leading_zeros;
    exponent -= leading_zeros as i32;

    // Widen to a radicand whose remaining exponent is even; its integer root has 64 bits.
    let widening = 64 - (exponent & 1);
    let radicand = u128::from(significand) << widening;
    let root = radicand.isqrt() as u64;
    let is_inexact = u128::from(root) * u128::from(root) != radicand;
    let root_exponent = (exponent - widening) / 2;

    // Round the 64-bit root to 53 bits, to nearest, ties to even; a root that is only the floor
    // of the true one (`is_inexact`) breaks a tie upward.
    let dropped_bits = root & 0x7ff;
    let mut kept = root >> 11;
    let rounds_up =
        dropped_bits > 0x400 || (dropped_bits == 0x400 && (is_inexact || kept & 1 == 1));
    kept += u64::from(rounds_up);

    // `kept` is at most `2^53`, so the conversion is exact, and so is the power of two (the root of
    // any positive F64 is a normal number).
    kept as f64 * 2.0f64.powi(root_exponent + 11)
}

fn expected_square(x: f64) -> Expected {
    if x.is_nan() {
        return Expected::Class(NonFinite::Nan);
    }

    // `hi` is the IEEE rounding of the exact `x * x`. The low word is not needed to judge the
    // result and is wrong where it underflows: it can tip a tie in `hi + lo` the other way.
    let product = DoubleDouble::two_prod(x, x).hi();

    if product.is_infinite() {
        return Expected::Class(NonFinite::PosInf);
    }

    Expected::Value(DoubleDouble::from_f64(product))
}

/// Verdict of one forward sweep.
#[derive(Debug, Default, PartialEq, Eq)]
pub(in super::super) struct SweepScore {
    pub(in super::super) checked: usize,
    pub(in super::super) max_ulp: u32,
    pub(in super::super) failures: usize,
    /// Bits of the first input whose result broke its bound.
    pub(in super::super) first_failure: Option<u64>,
}

/// Judge `candidate[i]` for `inputs[i]` against the reference of `family`: a class must match, a
/// zero must match bit for bit (its sign), any other value must lie within `bound` ULP of the
/// correctly rounded reference.
pub(in super::super) fn score_forward(
    family: &str,
    bound: u32,
    inputs: &[f64],
    candidate: &[f64],
) -> SweepScore {
    let mut score = SweepScore::default();

    for (&x, &result) in inputs.iter().zip(candidate) {
        let (within_bound, ulp) = match expected(family, x) {
            Expected::Class(class) => (non_finite(result) == Some(class), 0),
            Expected::Enclosure(endpoints) => score_enclosure(result, endpoints, bound),
            Expected::Value(reference) => {
                // `value()` would add a zero low word to a negative zero and lose its sign.
                let rounded = if reference.lo() == 0.0 {
                    reference.hi()
                } else {
                    reference.value()
                };
                let ulp = ulp_f64(result, rounded);
                let sign_matches = rounded != 0.0 || result.to_bits() == rounded.to_bits();

                (!result.is_nan() && sign_matches && ulp <= bound, ulp)
            }
        };

        score.checked += 1;
        score.max_ulp = score.max_ulp.max(ulp);

        if !within_bound {
            score.failures += 1;
            score.first_failure.get_or_insert(x.to_bits());
        }
    }

    score
}

fn score_enclosure(result: f64, endpoints: [f64; 2], bound: u32) -> (bool, u32) {
    let first = score_rounded(result, endpoints[0], bound);
    let second = score_rounded(result, endpoints[1], bound);

    (first.0 && second.0, first.1.max(second.1))
}

fn score_rounded(result: f64, rounded: f64, bound: u32) -> (bool, u32) {
    if let Some(class) = non_finite(rounded) {
        return (non_finite(result) == Some(class), 0);
    }

    let distance = ulp_f64(result, rounded);
    let sign_matches = rounded != 0.0 || result.to_bits() == rounded.to_bits();

    (
        result.is_finite() && sign_matches && distance <= bound,
        distance,
    )
}

fn candidate_output(input: &Tensor, family: &str) -> Result<Tensor, train_station::TensorError> {
    match family {
        "sqrt_f64" => input.sqrt(),
        "square_f64" => input.square(),
        "abs_f64" => input.abs(),
        "neg_f64" => input.neg(),
        "sign_f64" => input.sign(),
        "rsqrt_f64" => input.rsqrt(),
        "reciprocal_f64" => input.reciprocal(),
        "exp_f64" => input.exp(),
        "exp2_f64" => input.exp2(),
        "expm1_f64" => input.expm1(),
        "log_f64" => input.log(),
        "log2_f64" => input.log2(),
        "log10_f64" => input.log10(),
        "log1p_f64" => input.log1p(),
        "sin_f64" => input.sin(),
        "cos_f64" => input.cos(),
        "tan_f64" => input.tan(),
        "asin_f64" => input.asin(),
        "acos_f64" => input.acos(),
        "atan_f64" => input.atan(),
        "sinh_f64" => input.sinh(),
        "cosh_f64" => input.cosh(),
        "tanh_f64" => input.tanh(),
        "asinh_f64" => input.asinh(),
        "acosh_f64" => input.acosh(),
        "atanh_f64" => input.atanh(),
        "erf_f64" => input.erf(),
        "erfc_f64" => input.erfc(),
        "sigmoid_f64" => input.sigmoid(),
        "silu_f64" => input.silu(),
        "relu_f64" => input.relu(),
        "leaky_relu_f64" => input.leaky_relu(activations::LEAKY_SLOPE),
        _ => panic!("no F64 sweep candidate for {family}"),
    }
}

/// The family's candidate on `inputs` under `runtime`.
pub(in super::super) fn candidate_forward(
    runtime: &Runtime,
    family: &str,
    inputs: &[f64],
) -> Vec<f64> {
    runtime.enter(|| {
        let input = Tensor::from_slice(inputs).unwrap();
        let output = candidate_output(&input, family);

        output.unwrap().to_vec::<f64>().unwrap()
    })
}

/// The gradient of the family's candidate pulled back through `seeds`.
pub(in super::super) fn candidate_gradient(
    runtime: &Runtime,
    family: &str,
    inputs: &[f64],
    seeds: &[f64],
) -> Vec<f64> {
    runtime.enter(|| {
        let input = Tensor::from_slice(inputs)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let output = candidate_output(&input, family);

        output
            .unwrap()
            .backward_with(BackwardOptions::new().with_seed(Tensor::from_slice(seeds).unwrap()))
            .unwrap();

        input.grad().unwrap().to_vec::<f64>().unwrap()
    })
}

/// Finite, nonzero seeds of nonuniform magnitude and sign, one per input.
pub(in super::super) fn gradient_seeds(count: usize) -> Vec<f64> {
    let mut random = Random(SWEEP_SEED);

    (0..count)
        .map(|_| {
            let magnitude = 0.5 + 1.5 * random.unit();

            if random.next() & 1 == 1 {
                -magnitude
            } else {
                magnitude
            }
        })
        .collect()
}

/// The inputs whose gradient the `f64_vjp` targets model: they reject a non-finite operand, and
/// the square's `2 x seed` overflows past `1e300` (a class the targets do not model) and, below the
/// smallest normal, underflows to an exact zero that has no rounding allowance.
pub(in super::super) fn gradient_inputs(family: &str, values: &[f64]) -> Vec<f64> {
    values
        .iter()
        .copied()
        .filter(|x| x.is_finite() && x.abs() < 1.0e300)
        .filter(|x| family != "square_f64" || x.abs() >= f64::MIN_POSITIVE)
        .collect()
}

/// Score the candidate gradients of `family` against the `f64_vjp` targets, within the family's
/// rounding allowance. Root extremes with ATen's overflow branches have separate integration cases.
pub(in super::super) fn score_gradient(
    family: &str,
    inputs: &[f64],
    seeds: &[f64],
    candidate: &[f64],
) -> TargetScore {
    let operand = WideOperand {
        shape: vec![inputs.len()],
        values: inputs.to_vec(),
        wide: true,
    };
    let slots = vjp_targets(family, &[operand], seeds).expect("a modeled gradient family");
    let bytes: Vec<u8> = candidate
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();

    score_targets(&slots[0].targets, &bytes, false)
}
mod gelu;
mod gelu_tests;
