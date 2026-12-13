//! Exhaustive F32 unary math scorer: certified-band verdicts plus declared error domains.

use train_station::ops::ClampBounds;
use train_station::{ErrorKind, GeluApproximation, Tensor};

use super::eval::evaluate_forward;
use super::eval_act::tiny_activation_rounding;
use super::exhaustive::ChunkScore;
use super::types::SignedZeroRule;
use super::ulp::ulp_distance;
use crate::contract::{
    ClampValidation, GeluValidation, LeakyReluValidation, ReluValidation, SigmoidValidation,
    SiluValidation,
};
#[cfg(test)]
use crate::correctness::seed_families::outside_domain;
use crate::{
    AbsValidation, AcosValidation, AcoshValidation, AsinValidation, AsinhValidation,
    AtanValidation, AtanhValidation, CosValidation, CoshValidation, ErfValidation, ErfcValidation,
    Exp2Validation, ExpValidation, Expm1Validation, Log1pValidation, Log2Validation,
    Log10Validation, LogValidation, NegValidation, ReciprocalValidation, RsqrtValidation,
    SignValidation, SinValidation, SinhValidation, SqrtValidation, TanValidation, TanhValidation,
    ValidationOperation,
};

// Attribute-bearing sweeps cover these fixed parameters; the identity records them.
pub(super) const LEAKY_RELU_SLOPE: f32 = 0.01;
pub(super) const CLAMP_MIN: f32 = -1.0;
pub(super) const CLAMP_MAX: f32 = 1.0;

/// `(family, max ULP, contract identity)`; exact-in-F64 families allow 0 ULP.
pub(super) const UNARY_EXHAUSTIVE: [(&str, u32, &str); 33] = [
    ("exp", 1, "exp@f32/exhaustive-tensor-v1"),
    ("exp2", 1, "exp2@f32/exhaustive-tensor-v1"),
    ("expm1", 1, "expm1@f32/exhaustive-tensor-v1"),
    ("log", 1, "log@f32/exhaustive-tensor-v1"),
    ("log2", 1, "log2@f32/exhaustive-tensor-v1"),
    ("log10", 1, "log10@f32/exhaustive-tensor-v1"),
    ("log1p", 1, "log1p@f32/exhaustive-tensor-v1"),
    ("sqrt", 0, "sqrt@f32/exhaustive-tensor-v1"),
    ("rsqrt", 1, "rsqrt@f32/exhaustive-tensor-v1"),
    ("reciprocal", 0, "reciprocal@f32/exhaustive-tensor-v1"),
    ("abs", 0, "abs@f32/exhaustive-tensor-v1"),
    ("neg", 0, "neg@f32/exhaustive-tensor-v1"),
    ("sign", 0, "sign@f32/exhaustive-tensor-v1"),
    ("sin", 1, "sin@f32/exhaustive-tensor-v1"),
    ("cos", 1, "cos@f32/exhaustive-tensor-v1"),
    ("tan", 1, "tan@f32/exhaustive-tensor-v1"),
    ("asin", 1, "asin@f32/exhaustive-tensor-v1"),
    ("acos", 1, "acos@f32/exhaustive-tensor-v1"),
    ("atan", 1, "atan@f32/exhaustive-tensor-v1"),
    ("sinh", 1, "sinh@f32/exhaustive-tensor-v1"),
    ("cosh", 1, "cosh@f32/exhaustive-tensor-v1"),
    ("tanh", 1, "tanh@f32/exhaustive-tensor-v1"),
    ("asinh", 1, "asinh@f32/exhaustive-tensor-v1"),
    ("acosh", 1, "acosh@f32/exhaustive-tensor-v1"),
    ("atanh", 1, "atanh@f32/exhaustive-tensor-v1"),
    ("erf", 1, "erf@f32/exhaustive-tensor-v1"),
    ("erfc", 1, "erfc@f32/exhaustive-tensor-v1"),
    ("sigmoid", 1, "sigmoid@f32/exhaustive-tensor-v1"),
    ("silu", 1, "silu@f32/exhaustive-tensor-v1"),
    ("gelu", 1, "gelu@f32/exhaustive-tensor-v1/erf"),
    ("relu", 0, "relu@f32/exhaustive-tensor-v1"),
    (
        "leaky_relu",
        0,
        "leaky_relu@f32/exhaustive-tensor-v1/slope=3c23d70a",
    ),
    (
        "clamp",
        0,
        "clamp@f32/exhaustive-tensor-v1/min=bf800000/max=3f800000",
    ),
];

/// Declared ULP limit for an exhaustive unary family.
pub(in crate::correctness) fn unary_limit(family: &str) -> u32 {
    UNARY_EXHAUSTIVE
        .iter()
        .find(|(name, ..)| *name == family)
        .map_or(0, |(_, limit, _)| *limit)
}

pub(super) type CandidateRun = Result<Vec<f32>, (Option<ErrorKind>, String)>;

/// Candidate entry shared with the isolated worker; the inner `Err` is the operation error.
pub(super) fn run_candidate(family: &str, inputs: &[f32]) -> Result<CandidateRun, String> {
    let tensor = Tensor::from_iter(inputs.iter().copied(), &[inputs.len()])
        .map_err(|error| error.to_string())?;

    let run = match family {
        "exp" => ExpValidation::candidate(&(), &[tensor]),
        "exp2" => Exp2Validation::candidate(&(), &[tensor]),
        "expm1" => Expm1Validation::candidate(&(), &[tensor]),
        "log" => LogValidation::candidate(&(), &[tensor]),
        "log2" => Log2Validation::candidate(&(), &[tensor]),
        "log10" => Log10Validation::candidate(&(), &[tensor]),
        "log1p" => Log1pValidation::candidate(&(), &[tensor]),
        "sqrt" => SqrtValidation::candidate(&(), &[tensor]),
        "rsqrt" => RsqrtValidation::candidate(&(), &[tensor]),
        "reciprocal" => ReciprocalValidation::candidate(&(), &[tensor]),
        "abs" => AbsValidation::candidate(&(), &[tensor]),
        "neg" => NegValidation::candidate(&(), &[tensor]),
        "sign" => SignValidation::candidate(&(), &[tensor]),
        "sin" => SinValidation::candidate(&(), &[tensor]),
        "cos" => CosValidation::candidate(&(), &[tensor]),
        "tan" => TanValidation::candidate(&(), &[tensor]),
        "asin" => AsinValidation::candidate(&(), &[tensor]),
        "acos" => AcosValidation::candidate(&(), &[tensor]),
        "atan" => AtanValidation::candidate(&(), &[tensor]),
        "sinh" => SinhValidation::candidate(&(), &[tensor]),
        "cosh" => CoshValidation::candidate(&(), &[tensor]),
        "tanh" => TanhValidation::candidate(&(), &[tensor]),
        "asinh" => AsinhValidation::candidate(&(), &[tensor]),
        "acosh" => AcoshValidation::candidate(&(), &[tensor]),
        "atanh" => AtanhValidation::candidate(&(), &[tensor]),
        "erf" => ErfValidation::candidate(&(), &[tensor]),
        "erfc" => ErfcValidation::candidate(&(), &[tensor]),
        "sigmoid" => SigmoidValidation::candidate(&(), &[tensor]),
        "silu" => SiluValidation::candidate(&(), &[tensor]),
        "gelu" => GeluValidation::candidate(&GeluApproximation::Erf, &[tensor]),
        "relu" => ReluValidation::candidate(&(), &[tensor]),
        "leaky_relu" => LeakyReluValidation::candidate(&f64::from(LEAKY_RELU_SLOPE), &[tensor]),
        "clamp" => ClampValidation::candidate(&ClampBounds::new(CLAMP_MIN, CLAMP_MAX), &[tensor]),
        _ => return Err(format!("unknown exhaustive family {family}")),
    };

    let outputs = match run {
        Ok(outputs) => outputs,
        Err(error) => return Ok(Err((error.operation_kind(), error.to_string()))),
    };

    let output = outputs
        .first()
        .ok_or_else(|| format!("{family} produced no output"))?;

    Ok(output
        .to_vec::<f32>()
        .map_err(|error| (Some(error.kind()), error.to_string())))
}

/// Score one chunk: every input, the ones outside the mathematical domain included, against
/// the F64 band. A value outside the domain is the IEEE result (`log(0)` is `-inf`, `sqrt(-1)`
/// is NaN), as in PyTorch, so no input is set apart.
#[cfg(test)]
pub(super) fn score_unary_chunk(
    family: &'static str,
    inputs: &[f32],
) -> Result<ChunkScore, String> {
    let mut score = ChunkScore {
        outside_domain: inputs
            .iter()
            .filter(|x| outside_domain(family, **x))
            .count() as u64,
        ..ChunkScore::default()
    };

    if inputs.is_empty() {
        return Ok(score);
    }

    let candidate = run_candidate(family, inputs)?
        .map_err(|(kind, message)| format!("{family} run raised {kind:?}: {message}"))?;

    score_outputs(family, &inputs.to_vec(), &candidate, &mut score)?;
    Ok(score)
}

// `&Vec` keeps `from_ref` a zero-copy view for `evaluate_forward`, which takes `[Vec<f32>]`.
#[allow(clippy::ptr_arg)]
pub(super) fn score_outputs(
    family: &str,
    valid: &Vec<f32>,
    candidate: &[f32],
    score: &mut ChunkScore,
) -> Result<(), String> {
    if candidate.len() != valid.len() {
        return Err(format!("{family} output length mismatch"));
    }
    let shapes = [vec![valid.len()]];
    let attributes = match family {
        "leaky_relu" => LEAKY_RELU_SLOPE.to_le_bytes().to_vec(),
        "clamp" => [CLAMP_MIN.to_le_bytes(), CLAMP_MAX.to_le_bytes()].concat(),
        _ => Vec::new(),
    };

    let oracle = evaluate_forward(family, std::slice::from_ref(valid), &shapes, &attributes)
        .ok_or_else(|| format!("no oracle for {family}"))?;

    let limit = unary_limit(family);

    for (index, cand) in candidate.iter().enumerate() {
        let value = oracle.values[index];
        let uncertainty = oracle.uncertainty[index];

        // Erf GELU's published F32 contract canonicalizes every rounded zero to +0.
        // Only collapse a band when both endpoints round to zero.
        let band = if let Some(rounded) = tiny_activation_rounding(family, valid[index]) {
            (f64::from(rounded), 0.0)
        } else if family == "gelu"
            && (value - uncertainty) as f32 == 0.0
            && (value + uncertainty) as f32 == 0.0
        {
            (0.0, 0.0)
        } else {
            (value, uncertainty)
        };

        score_element(*cand, band, (limit, valid[index]), score);
    }

    Ok(())
}

/// Certified verdict for one element against the oracle enclosure `value ± uncertainty`.
///
/// F32 rounding is monotone, so the correctly rounded truth lies in `[f32(v-u), f32(v+u)]`.
/// Pass needs every admissible truth within `limit`; fail needs every one beyond it.
pub(super) fn score_element(
    candidate: f32,
    (value, uncertainty): (f64, f64),
    (limit, input): (u32, f32),
    score: &mut ChunkScore,
) {
    let (low, high) = if uncertainty == 0.0 || !value.is_finite() {
        (value as f32, value as f32)
    } else {
        ((value - uncertainty) as f32, (value + uncertainty) as f32)
    };

    let low_distance = ulp_distance(candidate, low, SignedZeroRule::Exact);

    if low.to_bits() == high.to_bits() {
        return match low_distance {
            Some(ulp) => record(score, ulp),
            None => score.class_failures += 1,
        };
    }

    match (
        low_distance,
        ulp_distance(candidate, high, SignedZeroRule::Exact),
    ) {
        (None, None) => score.class_failures += 1,
        (Some(low_ulp), Some(high_ulp)) if low_ulp.max(high_ulp) <= limit => {
            record(score, low_ulp.max(high_ulp));
        }
        (Some(low_ulp), Some(high_ulp))
            if !(low..=high).contains(&candidate) && low_ulp.min(high_ulp) > limit =>
        {
            record(score, low_ulp.min(high_ulp));
        }
        _ => match unique_rounding(value, uncertainty) {
            Some(rounded) => {
                score_element(candidate, (f64::from(rounded), 0.0), (limit, input), score)
            }
            None => {
                score.unresolved += 1;
                score.unresolved_bits.push(input.to_bits());
            }
        },
    }
}

/// Unique f32 rounding inside `[value ± uncertainty]`, using an exact midpoint.
///
/// Adjacent f32 values have a midpoint that is exact in f64. `two_sum` recovers that
/// midpoint from the endpoint sum. An interval that does not contain the midpoint
/// admits one rounding. An interval that contains it stays unresolved.
fn unique_rounding(value: f64, uncertainty: f64) -> Option<f32> {
    if !value.is_finite() {
        return Some(value as f32);
    }
    let (lo, hi) = (value - uncertainty, value + uncertainty);
    if !(lo.is_finite() && hi.is_finite()) {
        return None;
    }
    let left = lo as f32;
    let right = hi as f32;

    if left.to_bits() == right.to_bits() {
        return Some(left);
    }

    let gap = ulp_distance(left, right, SignedZeroRule::Exact)?;
    if gap != 1 {
        return None;
    }

    let (lower, upper) = if left.total_cmp(&right).is_lt() {
        (left, right)
    } else {
        (right, left)
    };

    let sum = super::ddouble::DoubleDouble::two_sum(f64::from(lower), f64::from(upper));
    let midpoint = sum.hi() * 0.5 + sum.lo() * 0.5;

    if hi < midpoint {
        return Some(lower);
    }
    if lo > midpoint {
        return Some(upper);
    }

    if lo == midpoint && hi == midpoint {
        return Some(if lower.to_bits() & 1 == 0 {
            lower
        } else {
            upper
        });
    }

    None
}

fn record(score: &mut ChunkScore, ulp: u32) {
    score.histogram.record(ulp);
    score.max_ulp = score.max_ulp.max(ulp);
}
