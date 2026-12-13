//! Score candidate outputs against the mathematical oracle.

mod vjp_rules;
mod vjp_slots;
use crate::correctness::oracle::bound::{self, score_bound_ratios};
use crate::correctness::oracle::eval::{OracleValues, evaluate_forward_typed};
use crate::correctness::oracle::eval_select::{SELECT_EXACT, TypedInputs};
use crate::correctness::oracle::eval_vjp::evaluate_vjp_typed;
use crate::correctness::oracle::types::{
    AccuracyReport, AccuracyReportBuilder, CanonicalKind, OracleStatus, ScoreKind, SignedZeroRule,
    is_convolution_family, is_training_family,
};
use crate::correctness::oracle::ulp::{self, score_exact_class, score_ulp};
pub(crate) use vjp_rules::score_slot_metric;

/// Elementwise VJP ULP limit. Shared-leaf accumulation uses the same ceiling.
pub(super) const ELEMENTWISE_VJP_MAX_ULP: u32 = 2;

/// One VJP buffer scored with the same metric as [`score_vjp`].
pub(crate) struct SlotMetric {
    pub status: OracleStatus,
    pub max_ulp: u32,
    pub histogram: super::ulp::UlpHistogram,
    pub bound_max: f64,
    pub used_bound: bool,
}

/// Extract logical F32 values from imported tensors (storage read, not a kernel).
pub fn logical_f32(tensors: &[train_station::Tensor]) -> Result<Vec<Vec<f32>>, String> {
    let mut out = Vec::with_capacity(tensors.len());
    for tensor in tensors {
        out.push(tensor.to_vec::<f32>().map_err(|error| error.to_string())?);
    }

    Ok(out)
}

/// Logical shape of each tensor, in argument order.
pub fn logical_shapes(tensors: &[train_station::Tensor]) -> Vec<Vec<usize>> {
    tensors
        .iter()
        .map(|tensor| tensor.shape().to_vec())
        .collect()
}

/// Score forward candidate bytes against the oracle for `family`.
pub fn score_forward(
    family: &str,
    inputs: &[Vec<f32>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
    candidate: &[f32],
    candidate_bytes: Option<&[u8]>,
) -> AccuracyReport {
    score_forward_typed(
        (family, inputs, shapes, attributes),
        &TypedInputs::default(),
        (candidate, candidate_bytes),
    )
}

/// Family, logical F32 inputs, their shapes and the attribute bytes of one case.
pub type ScoredCase<'a> = (&'a str, &'a [Vec<f32>], &'a [Vec<usize>], &'a [u8]);

/// Candidate gradients of a case: the seed, a gradient per input, and which inputs are tracked.
pub type ObservedGradients<'a> = (&'a [f32], &'a [Option<Vec<f32>>], &'a [bool]);

/// Candidate output of a case: its F32 values and its raw bytes.
pub type ObservedOutput<'a> = (&'a [f32], Option<&'a [u8]>);

/// [`score_forward`] for a case whose index or source dtype rides in `typed`.
///
/// A selection of an I64 or Bool source is a byte copy, so its bytes are scored
/// exactly; an F32 selection is scored at 0 ULP with signed zeros.
pub fn score_forward_typed(
    case: ScoredCase<'_>,
    typed: &TypedInputs,
    observed: ObservedOutput<'_>,
) -> AccuracyReport {
    let (family, inputs, shapes, attributes) = case;
    let (candidate, candidate_bytes) = observed;

    if is_training_family(family) {
        return super::training_bounds::forward(case, observed);
    }

    let canonical_kind = CanonicalKind::Canonical;
    let mut score_kind = ScoreKind::for_family(family);
    let Some(oracle) = evaluate_forward_typed(family, inputs, shapes, attributes, typed) else {
        return AccuracyReportBuilder::inconclusive(
            score_kind,
            canonical_kind,
            format!("no oracle formula for {family}"),
            "missing",
        );
    };

    if oracle.exactness == SELECT_EXACT && oracle.bool_bytes.is_some() {
        score_kind = ScoreKind::ExactClass;
    }

    match score_kind {
        ScoreKind::ExactClass => score_bool(oracle, candidate_bytes, score_kind, canonical_kind),
        ScoreKind::BoundRatio => score_bound(oracle, candidate, score_kind, canonical_kind),
        ScoreKind::Ulp => score_elementwise(oracle, candidate, score_kind, canonical_kind),
    }
}

fn score_bool(
    oracle: OracleValues,
    candidate_bytes: Option<&[u8]>,
    score_kind: ScoreKind,
    canonical_kind: CanonicalKind,
) -> AccuracyReport {
    let Some(expected) = oracle.bool_bytes.as_ref() else {
        return AccuracyReportBuilder::inconclusive(
            score_kind,
            canonical_kind,
            "missing bool oracle",
            "n/a",
        );
    };

    let Some(candidate) = candidate_bytes else {
        return AccuracyReportBuilder::inconclusive(
            score_kind,
            canonical_kind,
            "missing bool candidate bytes",
            "n/a",
        );
    };

    if candidate.len() != expected.len() {
        return AccuracyReportBuilder {
            status: OracleStatus::Fail,
            score_kind,
            canonical_kind,
            max_ulp: Some(u32::MAX),
            ulp_histogram: None,
            bound_ratio_max: None,
            reason: Some("bool length mismatch".into()),
            exactness: oracle.exactness,
        }
        .finish();
    }
    let (status, max_ulp, hist) = score_exact_class(candidate, expected);

    AccuracyReportBuilder {
        status,
        score_kind,
        canonical_kind,
        max_ulp: Some(max_ulp),
        ulp_histogram: Some(hist),
        bound_ratio_max: None,
        reason: (status != OracleStatus::Pass).then(|| "exact class mismatch".into()),
        exactness: oracle.exactness,
    }
    .finish()
}

fn score_bound(
    oracle: OracleValues,
    candidate: &[f32],
    score_kind: ScoreKind,
    canonical_kind: CanonicalKind,
) -> AccuracyReport {
    if candidate.len() != oracle.values.len() {
        return AccuracyReportBuilder::failed(
            score_kind,
            canonical_kind,
            "bound length mismatch",
            oracle.exactness,
        );
    }

    let (status, max_ratio) = score_bound_ratios(
        candidate,
        &oracle.values,
        &oracle.uncertainty,
        &oracle.abs_sums,
        &oracle.depths,
    );

    AccuracyReportBuilder {
        status,
        score_kind,
        canonical_kind,
        max_ulp: None,
        ulp_histogram: None,
        bound_ratio_max: Some(max_ratio),
        reason: match status {
            OracleStatus::Pass => None,
            OracleStatus::Fail => Some("bound ratio exceeded".into()),
            OracleStatus::Inconclusive => Some("oracle-inconclusive bound".into()),
        },
        exactness: oracle.exactness,
    }
    .finish()
}

fn score_elementwise(
    oracle: OracleValues,
    candidate: &[f32],
    score_kind: ScoreKind,
    canonical_kind: CanonicalKind,
) -> AccuracyReport {
    if candidate.len() != oracle.values.len() {
        return AccuracyReportBuilder {
            status: OracleStatus::Fail,
            score_kind,
            canonical_kind,
            max_ulp: Some(u32::MAX),
            ulp_histogram: None,
            bound_ratio_max: None,
            reason: Some("ulp length mismatch".into()),
            exactness: oracle.exactness,
        }
        .finish();
    }

    // Midpoint uncertainty: if rounding y* to f32 is ambiguous within uncertainty, inconclusive.
    if has_rounding_ambiguity(&oracle) {
        return AccuracyReportBuilder::inconclusive(
            score_kind,
            canonical_kind,
            "oracle-inconclusive rounding midpoint",
            oracle.exactness,
        );
    }

    let zeros = if oracle.exactness.contains("estimate") {
        SignedZeroRule::Ignore
    } else {
        oracle.signed_zeros
    };

    // F32 fmod is exact, so the only admissible fmod result is the oracle bit pattern.
    let max_allowed = if matches!(
        oracle.exactness,
        "f32_fmod_exact_in_f64" | SELECT_EXACT | super::eval_scatter::ASCENDING_F32
    ) {
        0
    } else {
        1
    };

    let (status, max_ulp, hist) = score_ulp(candidate, &oracle.values, zeros, max_allowed);

    AccuracyReportBuilder {
        status,
        score_kind,
        canonical_kind,
        max_ulp: Some(max_ulp),
        ulp_histogram: Some(hist),
        bound_ratio_max: None,
        reason: match status {
            OracleStatus::Pass => None,
            _ => Some("ulp threshold exceeded".into()),
        },
        exactness: oracle.exactness,
    }
    .finish()
}

fn has_rounding_ambiguity(oracle: &OracleValues) -> bool {
    for (value, uncertainty) in oracle.values.iter().zip(&oracle.uncertainty) {
        if *uncertainty == 0.0 || !value.is_finite() {
            continue;
        }

        let lo = (*value - uncertainty) as f32;
        let hi = (*value + uncertainty) as f32;

        if lo.to_bits() != hi.to_bits() {
            return true;
        }
    }

    false
}

/// Score analytic VJP slots against the F64 mathematical VJP.
pub fn score_vjp(
    family: &str,
    inputs: &[Vec<f32>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
    seed: &[f32],
    candidate_grads: &[Option<Vec<f32>>],
    tracked: &[bool],
) -> AccuracyReport {
    score_vjp_typed(
        (family, inputs, shapes, attributes),
        &TypedInputs::default(),
        (seed, candidate_grads, tracked),
    )
}

/// [`score_vjp`] for a case whose index dtype rides in `typed`.
pub fn score_vjp_typed(
    case: ScoredCase<'_>,
    typed: &TypedInputs,
    observed: ObservedGradients<'_>,
) -> AccuracyReport {
    let (family, inputs, shapes, attributes) = case;
    let (seed, candidate_grads, tracked) = observed;

    if is_training_family(family) {
        return super::training_bounds::gradients(case, observed);
    }

    if is_convolution_family(family) {
        return super::eval_conv::score_gradients(case, observed);
    }

    let canonical_kind = CanonicalKind::Canonical;
    let score_kind = ScoreKind::for_family(family);

    let Some(oracle_grads) = evaluate_vjp_typed(family, inputs, shapes, seed, (attributes, typed))
    else {
        return AccuracyReportBuilder::inconclusive(
            score_kind,
            canonical_kind,
            "no VJP oracle (or nonsmooth/not applicable)",
            "n/a",
        );
    };

    if candidate_grads.len() != oracle_grads.len() {
        // Mutation ops may publish fewer gradient slots than fixture inputs.
        let n = candidate_grads.len().min(oracle_grads.len());
        if n == 0 {
            return AccuracyReportBuilder::failed(
                score_kind,
                canonical_kind,
                "VJP arity mismatch",
                "math_vjp",
            );
        }
    }

    let declared =
        super::pow_base_model::base_expectations(family, inputs, shapes, attributes, seed);
    let exponent_classes =
        super::pow_exponent_seed_class::expectations((family, inputs, shapes), attributes, seed);
    let models = (declared.as_deref(), exponent_classes.as_deref());

    let mut slots = VjpSlots {
        family,
        shapes,
        seed_len: seed.len(),
        bound_ratio: score_kind == ScoreKind::BoundRatio,
        status: OracleStatus::Pass,
        reason: None,
        max_ulp: 0,
        hist: super::ulp::UlpHistogram::empty(),
        bound_max: 0.0,
    };

    score_slots(
        &mut slots,
        (candidate_grads, tracked),
        &oracle_grads,
        models,
    );

    let ulp_scored = !slots.bound_ratio && slots.bound_max == 0.0;
    AccuracyReportBuilder {
        status: slots.status,
        score_kind,
        canonical_kind,
        max_ulp: ulp_scored.then_some(slots.max_ulp),
        ulp_histogram: ulp_scored.then_some(slots.hist),
        bound_ratio_max: (!ulp_scored).then_some(slots.bound_max),
        reason: slots.reason,
        exactness: vjp_exactness(models),
    }
    .finish()
}

/// Score every requested slot of the candidate against the oracle gradients.
fn score_slots(
    slots: &mut VjpSlots<'_>,
    candidate: (&[Option<Vec<f32>>], &[bool]),
    oracle_grads: &[Vec<f64>],
    models: (
        Option<&[super::pow_base_model::PowBaseExpectation]>,
        Option<&[Option<super::pow_exponent_seed_class::ExponentSeedClass>]>,
    ),
) {
    let (candidate_grads, tracked) = candidate;
    let pairs = candidate_grads.len().min(oracle_grads.len());

    for index in 0..pairs {
        if !tracked.get(index).copied().unwrap_or(false) {
            if candidate_grads[index].is_some() {
                slots.note(
                    OracleStatus::Fail,
                    index,
                    "unrequested gradient was published",
                );
            }
            continue;
        }

        slots.score(
            index,
            candidate_grads[index].as_deref(),
            &oracle_grads[index],
            (
                (index == 0).then_some(models.0).flatten(),
                (index == 1).then_some(models.1).flatten(),
            ),
        );
    }
}

/// The exactness label of a VJP verdict, named by the declared policy classes that scored it.
fn vjp_exactness(
    models: (
        Option<&[super::pow_base_model::PowBaseExpectation]>,
        Option<&[Option<super::pow_exponent_seed_class::ExponentSeedClass>]>,
    ),
) -> &'static str {
    let (declared, exponent_classes) = models;
    let exponent_policy_scored =
        exponent_classes.is_some_and(|models| models.iter().any(Option::is_some));
    let policy_scored =
        declared.is_some_and(|models| models.iter().any(|model| model.policy().is_some()));

    if policy_scored && exponent_policy_scored {
        "pow-base-factor-and-exponent-seed-classes-v1"
    } else if exponent_policy_scored {
        super::pow_exponent_seed_class::DECLARATION
    } else if policy_scored {
        super::pow_base_model::DECLARATION
    } else {
        "math_vjp"
    }
}

use vjp_slots::VjpSlots;
