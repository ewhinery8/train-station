//! The frozen F16 spatial path retains F32 exp-sum/log intermediates in pinned ATen.
//! Rank remapping the same class rows onto its last axis instead stores both in half.
//! Train Station selects the latter invariant half-boundary contract for all row layouts.

use crate::ValidationOperation;
use crate::contract::CrossEntropyWords;
use crate::correctness::dtype_half::{Scenario, compare_power, decode, encode, sum};
use crate::correctness::{CheckStatus, ComparisonOutcome, SeedCase};
use crate::worker::{EncodedTensor, GradSlot};

pub(in crate::correctness) const DECISION: &str = "half-cross-entropy-spatial-normalizer-staging";

fn frozen_fixture() -> crate::Fixture {
    let values: Vec<_> = (0..28)
        .map(|index| (index % 13) as f64 * 0.125 - 0.75)
        .collect();
    let bits: Vec<_> = values.iter().map(|&value| encode(value, false)).collect();
    let logits = crate::correctness::dtype_f64::Operand::half_bits(
        "logits",
        &[2, 7, 2],
        ("f16", &bits, values),
    )
    .tracked();

    let targets =
        crate::correctness::dtype_f64::Operand::integer("targets", &[2, 2], vec![0, 1, 2, 3]);

    crate::correctness::dtype_f64::fixture(&[logits, targets]).unwrap()
}

pub(in crate::correctness) fn is_divergence(family: &str, scenario: &Scenario, order: u32) -> bool {
    if family != "cross_entropy"
        || scenario.brain
        || order > 1
        || scenario.name != "half_f16_spatial"
        || scenario.attributes != CrossEntropyWords([0, (-100i64) as u64, 0]).encode()
        || !scenario
            .seed
            .iter()
            .map(|value| value.to_bits())
            .eq([-0.75f32, 0.25, 1.5, -0.5].map(f32::to_bits))
    {
        return false;
    }

    scenario.fixture == frozen_fixture()
}

pub(in crate::correctness) fn covers(case: &SeedCase, scenario: &Scenario) -> bool {
    is_divergence(&case.family, scenario, case.derivative_order)
        && case.scenario == scenario.name
        && case.path == "cross_entropy_cpu_scalar"
        && case.contract == crate::contract::CrossEntropyValidation::contract()
        && case.fixture == scenario.fixture
        && case.attributes == scenario.attributes
        && !case.gap
        && !case.expected_error
        && case.expected_error_kind.is_none()
        && case.seed_wide.is_none()
        && case.seed.as_ref().is_some_and(|seed| {
            seed.iter()
                .map(|value| value.to_bits())
                .eq(scenario.seed.iter().map(|value| value.to_bits()))
        })
        && case.force_path.as_ref().is_none_or(|(name, version)| {
            crate::correctness::cases::registered_kernel_paths("cross_entropy")
                .unwrap()
                .iter()
                .any(|path| {
                    path.name == *name
                        && path.version == *version
                        && crate::correctness::cases_catalog::host_has_feature(
                            path.feature.as_deref(),
                        )
                })
        })
}

fn expected(scenario: &Scenario) -> (EncodedTensor, EncodedTensor) {
    let mut losses = Vec::new();
    let mut derivatives = vec![0.0f32; 28];
    for row in 0..4 {
        let index = |column| (row / 2 * 7 + column) * 2 + row % 2;
        let values: Vec<_> = (0..7)
            .map(|column| (index(column) % 13) as f32 * 0.125 - 0.75)
            .collect();

        let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let terms: Vec<_> = values
            .iter()
            .map(|&value| f64::from(value - maximum).exp() as f32)
            .collect();

        let shift = f64::from(sum(&terms)).ln() as f32;
        let logged: Vec<_> = values
            .iter()
            .map(|&value| decode(encode(f64::from(value - maximum - shift), false), false) as f32)
            .collect();

        let target = row;
        losses.push(-logged[target]);
        let incoming = scenario.seed[row];

        for column in 0..7 {
            let seed = if column == target { -incoming } else { 0.0 };
            derivatives[index(column)] =
                seed - (f64::from(logged[column]).exp() as f32) * -incoming;
        }
    }

    let pack = |shape: Vec<u64>, values: Vec<f32>| {
        EncodedTensor::new(
            shape,
            values
                .into_iter()
                .flat_map(|value| encode(f64::from(value), false).to_le_bytes())
                .collect(),
        )
    };

    (pack(vec![2, 2], losses), pack(vec![2, 7, 2], derivatives))
}

pub(in crate::correctness) fn forward(
    scenario: &Scenario,
    pair: (&[EncodedTensor], &[EncodedTensor]),
) -> ComparisonOutcome {
    let candidate = super::compare(scenario, pair.0, None);
    if candidate.status() != CheckStatus::Pass {
        return candidate;
    }

    let mut score = compare_power(pair.1, &[expected(scenario).0], false);
    if score.status() == CheckStatus::Pass {
        score.reason = Some(format!(
            "native_divergence={DECISION} candidate=independent-staged-half-enclosure native=spatial-f32-normalizer"
        ));
    }

    score
}

pub(in crate::correctness) fn vjp(
    scenario: &Scenario,
    pair: (&[GradSlot], &[GradSlot]),
) -> ComparisonOutcome {
    let (
        [GradSlot::Defined(candidate), GradSlot::Unused],
        [GradSlot::Defined(native), GradSlot::Unused],
    ) = pair
    else {
        return ComparisonOutcome {
            status: CheckStatus::Fail,
            metrics: None,
            reason: Some("class loss requires defined logits and unused integer targets".into()),
        };
    };

    let accuracy = super::compare(scenario, std::slice::from_ref(candidate), Some(0));
    if accuracy.status() != CheckStatus::Pass {
        return accuracy;
    }

    let mut score = compare_power(std::slice::from_ref(native), &[expected(scenario).1], false);
    if score.status() == CheckStatus::Pass {
        score.reason = Some(format!(
            "native_divergence={DECISION} candidate=independent-staged-half-enclosure native=spatial-f32-normalizer"
        ));
    }

    score
}

#[cfg(test)]
mod tests;
