//! Gradient presence and storage-leaf shape, independently of numeric accuracy.

use crate::Fixture;
use crate::correctness::{CheckStatus, ComparisonOutcome};
use crate::worker::GradSlot;

pub(super) fn compare_state(
    fixture: &Fixture,
    candidate: &[GradSlot],
    reference: &[GradSlot],
) -> ComparisonOutcome {
    let reason = state_error(fixture, candidate, reference);
    ComparisonOutcome {
        status: if reason.is_some() {
            CheckStatus::Fail
        } else {
            CheckStatus::Pass
        },
        reason: reason.map(str::to_string),
        metrics: None,
    }
}

fn state_error(
    fixture: &Fixture,
    candidate: &[GradSlot],
    reference: &[GradSlot],
) -> Option<&'static str> {
    if candidate.len() != fixture.tensors().len() || reference.len() != candidate.len() {
        return Some("gradient arity mismatch");
    }

    for ((input, left), right) in fixture.tensors().iter().zip(candidate).zip(reference) {
        match (left, right) {
            // A requested storage leaf can be disconnected from the output.
            (GradSlot::Unused, GradSlot::Unused) => {}
            (GradSlot::Defined(left), GradSlot::Defined(right)) => {
                if input.leaf_id().is_none() {
                    return Some("unrequested gradient is defined");
                }

                let base = fixture
                    .bases()
                    .iter()
                    .find(|base| base.id() == input.base_id())
                    .expect("encoded fixture has validated storage bases");

                for gradient in [left, right] {
                    if gradient.shape().len() != base.shape().len()
                        || !gradient
                            .shape()
                            .iter()
                            .zip(base.shape())
                            .all(|(actual, expected)| *actual == *expected as u64)
                    {
                        return Some("gradient storage-leaf shape mismatch");
                    }
                    if gradient.bytes().len() != base.bytes().len() {
                        return Some("gradient value length mismatch");
                    }
                }
            }
            _ => return Some("unused versus defined gradient"),
        }
    }

    None
}

pub(super) fn higher_rows(
    case: &crate::correctness::SeedCase,
    candidate: &[crate::worker::EncodedTensor],
    reference: Option<&[crate::worker::EncodedTensor]>,
) -> Result<Vec<super::CheckRow>, crate::ValidationError> {
    use crate::correctness::{CheckKind, ComparisonPolicy, compare_values};

    let native = reference
        .map(|reference| compare_values(candidate, reference, ComparisonPolicy::F32_NUMERICAL));
    let expected = higher_analytic(case)?;
    let analytic = compare_values(candidate, &[expected], ComparisonPolicy::F32_NUMERICAL);

    Ok([(CheckKind::HigherOrder, native), (CheckKind::AnalyticIdentity, Some(analytic))].into_iter().map(|(kind, comparison)| {
        let status = comparison.as_ref().map_or(CheckStatus::Inconclusive, |comparison| comparison.status());
        let reason = comparison.as_ref().and_then(|comparison| comparison.reason().map(str::to_string));
        super::CheckRow::new(kind, status, format!("{}: native autograd::grad create_graph + analytic Hessian-vector identity; mode={}\n", case.case_id, u32::from_le_bytes(case.attributes[4..8].try_into().unwrap())).into_bytes())
            .with_reason(reason)
            .with_comparison(comparison)
    }).collect())
}

fn higher_analytic(
    case: &crate::correctness::SeedCase,
) -> Result<crate::worker::EncodedTensor, crate::ValidationError> {
    let values = |index: usize| -> Vec<f64> {
        case.fixture.bases()[index]
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes) as f64)
            .collect()
    };

    let x = values(0);
    let mode = u32::from_le_bytes(case.attributes[4..8].try_into().unwrap());

    let (root, expected) = match mode {
        0 => (
            1,
            x.iter().map(|value| 2. * value * value).collect::<Vec<_>>(),
        ),
        1 => (0, x.iter().map(|value| value.exp()).collect()),
        2 => (
            0,
            vec![2. * case.fixture.bases()[1].shape().iter().product::<usize>() as f64],
        ),
        3 => (
            0,
            (0..x.len())
                .map(|index| {
                    2. * (0..=x.len() - 3)
                        .filter(|&start| (start..start + 3).contains(&index))
                        .count() as f64
                })
                .collect(),
        ),
        4 => {
            let w = values(1);
            let mut rows = [0.0; 3];
            for k in 0..3 {
                for j in 0..3 {
                    for column in 0..2 {
                        rows[k] += 2. * w[k * 2 + column] * w[j * 2 + column];
                    }
                }
            }

            (0, rows.repeat(2))
        }
        5 => {
            let w = values(1);
            (
                1,
                x.iter()
                    .zip(w)
                    .map(|(value, divisor)| 2. * value / divisor.powi(3))
                    .collect(),
            )
        }
        _ => {
            return Err(crate::ValidationError::new(
                crate::ValidationErrorKind::Setup,
                "unknown analytic Hessian identity",
            ));
        }
    };

    Ok(crate::worker::EncodedTensor::new(
        case.fixture.bases()[root]
            .shape()
            .iter()
            .map(|&extent| extent as u64)
            .collect(),
        expected
            .into_iter()
            .flat_map(|value| (value as f32).to_le_bytes())
            .collect(),
    ))
}

#[cfg(test)]
mod tests;
