//! The oracle halves of an F64-matrix case: bounded LibTorch comparison, gradient scoring and
//! forced-schedule bit invariance.

#![allow(clippy::too_many_arguments)]

use crate::ValidationError;
use crate::correctness::dtype_f64::{force_configs, leaf_targets, logical_operands};
use crate::correctness::oracle::{
    GradBaseline, OracleStatus, compare_within_bound, forward_targets_with, run_with_configs,
    score_targets, vjp_targets_with,
};
use crate::correctness::{
    CheckKind, CheckStatus, ComparisonMetrics, ComparisonOutcome, SeedCase, compare_structure,
};
use crate::worker::{CaseRequest, EncodedTensor, GradSlot, IsolatedWorker};

use super::CheckRow;
use crate::correctness::execute::helpers::SplitOutcome;
use crate::correctness::execute::wide::{oracle_status, row};

/// Reduction and contraction values against LibTorch: each result is within the contract's
/// `gamma` bound of the exact value, so the two may differ by twice that bound (not by a
/// tolerance scaled from the result, which a cancelling sum makes meaningless).
pub(super) fn bounded_comparison(
    case: &SeedCase,
    candidate: &[EncodedTensor],
    reference: &[EncodedTensor],
) -> Result<ComparisonOutcome, ValidationError> {
    let structure = compare_structure(candidate, reference);

    if structure.status() != CheckStatus::Pass {
        return Ok(structure);
    }

    let logical = logical_operands(&case.fixture)?;
    let expected = forward_targets_with(&case.family, &logical, &case.attributes)
        .ok_or_else(|| ValidationError::setup("no forward oracle for the bounded comparison"))?;

    let (Some(left), Some(right)) = (candidate.first(), reference.first()) else {
        return Ok(compare_structure(candidate, reference));
    };
    Ok(
        match compare_within_bound(
            &expected.targets,
            (left.bytes(), right.bytes()),
            expected.narrow,
        ) {
            Ok(stats) => ComparisonOutcome {
                status: if stats.mismatches == 0 {
                    CheckStatus::Pass
                } else {
                    CheckStatus::Fail
                },
                reason: (stats.mismatches != 0).then(|| "value mismatch".to_string()),
                metrics: Some(ComparisonMetrics {
                    max_abs: stats.max_abs,
                    max_rel: stats.max_rel,
                    rms: if stats.counted == 0 {
                        0.0
                    } else {
                        (stats.sum_sq / stats.counted as f64).sqrt()
                    },
                    mismatches: stats.mismatches,
                }),
            },
            Err(reason) => ComparisonOutcome {
                status: CheckStatus::Fail,
                reason: Some(reason),
                metrics: None,
            },
        },
    )
}

/// Score every storage-leaf gradient against the double-double expectation.
pub(super) fn gradient_oracle_row(
    case: &SeedCase,
    logical: &[crate::correctness::oracle::WideOperand],
    grads: &[GradSlot],
) -> Result<CheckRow, ValidationError> {
    let seed = case.seed_wide.as_deref().unwrap_or(&[]);
    let Some(slots) = vjp_targets_with(&case.family, logical, seed, &case.attributes) else {
        return Ok(row(
            CheckKind::GradientOracle,
            CheckStatus::Fail,
            Some("no gradient oracle for this family and operands".to_string()),
            &[],
            "gradient-oracle",
        ));
    };

    let leaves = leaf_targets(&case.fixture, &slots)?;
    if grads.len() != leaves.len() {
        return Ok(row(
            CheckKind::GradientOracle,
            CheckStatus::Fail,
            Some("gradient arity mismatch".to_string()),
            &[],
            "gradient-oracle",
        ));
    }

    let mut status = OracleStatus::Pass;
    let mut reason = None;
    let mut worst: Option<f64> = None;
    for (index, (slot, leaf)) in grads.iter().zip(&leaves).enumerate() {
        let verdict = match (slot, leaf) {
            (GradSlot::Unused, None) => continue,
            (GradSlot::Defined(grad), Some(leaf)) => {
                let shape: Vec<u64> = leaf.shape.iter().map(|dim| *dim as u64).collect();
                if grad.shape() != shape {
                    (
                        OracleStatus::Fail,
                        Some("gradient is not in the storage-leaf shape".to_string()),
                        None,
                    )
                } else {
                    let score = score_targets(&leaf.targets, grad.bytes(), leaf.narrow);
                    (score.status, score.reason, score.max_ratio)
                }
            }
            (GradSlot::Unused, Some(_)) => (
                OracleStatus::Fail,
                Some("a requested gradient is missing".to_string()),
                None,
            ),
            (GradSlot::Defined(_), None) => (
                OracleStatus::Fail,
                Some("an unrequested gradient is defined".to_string()),
                None,
            ),
        };

        if let Some(ratio) = verdict.2 {
            worst = Some(worst.map_or(ratio, |kept| kept.max(ratio)));
        }
        if verdict.0 != OracleStatus::Pass && status == OracleStatus::Pass {
            status = verdict.0;
            reason = verdict.1.map(|text| format!("slot {index}: {text}"));
        }
    }

    let mut result = row(
        CheckKind::GradientOracle,
        oracle_status(status),
        reason,
        &[],
        "gradient-oracle f64-double-double\n",
    );
    result.evidence = format!(
        "gradient-oracle f64-double-double bound_ratio_max={}\n",
        worst.map_or_else(|| "none".to_string(), |ratio| format!("{ratio:e}"))
    )
    .into_bytes();

    Ok(result)
}

/// The forward oracle row and the bit-invariance row over every forced kernel and schedule.
pub(super) fn forward_oracle_rows(
    candidate: &mut IsolatedWorker,
    case: &SeedCase,
    forward: (
        &[crate::correctness::oracle::WideOperand],
        &EncodedTensor,
        &CaseRequest,
    ),
    gradient: Option<(&EncodedTensor, &SplitOutcome)>,
) -> Result<Vec<CheckRow>, ValidationError> {
    let (logical, output, request) = forward;

    let report = match forward_targets_with(&case.family, logical, &case.attributes) {
        Some(expected) => {
            score_targets(&expected.targets, output.bytes(), expected.narrow).report()
        }
        None => {
            return Ok(vec![row(
                CheckKind::AccuracyOracle,
                CheckStatus::Fail,
                Some("no forward oracle for this family and operands".to_string()),
                &[],
                "oracle-missing\n",
            )]);
        }
    };

    let max_workers = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(1);
    let configs = force_configs(&case.family, &case.fixture, &case.attributes, max_workers)?;
    let baseline = gradient.map(|(seed, outcome)| (seed, &outcome.grads));

    let invariance = run_with_configs(
        candidate,
        std::slice::from_ref(output),
        request,
        configs,
        baseline.map(|(seed, slots)| GradBaseline { slots, seed }),
    )?;

    let evidence = format!(
        "configs={} mismatches={} hardware_deferred={} ineligible={}\n",
        invariance.configs_compared(),
        invariance.bitwise_mismatches(),
        invariance.hardware_deferred(),
        invariance.ineligible()
    );
    let matched = invariance.matched_paths().to_vec();
    let invariance_status = oracle_status(invariance.status());
    let invariance_reason = invariance.reason().map(str::to_string);
    let report = report.with_invariance(invariance);

    Ok(vec![
        CheckRow::new(
            CheckKind::AccuracyOracle,
            oracle_status(report.status()),
            format!(
                "exactness={} oracle=f64-double-double\n",
                report.exactness()
            )
            .into_bytes(),
        )
        .with_reason(report.reason().map(str::to_string))
        .with_accuracy(Some(report.clone())),
        CheckRow::new(
            CheckKind::CanonicalInvariance,
            invariance_status,
            evidence.into_bytes(),
        )
        .with_paths(matched)
        .with_reason(invariance_reason)
        .with_accuracy(Some(report)),
    ])
}
