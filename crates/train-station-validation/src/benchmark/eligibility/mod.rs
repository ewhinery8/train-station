//! Semantic timing eligibility. A CLI label is not a speed claim.

use std::path::Path;

use crate::{ValidationError, ValidationErrorKind};

mod source;

pub(super) use source::{fixture_shape_class, load, reference_sha_matches};

/// Faults the checker rejects. Tests inject one fault at a time.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Gate {
    pub skipped: bool,
    pub reused_ready: bool,
    pub fence_omitted: bool,
    pub materialized_inside: bool,
    pub recipe_known: bool,
    pub required_results: bool,
    pub checksum_match: bool,
    pub identity_match: bool,
    /// Every timed selected path passed validation for the same operation,
    /// shape class, and kernel configuration.
    pub configuration_match: bool,
    pub debug_as_release: bool,
    pub oracle_verdict: bool,
    pub smoke: bool,
    pub reference_present: bool,
    /// Equal configured intra-op budgets for eager end-to-end comparison; executing teams may differ or be unknown.
    pub budget_match: bool,
}

/// Speed-claim and oracle decisions for one timed row.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Verdict {
    pub speed_eligible: bool,
    pub speed_reason: &'static str,
    pub oracle_eligible: bool,
    pub oracle_reason: &'static str,
}

impl Gate {
    /// Returns a gate with every check passing.
    pub const fn clear() -> Self {
        Self {
            skipped: false,
            reused_ready: false,
            fence_omitted: false,
            materialized_inside: false,
            recipe_known: true,
            required_results: true,
            checksum_match: true,
            identity_match: true,
            configuration_match: true,
            debug_as_release: false,
            oracle_verdict: true,
            smoke: false,
            reference_present: true,
            budget_match: true,
        }
    }
}

/// Rejects skipped work, reused output, omitted fences, and the other named gaps.
pub fn judge(gate: Gate) -> Verdict {
    let oracle_reason = if gate.skipped {
        "deliberately skipped work"
    } else if gate.reused_ready {
        "reused ready output"
    } else if gate.fence_omitted {
        "omitted completion fence"
    } else if gate.materialized_inside {
        "materialized inputs inside the timer"
    } else if !gate.checksum_match {
        "artifact checksum mismatch"
    } else if !gate.identity_match {
        "mismatched artifact profile or configuration identity"
    } else if !gate.required_results {
        "missing required result"
    } else if !gate.oracle_verdict {
        "missing oracle verdict"
    } else if !gate.configuration_match {
        "timed selected path has no passing validated case with the same shape class and kernel configuration"
    } else {
        ""
    };
    let speed_reason = if !oracle_reason.is_empty() {
        oracle_reason
    } else if !gate.recipe_known {
        "stale or unknown recipe"
    } else if gate.debug_as_release {
        "debug build presented as release measurement"
    } else if gate.smoke {
        "smoke profile cannot claim release speed"
    } else if !gate.reference_present {
        "missing same-machine reference"
    } else if !gate.budget_match {
        "reference configured worker budget differs from candidate budget"
    } else {
        ""
    };
    Verdict {
        speed_eligible: speed_reason.is_empty(),
        speed_reason: if speed_reason.is_empty() {
            "eligible"
        } else {
            speed_reason
        },
        oracle_eligible: oracle_reason.is_empty(),
        oracle_reason: if oracle_reason.is_empty() {
            "oracle verdict present"
        } else {
            oracle_reason
        },
    }
}

/// Same configured resource cap; selected or unobserved teams do not alter this criterion.
pub(super) fn configured_budget_match(
    candidate: u32,
    reference: Option<crate::worker::TimedFacts>,
) -> bool {
    reference.is_none_or(|facts| facts.worker_budget() == candidate)
}

/// Reference median divided by candidate median. Empty when a denominator is not positive.
#[cfg(test)]
pub fn speedup_ratio(reference_median: f64, candidate_median: f64) -> Option<f64> {
    if reference_median > 0.0 && candidate_median > 0.0 {
        Some(reference_median / candidate_median)
    } else {
        None
    }
}

pub(super) struct SourceRun {
    pub run_id: String,
    pub summary_id: String,
    pub has_summary: bool,
    pub checksum_match: bool,
    pub identity_match: bool,
    pub profile_id: String,
    pub math_mode: String,
    pub ops: Vec<OpHit>,
    /// `(operation, shape class, name@version+configuration)` of every path a
    /// passing oracle case selected.
    pub validated: Vec<ValidatedPath>,
}

pub(super) struct ValidatedPath {
    pub operation: String,
    pub shape_class: String,
    pub configuration: String,
    pub record_ids: Vec<String>,
}

#[derive(Clone, Debug)]
pub(super) struct OpHit {
    pub name: String,
    pub version: String,
    pub has_result: bool,
    operation_fail: bool,
    passed_classes: Vec<String>,
    vetoed_classes: Vec<String>,
}

impl OpHit {
    /// Every oracle case passed or was allowed, and none failed.
    #[cfg(test)]
    #[inline]
    pub(super) fn oracle(&self) -> bool {
        self.has_result
            && !self.operation_fail
            && self.vetoed_classes.is_empty()
            && !self.passed_classes.is_empty()
    }

    /// Oracle for one shape class. A real failure vetoes every class; an inconclusive
    /// veto stays on the class that produced it.
    #[inline]
    pub(super) fn class_oracle(&self, shape_class: &str) -> bool {
        !self.operation_fail
            && self.passed_classes.iter().any(|class| class == shape_class)
            && !self.vetoed_classes.iter().any(|class| class == shape_class)
    }
}

impl SourceRun {
    pub(super) fn hit(&self, operation: &str) -> OpHit {
        self.ops
            .iter()
            .find(|hit| hit.name == operation)
            .cloned()
            .unwrap_or(OpHit {
                name: operation.to_string(),
                version: String::new(),
                has_result: false,
                operation_fail: false,
                passed_classes: Vec::new(),
                vetoed_classes: Vec::new(),
            })
    }

    /// True when the row selected at least one path and every selected path
    /// passed validation for this operation and shape class. Worker count is
    /// dropped: canonical invariance covers team counts for one configuration.
    pub(super) fn configuration_match(&self, case: (&str, &str), path_ids: &[String]) -> bool {
        let (operation, class) = case;
        !path_ids.is_empty()
            && path_ids.iter().all(|id| {
                let key = configuration_key(id);
                self.validated.iter().any(|entry| {
                    entry.operation == operation
                        && entry.shape_class == class
                        && entry.configuration == key
                })
            })
    }

    pub(super) fn references_for(&self, case: (&str, &str), path_ids: &[String]) -> Vec<String> {
        let (operation, class) = case;
        let mut references = Vec::new();
        for path in path_ids {
            let key = configuration_key(path);
            if let Some(entry) = self.validated.iter().find(|entry| {
                entry.operation == operation
                    && entry.shape_class == class
                    && entry.configuration == key
            }) {
                for record in &entry.record_ids {
                    if !references.contains(record) {
                        references.push(record.clone());
                    }
                }
            }
        }
        references
    }
}

/// `name@version+configuration@workers` without the worker suffix. Identifiers
/// without a configuration stay whole and cannot match a configured timed path.
pub(crate) fn configuration_key(identifier: &str) -> &str {
    match identifier.rfind('@') {
        Some(at) if identifier[..at].contains('+') => &identifier[..at],
        _ => identifier,
    }
}

pub(super) fn copy_source(directory: &Path, destination: &Path) -> Result<(), ValidationError> {
    if let Some(parent) = destination.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| ValidationError::new(ValidationErrorKind::Codec, error.to_string()))?;
    }
    std::fs::copy(directory.join("report.jsonl"), destination)
        .map_err(|error| ValidationError::new(ValidationErrorKind::Codec, error.to_string()))?;
    Ok(())
}

#[cfg(test)]
mod tests;
