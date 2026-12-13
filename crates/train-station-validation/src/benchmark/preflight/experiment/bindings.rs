//! Fail-closed trial inventory: an incumbent request is never evidence for a new body.

use std::io::Write;
use std::path::Path;

use super::super::census::Census;
use super::super::io_error;
#[cfg(test)]
use super::super::matrix::Definition;
use super::super::matrix::Matrix;
use crate::ValidationError;

pub(in crate::benchmark::preflight) const EXPERIMENTS: [&str; 17] = [
    "trial-linear-dw",
    "trial-destination",
    "trial-step-cost",
    "trial-shell",
    "trial-backward",
    "trial-tuning",
    "trial-epilogue",
    "trial-conv-pack",
    "trial-team-gate",
    "trial-spin",
    "trial-ceiling",
    "trial-cache-cap",
    "trial-placement",
    "trial-cache-detect",
    "trial-stream-store",
    "trial-native-pack",
    "workload-selection",
];

fn binding(id: &str) -> (&'static str, &'static [&'static str]) {
    match id {
        "trial-linear-dw" => ("arm-linear-control", &["arm-linear-flat"]),
        "trial-destination" => ("arm-destination-control", &["arm-destination-reuse"]),
        "trial-step-cost" => ("arm-step-control", &["arm-step-stages"]),
        "trial-shell" => ("arm-shell-off", &["arm-shell-on"]),
        "trial-backward" => ("arm-backward-control", &["arm-backward-indexed"]),
        "trial-tuning" => ("arm-tuning-control", &["arm-tuning-existing"]),
        "trial-epilogue" => ("arm-epilogue-control", &["arm-epilogue-fused"]),
        "trial-conv-pack" => ("arm-conv-pack-control", &["arm-conv-pack-run"]),
        "trial-team-gate" => (
            "arm-team-gate-control",
            &[
                "arm-team-gate-8192",
                "arm-team-gate-16384",
                "arm-team-gate-32768",
                "arm-team-gate-65536",
            ],
        ),
        "trial-spin" => (
            "arm-spin-0",
            &["arm-spin-64", "arm-spin-256", "arm-spin-1024"],
        ),
        "trial-ceiling" => (
            "arm-ceiling-control",
            &["arm-ceiling-8", "arm-ceiling-16", "arm-ceiling-32"],
        ),
        "trial-cache-cap" => (
            "arm-cache-control",
            &["arm-cache-64", "arm-cache-256", "arm-cache-512"],
        ),
        "trial-placement" => (
            "arm-placement-control",
            &["arm-placement-unpinned", "arm-placement-pinned"],
        ),
        "trial-cache-detect" => ("arm-cache-detect-control", &["arm-cache-detect-cpuid"]),
        "trial-stream-store" => ("arm-stream-control", &["arm-stream-store"]),
        "trial-native-pack" => ("arm-native-pack-control", &["arm-native-pack"]),
        "workload-selection" => ("arm-memo-off", &["arm-memo-on"]),
        _ => unreachable!("closed frozen experiment list"),
    }
}

pub(in crate::benchmark::preflight) fn admit(matrix: &Matrix, census: &mut Census) {
    for definition in &matrix.definitions {
        if !EXPERIMENTS.contains(&definition.id.as_str()) {
            continue;
        }
        let (_, variants) = binding(&definition.id);

        let missing: Vec<_> = variants
            .iter()
            .filter(|force| {
                !census.rows.values().any(|trial| {
                    trial.force == **force && pair(&definition.id, trial, census).is_some()
                })
            })
            .collect();

        if !missing.is_empty() {
            census.unresolved.insert(definition.id.clone(), format!(
                "no independently admitted trial/control pair for {missing:?} at {}; renamed incumbents, unmatched fixtures and dependency aliases do not prove a mechanism",
                definition.source
            ));
        }
    }
}

fn pair<'a>(
    id: &str,
    trial: &super::super::census::Row,
    census: &'a Census,
) -> Option<&'a super::super::census::Row> {
    let (control, variants) = binding(id);
    if !variants.contains(&trial.force.as_str()) || !trial.aliases.contains(id) {
        return None;
    }

    let suffix = trial
        .case_id
        .strip_prefix(&format!("{id}-trial-{}-", trial.force))?;
    let key = (
        format!("{id}-control-{control}-{suffix}"),
        trial.scope.clone(),
        trial.workers,
    );
    let incumbent = census.rows.get(&key)?;

    (incumbent.force == control
        && incumbent.aliases.contains(id)
        && incumbent.fixture_sha256 == trial.fixture_sha256
        && incumbent.operation == trial.operation
        && incumbent.ticket == trial.ticket
        && incumbent.helper_permission == trial.helper_permission
        && incumbent.payload_sha256 != trial.payload_sha256)
        .then_some(incumbent)
}

pub(in crate::benchmark::preflight) fn publish(
    directory: &Path,
    matrix: &Matrix,
    census: &Census,
) -> Result<(), ValidationError> {
    let mut output = std::io::BufWriter::new(
        std::fs::File::create(directory.join("experiment-bindings.tsv")).map_err(io_error)?,
    );
    writeln!(output, "definition_id\ttrial_case_id\ttrial_force\tstatus\tcontrol_case_id\tcontrol_force\tscope\tworkers\ttrial_descriptor_sha256\tcontrol_descriptor_sha256\tfixture_sha256\ttrial_owner").map_err(io_error)?;

    for definition in &matrix.definitions {
        if !EXPERIMENTS.contains(&definition.id.as_str()) {
            continue;
        }
        let (_, variants) = binding(&definition.id);
        for trial in census.rows.values().filter(|row| {
            variants.contains(&row.force.as_str()) && row.aliases.contains(&definition.id)
        }) {
            let control = pair(&definition.id, trial, census);

            let status = if control.is_none() {
                "missing-implementation-or-control"
            } else if census
                .dispositions
                .get(&trial.case_id)
                .is_some_and(|reason| reason.starts_with("hardware-deferred:"))
            {
                "bound-hardware-deferred"
            } else {
                "bound-force-only"
            };
            let (control_force, _) = binding(&definition.id);

            writeln!(
                output,
                "{}\t{}\t{}\t{status}\t{}\t{control_force}\t{}\t{}\t{}\t{}\t{}\t{}",
                definition.id,
                trial.case_id,
                trial.force,
                control.map_or("", |row| row.case_id.as_str()),
                trial.scope,
                trial.workers,
                trial.payload_sha256,
                control.map_or("", |row| row.payload_sha256.as_str()),
                trial.fixture_sha256,
                definition.source
            )
            .map_err(io_error)?;
        }
    }

    output.flush().map_err(io_error)
}

#[cfg(test)]
fn controls<'a>(definition: &Definition, census: &'a Census) -> Vec<&'a super::super::census::Row> {
    let trial_prefix = format!("{}-trial-", definition.id);
    census
        .rows
        .values()
        .filter(|row| {
            !row.case_id.starts_with(&trial_prefix)
                && (row.aliases.contains(&definition.id)
                    || definition
                        .references
                        .iter()
                        .any(|origin| row.aliases.contains(origin)))
        })
        .collect()
}

#[cfg(test)]
mod tests;
