//! JSON payloads for timing JSONL records.

mod stats;
mod threads;

use crate::ValidationError;
use crate::report::{JsonNumber, JsonValue};

use super::Publish;
use super::json_util::{float, number, reason_value, scope_tag, text, utc_now};
use super::provenance::Provenance;
use super::timing::BlockRow;
use super::wheel_report::artifact_for_existing;
use stats::{
    comparisons, engine, environment, kernel_measurement, measurement, probe_object,
    reference_measurement, roofline_object, scope_object, statistics, thread_settings,
};

pub(super) const BOOTSTRAP_SEED: u64 = 0x5300_5311;
pub(super) const RESAMPLES: u32 = 1_000;

pub(super) struct ManifestParts<'a> {
    pub(super) job: &'a Publish<'a>,
    pub(super) configuration: &'a JsonValue,
    pub(super) schedule: &'a JsonValue,
    pub(super) source_ledger: &'a JsonValue,
    pub(super) report_art: &'a JsonValue,
    pub(super) manifest_art: &'a JsonValue,
    pub(super) provenance: &'a Provenance,
}

pub(super) fn manifest_payload(parts: ManifestParts<'_>) -> Result<JsonValue, ValidationError> {
    let job = parts.job;
    let source = source_manifest(job)?;

    let mut stores = source
        .get("artifact_stores")
        .and_then(JsonValue::as_array)
        .expect("source schema")
        .to_vec();

    stores.push(JsonValue::pairs(&[
        ("store_id", text("validation-source")),
        (
            "location",
            text(
                &job.request
                    .validated_run
                    .canonicalize()
                    .map_err(crate::report::bundle::io_error)?
                    .to_string_lossy(),
            ),
        ),
        ("read_only", JsonValue::Bool(true)),
    ])?);

    let mut source_report = parts
        .report_art
        .as_object()
        .expect("artifact")
        .fields()
        .to_vec();
    source_report
        .iter_mut()
        .find(|(key, _)| key == "path")
        .expect("artifact path")
        .1 = text("report.jsonl");
    source_report.push(("store_id".into(), text("validation-source")));

    JsonValue::pairs(&[
        ("created_at", JsonValue::String(utc_now())),
        ("design_revision", text("1.0.0")),
        ("protocol_version", text("1")),
        ("fixture_format_version", text("1.0.0")),
        (
            "controller",
            artifact_for_existing(&job.request.output, ("controller", "controller.txt", "txt"))?,
        ),
        ("hardware_id", text("cpu-host")),
        (
            "environment",
            environment(job.hardware, &job.request.output)?,
        ),
        (
            "engines",
            JsonValue::Array(vec![
                engine(
                    job,
                    ("candidate", job.candidate_release()),
                    parts.provenance,
                )?,
                engine(
                    job,
                    ("reference", job.reference_present()),
                    parts.provenance,
                )?,
            ]),
        ),
        (
            "profiles",
            JsonValue::Array(vec![profile_object(job, parts.configuration)?]),
        ),
        ("correctness_ledger", parts.source_ledger.clone()),
        ("benchmark_schedule", parts.schedule.clone()),
        (
            "doctor_evidence",
            artifact_for_existing(&job.request.output, ("doctor", "doctor.txt", "txt"))?,
        ),
        ("artifact_stores", JsonValue::Array(stores)),
        (
            "validation_sources",
            JsonValue::Array(vec![JsonValue::pairs(&[
                ("run_id", JsonValue::String(job.source.run_id.clone())),
                ("manifest", parts.manifest_art.clone()),
                ("report", JsonValue::object(source_report)?),
            ])?]),
        ),
    ])
}

pub(super) fn source_manifest(
    job: &Publish<'_>,
) -> Result<crate::report::JsonObject, ValidationError> {
    let records =
        crate::report::bundle::load_records(&job.request.validated_run.join("report.jsonl"))?;
    Ok(crate::report::bundle::payload(&records[0])?.clone())
}

fn profile_object(
    job: &Publish<'_>,
    configuration: &JsonValue,
) -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        ("profile_id", JsonValue::String(job.request.profile.clone())),
        ("math_mode", text("strict")),
        ("precision", text("f32")),
        ("gradient_mode", text("scenario_defined")),
        ("threads", thread_settings(job)?),
        ("configuration", configuration.clone()),
        (
            "comparison_policy",
            artifact_for_existing(
                &job.request.output,
                ("compare", "comparison-policy.txt", "txt"),
            )?,
        ),
        (
            "sampling_policy",
            artifact_for_existing(
                &job.request.output,
                ("sample", "sampling-policy.txt", "txt"),
            )?,
        ),
        ("performance_policy", text("report_only")),
        ("d7", probe_object(job.probe)?),
    ])
}

pub(super) fn sample_payload(
    row: &BlockRow,
    ids: (&str, &[String]),
    execution: &JsonValue,
) -> Result<JsonValue, ValidationError> {
    let (run_id, record_ids) = ids;
    let scope = crate::worker::TimingScope::from_u8(scope_tag(&row.scope))
        .unwrap_or(crate::worker::TimingScope::ForwardWarm);

    let mut measurements = vec![measurement(row)?, kernel_measurement(row)?];
    measurements.extend(threads::measurements(row)?);

    match (
        row.reference_wall_ns,
        row.reference_iterations,
        row.reference_ns_per_call,
    ) {
        (Some(wall_ns), Some(iterations), Some(_)) => {
            measurements.push(reference_measurement(
                row,
                ("reference_wall_time", "block", "nanoseconds"),
                float(wall_ns as f64)?,
            )?);
            measurements.push(reference_measurement(
                row,
                ("reference_iterations", "block", "count"),
                number(u64::from(iterations))?,
            )?);
        }
        (None, None, None) => {}
        _ => {
            return Err(ValidationError::new(
                crate::ValidationErrorKind::Codec,
                "reference timing evidence is incomplete",
            ));
        }
    }

    JsonValue::pairs(&[
        ("case_id", JsonValue::String(row.case_id.clone())),
        ("engine_id", text("candidate")),
        ("profile_id", text(&row.profile)),
        (
            "validation_references",
            JsonValue::Array(
                record_ids
                    .iter()
                    .map(|record_id| {
                        JsonValue::pairs(&[
                            ("run_id", JsonValue::String(run_id.to_string())),
                            ("record_id", JsonValue::String(record_id.clone())),
                        ])
                    })
                    .collect::<Result<_, _>>()?,
            ),
        ),
        ("experiment", text("timing")),
        ("scope", scope_object(&row.scope, scope)?),
        ("sample_kind", text("throughput_block")),
        ("process_repeat", number(row.repeat_index)?),
        ("sample_index", number(row.block_index)?),
        ("ab_order", text(row.ab_order)),
        ("iterations", number(row.iterations.max(1))?),
        ("isolation", text("fresh_process_per_repeat")),
        ("status", JsonValue::String(row.status.clone())),
        ("reason", reason_value(row)),
        ("measurements", JsonValue::Array(measurements)),
        ("execution_evidence", execution.clone()),
        ("roofline", roofline_object(row)?),
    ])
}

pub(super) fn summary_payload(
    rows: &[BlockRow],
    artifacts: (&JsonValue, &JsonValue),
    schedule: ((u64, u32, u32), Option<&ValidationError>),
) -> Result<JsonValue, ValidationError> {
    let (evidence, ledger) = artifacts;
    let (expected, failure) = schedule;
    let (expected_rows, repeats, blocks) = expected;

    let mut passed = 0i64;
    let mut failed = 0i64;
    let mut inconclusive = 0i64;
    let mut harness = 0i64;

    for row in rows {
        match row.status.as_str() {
            "pass" => passed += 1,
            "fail" => failed += 1,
            "harness_error" => harness += 1,
            _ => inconclusive += 1,
        }
    }

    let observed_rows = rows.len() as u64;
    let pending = expected_rows.saturating_sub(observed_rows);

    let (completion, status, reason) = if failed > 0 {
        (
            "incomplete",
            "fail",
            JsonValue::String(format!(
                "{failed} timed blocks failed; worker_failure={}",
                failure.map_or_else(
                    || "none".to_string(),
                    |error| format!("{:?}: {}", error.kind(), error.message())
                )
            )),
        )
    } else if let Some(error) = failure {
        (
            "incomplete",
            "harness_error",
            JsonValue::String(format!(
                "timing worker/protocol failure {:?}: {}",
                error.kind(),
                error.message()
            )),
        )
    } else if observed_rows != expected_rows {
        (
            "incomplete",
            "harness_error",
            JsonValue::String(format!(
                "timing schedule requires {expected_rows} blocks but recorded {observed_rows}"
            )),
        )
    } else if harness > 0 {
        (
            "incomplete",
            "harness_error",
            JsonValue::String(format!("{harness} timed blocks had harness errors")),
        )
    } else if inconclusive > 0 {
        (
            "incomplete",
            "inconclusive",
            JsonValue::String(format!("{inconclusive} timed blocks were inconclusive")),
        )
    } else {
        ("complete", "pass", JsonValue::Null)
    };

    JsonValue::pairs(&[
        ("finished_at", JsonValue::String(utc_now())),
        ("completion", text(completion)),
        ("status", text(status)),
        ("reason", reason),
        ("parity", text("not_claimed")),
        (
            "coverage",
            JsonValue::pairs(&[
                ("required", number(expected_rows.max(observed_rows))?),
                ("passed", JsonValue::Number(JsonNumber::integer(passed)?)),
                ("failed", JsonValue::Number(JsonNumber::integer(failed)?)),
                ("unsupported", number(0)?),
                ("skipped", number(0)?),
                (
                    "inconclusive",
                    JsonValue::Number(JsonNumber::integer(inconclusive)?),
                ),
                (
                    "harness_errors",
                    JsonValue::Number(JsonNumber::integer(harness)?),
                ),
                ("pending", number(pending)?),
                ("workspace_divergence", number(0)?),
                ("allowed_midpoint", number(0)?),
                ("allowed_nonsmooth", number(0)?),
                ("ledger", ledger.clone()),
            ])?,
        ),
        ("statistics", JsonValue::Array(statistics(rows)?)),
        (
            "performance_comparisons",
            JsonValue::Array(comparisons(rows, evidence, (repeats, blocks))?),
        ),
        ("artifacts", JsonValue::Array(vec![evidence.clone()])),
    ])
}

#[cfg(test)]
mod tests;

/// The frozen collector shares the existing paired-repeat statistics without changing engine IDs.
pub(in crate::benchmark) fn comparison_statistics(
    rows: &[BlockRow],
    (reference_engine, descriptor): (&str, &str),
    expected: (u32, u32),
) -> Result<JsonValue, ValidationError> {
    let evidence = JsonValue::pairs(&[("descriptor_sha256", text(descriptor))])?;
    JsonValue::pairs(&[
        ("statistics", JsonValue::Array(stats::statistics(rows)?)),
        (
            "comparisons",
            JsonValue::Array(stats::comparisons_for(
                rows,
                &evidence,
                (expected, reference_engine),
            )?),
        ),
    ])
}
