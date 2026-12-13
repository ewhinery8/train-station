//! Timing run record writer.
//!
//! `wheel_report` is the railroad name for this JSONL writer.

use std::path::Path;

use crate::report::bundle::io_error;
use crate::report::{JsonRecord, JsonValue, RecordHeader, RecordKind, ReportFile};
use crate::worker::file_sha256;
use crate::{ValidationError, ValidationErrorKind};

mod cases;

use cases::calibration_bytes;
pub(super) use cases::case_definition;

use super::Publish;
use super::json_util::number;
use super::payload::{ManifestParts, manifest_payload, sample_payload, summary_payload};
use super::provenance;
use super::timing::BlockRow;

pub(super) fn publish(job: Publish<'_>) -> Result<(), ValidationError> {
    std::fs::create_dir(&job.request.output).map_err(io_error)?;
    let root = &job.request.output;

    eligibility_copy(job.source_dir(), root)?;
    let provenance = provenance::prepare(&job)?;
    let calibration = calibration_bytes(job.probe, job.hardware, job.budget_text())?;
    let configuration = write_artifact(
        root,
        ("configuration", "profile/calibration.json", "json"),
        &calibration,
    )?;
    let execution = write_artifact(
        root,
        ("execution", "execution.txt", "txt"),
        execution_text(job.budget).as_bytes(),
    )?;
    let comparison_evidence = comparison_evidence_text(job.rows);
    let evidence = write_artifact(
        root,
        ("comparison-evidence", "evidence/comparison.txt", "txt"),
        comparison_evidence.as_bytes(),
    )?;
    let ledger = write_artifact(
        root,
        ("ledger", "ledger.txt", "txt"),
        timing_ledger_text(&job).as_bytes(),
    )?;
    let source_ledger =
        artifact_for_existing(root, ("source-ledger", "sources/ledger.txt", "txt"))?;
    let schedule = write_artifact(
        root,
        ("schedule", "schedule.txt", "txt"),
        schedule_text(&job).as_bytes(),
    )?;
    let report_art =
        artifact_for_existing(root, ("source-report", "sources/report.jsonl", "jsonl"))?;
    let manifest_art = write_artifact(
        root,
        ("source-manifest", "sources/manifest.txt", "txt"),
        format!(
            "run_id={}\nsource={}\nsource_report_sha256={}\nsource_ledger_sha256={}\n",
            job.source.run_id,
            job.source_dir().display(),
            file_sha256(&root.join("sources/report.jsonl"))?,
            file_sha256(&root.join("sources/ledger.txt"))?
        )
        .as_bytes(),
    )?;

    let mut file = ReportFile::create(root)?;
    let mut sequence = 0u64;

    write_record(
        &mut file,
        ("manifest-0", sequence, job.request.profile.as_str()),
        (
            RecordKind::RunManifest,
            manifest_payload(ManifestParts {
                job: &job,
                configuration: &configuration,
                schedule: &schedule,
                source_ledger: &source_ledger,
                report_art: &report_art,
                manifest_art: &manifest_art,
                provenance: &provenance,
            })?,
        ),
    )?;
    sequence += 1;

    let mut defined = Vec::new();
    for row in job.rows {
        if defined.contains(&row.case_id) {
            continue;
        }
        defined.push(row.case_id.clone());

        let record_id = format!("case-{}", row.case_id);
        write_record(
            &mut file,
            (record_id.as_str(), sequence, job.request.profile.as_str()),
            (
                RecordKind::CaseDefinition,
                case_definition(
                    (
                        root,
                        job.items
                            .iter()
                            .find(|item| {
                                item.case_id == row.case_id && item.scope.as_str() == row.scope
                            })
                            .expect("scheduled row"),
                    ),
                    row,
                    job.rows,
                )?,
            ),
        )?;
        sequence += 1;
    }

    for row in job.rows {
        let mut references = job
            .source
            .references_for((&row.operation, &row.shape_class), &row.path_ids);

        if references.is_empty() {
            if row.oracle_eligible {
                return Err(ValidationError::new(
                    ValidationErrorKind::Codec,
                    format!(
                        "eligible timed row {} has no case-bound validation record",
                        row.record_id
                    ),
                ));
            }
            references.push(job.source.summary_id.clone());
        }

        write_record(
            &mut file,
            (
                row.record_id.as_str(),
                sequence,
                job.request.profile.as_str(),
            ),
            (
                RecordKind::BenchmarkSample,
                sample_payload(row, (&job.source.run_id, &references), &execution)?,
            ),
        )?;
        sequence += 1;
    }

    write_record(
        &mut file,
        ("summary-0", sequence, job.request.profile.as_str()),
        (
            RecordKind::RunSummary,
            summary_payload(
                job.rows,
                (&evidence, &ledger),
                (
                    (
                        job.expected_blocks(),
                        job.budget.repeats(),
                        job.budget.blocks(),
                    ),
                    job.failure,
                ),
            )?,
        ),
    )?;

    file.finish()
}

fn execution_text(budget: &super::Budget) -> String {
    format!(
        "clock=std::time::Instant\nisolation=fresh_process_per_repeat\nab_order=alternating_by_repeat_and_block_parity\nfence=eval_then_address_span_of_every_output_and_gradient_before_stop\ncalibration=same_scope_blocks_fitted_to_min_block_ns\nstatistic=per_call_block_time\nrepeats={}\nblocks={}\nsmoke={}\nwarmup={}\nmin_block_ns={}\nfmod_churn_iteration_unit=complete_16_65_65537_65_cycle\nfmod_churn_stage_calls_per_cycle=4\nfmod_churn_phase_reset=stage0_for_each_calibration_warmup_block_repeat_capture\nfmod_churn_capture=one_separate_untimed_full_cycle_per_request\nfmod_churn_clock=fresh_runtime_import_reset_nonleaf_update_cast_publication_requested_backward_fence_final_private_import_runtime_retirement\nfmod_churn_reference=native_completed_cycle_clock_when_reference_configured\nfmod_churn_raw_phase_requests=cases/CASE/contract.json\nfmod_churn_corpus=replay/corpus.json\n",
        budget.repeats(),
        budget.blocks(),
        budget.smoke(),
        budget.warmup(),
        budget.min_block_ns()
    )
}

fn schedule_text(job: &Publish<'_>) -> String {
    job.items
        .iter()
        .map(|item| {
            format!(
                "{}:{}:{}:{}",
                item.operation,
                item.class_name,
                item.case_id,
                item.scope.as_str()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn timing_ledger_text(job: &Publish<'_>) -> String {
    let mut body = format!(
        "expected_blocks={}\nobserved_blocks={}\n",
        job.expected_blocks(),
        job.rows.len()
    );

    for row in job.rows {
        body.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            row.record_id,
            row.case_id,
            row.class_name,
            row.scope,
            row.repeat_index,
            row.block_index,
            row.status
        ));
    }

    body
}

pub(super) fn comparison_evidence_text(rows: &[BlockRow]) -> String {
    let mut text = String::from(
        "claim=report_only_for_eligible_rows; none_for_ineligible_rows\ncomparison_criterion=configured-budget-end-to-end-v1; no equal executing-team claim\nprocess_ratio=median(reference_wall_ns/reference_iterations over blocks)/median(candidate_wall_ns/candidate_iterations over blocks)\nspeedup=median(process_ratios); interval=95pct_cluster_bootstrap_over_process_ratios\ncase_id\tscope\tprocess_repeat\tblock\tab_order\tstatus\tcandidate_wall_ns\tcandidate_iterations\treference_wall_ns\treference_iterations\tcandidate_budget\tcandidate_selected_max\tcandidate_uniform_workers\treference_budget\treference_admission\tselected_paths\n",
    );

    for row in rows {
        let reference_wall = row
            .reference_wall_ns
            .map_or_else(|| "null".to_string(), |value| value.to_string());
        let reference_iterations = row
            .reference_iterations
            .map_or_else(|| "null".to_string(), |value| value.to_string());

        text.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{:.0}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            row.case_id,
            row.scope,
            row.repeat_index,
            row.block_index,
            row.ab_order,
            row.status,
            row.wall_ns,
            row.iterations,
            reference_wall,
            reference_iterations,
            row.candidate_budget,
            row.team_size,
            worker_count(row.uniform_workers),
            worker_count(row.reference_budget),
            worker_count(row.reference_admission),
            row.path_ids.join(","),
        ));
    }

    text
}

fn worker_count(count: Option<u32>) -> String {
    count.map_or_else(|| "unknown".into(), |value| value.to_string())
}

fn write_record(
    file: &mut ReportFile,
    identity: (&str, u64, &str),
    body: (RecordKind, JsonValue),
) -> Result<(), ValidationError> {
    let (record_id, sequence, _profile) = identity;
    let (kind, payload) = body;

    let record = JsonRecord::new(
        RecordHeader::new("benchmark", record_id, sequence),
        kind,
        payload,
    );

    file.append(&record).map_err(|error| {
        ValidationError::new(error.kind(), format!("{record_id}: {}", error.message()))
    })
}

pub(super) fn write_artifact(
    root: &Path,
    names: (&str, &str, &str),
    bytes: &[u8],
) -> Result<JsonValue, ValidationError> {
    let (id, relative, format) = names;
    let path = root.join(relative);

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(io_error)?;
    }
    std::fs::write(&path, bytes).map_err(io_error)?;

    artifact_value((id, relative, format), &path)
}

pub(super) fn artifact_for_existing(
    root: &Path,
    names: (&str, &str, &str),
) -> Result<JsonValue, ValidationError> {
    let relative = names.1;
    artifact_value(names, &root.join(relative))
}

fn artifact_value(names: (&str, &str, &str), path: &Path) -> Result<JsonValue, ValidationError> {
    let (id, relative, format) = names;
    let length = path.metadata().map_err(io_error)?.len();

    JsonValue::pairs(&[
        ("artifact_id", JsonValue::String(id.to_string())),
        ("path", JsonValue::String(relative.to_string())),
        ("format", JsonValue::String(format.to_string())),
        ("byte_length", number(length)?),
        ("sha256", JsonValue::String(file_sha256(path)?)),
    ])
}

fn eligibility_copy(source: &Path, root: &Path) -> Result<(), ValidationError> {
    super::eligibility::copy_source(source, &root.join("sources/report.jsonl"))
}

impl Publish<'_> {
    fn expected_blocks(&self) -> u64 {
        self.items
            .iter()
            .map(|item| {
                let blocks = if item.fanout == u32::MAX {
                    std::thread::available_parallelism()
                        .map(|count| count.get() as u64)
                        .unwrap_or(1)
                } else if item.fanout != 0 {
                    u64::from(item.fanout)
                } else if item.scope == crate::worker::TimingScope::ProcessCold {
                    1
                } else {
                    u64::from(self.budget.blocks())
                };
                blocks * u64::from(self.budget.repeats())
            })
            .sum()
    }

    fn source_dir(&self) -> &Path {
        &self.request.validated_run
    }

    fn budget_text(&self) -> String {
        format!(
            "repeats={} blocks={} smoke={}",
            self.budget.repeats(),
            self.budget.blocks(),
            self.budget.smoke()
        )
    }

    pub(super) fn candidate_release(&self) -> bool {
        let text = self.candidate.to_string_lossy();
        text.contains("/release/") && !text.contains("/debug/") && !cfg!(debug_assertions)
    }

    #[inline]
    pub(super) fn reference_present(&self) -> bool {
        self.rows
            .iter()
            .any(|row| row.reference_ns_per_call.is_some())
    }
}

#[cfg(test)]
mod tests;
