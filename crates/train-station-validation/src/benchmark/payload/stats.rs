//! Statistics, comparison, roofline, probe and environment objects for the timing payload.

use train_station::runtime::HardwareProfile;

use crate::ValidationError;
use crate::report::JsonValue;

use super::super::Publish;
use super::super::json_util::{block_count, float, number, optional_float, strings, text};
use super::super::probe::{NOISE_RULE, ProbeReport};
use super::super::provenance::Provenance;
use super::super::scopes::{excluded, included};
use super::super::timing::BlockRow;
use super::super::wheel_report::artifact_for_existing;
use super::{BOOTSTRAP_SEED, RESAMPLES};

pub(super) fn statistics(rows: &[BlockRow]) -> Result<Vec<JsonValue>, ValidationError> {
    let mut out = Vec::new();
    let mut seen = Vec::new();
    for row in rows {
        let key = format!("{}|{}", row.case_id, row.scope);

        if seen.contains(&key) {
            continue;
        }

        seen.push(key);
        let samples = super::super::timing::repeat_medians(rows, &row.case_id, &row.scope);

        if samples.is_empty() {
            continue;
        }

        let ids: Vec<JsonValue> = rows
            .iter()
            .filter(|other| other.case_id == row.case_id && other.scope == row.scope)
            .map(|other| JsonValue::String(other.record_id.clone()))
            .collect();

        let (q1, median, q3, lower) =
            super::super::timing::bootstrap(&samples, BOOTSTRAP_SEED, RESAMPLES);
        let upper = super::super::timing::bootstrap_upper(&samples, BOOTSTRAP_SEED, RESAMPLES);

        out.push(JsonValue::pairs(&[
            ("case_id", JsonValue::String(row.case_id.clone())),
            ("engine_id", text("candidate")),
            ("profile_id", text(&row.profile)),
            ("scope_id", JsonValue::String(row.scope.clone())),
            ("metric", text("wall_time")),
            ("unit", text("nanoseconds_per_invocation")),
            ("sample_record_ids", JsonValue::Array(ids)),
            ("process_repeats", number(samples.len() as u64)?),
            ("block_count", number(block_count(rows, row)?)?),
            ("median", float(median)?),
            ("first_quartile", float(q1)?),
            ("third_quartile", float(q3)?),
            (
                "confidence_interval",
                JsonValue::pairs(&[
                    ("level", float(0.95)?),
                    ("lower", float(lower)?),
                    ("upper", float(upper.max(lower))?),
                    (
                        "method",
                        text("deterministic cluster bootstrap over process repeats"),
                    ),
                ])?,
            ),
            ("interval_reason", JsonValue::Null),
            (
                "method",
                JsonValue::String(format!(
                    "median of per-repeat block medians of per-call time; seed {BOOTSTRAP_SEED}; resamples {RESAMPLES}"
                )),
            ),
            ("clock_source", text("std::time::Instant")),
            ("aggregation", text("process_repeats")),
            ("bootstrap_seed", number(BOOTSTRAP_SEED)?),
            ("resample_count", number(u64::from(RESAMPLES))?),
        ])?);
    }

    Ok(out)
}

pub(super) fn comparisons(
    rows: &[BlockRow],
    evidence: &JsonValue,
    expected: (u32, u32),
) -> Result<Vec<JsonValue>, ValidationError> {
    comparisons_for(rows, evidence, (expected, "libtorch"))
}

pub(super) fn comparisons_for(
    rows: &[BlockRow],
    evidence: &JsonValue,
    (expected, reference_engine): ((u32, u32), &str),
) -> Result<Vec<JsonValue>, ValidationError> {
    let mut out = Vec::new();
    let mut seen = Vec::new();
    for row in rows {
        let key = format!("{}|{}", row.case_id, row.scope);

        if seen.contains(&key) {
            continue;
        }

        seen.push(key);

        let group: Vec<&BlockRow> = rows
            .iter()
            .filter(|item| item.case_id == row.case_id && item.scope == row.scope)
            .collect();
        let ratios = super::super::timing::paired_repeat_ratios(&group, expected);
        let speedup = ratios
            .as_ref()
            .map(|samples| super::super::probe::median(samples));
        let eligible = speedup.is_some();

        let interval = if let Some(samples) = ratios.as_ref() {
            let (_, _, _, lower) =
                super::super::timing::bootstrap(samples, BOOTSTRAP_SEED, RESAMPLES);
            let upper = super::super::timing::bootstrap_upper(samples, BOOTSTRAP_SEED, RESAMPLES);
            JsonValue::pairs(&[
                ("level", float(0.95)?),
                ("lower", float(lower)?),
                ("upper", float(upper.max(lower))?),
                (
                    "method",
                    JsonValue::String(format!(
                        "deterministic cluster bootstrap over paired process-repeat speedup ratios; seed {BOOTSTRAP_SEED}; resamples {RESAMPLES}"
                    )),
                ),
            ])?
        } else {
            JsonValue::Null
        };

        let reason = if eligible {
            JsonValue::Null
        } else {
            JsonValue::String(format!(
                "paired comparison requires at least two complete independent repeats with every candidate block passing and every reference block valid; first_reason={}",
                group
                    .iter()
                    .find(|item| item.status != "pass" || !item.speed_eligible)
                    .and_then(|item| item.reason.as_deref())
                    .unwrap_or(&row.speed_reason)
            ))
        };

        out.push(JsonValue::pairs(&[
            ("case_id", JsonValue::String(row.case_id.clone())),
            ("profile_id", text(&row.profile)),
            ("scope_id", JsonValue::String(row.scope.clone())),
            ("metric", text("wall_time")),
            ("candidate_engine", text("candidate")),
            ("reference_engine", text(reference_engine)),
            (
                "eligibility",
                text(if eligible { "eligible" } else { "ineligible" }),
            ),
            ("reason", reason),
            (
                "speedup",
                optional_float(if eligible { speedup } else { None })?,
            ),
            ("confidence_interval", interval),
            ("claim", text(if eligible { "report_only" } else { "none" })),
            ("evidence", evidence.clone()),
        ])?);
    }

    Ok(out)
}

pub(super) fn roofline_object(row: &BlockRow) -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        ("flops", number(row.flops)?),
        ("logical_bytes", number(row.logical_bytes)?),
        ("issued_bytes", number(row.issued_bytes)?),
        ("modeled_cache_bytes", number(row.cache_bytes)?),
        ("modeled_dram_bytes", number(row.dram_bytes)?),
        ("traffic_label", text("estimate")),
        (
            "traffic_assumption",
            JsonValue::String(row.assumption.clone()),
        ),
        ("arithmetic_intensity", float(row.intensity)?),
        ("attainable", float(row.attainable)?),
        (
            "attainable_unit",
            JsonValue::String(row.attainable_unit.clone()),
        ),
        ("achieved_fraction", float(row.fraction)?),
        ("framework_overhead_ns", float(row.overhead_ns)?),
        ("scaling_efficiency", optional_float(row.scaling)?),
        (
            "oracle_eligibility",
            text(if row.oracle_eligible {
                "eligible"
            } else {
                "ineligible"
            }),
        ),
        (
            "oracle_reason",
            if row.oracle_eligible {
                JsonValue::Null
            } else {
                JsonValue::String(row.oracle_reason.clone())
            },
        ),
        ("memory_level", JsonValue::String(row.memory_level.clone())),
        ("bandwidth_known", JsonValue::Bool(row.bandwidth_known)),
        ("peak_known", JsonValue::Bool(row.peak_known)),
        ("roofline_efficient", JsonValue::Bool(row.efficient)),
    ])
}

pub(super) fn probe_object(probe: &ProbeReport) -> Result<JsonValue, ValidationError> {
    let core = train_station::runtime::HardwareProfile::detect()
        .core_class()
        .as_str();

    let mut bandwidth = Vec::new();
    for band in &probe.bandwidth {
        bandwidth.push(JsonValue::pairs(&[
            ("level", JsonValue::String(band.level.to_string())),
            ("op", JsonValue::String(band.op.to_string())),
            ("bytes_per_second", float(band.bytes_per_second)?),
            ("working_set_bytes", number(band.working_set_bytes)?),
            ("quality", text("measured")),
            ("command", JsonValue::String(band.command.clone())),
        ])?);
    }

    let mut peaks = Vec::new();
    for peak in &probe.peaks {
        peaks.push(JsonValue::pairs(&[
            ("isa", JsonValue::String(peak.isa.to_string())),
            ("core_class", text(core)),
            ("flops_per_second", float(peak.flops_per_second)?),
            ("quality", text("measured")),
        ])?);
    }

    JsonValue::pairs(&[
        ("core_class", text(core)),
        ("frequency_state", text("unpinned")),
        ("clock_source", text("std::time::Instant")),
        ("dispatch_floor_ns", float(probe.dispatch_floor_ns)?),
        ("repeat_variability", float(probe.variability)?),
        ("noise_rule", text(NOISE_RULE)),
        ("bandwidth", JsonValue::Array(bandwidth)),
        ("peak_fma", JsonValue::Array(peaks)),
    ])
}

pub(super) fn kernel_measurement(row: &BlockRow) -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        ("name", text("invocation_time")),
        ("value", float(row.kernel_ns)?),
        ("quantity", text("absolute")),
        ("unit", text("nanoseconds")),
        ("source", text("std::time::Instant")),
        ("scope", JsonValue::String(row.scope.clone())),
        ("phase", text("invocation")),
        ("quality", text("exact")),
        ("unavailable_reason", JsonValue::Null),
    ])
}

pub(super) fn measurement(row: &BlockRow) -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        ("name", text("wall_time")),
        ("value", float(row.wall_ns)?),
        ("quantity", text("absolute")),
        ("unit", text("nanoseconds")),
        ("source", text("std::time::Instant")),
        ("scope", JsonValue::String(row.scope.clone())),
        ("phase", text("block")),
        ("quality", text("exact")),
        ("unavailable_reason", JsonValue::Null),
    ])
}

pub(super) fn scope_object(
    name: &str,
    scope: crate::worker::TimingScope,
) -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        ("scope_id", JsonValue::String(name.to_string())),
        ("kind", JsonValue::String(name.to_string())),
        ("included_work", strings(included(scope))),
        ("excluded_work", strings(excluded(scope))),
    ])
}

pub(super) fn environment(
    hardware: &HardwareProfile,
    root: &std::path::Path,
) -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        ("operating_system", text(std::env::consts::OS)),
        ("architecture", text(std::env::consts::ARCH)),
        ("cpu", text(hardware.core_class().as_str())),
        ("devices", JsonValue::Array(vec![text("cpu")])),
        (
            "controls",
            JsonValue::pairs(&[
                (
                    "pinning",
                    JsonValue::String(hardware.pinning().as_str().to_string()),
                ),
                ("frequency_state", text("unpinned")),
                (
                    "logical_processors",
                    number(u64::from(hardware.logical_processor_count()))?,
                ),
            ])?,
        ),
        (
            "details",
            artifact_for_existing(root, ("env", "environment.txt", "txt"))?,
        ),
    ])
}

pub(super) fn engine(
    job: &Publish<'_>,
    spec: (&str, bool),
    provenance: &Provenance,
) -> Result<JsonValue, ValidationError> {
    let (role, release) = spec;
    let root = &job.request.output;

    let version = if role == "reference" {
        &provenance.libtorch_version
    } else {
        "1.0.0"
    };

    let revision = if role == "reference" {
        &provenance.libtorch_revision
    } else {
        &provenance.revision
    };

    let mut fields = vec![
        ("engine_id", JsonValue::String(role.to_string())),
        ("role", JsonValue::String(role.to_string())),
        (
            "name",
            JsonValue::String(if role == "reference" {
                "libtorch".to_string()
            } else {
                "train-station".to_string()
            }),
        ),
        ("version", JsonValue::String(version.to_string())),
        ("mode", text("eager")),
        ("release_build", JsonValue::Bool(release)),
        ("source_revision", JsonValue::String(revision.to_string())),
        (
            "executable",
            artifact_for_existing(
                root,
                (
                    &format!("{role}-exe"),
                    &format!("engines/{role}.txt"),
                    "txt",
                ),
            )?,
        ),
        (
            "build_manifest",
            artifact_for_existing(
                root,
                if role == "reference" {
                    ("libtorch-build", "engines/libtorch-build.txt", "txt")
                } else {
                    ("build", "build.txt", "txt")
                },
            )?,
        ),
        (
            "capabilities",
            artifact_for_existing(root, ("caps", "capabilities.txt", "txt"))?,
        ),
        (
            "linkage_evidence",
            artifact_for_existing(root, ("link", "linkage.txt", "txt"))?,
        ),
        (
            "settings",
            if role == "reference" {
                crate::worker::reference_provenance::settings()?
            } else {
                JsonValue::object(Vec::new())?
            },
        ),
    ];

    if role == "reference" {
        fields.push((
            "reference_distribution",
            super::source_manifest(job)?
                .get("engines")
                .and_then(JsonValue::as_array)
                .expect("source schema")
                .iter()
                .filter_map(JsonValue::as_object)
                .find(|engine| engine.get("role").and_then(JsonValue::as_str) == Some("reference"))
                .and_then(|engine| engine.get("reference_distribution"))
                .cloned()
                .ok_or_else(|| {
                    crate::ValidationError::new(
                        crate::ValidationErrorKind::Setup,
                        "source distribution archive absent",
                    )
                })?,
        ));
    }

    JsonValue::pairs(&fields)
}

pub(super) fn thread_settings(job: &Publish<'_>) -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        ("repeats", number(u64::from(job.budget.repeats()))?),
        ("blocks", number(u64::from(job.budget.blocks()))?),
        ("smoke", JsonValue::Bool(job.budget.smoke())),
        ("ab_order", text("alternating_by_repeat_and_block_parity")),
        ("clock_source", text("std::time::Instant")),
        ("isolation", text("fresh_process_per_repeat")),
        (
            "comparison_criterion",
            text("configured-budget-end-to-end-v1"),
        ),
        (
            "team_observation",
            text("candidate selected admissions; native actual team unobserved"),
        ),
    ])
}

pub(super) fn reference_measurement(
    row: &BlockRow,
    tags: (&str, &str, &str),
    value: JsonValue,
) -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        ("name", text(tags.0)),
        ("value", value),
        ("quantity", text("absolute")),
        ("unit", text(tags.2)),
        (
            "source",
            text(if tags.2 == "count" {
                "LibTorch timing ticket"
            } else {
                "LibTorch worker std::time::Instant"
            }),
        ),
        ("scope", JsonValue::String(row.scope.clone())),
        ("phase", text(tags.1)),
        ("quality", text("exact")),
        ("unavailable_reason", JsonValue::Null),
    ])
}
