use super::{JsonValue, ValidationError};
use crate::correctness::CoverageCounts;
use crate::report::JsonNumber;

impl super::ReportWriter {
    pub(super) fn replay_command(&self, case: &str, check: &str) -> String {
        let Some(reference) = &self.provenance.reference else {
            return "unavailable: reference executable was not captured".into();
        };

        let quote = |value: &str| format!("'{}'", value.replace('\'', "'\\''"));
        let root = self.artifacts.root();

        format!(
            "train-station-validate replay --run {} --case {} --check {} --candidate {} --reference {} --output {}",
            quote(&root.to_string_lossy()),
            quote(case),
            quote(check),
            quote(&self.provenance.candidate.to_string_lossy()),
            quote(&reference.to_string_lossy()),
            quote(&root.join(format!("replay-{check}")).to_string_lossy()),
        )
    }
}

pub(super) fn coverage_json(
    coverage: CoverageCounts,
    ledger: JsonValue,
) -> Result<JsonValue, ValidationError> {
    let count = |value: u64| JsonNumber::integer(value as i64);
    JsonValue::pairs(&[
        ("required", JsonValue::Number(count(coverage.required())?)),
        ("passed", JsonValue::Number(count(coverage.passed())?)),
        ("failed", JsonValue::Number(count(coverage.failed())?)),
        (
            "unsupported",
            JsonValue::Number(count(coverage.unsupported())?),
        ),
        ("skipped", JsonValue::Number(count(coverage.skipped())?)),
        (
            "inconclusive",
            JsonValue::Number(count(coverage.inconclusive())?),
        ),
        (
            "harness_errors",
            JsonValue::Number(count(coverage.harness_errors())?),
        ),
        ("pending", JsonValue::Number(count(coverage.pending())?)),
        (
            "workspace_divergence",
            JsonValue::Number(count(coverage.workspace_divergence())?),
        ),
        (
            "allowed_midpoint",
            JsonValue::Number(count(coverage.allowed_midpoint())?),
        ),
        (
            "allowed_nonsmooth",
            JsonValue::Number(count(coverage.allowed_nonsmooth())?),
        ),
        ("ledger", ledger),
    ])
}

pub(super) fn threads_settings() -> Result<JsonValue, ValidationError> {
    let profile = train_station::runtime::HardwareProfile::detect();
    let quota = profile.quota();

    let physical = match profile.physical_core_count() {
        Some(count) => JsonValue::Number(JsonNumber::integer(i64::from(count))?),
        None => JsonValue::String("unknown".to_string()),
    };

    let quota_value = if quota.provenance() == train_station::runtime::FactProvenance::Unknown {
        JsonValue::String("unknown".to_string())
    } else if quota.is_unlimited() {
        JsonValue::String("max".to_string())
    } else if let Some(max) = quota.max_micros() {
        JsonValue::Number(JsonNumber::integer(i64::try_from(max).unwrap_or(i64::MAX))?)
    } else {
        JsonValue::String("unknown".to_string())
    };

    JsonValue::pairs(&[
        ("allowed_cpus", JsonValue::String(profile.diagnostic_cpus())),
        (
            "logical_processors",
            JsonValue::Number(JsonNumber::integer(i64::from(
                profile.logical_processor_count(),
            ))?),
        ),
        ("physical_cores", physical),
        (
            "pinning",
            JsonValue::String(profile.pinning().as_str().to_string()),
        ),
        (
            "pinning_provenance",
            JsonValue::String(profile.pinning_provenance().as_str().to_string()),
        ),
        ("quota", quota_value),
        ("cpu_ids_known", JsonValue::Bool(profile.cpu_ids_known())),
    ])
}

pub(super) fn accuracy_fields(
    accuracy: Option<&super::super::oracle::AccuracyReport>,
) -> Result<(JsonValue, JsonValue, JsonValue, JsonValue, JsonValue), ValidationError> {
    let Some(report) = accuracy else {
        return Ok((
            JsonValue::Null,
            JsonValue::Null,
            JsonValue::Null,
            JsonValue::Null,
            JsonValue::Null,
        ));
    };

    let obj = super::super::oracle::accuracy_json(report)?;
    let JsonValue::Object(map) = obj else {
        return Ok((
            JsonValue::Null,
            JsonValue::Null,
            JsonValue::Null,
            JsonValue::Null,
            JsonValue::Null,
        ));
    };

    Ok((
        map.get("max_ulp").cloned().unwrap_or(JsonValue::Null),
        map.get("ulp_histogram").cloned().unwrap_or(JsonValue::Null),
        map.get("bound_ratio_max")
            .cloned()
            .unwrap_or(JsonValue::Null),
        map.get("invariance").cloned().unwrap_or(JsonValue::Null),
        map.get("oracle_disagrees_with_libtorch")
            .cloned()
            .unwrap_or(JsonValue::Null),
    ))
}
