//! Measurement, benchmark and summary schemas.
use crate::ValidationError;
use crate::report::codec::{JsonObject, JsonValue};
use crate::report::fields::{
    arr, artifact, artifacts, closed, closed_required, count, date_time, enum_str, expect_const,
    get, identifier, identifiers, nonnegative, object_of, positive_count, record_refs, required,
    schema_error, status_reason, strings, text,
};
use crate::report::validate::STATUS;
pub(super) fn sample_payload(object: &JsonObject) -> Result<(), ValidationError> {
    const REQUIRED: &[&str] = &[
        "case_id",
        "engine_id",
        "profile_id",
        "validation_references",
        "experiment",
        "scope",
        "sample_kind",
        "process_repeat",
        "sample_index",
        "iterations",
        "isolation",
        "status",
        "reason",
        "measurements",
        "execution_evidence",
        "roofline",
    ];

    let mut allowed = REQUIRED.to_vec();
    allowed.push("ab_order");
    closed(object, &allowed)?;
    required(object, REQUIRED)?;
    identifier(get(object, "case_id")?)?;
    identifier(get(object, "engine_id")?)?;
    identifier(get(object, "profile_id")?)?;
    record_refs(get(object, "validation_references")?)?;
    let experiment = enum_str(
        get(object, "experiment")?,
        &["timing", "memory", "transfer"],
    )?;
    let scope = object_of(get(object, "scope")?)?;
    scope_object(scope)?;
    let kind = enum_str(
        get(object, "sample_kind")?,
        &["throughput_block", "single_invocation", "memory_snapshot"],
    )?;
    count(get(object, "process_repeat")?)?;
    count(get(object, "sample_index")?)?;

    if let Some(order) = object.get("ab_order") {
        enum_str(
            order,
            &[
                "candidate_only",
                "candidate_reference",
                "reference_candidate",
            ],
        )?;
    }

    let iterations = positive_count(get(object, "iterations")?)?;
    expect_const(get(object, "isolation")?, "fresh_process_per_repeat")?;
    let status = enum_str(get(object, "status")?, STATUS)?;
    status_reason(status, get(object, "reason")?)?;

    let measurements = arr(get(object, "measurements")?, 0, 4096)?;
    let mut numeric = false;
    for item in measurements {
        let measured = object_of(item)?;
        measurement(measured)?;
        numeric |= measured
            .get("value")
            .and_then(JsonValue::as_number)
            .is_some();
    }

    artifact(get(object, "execution_evidence")?, false)?;
    let roofline = get(object, "roofline")?;
    if !(experiment == "memory" && roofline.is_null()) {
        super::roofline::roofline_object(object_of(roofline)?)?;
    }

    if status == "pass" && (measurements.is_empty() || !numeric) {
        return Err(schema_error("pass sample requires a numeric measurement"));
    }
    if matches!(kind, "single_invocation" | "memory_snapshot") && iterations != 1 {
        return Err(schema_error("iterations must be 1"));
    }

    if experiment == "memory" {
        if kind != "memory_snapshot" {
            return Err(schema_error("memory experiment requires memory_snapshot"));
        }
        enum_str(get(scope, "kind")?, &["memory_lifecycle"]).map(|_| ())
    } else if kind == "memory_snapshot" {
        Err(schema_error("memory_snapshot only for memory experiment"))
    } else {
        Ok(())
    }
}

pub(super) fn summary_payload(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(
        object,
        &[
            "finished_at",
            "completion",
            "status",
            "reason",
            "parity",
            "coverage",
            "statistics",
            "performance_comparisons",
            "artifacts",
        ],
    )?;
    date_time(get(object, "finished_at")?)?;
    let completion = enum_str(get(object, "completion")?, &["complete", "incomplete"])?;
    let status = enum_str(get(object, "status")?, STATUS)?;
    status_reason(status, get(object, "reason")?)?;
    let parity = enum_str(get(object, "parity")?, &["full", "partial", "not_claimed"])?;
    let coverage = object_of(get(object, "coverage")?)?;
    coverage_object(coverage)?;

    for item in arr(get(object, "statistics")?, 0, 65536)? {
        statistic_object(object_of(item)?)?;
    }
    for item in arr(get(object, "performance_comparisons")?, 0, 65536)? {
        performance_object(object_of(item)?)?;
    }
    artifacts(get(object, "artifacts")?)?;

    if completion == "complete" && count(get(coverage, "pending")?)? != 0 {
        return Err(schema_error("complete summary requires pending 0"));
    }
    if status == "pass" && (completion != "complete" || !passing_coverage(coverage)?) {
        return Err(schema_error(
            "pass summary requires complete passing coverage",
        ));
    }
    if parity == "full" && (status != "pass" || !passing_coverage(coverage)?) {
        return Err(schema_error("full parity requires pass coverage"));
    }
    Ok(())
}

pub(super) fn measurement(object: &JsonObject) -> Result<(), ValidationError> {
    closed(
        object,
        &[
            "name",
            "value",
            "quantity",
            "unit",
            "source",
            "scope",
            "phase",
            "quality",
            "unavailable_reason",
            "sampling_interval_nanoseconds",
        ],
    )?;
    required(
        object,
        &[
            "name",
            "value",
            "quantity",
            "unit",
            "source",
            "scope",
            "phase",
            "quality",
            "unavailable_reason",
        ],
    )?;

    identifier(get(object, "name")?)?;
    let value = get(object, "value")?;
    let quantity = enum_str(get(object, "quantity")?, &["absolute", "delta"])?;
    let unit = enum_str(
        get(object, "unit")?,
        &[
            "nanoseconds",
            "bytes",
            "count",
            "ratio",
            "elements_per_second",
            "dimensionless",
        ],
    )?;
    text(get(object, "source")?)?;
    text(get(object, "scope")?)?;
    identifier(get(object, "phase")?)?;
    let quality = enum_str(
        get(object, "quality")?,
        &[
            "exact",
            "resolution_limited",
            "sampled_lower_bound",
            "estimate",
            "unavailable",
        ],
    )?;
    let unavailable = get(object, "unavailable_reason")?;

    match value {
        JsonValue::Null => {
            if quality != "unavailable" {
                return Err(schema_error(
                    "null measurement requires unavailable quality",
                ));
            }

            text(unavailable)?;
        }
        JsonValue::Number(number) => {
            if quality == "unavailable" || !unavailable.is_null() {
                return Err(schema_error(
                    "numeric measurement forbids unavailable reason",
                ));
            }

            if matches!(unit, "bytes" | "count") && number.as_integer().is_none() {
                return Err(schema_error("bytes/count values must be integers"));
            }

            if quantity == "absolute" && number.as_float() < 0.0 {
                return Err(schema_error("absolute measurement must be nonnegative"));
            }
        }
        _ => return Err(schema_error("measurement value must be number or null")),
    }

    if quality == "sampled_lower_bound" || object.contains("sampling_interval_nanoseconds") {
        positive_count(get(object, "sampling_interval_nanoseconds")?)?;
    }
    Ok(())
}

pub(super) fn scope_object(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(
        object,
        &["scope_id", "kind", "included_work", "excluded_work"],
    )?;
    identifier(get(object, "scope_id")?)?;
    enum_str(
        get(object, "kind")?,
        &[
            "graph_build",
            "process_cold",
            "forward_cold",
            "forward_warm",
            "forward_backward",
            "backward_only",
            "retained_backward",
            "kernel_replay",
            "transfer",
            "memory_lifecycle",
        ],
    )?;

    if strings(get(object, "included_work")?)?.is_empty() {
        return Err(schema_error("included_work minItems 1"));
    }
    strings(get(object, "excluded_work")?).map(|_| ())
}

pub(super) fn statistic_object(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(
        object,
        &[
            "case_id",
            "engine_id",
            "profile_id",
            "scope_id",
            "metric",
            "unit",
            "sample_record_ids",
            "process_repeats",
            "block_count",
            "median",
            "first_quartile",
            "third_quartile",
            "confidence_interval",
            "interval_reason",
            "method",
            "clock_source",
            "aggregation",
            "bootstrap_seed",
            "resample_count",
        ],
    )?;
    identifier(get(object, "case_id")?)?;
    identifier(get(object, "engine_id")?)?;
    identifier(get(object, "profile_id")?)?;
    identifier(get(object, "scope_id")?)?;
    identifier(get(object, "metric")?)?;
    enum_str(
        get(object, "unit")?,
        &[
            "nanoseconds_per_invocation",
            "nanoseconds_per_cycle",
            "nanoseconds",
            "bytes",
            "count",
            "elements_per_second",
        ],
    )?;

    if identifiers(get(object, "sample_record_ids")?)?.is_empty() {
        return Err(schema_error("sample_record_ids minItems 1"));
    }

    positive_count(get(object, "process_repeats")?)?;
    positive_count(get(object, "block_count")?)?;
    nonnegative(get(object, "median")?)?;
    nonnegative(get(object, "first_quartile")?)?;
    nonnegative(get(object, "third_quartile")?)?;

    match get(object, "confidence_interval")? {
        JsonValue::Null => text(get(object, "interval_reason")?).map(|_| ()),
        other => {
            if !get(object, "interval_reason")?.is_null() {
                return Err(schema_error(
                    "interval_reason must be null when interval is present",
                ));
            }
            interval_object(object_of(other)?)
        }
    }?;

    text(get(object, "method")?)?;
    expect_const(get(object, "clock_source")?, "std::time::Instant")?;
    expect_const(get(object, "aggregation")?, "process_repeats")?;
    count(get(object, "bootstrap_seed")?)?;
    positive_count(get(object, "resample_count")?).map(|_| ())
}

pub(super) fn performance_object(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(
        object,
        &[
            "case_id",
            "profile_id",
            "scope_id",
            "metric",
            "candidate_engine",
            "reference_engine",
            "eligibility",
            "reason",
            "speedup",
            "confidence_interval",
            "claim",
            "evidence",
        ],
    )?;
    identifier(get(object, "case_id")?)?;
    identifier(get(object, "profile_id")?)?;
    identifier(get(object, "scope_id")?)?;
    enum_str(get(object, "metric")?, &["wall_time", "device_time"])?;
    identifier(get(object, "candidate_engine")?)?;
    identifier(get(object, "reference_engine")?)?;
    let eligibility = enum_str(get(object, "eligibility")?, &["eligible", "ineligible"])?;
    let claim = enum_str(
        get(object, "claim")?,
        &["faster", "slower", "no_clear_change", "report_only", "none"],
    )?;
    let speedup = get(object, "speedup")?;
    let reason = get(object, "reason")?;

    if eligibility == "eligible" {
        if speedup.is_null() || !reason.is_null() || claim == "none" {
            return Err(schema_error(
                "eligible comparison requires speedup and a claim",
            ));
        }

        if nonnegative(speedup)? <= 0.0 {
            return Err(schema_error("speedup exclusiveMinimum 0"));
        }
    } else if !speedup.is_null() || text(reason).is_err() || claim != "none" {
        return Err(schema_error(
            "ineligible comparison requires null speedup, reason, claim none",
        ));
    }

    match get(object, "confidence_interval")? {
        JsonValue::Null => {}
        other => interval_object(object_of(other)?)?,
    }

    if matches!(claim, "faster" | "slower") {
        interval_object(object_of(get(object, "confidence_interval")?)?)?;
    }

    artifact(get(object, "evidence")?, false)
}

pub(super) fn coverage_object(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(
        object,
        &[
            "required",
            "passed",
            "failed",
            "unsupported",
            "skipped",
            "inconclusive",
            "harness_errors",
            "pending",
            "workspace_divergence",
            "allowed_midpoint",
            "allowed_nonsmooth",
            "ledger",
        ],
    )?;

    for key in [
        "required",
        "passed",
        "failed",
        "unsupported",
        "skipped",
        "inconclusive",
        "harness_errors",
        "pending",
        "workspace_divergence",
        "allowed_midpoint",
        "allowed_nonsmooth",
    ] {
        count(get(object, key)?)?;
    }

    artifact(get(object, "ledger")?, false)
}

pub(super) fn passing_coverage(object: &JsonObject) -> Result<bool, ValidationError> {
    Ok(count(get(object, "required")?)? >= 1
        && count(get(object, "failed")?)? == 0
        && count(get(object, "unsupported")?)? == 0
        && count(get(object, "skipped")?)? == 0
        && count(get(object, "inconclusive")?)? == 0
        && count(get(object, "harness_errors")?)? == 0
        && count(get(object, "pending")?)? == 0)
}

pub(super) fn interval_object(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(object, &["level", "lower", "upper", "method"])?;
    let level = nonnegative(get(object, "level")?)?;

    if level <= 0.0 || level >= 1.0 {
        return Err(schema_error("interval level must be exclusive (0, 1)"));
    }

    nonnegative(get(object, "lower")?)?;
    nonnegative(get(object, "upper")?)?;
    text(get(object, "method")?).map(|_| ())
}
