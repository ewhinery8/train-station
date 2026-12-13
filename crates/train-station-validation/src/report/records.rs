//! Manifest, case and correctness-result schemas.
use crate::ValidationError;
use crate::report::codec::{JsonObject, JsonValue};
use crate::report::fields::{
    arr, artifact, artifact_stores, artifacts, closed, closed_required, count, date_time, enum_str,
    expect_bool, extent, get, identifier, identifiers, nonnegative, object_of, required,
    schema_error, seed_or_null, selected_paths, settings, status_reason, stride_value, strings,
    text, validation_sources,
};
use crate::report::outcomes::measurement;
use crate::report::validate::{CHECKS, STATUS};
pub(super) fn manifest(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(
        object,
        &[
            "created_at",
            "design_revision",
            "protocol_version",
            "fixture_format_version",
            "controller",
            "hardware_id",
            "environment",
            "engines",
            "profiles",
            "correctness_ledger",
            "benchmark_schedule",
            "doctor_evidence",
            "artifact_stores",
            "validation_sources",
        ],
    )?;
    date_time(get(object, "created_at")?)?;
    identifier(get(object, "design_revision")?)?;
    identifier(get(object, "protocol_version")?)?;
    identifier(get(object, "fixture_format_version")?)?;
    artifact(get(object, "controller")?, false)?;
    identifier(get(object, "hardware_id")?)?;
    environment(object_of(get(object, "environment")?)?)?;

    let engines = arr(get(object, "engines")?, 2, 64)?;
    let mut candidate = false;
    let mut reference = false;
    for engine in engines {
        match engine_object(object_of(engine)?)? {
            "candidate" => candidate = true,
            _ => reference = true,
        }
    }

    if !candidate || !reference {
        return Err(schema_error(
            "manifest requires candidate and reference engines",
        ));
    }

    for profile in arr(get(object, "profiles")?, 1, 256)? {
        profile_object(object_of(profile)?)?;
    }

    artifact(get(object, "correctness_ledger")?, false)?;
    artifact(get(object, "benchmark_schedule")?, false)?;
    artifact(get(object, "doctor_evidence")?, false)?;
    artifact_stores(get(object, "artifact_stores")?)?;
    validation_sources(get(object, "validation_sources")?)
}

pub(super) fn environment(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(
        object,
        &[
            "operating_system",
            "architecture",
            "cpu",
            "devices",
            "controls",
            "details",
        ],
    )?;
    text(get(object, "operating_system")?)?;
    identifier(get(object, "architecture")?)?;
    text(get(object, "cpu")?)?;
    strings(get(object, "devices")?)?;
    settings(get(object, "controls")?)?;
    artifact(get(object, "details")?, false)
}

pub(super) fn engine_object(object: &JsonObject) -> Result<&str, ValidationError> {
    closed(
        object,
        &[
            "engine_id",
            "role",
            "name",
            "version",
            "mode",
            "release_build",
            "source_revision",
            "executable",
            "build_manifest",
            "capabilities",
            "linkage_evidence",
            "settings",
            "reference_distribution",
        ],
    )?;
    required(
        object,
        &[
            "engine_id",
            "role",
            "name",
            "version",
            "mode",
            "release_build",
            "source_revision",
            "executable",
            "build_manifest",
            "capabilities",
            "linkage_evidence",
            "settings",
        ],
    )?;
    identifier(get(object, "engine_id")?)?;
    let role = enum_str(get(object, "role")?, &["candidate", "reference"])?;
    identifier(get(object, "name")?)?;
    identifier(get(object, "version")?)?;
    identifier(get(object, "mode")?)?;
    expect_bool(get(object, "release_build")?)?;
    text(get(object, "source_revision")?)?;
    artifact(get(object, "executable")?, false)?;
    artifact(get(object, "build_manifest")?, false)?;
    artifact(get(object, "capabilities")?, false)?;
    artifact(get(object, "linkage_evidence")?, false)?;
    settings(get(object, "settings")?)?;

    if role == "reference" || object.contains("reference_distribution") {
        artifact(get(object, "reference_distribution")?, true)?;
    }

    Ok(role)
}

pub(super) fn profile_object(object: &JsonObject) -> Result<(), ValidationError> {
    closed(
        object,
        &[
            "profile_id",
            "math_mode",
            "precision",
            "gradient_mode",
            "threads",
            "configuration",
            "comparison_policy",
            "sampling_policy",
            "performance_policy",
            "d7",
        ],
    )?;
    required(
        object,
        &[
            "profile_id",
            "math_mode",
            "precision",
            "gradient_mode",
            "threads",
            "configuration",
            "comparison_policy",
            "sampling_policy",
            "performance_policy",
        ],
    )?;
    identifier(get(object, "profile_id")?)?;
    identifier(get(object, "math_mode")?)?;
    text(get(object, "precision")?)?;
    enum_str(
        get(object, "gradient_mode")?,
        &["no_grad", "recorded", "inference_mode", "scenario_defined"],
    )?;
    settings(get(object, "threads")?)?;
    artifact(get(object, "configuration")?, false)?;
    artifact(get(object, "comparison_policy")?, false)?;
    artifact(get(object, "sampling_policy")?, false)?;
    enum_str(
        get(object, "performance_policy")?,
        &["report_only", "hardware_gate"],
    )?;

    if object.contains("d7") {
        super::roofline::probe_object(object_of(get(object, "d7")?)?)?;
    }

    Ok(())
}

pub(super) fn case_payload(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(
        object,
        &[
            "case_id",
            "operation",
            "semantic_version",
            "profile_id",
            "contract",
            "fixture",
            "attributes",
            "inputs",
            "output_count",
            "gradient_inputs",
            "seed_fixture",
            "derivative_order",
            "scenario",
            "obligation_ids",
            "required_checks",
            "mappings",
            "replay",
        ],
    )?;
    identifier(get(object, "case_id")?)?;
    identifier(get(object, "operation")?)?;
    identifier(get(object, "semantic_version")?)?;
    identifier(get(object, "profile_id")?)?;
    artifact(get(object, "contract")?, false)?;
    artifact(get(object, "fixture")?, false)?;
    artifact(get(object, "attributes")?, false)?;

    for input in arr(get(object, "inputs")?, 0, 4096)? {
        tensor_object(object_of(input)?)?;
    }

    let derivative = count(get(object, "derivative_order")?)?;
    count(get(object, "output_count")?)?;
    let grads = identifiers(get(object, "gradient_inputs")?)?;
    seed_or_null(get(object, "seed_fixture")?)?;
    identifier(get(object, "scenario")?)?;

    if identifiers(get(object, "obligation_ids")?)?.is_empty()
        || identifiers(get(object, "required_checks")?)?.is_empty()
    {
        return Err(schema_error(
            "obligation_ids and required_checks minItems 1",
        ));
    }

    let mappings = arr(get(object, "mappings")?, 1, 64)?;
    for mapping in mappings {
        mapping_object(object_of(mapping)?)?;
    }

    text(get(object, "replay")?)?;

    if derivative >= 1 {
        artifact(get(object, "seed_fixture")?, false)?;
        if grads.is_empty() {
            return Err(schema_error(
                "gradient_inputs required when derivative_order >= 1",
            ));
        }
    }

    Ok(())
}

pub(super) fn tensor_object(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(
        object,
        &[
            "name",
            "shape",
            "dtype",
            "device",
            "base_id",
            "byte_offset",
            "byte_strides",
            "leaf_id",
            "view_recipe",
        ],
    )?;
    identifier(get(object, "name")?)?;

    for dim in arr(get(object, "shape")?, 0, 4096)? {
        extent(dim)?;
    }

    identifier(get(object, "dtype")?)?;
    identifier(get(object, "device")?)?;
    identifier(get(object, "base_id")?)?;
    extent(get(object, "byte_offset")?)?;

    for stride in arr(get(object, "byte_strides")?, 0, 4096)? {
        stride_value(stride)?;
    }

    match get(object, "leaf_id")? {
        JsonValue::Null => {}
        other => identifier(other).map(|_| ())?,
    }

    identifier(get(object, "view_recipe")?).map(|_| ())
}

pub(super) fn mapping_object(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(
        object,
        &[
            "engine_id",
            "operation",
            "overload",
            "equivalence",
            "recipe",
        ],
    )?;
    identifier(get(object, "engine_id")?)?;
    text(get(object, "operation")?)?;
    text(get(object, "overload")?)?;
    enum_str(
        get(object, "equivalence")?,
        &[
            "direct",
            "functional",
            "normalized",
            "native_contract_only",
            "workspace_divergence",
        ],
    )?;
    artifact(get(object, "recipe")?, false)
}

pub(super) fn validation_payload(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(
        object,
        &[
            "case_id",
            "check_id",
            "check_kind",
            "targets",
            "engine_ids",
            "status",
            "reason",
            "comparison",
            "selected_paths",
            "evidence",
            "replay",
            "max_ulp",
            "ulp_histogram",
            "bound_ratio_max",
            "invariance",
            "oracle_disagrees_with_libtorch",
        ],
    )?;
    identifier(get(object, "case_id")?)?;
    identifier(get(object, "check_id")?)?;
    enum_str(get(object, "check_kind")?, CHECKS)?;
    identifiers(get(object, "targets")?)?;
    if identifiers(get(object, "engine_ids")?)?.is_empty() {
        return Err(schema_error("engine_ids minItems 1"));
    }

    let status = enum_str(get(object, "status")?, STATUS)?;
    status_reason(status, get(object, "reason")?)?;

    match get(object, "comparison")? {
        JsonValue::Null => {}
        other => comparison_object(object_of(other)?)?,
    }
    selected_paths(get(object, "selected_paths")?)?;

    if status == "pass" && artifacts(get(object, "evidence")?)? == 0 {
        return Err(schema_error("pass requires evidence"));
    }

    artifacts(get(object, "evidence")?)?;
    text(get(object, "replay")?)?;
    accuracy_fields(object)?;
    Ok(())
}

fn accuracy_fields(object: &JsonObject) -> Result<(), ValidationError> {
    match get(object, "max_ulp")? {
        JsonValue::Null => {}
        other => {
            count(other)?;
        }
    }

    match get(object, "ulp_histogram")? {
        JsonValue::Null => {}
        other => ulp_histogram_object(object_of(other)?)?,
    }

    match get(object, "bound_ratio_max")? {
        JsonValue::Null => {}
        other => {
            nonnegative(other)?;
        }
    }

    match get(object, "invariance")? {
        JsonValue::Null => {}
        other => invariance_object(object_of(other)?)?,
    }

    match get(object, "oracle_disagrees_with_libtorch")? {
        JsonValue::Null | JsonValue::Bool(_) => Ok(()),
        _ => Err(schema_error(
            "oracle_disagrees_with_libtorch must be bool or null",
        )),
    }
}

fn ulp_histogram_object(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(object, &["exact", "one", "two", "up_to_four", "above_four"])?;
    count(get(object, "exact")?)?;
    count(get(object, "one")?)?;
    count(get(object, "two")?)?;
    count(get(object, "up_to_four")?)?;
    count(get(object, "above_four")?).map(|_| ())
}

fn invariance_object(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(
        object,
        &[
            "status",
            "canonical_kind",
            "configs_compared",
            "bitwise_mismatches",
            "hardware_deferred",
            "ineligible",
            "fusion_note",
            "reason",
        ],
    )?;
    enum_str(get(object, "status")?, STATUS)?;
    enum_str(
        get(object, "canonical_kind")?,
        &["canonical", "non_canonical_pending_84"],
    )?;
    count(get(object, "configs_compared")?)?;
    count(get(object, "bitwise_mismatches")?)?;
    count(get(object, "hardware_deferred")?)?;
    count(get(object, "ineligible")?)?;
    text(get(object, "fusion_note")?)?;

    match get(object, "reason")? {
        JsonValue::Null => Ok(()),
        other => text(other).map(|_| ()),
    }
}

pub(super) fn comparison_object(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(
        object,
        &[
            "policy_id",
            "rtol",
            "atol",
            "relative_floor",
            "nan_policy",
            "infinity_policy",
            "signed_zero_policy",
            "unused_gradient_policy",
            "metrics",
            "worst_index",
        ],
    )?;
    identifier(get(object, "policy_id")?)?;
    nonnegative(get(object, "rtol")?)?;
    nonnegative(get(object, "atol")?)?;

    if nonnegative(get(object, "relative_floor")?)? <= 0.0 {
        return Err(schema_error("relative_floor exclusiveMinimum 0"));
    }

    enum_str(
        get(object, "nan_policy")?,
        &["reject", "matching_locations"],
    )?;
    enum_str(
        get(object, "infinity_policy")?,
        &["reject", "matching_signs"],
    )?;
    enum_str(get(object, "signed_zero_policy")?, &["exact", "ignore"])?;
    enum_str(
        get(object, "unused_gradient_policy")?,
        &["distinguish", "declared_zero_normalization"],
    )?;

    for metric in arr(get(object, "metrics")?, 0, 4096)? {
        measurement(object_of(metric)?)?;
    }

    match get(object, "worst_index")? {
        JsonValue::Null => Ok(()),
        JsonValue::Array(items) if items.len() <= 4096 => {
            for item in items {
                count(item)?;
            }
            Ok(())
        }
        _ => Err(schema_error("worst_index must be array or null")),
    }
}
