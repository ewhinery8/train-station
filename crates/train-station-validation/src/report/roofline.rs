//! Closed machine-probe objects on benchmark samples and optional profile calibration.
use crate::ValidationError;
use crate::report::codec::{JsonObject, JsonValue};
use crate::report::fields::{
    arr, closed_required, count, enum_str, expect_bool, get, nonnegative, object_of, text,
};

pub(super) fn probe_object(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(
        object,
        &[
            "core_class",
            "frequency_state",
            "clock_source",
            "dispatch_floor_ns",
            "repeat_variability",
            "noise_rule",
            "bandwidth",
            "peak_fma",
        ],
    )?;
    enum_str(
        get(object, "core_class")?,
        &["unknown", "performance", "efficiency"],
    )?;
    enum_str(get(object, "frequency_state")?, &["pinned", "unpinned"])?;
    text(get(object, "clock_source")?)?;
    nonnegative(get(object, "dispatch_floor_ns")?)?;
    nonnegative(get(object, "repeat_variability")?)?;
    text(get(object, "noise_rule")?)?;

    for item in arr(get(object, "bandwidth")?, 0, 64)? {
        bandwidth_object(object_of(item)?)?;
    }

    for item in arr(get(object, "peak_fma")?, 0, 16)? {
        peak_object(object_of(item)?)?;
    }

    Ok(())
}

fn bandwidth_object(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(
        object,
        &[
            "level",
            "op",
            "bytes_per_second",
            "working_set_bytes",
            "quality",
            "command",
        ],
    )?;
    enum_str(get(object, "level")?, &["L1", "L2", "L3", "DRAM"])?;
    enum_str(
        get(object, "op")?,
        &["read", "write", "copy", "map", "triad"],
    )?;
    nonnegative(get(object, "bytes_per_second")?)?;
    count(get(object, "working_set_bytes")?)?;
    enum_str(get(object, "quality")?, &["measured"])?;
    text(get(object, "command")?).map(|_| ())
}

fn peak_object(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(
        object,
        &["isa", "core_class", "flops_per_second", "quality"],
    )?;
    enum_str(get(object, "isa")?, &["scalar", "sse", "avx2", "avx512"])?;
    enum_str(
        get(object, "core_class")?,
        &["unknown", "performance", "efficiency"],
    )?;
    nonnegative(get(object, "flops_per_second")?)?;
    enum_str(get(object, "quality")?, &["measured"]).map(|_| ())
}

pub(super) fn roofline_object(object: &JsonObject) -> Result<(), ValidationError> {
    closed_required(
        object,
        &[
            "flops",
            "logical_bytes",
            "issued_bytes",
            "modeled_cache_bytes",
            "modeled_dram_bytes",
            "traffic_label",
            "traffic_assumption",
            "arithmetic_intensity",
            "attainable",
            "attainable_unit",
            "achieved_fraction",
            "framework_overhead_ns",
            "scaling_efficiency",
            "oracle_eligibility",
            "oracle_reason",
            "memory_level",
            "bandwidth_known",
            "peak_known",
            "roofline_efficient",
        ],
    )?;
    count(get(object, "flops")?)?;
    count(get(object, "logical_bytes")?)?;
    count(get(object, "issued_bytes")?)?;
    count(get(object, "modeled_cache_bytes")?)?;
    count(get(object, "modeled_dram_bytes")?)?;
    enum_str(get(object, "traffic_label")?, &["estimate", "measured"])?;
    text(get(object, "traffic_assumption")?)?;
    nonnegative(get(object, "arithmetic_intensity")?)?;
    nonnegative(get(object, "attainable")?)?;
    enum_str(
        get(object, "attainable_unit")?,
        &["flops_per_second", "invocations_per_second"],
    )?;
    nonnegative(get(object, "achieved_fraction")?)?;
    nonnegative(get(object, "framework_overhead_ns")?)?;

    match get(object, "scaling_efficiency")? {
        JsonValue::Null => {}
        other => {
            nonnegative(other)?;
        }
    }

    let eligibility = enum_str(
        get(object, "oracle_eligibility")?,
        &["eligible", "ineligible"],
    )?;
    let reason = get(object, "oracle_reason")?;

    if eligibility == "eligible" {
        if !reason.is_null() {
            return Err(super::fields::schema_error(
                "eligible oracle requires a null reason",
            ));
        }
    } else {
        text(reason)?;
    }

    enum_str(
        get(object, "memory_level")?,
        &[
            "dispatch_floor",
            "L1",
            "L2",
            "L3",
            "L3/DRAM transition",
            "DRAM",
        ],
    )?;
    expect_bool(get(object, "bandwidth_known")?)?;
    expect_bool(get(object, "peak_known")?)?;
    expect_bool(get(object, "roofline_efficient")?).map(|_| ())
}
