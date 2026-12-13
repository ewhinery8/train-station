//! JSON encoders for accuracy rows and exhaustive-mode summaries.

use crate::ValidationError;
use crate::correctness::oracle::types::{AccuracyReport, ExhaustiveReport};
use crate::correctness::oracle::ulp::UlpHistogram;
use crate::report::{JsonNumber, JsonValue};

fn integer(value: i64) -> Result<JsonValue, ValidationError> {
    JsonNumber::integer(value).map(JsonValue::Number)
}

/// JSON object for accuracy fields on a validation_result row.
pub fn accuracy_json(report: &AccuracyReport) -> Result<JsonValue, ValidationError> {
    let hist = match report.ulp_histogram() {
        Some(histogram) => histogram_json(histogram)?,
        None => JsonValue::Null,
    };
    let inv = report.invariance();
    let invariance = JsonValue::pairs(&[
        (
            "status",
            JsonValue::String(inv.status().as_str().to_string()),
        ),
        (
            "canonical_kind",
            JsonValue::String(inv.canonical_kind().as_str().to_string()),
        ),
        ("configs_compared", integer(inv.configs_compared() as i64)?),
        (
            "bitwise_mismatches",
            integer(inv.bitwise_mismatches() as i64)?,
        ),
        (
            "hardware_deferred",
            integer(inv.hardware_deferred() as i64)?,
        ),
        ("ineligible", integer(inv.ineligible() as i64)?),
        (
            "fusion_note",
            JsonValue::String(inv.fusion_note().to_string()),
        ),
        (
            "reason",
            match inv.reason() {
                Some(text) => JsonValue::String(text.to_string()),
                None => JsonValue::Null,
            },
        ),
    ])?;

    JsonValue::pairs(&[
        (
            "status",
            JsonValue::String(report.status().as_str().to_string()),
        ),
        (
            "score_kind",
            JsonValue::String(report.score_kind().as_str().to_string()),
        ),
        (
            "canonical_kind",
            JsonValue::String(report.canonical_kind().as_str().to_string()),
        ),
        (
            "max_ulp",
            match report.max_ulp() {
                Some(max_ulp) => integer(max_ulp as i64)?,
                None => JsonValue::Null,
            },
        ),
        ("ulp_histogram", hist),
        (
            "bound_ratio_max",
            match report.bound_ratio_max() {
                Some(ratio) => JsonValue::Number(JsonNumber::float(ratio.max(0.0))?),
                None => JsonValue::Null,
            },
        ),
        ("invariance", invariance),
        (
            "oracle_disagrees_with_libtorch",
            match report.oracle_disagrees_with_libtorch() {
                Some(disagrees) => JsonValue::Bool(disagrees),
                None => JsonValue::Null,
            },
        ),
        (
            "exactness",
            JsonValue::String(report.exactness().to_string()),
        ),
        (
            "reason",
            match report.reason() {
                Some(text) => JsonValue::String(text.to_string()),
                None => JsonValue::Null,
            },
        ),
    ])
}

fn histogram_json(histogram: UlpHistogram) -> Result<JsonValue, ValidationError> {
    let count = |value: u64| integer(value as i64);
    JsonValue::pairs(&[
        ("exact", count(histogram.exact)?),
        ("one", count(histogram.one)?),
        ("two", count(histogram.two)?),
        ("up_to_four", count(histogram.up_to_four)?),
        ("above_four", count(histogram.above_four)?),
    ])
}

/// JSON for an exhaustive-mode summary artifact.
pub fn exhaustive_json(report: &ExhaustiveReport) -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        ("class_failures", integer(report.class_failures as i64)?),
        ("outside_domain", integer(report.outside_domain as i64)?),
        ("ulp_histogram", histogram_json(report.ulp_histogram())?),
        (
            "operation",
            JsonValue::String(report.operation().to_string()),
        ),
        ("tested_count", integer(report.tested_count() as i64)?),
        ("shard_count", integer(report.shard_count as i64)?),
        ("max_ulp", integer(report.max_ulp() as i64)?),
        (
            "unresolved_oracle",
            integer(report.unresolved_oracle as i64)?,
        ),
        ("complete", JsonValue::Bool(report.complete())),
        (
            "contract_identity",
            JsonValue::String(report.contract_identity.to_string()),
        ),
        ("wall_time_ns", integer(report.wall_time_ns as i64)?),
        ("kernel", JsonValue::String(report.kernel.clone())),
        ("isa", JsonValue::String(report.isa.clone())),
        (
            "bitwise_mismatch_count",
            integer(report.bitwise_mismatch_count as i64)?,
        ),
        ("bitwise_examples", bit_list(&report.bitwise_examples)?),
        ("unresolved_inputs", bit_list(&report.unresolved_inputs)?),
        (
            "inplace_mismatch_count",
            integer(report.inplace_mismatch_count as i64)?,
        ),
        (
            "artifact_sha256",
            JsonValue::String(report.artifact_sha256.clone()),
        ),
    ])
}

fn bit_list(bits: &[u32]) -> Result<JsonValue, ValidationError> {
    let mut values = Vec::with_capacity(bits.len());

    for bits in bits {
        values.push(integer(i64::from(*bits))?);
    }

    Ok(JsonValue::Array(values))
}
