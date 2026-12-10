//! JSON payload helpers for V3 correctness reports.

use super::{ComparisonOutcome, ComparisonPolicy};
use crate::correctness::cases::SeedCase;
use crate::report::bundle::io_error;
use crate::report::{JsonNumber, JsonValue};
use crate::worker::PathId;
use crate::{FixtureTensor, StorageBase, ValidationError, ValidationErrorKind};

pub(super) fn comparison_json(
    comparison: Option<&ComparisonOutcome>,
    policy: ComparisonPolicy,
) -> Result<JsonValue, ValidationError> {
    let Some(comparison) = comparison else {
        return Ok(JsonValue::Null);
    };

    let scope = if policy.id() == ComparisonPolicy::BOOL.id() {
        "compared bytes"
    } else {
        "finite value pairs; RMS denominator is finite pair count; matching nonfinite classes checked separately"
    };

    let metrics = if let Some(metrics) = comparison.metrics() {
        vec![
            measurement("max_abs", metrics.max_abs(), scope)?,
            measurement("max_rel", metrics.max_rel(), scope)?,
            measurement("rms", metrics.rms(), scope)?,
        ]
    } else {
        Vec::new()
    };

    JsonValue::pairs(&[
        ("policy_id", JsonValue::String(policy.id().to_string())),
        ("rtol", JsonValue::Number(JsonNumber::float(policy.rtol())?)),
        ("atol", JsonValue::Number(JsonNumber::float(policy.atol())?)),
        (
            "relative_floor",
            JsonValue::Number(JsonNumber::float(policy.relative_floor())?),
        ),
        (
            "nan_policy",
            JsonValue::String(
                match policy.nan_policy() {
                    super::NanPolicy::Reject => "reject",
                    super::NanPolicy::MatchingLocations => "matching_locations",
                }
                .to_string(),
            ),
        ),
        (
            "infinity_policy",
            JsonValue::String(
                match policy.infinity_policy() {
                    super::InfinityPolicy::Reject => "reject",
                    super::InfinityPolicy::MatchingSigns => "matching_signs",
                }
                .to_string(),
            ),
        ),
        (
            "signed_zero_policy",
            JsonValue::String(
                match policy.signed_zero_policy() {
                    super::SignedZeroPolicy::Exact => "exact",
                    super::SignedZeroPolicy::Ignore => "ignore",
                }
                .to_string(),
            ),
        ),
        (
            "unused_gradient_policy",
            JsonValue::String(
                match policy.unused_gradient_policy() {
                    super::UnusedGradientPolicy::Distinguish => "distinguish",
                    super::UnusedGradientPolicy::DeclaredZeroNormalization => {
                        "declared_zero_normalization"
                    }
                }
                .to_string(),
            ),
        ),
        ("metrics", JsonValue::Array(metrics)),
        ("worst_index", JsonValue::Null),
    ])
}

fn measurement(name: &str, value: f64, scope: &str) -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        ("name", JsonValue::String(name.to_string())),
        (
            "value",
            JsonValue::Number(JsonNumber::float(value.max(0.0))?),
        ),
        ("quantity", JsonValue::String("absolute".to_string())),
        ("unit", JsonValue::String("dimensionless".to_string())),
        ("source", JsonValue::String("comparison".to_string())),
        ("scope", JsonValue::String(scope.to_string())),
        ("phase", JsonValue::String("compare".to_string())),
        ("quality", JsonValue::String("exact".to_string())),
        ("unavailable_reason", JsonValue::Null),
    ])
}

pub(super) fn mapping(equivalence: &str, recipe: JsonValue) -> Result<JsonValue, ValidationError> {
    JsonValue::pairs(&[
        ("engine_id", JsonValue::String("libtorch".to_string())),
        ("operation", JsonValue::String("torch.native".to_string())),
        ("overload", JsonValue::String("native@2.14.0".to_string())),
        ("equivalence", JsonValue::String(equivalence.to_string())),
        ("recipe", recipe),
    ])
}

pub(super) fn tensor_json_values(case: &SeedCase) -> Result<Vec<JsonValue>, ValidationError> {
    let mut values = Vec::new();
    for tensor in case.fixture.tensors() {
        let base = case
            .fixture
            .bases()
            .iter()
            .find(|base| base.id() == tensor.base_id())
            .ok_or_else(|| {
                ValidationError::new(
                    ValidationErrorKind::Codec,
                    format!("missing fixture storage base {}", tensor.base_id()),
                )
            })?;

        values.push(tensor_json(tensor, base)?);
    }
    Ok(values)
}

pub(crate) fn tensor_json(
    tensor: &FixtureTensor,
    base: &StorageBase,
) -> Result<JsonValue, ValidationError> {
    let leaf = match tensor.leaf_id() {
        Some(leaf) => JsonValue::String(leaf.to_string()),
        None => JsonValue::Null,
    };

    let mut shape = Vec::new();
    for dim in tensor.shape() {
        shape.push(JsonValue::Number(JsonNumber::integer(
            i64::try_from(*dim).map_err(|error| io_error(std::io::Error::other(error)))?,
        )?));
    }

    let mut strides = Vec::new();
    for stride in tensor.byte_strides() {
        strides.push(JsonValue::Number(JsonNumber::integer(
            i64::try_from(*stride).map_err(|error| io_error(std::io::Error::other(error)))?,
        )?));
    }

    JsonValue::pairs(&[
        ("name", JsonValue::String(tensor.name().to_string())),
        ("shape", JsonValue::Array(shape)),
        ("dtype", JsonValue::String(base.dtype().to_string())),
        ("device", JsonValue::String(base.device().to_string())),
        ("base_id", JsonValue::String(tensor.base_id().to_string())),
        (
            "byte_offset",
            JsonValue::Number(JsonNumber::integer(
                i64::try_from(tensor.byte_offset())
                    .map_err(|error| io_error(std::io::Error::other(error)))?,
            )?),
        ),
        ("byte_strides", JsonValue::Array(strides)),
        ("leaf_id", leaf),
        (
            "view_recipe",
            JsonValue::String(tensor.view_recipe().identifier()?),
        ),
    ])
}

pub(super) fn unique_path_ids(paths: &[PathId]) -> Vec<JsonValue> {
    let mut ids = Vec::new();
    for path in paths {
        let id = path.identifier();
        if !ids.iter().any(|existing| existing == &id) {
            ids.push(id);
        }
    }

    ids.into_iter().map(JsonValue::String).collect()
}

#[cfg(test)]
mod tests;
