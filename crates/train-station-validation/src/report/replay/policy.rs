//! Stored comparison policy recognition for replay.

use crate::ValidationError;
use crate::correctness::ComparisonPolicy;
use crate::report::bundle::string;
use crate::report::fields::{get, schema_error};
use crate::report::{JsonObject, JsonValue};

pub(super) fn policy(check: &JsonObject) -> Result<ComparisonPolicy, ValidationError> {
    use crate::correctness::{InfinityPolicy, NanPolicy, SignedZeroPolicy, UnusedGradientPolicy};
    let Some(stored) = get(check, "comparison")?.as_object() else {
        return Ok(ComparisonPolicy::F32);
    };

    let choices = [
        ComparisonPolicy::F32,
        ComparisonPolicy::F32_IEEE,
        ComparisonPolicy::F32_NUMERICAL,
        ComparisonPolicy::F64_EXACT,
        ComparisonPolicy::F64_REDUCTION,
        ComparisonPolicy::BOOL,
        ComparisonPolicy::I64,
    ];

    for policy in choices {
        if string(stored, "policy_id")? != policy.id() {
            continue;
        }

        let numbers = [
            ("rtol", policy.rtol()),
            ("atol", policy.atol()),
            ("relative_floor", policy.relative_floor()),
        ];

        let flags = [
            (
                "nan_policy",
                if policy.nan_policy() == NanPolicy::Reject {
                    "reject"
                } else {
                    "matching_locations"
                },
            ),
            (
                "infinity_policy",
                if policy.infinity_policy() == InfinityPolicy::Reject {
                    "reject"
                } else {
                    "matching_signs"
                },
            ),
            (
                "signed_zero_policy",
                if policy.signed_zero_policy() == SignedZeroPolicy::Exact {
                    "exact"
                } else {
                    "ignore"
                },
            ),
            (
                "unused_gradient_policy",
                if policy.unused_gradient_policy() == UnusedGradientPolicy::Distinguish {
                    "distinguish"
                } else {
                    "declared_zero_normalization"
                },
            ),
        ];

        if numbers.iter().all(|(key, expected)| {
            stored
                .get(key)
                .and_then(JsonValue::as_number)
                .is_some_and(|number| number.as_float().to_bits() == expected.to_bits())
        }) && flags
            .iter()
            .all(|(key, value)| stored.get(key).and_then(JsonValue::as_str) == Some(value))
        {
            return Ok(policy);
        }
    }

    Err(schema_error("stored comparison policy is incompatible"))
}
