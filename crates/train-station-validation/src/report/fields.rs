//! Shared closed-schema field validators.
use std::collections::HashSet;

use crate::report::codec::{JSON_INTEGER_MAX, JsonObject, JsonValue, identifier_bound, text_bound};
use crate::{ValidationError, ValidationErrorKind};
pub(super) fn artifact(value: &JsonValue, sha_required: bool) -> Result<(), ValidationError> {
    let object = object_of(value)?;
    closed(
        object,
        &[
            "artifact_id",
            "path",
            "format",
            "byte_length",
            "sha256",
            "store_id",
        ],
    )?;
    required(object, &["artifact_id", "path", "format", "byte_length"])?;
    identifier(get(object, "artifact_id")?)?;
    relative_path(get(object, "path")?)?;
    identifier(get(object, "format")?)?;
    count(get(object, "byte_length")?)?;

    let has_store = object.contains("store_id");
    if has_store {
        identifier(get(object, "store_id")?)?;
    }

    if sha_required || has_store || object.contains("sha256") {
        sha256(get(object, "sha256")?)?;
    }

    if has_store && get(object, "sha256").is_err() {
        return Err(schema_error("store_id requires sha256"));
    }

    Ok(())
}

pub(super) fn artifacts(value: &JsonValue) -> Result<usize, ValidationError> {
    let items = arr(value, 0, 4096)?;
    for item in items {
        artifact(item, false)?;
    }

    Ok(items.len())
}

pub(super) fn settings(value: &JsonValue) -> Result<(), ValidationError> {
    let object = object_of(value)?;
    if object.len() > 256 {
        return Err(schema_error("settings exceed maxProperties"));
    }

    for (_key, item) in object.fields() {
        match item {
            JsonValue::Bool(_) | JsonValue::Number(_) => {}
            JsonValue::String(text) if text.chars().count() <= 4096 => {}
            _ => {
                return Err(schema_error(
                    "settings values must be string, number, or boolean",
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn artifact_stores(value: &JsonValue) -> Result<(), ValidationError> {
    for item in arr(value, 0, 64)? {
        let object = object_of(item)?;
        closed_required(object, &["store_id", "location", "read_only"])?;
        identifier(get(object, "store_id")?)?;
        text(get(object, "location")?)?;

        match get(object, "read_only")? {
            JsonValue::Bool(true) => {}
            _ => return Err(schema_error("artifact store read_only must be true")),
        }
    }
    Ok(())
}

pub(super) fn validation_sources(value: &JsonValue) -> Result<(), ValidationError> {
    for item in arr(value, 0, 256)? {
        let object = object_of(item)?;
        closed_required(object, &["run_id", "manifest", "report"])?;
        identifier(get(object, "run_id")?)?;
        artifact(get(object, "manifest")?, true)?;
        artifact(get(object, "report")?, true)?;
    }
    Ok(())
}

pub(super) fn selected_paths(value: &JsonValue) -> Result<(), ValidationError> {
    for item in arr(value, 0, 64)? {
        let object = object_of(item)?;
        closed_required(object, &["engine_id", "path_ids"])?;
        identifier(get(object, "engine_id")?)?;
        identifiers(get(object, "path_ids")?)?;
    }
    Ok(())
}

pub(super) fn record_refs(value: &JsonValue) -> Result<(), ValidationError> {
    let items = arr(value, 1, 65536)?;
    let mut seen = HashSet::new();
    for item in items {
        let object = object_of(item)?;
        closed_required(object, &["run_id", "record_id"])?;
        let run = identifier(get(object, "run_id")?)?;
        let record = identifier(get(object, "record_id")?)?;
        let key = (run, record);

        if !seen.insert(key) {
            return Err(schema_error("validation_references uniqueItems"));
        }
    }
    Ok(())
}

pub(super) fn seed_or_null(value: &JsonValue) -> Result<(), ValidationError> {
    if value.is_null() {
        Ok(())
    } else {
        artifact(value, false)
    }
}

pub(super) fn closed_required(object: &JsonObject, keys: &[&str]) -> Result<(), ValidationError> {
    closed(object, keys)?;
    required(object, keys)
}

pub(super) fn closed(object: &JsonObject, keys: &[&str]) -> Result<(), ValidationError> {
    for (key, _) in object.fields() {
        if !keys.contains(&key.as_str()) {
            return Err(schema_error("unexpected object key"));
        }
    }
    Ok(())
}

pub(super) fn required(object: &JsonObject, keys: &[&str]) -> Result<(), ValidationError> {
    for key in keys {
        if !object.contains(key) {
            return Err(ValidationError::new(
                ValidationErrorKind::Codec,
                format!("missing required field {key}"),
            ));
        }
    }
    Ok(())
}

pub(super) fn get<'a>(
    object: &'a JsonObject,
    name: &str,
) -> Result<&'a JsonValue, ValidationError> {
    object.get(name).ok_or_else(|| {
        ValidationError::new(
            ValidationErrorKind::Codec,
            format!("missing required field {name}"),
        )
    })
}

pub(super) fn object_of(value: &JsonValue) -> Result<&JsonObject, ValidationError> {
    value
        .as_object()
        .ok_or_else(|| schema_error("expected object"))
}

pub(super) fn arr(
    value: &JsonValue,
    min: usize,
    max: usize,
) -> Result<&[JsonValue], ValidationError> {
    let items = value
        .as_array()
        .ok_or_else(|| schema_error("expected array"))?;

    if items.len() < min || items.len() > max {
        return Err(schema_error("array length out of range"));
    }

    Ok(items)
}

pub(super) fn identifier(value: &JsonValue) -> Result<&str, ValidationError> {
    let text = value
        .as_str()
        .ok_or_else(|| schema_error("expected identifier"))?;
    identifier_bound(text)?;
    Ok(text)
}

pub(super) fn text(value: &JsonValue) -> Result<&str, ValidationError> {
    let text = value
        .as_str()
        .ok_or_else(|| schema_error("expected text"))?;
    text_bound(text)?;
    Ok(text)
}

pub(super) fn enum_str<'a>(
    value: &'a JsonValue,
    allowed: &'a [&str],
) -> Result<&'a str, ValidationError> {
    let text = value
        .as_str()
        .ok_or_else(|| schema_error("expected enum string"))?;
    allowed
        .iter()
        .copied()
        .find(|item| *item == text)
        .ok_or_else(|| schema_error("invalid enum value"))
}

pub(super) fn expect_const(value: &JsonValue, expected: &str) -> Result<(), ValidationError> {
    if value.as_str() == Some(expected) {
        Ok(())
    } else {
        Err(schema_error("constant mismatch"))
    }
}

pub(super) fn expect_bool(value: &JsonValue) -> Result<bool, ValidationError> {
    value
        .as_bool()
        .ok_or_else(|| schema_error("expected boolean"))
}

pub(super) fn count(value: &JsonValue) -> Result<i64, ValidationError> {
    integer_in(value, 0, JSON_INTEGER_MAX)
}

pub(super) fn positive_count(value: &JsonValue) -> Result<i64, ValidationError> {
    integer_in(value, 1, JSON_INTEGER_MAX)
}

pub(super) fn integer_in(value: &JsonValue, min: i64, max: i64) -> Result<i64, ValidationError> {
    let number = value
        .as_number()
        .ok_or_else(|| schema_error("expected integer"))?;
    let integer = number
        .as_integer()
        .ok_or_else(|| schema_error("expected integer"))?;

    if integer < min || integer > max {
        return Err(schema_error("integer out of range"));
    }

    Ok(integer)
}

pub(super) fn nonnegative(value: &JsonValue) -> Result<f64, ValidationError> {
    let number = value
        .as_number()
        .ok_or_else(|| schema_error("expected number"))?;
    let float = number.as_float();

    if !float.is_finite() || float < 0.0 {
        return Err(schema_error("expected finite nonnegative number"));
    }

    Ok(float)
}

pub(super) fn extent(value: &JsonValue) -> Result<(), ValidationError> {
    match value {
        JsonValue::Number(_) => count(value).map(|_| ()),
        JsonValue::String(text) if is_u64_decimal(text) => Ok(()),
        _ => Err(schema_error("invalid extent")),
    }
}

pub(super) fn stride_value(value: &JsonValue) -> Result<(), ValidationError> {
    match value {
        JsonValue::Number(number) => {
            let integer = number
                .as_integer()
                .ok_or_else(|| schema_error("invalid stride"))?;

            if !(-JSON_INTEGER_MAX..=JSON_INTEGER_MAX).contains(&integer) {
                return Err(schema_error("stride out of range"));
            }

            Ok(())
        }
        JsonValue::String(text) if is_i64_decimal(text) => Ok(()),
        _ => Err(schema_error("invalid stride")),
    }
}

pub(super) fn identifiers(value: &JsonValue) -> Result<Vec<&str>, ValidationError> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for item in arr(value, 0, 65536)? {
        let text = identifier(item)?;
        if !seen.insert(text) {
            return Err(schema_error("identifiers uniqueItems"));
        }
        out.push(text);
    }

    Ok(out)
}

pub(super) fn strings(value: &JsonValue) -> Result<Vec<&str>, ValidationError> {
    let mut out = Vec::new();
    for item in arr(value, 0, 4096)? {
        out.push(text(item)?);
    }
    Ok(out)
}

pub(super) fn status_reason(status: &str, reason: &JsonValue) -> Result<(), ValidationError> {
    if status == "pass" {
        if reason.is_null() {
            Ok(())
        } else {
            Err(schema_error("pass reason must be null"))
        }
    } else {
        text(reason).map(|_| ())
    }
}

pub(super) fn relative_path(value: &JsonValue) -> Result<(), ValidationError> {
    let text = text(value)?;
    let first = text
        .as_bytes()
        .first()
        .copied()
        .ok_or_else(|| schema_error("empty path"))?;

    if first == b'/' || first == b'\\' {
        return Err(schema_error("artifact path must be relative"));
    }

    Ok(())
}

pub(super) fn sha256(value: &JsonValue) -> Result<(), ValidationError> {
    let text = value
        .as_str()
        .ok_or_else(|| schema_error("expected sha256"))?;
    if text.len() == 64
        && text
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    {
        Ok(())
    } else {
        Err(schema_error("invalid sha256"))
    }
}

pub(super) fn date_time(value: &JsonValue) -> Result<(), ValidationError> {
    let bytes = text(value)?.as_bytes();
    if bytes.len() < 20
        || bytes[4] != b'-'
        || bytes[7] != b'-'
        || !matches!(bytes[10], b'T' | b't')
        || bytes[13] != b':'
        || bytes[16] != b':'
    {
        return Err(schema_error("invalid date-time"));
    }

    let year = decimal(&bytes[..4])?;
    let month = decimal(&bytes[5..7])?;
    let day = decimal(&bytes[8..10])?;
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);

    let days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if leap {
                29
            } else {
                28
            }
        }
        _ => 0,
    };

    if day == 0
        || day > days
        || decimal(&bytes[11..13])? > 23
        || decimal(&bytes[14..16])? > 59
        || decimal(&bytes[17..19])? > 60
    {
        return Err(schema_error("date-time component out of range"));
    }

    let mut zone = 19;
    if bytes[zone] == b'.' {
        zone += 1;
        let start = zone;
        while bytes.get(zone).is_some_and(u8::is_ascii_digit) {
            zone += 1;
        }

        if zone == start {
            return Err(schema_error("empty fractional seconds"));
        }
    }

    let suffix = &bytes[zone..];
    match suffix {
        [b'Z' | b'z'] => Ok(()),
        [b'+' | b'-', _, _, b':', _, _]
            if decimal(&suffix[1..3])? <= 23 && decimal(&suffix[4..6])? <= 59 =>
        {
            Ok(())
        }
        _ => Err(schema_error("invalid date-time offset")),
    }
}

fn decimal(bytes: &[u8]) -> Result<u32, ValidationError> {
    bytes.iter().try_fold(0, |value, byte| {
        if byte.is_ascii_digit() {
            Ok(value * 10 + u32::from(byte - b'0'))
        } else {
            Err(schema_error("invalid date-time digits"))
        }
    })
}

pub(super) fn is_u64_decimal(text: &str) -> bool {
    if text == "0" {
        return true;
    }

    let bytes = text.as_bytes();
    !bytes.is_empty()
        && bytes.first() != Some(&b'0')
        && bytes.len() <= 20
        && bytes.iter().all(|byte| byte.is_ascii_digit())
}

pub(super) fn is_i64_decimal(text: &str) -> bool {
    if text == "0" {
        return true;
    }

    let body = text.strip_prefix('-').unwrap_or(text);
    !body.is_empty()
        && body.as_bytes().first() != Some(&b'0')
        && body.len() <= 19
        && body.bytes().all(|byte| byte.is_ascii_digit())
}

pub(super) fn strip_record(bytes: &[u8]) -> &[u8] {
    bytes.trim_ascii()
}

pub(super) fn schema_error(message: &'static str) -> ValidationError {
    ValidationError::new(ValidationErrorKind::Codec, message)
}
