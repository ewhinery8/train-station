//! Small JSON constructors shared by the timing report.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::ValidationError;
use crate::report::{JsonNumber, JsonValue};

use super::timing::BlockRow;

pub(super) fn strings(items: &[&str]) -> JsonValue {
    JsonValue::Array(items.iter().map(|item| text(item)).collect())
}

pub(super) fn text(value: &str) -> JsonValue {
    JsonValue::String(value.to_string())
}

pub(super) fn number(value: u64) -> Result<JsonValue, ValidationError> {
    let integer = i64::try_from(value).unwrap_or(crate::report::JSON_INTEGER_MAX);
    Ok(JsonValue::Number(JsonNumber::integer(
        integer.min(crate::report::JSON_INTEGER_MAX),
    )?))
}

pub(super) fn float(value: f64) -> Result<JsonValue, ValidationError> {
    let finite = if value.is_finite() && value >= 0.0 {
        value
    } else {
        0.0
    };
    Ok(JsonValue::Number(JsonNumber::float(finite)?))
}

pub(super) fn optional_float(value: Option<f64>) -> Result<JsonValue, ValidationError> {
    match value {
        Some(number) if number.is_finite() && number >= 0.0 => float(number),
        Some(number) if number.is_finite() => float(0.0),
        _ => Ok(JsonValue::Null),
    }
}

pub(super) fn reason_value(row: &BlockRow) -> JsonValue {
    match &row.reason {
        Some(reason) if row.status != "pass" => JsonValue::String(reason.clone()),
        _ => JsonValue::Null,
    }
}

pub(super) fn block_count(rows: &[BlockRow], row: &BlockRow) -> Result<u64, ValidationError> {
    let count = rows
        .iter()
        .filter(|other| {
            other.case_id == row.case_id
                && other.scope == row.scope
                && other.repeat_index == row.repeat_index
        })
        .count();
    Ok(count.max(1) as u64)
}

pub(super) fn scope_tag(name: &str) -> u8 {
    match name {
        "process_cold" => 1,
        "forward_cold" => 2,
        "forward_warm" => 3,
        "forward_backward" => 4,
        "backward_only" => 5,
        "retained_backward" => 6,
        _ => 0,
    }
}

pub(super) fn utc_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|item| item.as_secs())
        .unwrap_or(0);
    let days = secs / 86_400;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    let (year, month, day) = civil_ymd(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

pub(super) fn civil_ymd(days: u64) -> (i32, u32, u32) {
    let mut serial = days as i64 + 719_468;
    let era = if serial >= 0 {
        serial
    } else {
        serial - 146_096
    } / 146_097;
    let day_of_era = (serial - era * 146_097) as u64;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    serial = year_of_era as i64 + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = if month_prime < 10 {
        month_prime + 3
    } else {
        month_prime - 9
    };
    if month <= 2 {
        serial += 1;
    }
    (serial as i32, month as u32, day as u32)
}
