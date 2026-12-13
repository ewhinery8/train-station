//! Bounded schema-specific JSON reader/writer. Not a general JSON Schema engine.

use std::io::Write;

use crate::ValidationError;
use crate::report::bundle::io_error;
use crate::report::parser::Parser;
use crate::worker::ProtocolLimits;

pub(super) const MAX_IDENTIFIER: usize = 256;
pub(super) const MAX_TEXT: usize = 4096;
/// Largest integer magnitude a JSON reader represents exactly (2^53 - 1).
pub const JSON_INTEGER_MAX: i64 = 9_007_199_254_740_991;
/// Schema version written into every record.
pub const SCHEMA_VERSION: &str = "1.0.0";

/// JSON number with the original lexeme and a finite value.
#[derive(Clone, Debug, PartialEq)]
pub struct JsonNumber {
    pub(super) raw: String,
    pub(super) integer: Option<i64>,
    pub(super) float: f64,
}

impl JsonNumber {
    /// Builds an integer number; a value outside the exact interoperable range is an error.
    pub fn integer(value: i64) -> Result<Self, ValidationError> {
        if !(-JSON_INTEGER_MAX..=JSON_INTEGER_MAX).contains(&value) {
            return Err(ValidationError::codec(
                "JSON integer outside exact interoperable range",
            ));
        }

        Ok(Self {
            raw: value.to_string(),
            integer: Some(value),
            float: value as f64,
        })
    }

    /// Builds a floating-point number; a non-finite value is an error.
    pub fn float(value: f64) -> Result<Self, ValidationError> {
        if !value.is_finite() {
            return Err(ValidationError::codec("JSON numbers must be finite"));
        }

        let integer = if value.fract() == 0.0
            && value >= -JSON_INTEGER_MAX as f64
            && value <= JSON_INTEGER_MAX as f64
        {
            Some(value as i64)
        } else {
            None
        };

        Ok(Self {
            raw: trim_float(value),
            integer,
            float: value,
        })
    }

    /// Returns the number as it is written.
    #[inline]
    pub fn raw(&self) -> &str {
        &self.raw
    }

    /// Returns the integer value when the number is integral and in range.
    #[inline]
    pub const fn as_integer(&self) -> Option<i64> {
        self.integer
    }

    /// Returns the value as `f64`.
    #[inline]
    pub const fn as_float(&self) -> f64 {
        self.float
    }
}

/// Object with unique keys in parse/write order.
#[derive(Clone, Debug, PartialEq)]
pub struct JsonObject {
    fields: Vec<(String, JsonValue)>,
}

impl JsonObject {
    /// Builds an object from ordered fields; a duplicate key is an error.
    pub fn from_fields(fields: Vec<(String, JsonValue)>) -> Result<Self, ValidationError> {
        for index in 0..fields.len() {
            let key = &fields[index].0;
            if fields[..index].iter().any(|(existing, _)| existing == key) {
                return Err(ValidationError::codec("duplicate object key"));
            }
        }

        Ok(Self { fields })
    }

    /// Returns the fields in parse and write order.
    #[inline]
    pub fn fields(&self) -> &[(String, JsonValue)] {
        &self.fields
    }

    /// Returns the value stored under `name`, if present.
    #[inline]
    pub fn get(&self, name: &str) -> Option<&JsonValue> {
        self.fields
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value)
    }

    /// Returns whether a field named `name` exists.
    #[inline]
    pub fn contains(&self, name: &str) -> bool {
        self.fields.iter().any(|(key, _)| key == name)
    }

    /// Returns the number of fields.
    #[inline]
    pub fn len(&self) -> usize {
        self.fields.len()
    }

    /// Returns whether the object has no fields.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }
}

/// Bounded JSON value used by the report codec.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(JsonNumber),
    String(String),
    Array(Vec<JsonValue>),
    Object(JsonObject),
}

impl JsonValue {
    /// Builds an object value from ordered fields; a duplicate key is an error.
    pub fn object(fields: Vec<(String, JsonValue)>) -> Result<Self, ValidationError> {
        Ok(Self::Object(JsonObject::from_fields(fields)?))
    }

    /// Builds an object value from borrowed name and value pairs; a duplicate key is an error.
    pub fn pairs(fields: &[(&str, JsonValue)]) -> Result<Self, ValidationError> {
        Self::object(
            fields
                .iter()
                .map(|(key, value)| ((*key).to_string(), value.clone()))
                .collect(),
        )
    }

    /// Returns whether the value is `Null`.
    #[inline]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Returns the boolean when the value is `Bool`.
    #[inline]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// Returns the text when the value is `String`.
    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    /// Returns the number when the value is `Number`.
    #[inline]
    pub const fn as_number(&self) -> Option<&JsonNumber> {
        match self {
            Self::Number(value) => Some(value),
            _ => None,
        }
    }

    /// Returns the elements when the value is `Array`.
    #[inline]
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(values) => Some(values),
            _ => None,
        }
    }

    /// Returns the object when the value is `Object`.
    #[inline]
    pub const fn as_object(&self) -> Option<&JsonObject> {
        match self {
            Self::Object(object) => Some(object),
            _ => None,
        }
    }
}

/// Parses one JSON value; trailing non-whitespace is an error.
pub fn parse_json(bytes: &[u8]) -> Result<JsonValue, ValidationError> {
    parse_json_with(bytes, ProtocolLimits::DEFAULT)
}

/// Parses one JSON value under `limits`; oversized input or trailing bytes is an error.
pub fn parse_json_with(bytes: &[u8], limits: ProtocolLimits) -> Result<JsonValue, ValidationError> {
    parse_accounted(bytes, limits).map(|(value, _)| value)
}

/// Returns the parser's charged decoded storage alongside the value.
pub(super) fn parse_accounted(
    bytes: &[u8],
    limits: ProtocolLimits,
) -> Result<(JsonValue, usize), ValidationError> {
    if bytes.len() > limits.max_frame() {
        return Err(ValidationError::codec("JSON record exceeds input limit"));
    }

    let mut parser = Parser {
        bytes,
        offset: 0,
        nesting: 0,
        allocated: 0,
        limits,
    };

    let value = parser.parse_value()?;
    parser.skip_ws();

    if parser.offset != parser.bytes.len() {
        return Err(ValidationError::codec("trailing bytes after JSON value"));
    }

    Ok((value, parser.allocated))
}

/// Writes compact JSON with finite numbers and escaped strings.
pub fn write_json(value: &JsonValue, writer: &mut impl Write) -> Result<(), ValidationError> {
    check_json(value)?;
    write_value(value, writer)
}

fn write_value(value: &JsonValue, writer: &mut impl Write) -> Result<(), ValidationError> {
    match value {
        JsonValue::Null => writer.write_all(b"null").map_err(io_error),
        JsonValue::Bool(true) => writer.write_all(b"true").map_err(io_error),
        JsonValue::Bool(false) => writer.write_all(b"false").map_err(io_error),
        JsonValue::Number(number) => writer.write_all(number.raw.as_bytes()).map_err(io_error),
        JsonValue::String(text) => write_string(text, writer),
        JsonValue::Array(items) => write_array(items, writer),
        JsonValue::Object(object) => write_object(object, writer),
    }
}

fn write_array(items: &[JsonValue], writer: &mut impl Write) -> Result<(), ValidationError> {
    writer.write_all(b"[").map_err(io_error)?;

    for (index, item) in items.iter().enumerate() {
        if index > 0 {
            writer.write_all(b",").map_err(io_error)?;
        }

        write_value(item, writer)?;
    }

    writer.write_all(b"]").map_err(io_error)
}

fn write_object(object: &JsonObject, writer: &mut impl Write) -> Result<(), ValidationError> {
    writer.write_all(b"{").map_err(io_error)?;

    for (index, (key, value)) in object.fields().iter().enumerate() {
        if index > 0 {
            writer.write_all(b",").map_err(io_error)?;
        }

        write_string(key, writer)?;
        writer.write_all(b":").map_err(io_error)?;
        write_value(value, writer)?;
    }

    writer.write_all(b"}").map_err(io_error)
}

fn write_string(text: &str, writer: &mut impl Write) -> Result<(), ValidationError> {
    writer.write_all(b"\"").map_err(io_error)?;

    for ch in text.chars() {
        match ch {
            '"' => writer.write_all(b"\\\"").map_err(io_error)?,
            '\\' => writer.write_all(b"\\\\").map_err(io_error)?,
            '\u{0008}' => writer.write_all(b"\\b").map_err(io_error)?,
            '\u{000C}' => writer.write_all(b"\\f").map_err(io_error)?,
            '\n' => writer.write_all(b"\\n").map_err(io_error)?,
            '\r' => writer.write_all(b"\\r").map_err(io_error)?,
            '\t' => writer.write_all(b"\\t").map_err(io_error)?,
            ch if (ch as u32) < 0x20 => {
                write!(writer, "\\u{:04x}", ch as u32).map_err(io_error)?;
            }
            ch => {
                let mut buf = [0u8; 4];
                writer
                    .write_all(ch.encode_utf8(&mut buf).as_bytes())
                    .map_err(io_error)?;
            }
        }
    }

    writer.write_all(b"\"").map_err(io_error)
}

fn trim_float(value: f64) -> String {
    let text = value.to_string();

    if text.len() + 2 > MAX_IDENTIFIER {
        return format!("{value:e}");
    }

    if text.contains('.') || text.contains('e') || text.contains('E') {
        text
    } else {
        format!("{text}.0")
    }
}

pub(super) fn hex_digit(byte: u8) -> Option<u32> {
    match byte {
        b'0'..=b'9' => Some((byte - b'0') as u32),
        b'a'..=b'f' => Some((byte - b'a') as u32 + 10),
        b'A'..=b'F' => Some((byte - b'A') as u32 + 10),
        _ => None,
    }
}

/// Rejects an empty identifier or one longer than the identifier limit.
pub fn identifier_bound(text: &str) -> Result<(), ValidationError> {
    if text.is_empty() || text.chars().count() > MAX_IDENTIFIER {
        return Err(ValidationError::codec("identifier length out of range"));
    }
    Ok(())
}

/// Rejects empty text or text longer than the text limit.
pub fn text_bound(text: &str) -> Result<(), ValidationError> {
    if text.is_empty() || text.chars().count() > MAX_TEXT {
        return Err(ValidationError::codec("text length out of range"));
    }
    Ok(())
}

// Check before recursion, cloning, or writing any part of a caller-built record.
pub(super) fn check_json(value: &JsonValue) -> Result<(), ValidationError> {
    let mut bytes = 0;
    check_value(value, 0, &mut bytes)
}

fn check_value(value: &JsonValue, depth: usize, bytes: &mut usize) -> Result<(), ValidationError> {
    if depth > ProtocolLimits::DEFAULT.max_nesting()
        || (depth == ProtocolLimits::DEFAULT.max_nesting()
            && matches!(value, JsonValue::Array(_) | JsonValue::Object(_)))
    {
        return Err(ValidationError::codec("JSON nesting exceeds limit"));
    }

    let size = match value {
        JsonValue::Null => 4,
        JsonValue::Bool(_) => 5,
        JsonValue::Number(number) => number.raw.len(),
        JsonValue::String(text) => string_size(text)?,
        JsonValue::Array(items) => {
            for item in items {
                check_value(item, depth + 1, bytes)?;
            }
            items.len().saturating_add(2)
        }
        JsonValue::Object(object) => {
            if object.len() > 256 {
                return Err(ValidationError::codec("object exceeds property limit"));
            }

            for (key, item) in object.fields() {
                *bytes = bytes
                    .checked_add(string_size(key)?)
                    .ok_or_else(|| ValidationError::codec("JSON size overflow"))?;
                check_value(item, depth + 1, bytes)?;
            }

            object.len().saturating_mul(2).saturating_add(2)
        }
    };

    *bytes = bytes
        .checked_add(size)
        .ok_or_else(|| ValidationError::codec("JSON size overflow"))?;

    if *bytes > ProtocolLimits::DEFAULT.max_frame() {
        return Err(ValidationError::codec("JSON record exceeds size limit"));
    }

    Ok(())
}

fn string_size(text: &str) -> Result<usize, ValidationError> {
    if text.chars().count() > MAX_TEXT {
        return Err(ValidationError::codec("string exceeds character limit"));
    }

    Ok(2 + text
        .chars()
        .map(|ch| match ch {
            '"' | '\\' | '\n' | '\r' | '\t' | '\u{0008}' | '\u{000c}' => 2,
            ch if (ch as u32) < 0x20 => 6,
            ch => ch.len_utf8(),
        })
        .sum::<usize>())
}
