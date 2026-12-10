//! Owned JSON values independent of the persistence reader and writer.
use std::collections::BTreeMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::{Index, IndexMut};
use std::str::FromStr;

use crate::io::IoError;

/// Object members in ascending UTF-8 key order. Inserting an existing key replaces its value.
pub type JsonObject = BTreeMap<String, JsonValue>;

/// A validated RFC 8259 number. Equality and hashing compare the exact lexeme:
/// `1`, `1.0`, and `1e0` are distinct. Conversions are cached at construction.
#[derive(Clone, Debug)]
pub struct JsonNumber {
    lexeme: String,
    integer: Integer,
    float: f64,
}

impl JsonNumber {
    /// Accepts one number without surrounding whitespace, preserving its spelling.
    /// Magnitude and precision are unrestricted; a finite binary64 conversion is optional.
    pub fn try_new(lexeme: String) -> Result<Self, IoError> {
        validate_number(&lexeme)?;
        Ok(Self::validated(lexeme))
    }

    /// Uses Rust's shortest round-tripping decimal, preserving negative zero.
    /// Non-finite values have no JSON number representation.
    pub fn from_f64(value: f64) -> Option<Self> {
        value
            .is_finite()
            .then(|| Self::validated(format!("{value:?}")))
    }

    #[inline]
    /// Exact validated number lexeme retained at construction.
    pub const fn as_str(&self) -> &str {
        self.lexeme.as_str()
    }

    /// Exact integer conversion. Fraction and exponent forms return `None`.
    #[inline]
    pub const fn as_i64(&self) -> Option<i64> {
        match self.integer {
            Integer::Negative(value) => Some(value),
            Integer::Nonnegative(value) if value <= i64::MAX as u64 => Some(value as i64),
            _ => None,
        }
    }

    /// Exact unsigned integer conversion. A leading minus, fraction, or exponent returns `None`.
    #[inline]
    pub const fn as_u64(&self) -> Option<u64> {
        match self.integer {
            Integer::Nonnegative(value) => Some(value),
            _ => None,
        }
    }

    /// Nearest-even binary64 conversion, including signed underflow to zero.
    /// Returns `None` if rounding overflows to infinity; the lexeme is still retained.
    #[inline]
    pub const fn as_f64(&self) -> Option<f64> {
        if self.float.is_finite() {
            Some(self.float)
        } else {
            None
        }
    }

    fn validated(lexeme: String) -> Self {
        let integer = if lexeme.starts_with('-') {
            lexeme.parse().map(Integer::Negative)
        } else {
            lexeme.parse().map(Integer::Nonnegative)
        }
        .unwrap_or(Integer::Other);
        let float = lexeme.parse().expect("validated JSON number parses as f64");

        Self {
            lexeme,
            integer,
            float,
        }
    }
}

impl FromStr for JsonNumber {
    type Err = IoError;

    fn from_str(lexeme: &str) -> Result<Self, Self::Err> {
        validate_number(lexeme)?;
        Ok(Self::validated(lexeme.to_owned()))
    }
}

impl TryFrom<String> for JsonNumber {
    type Error = IoError;

    fn try_from(lexeme: String) -> Result<Self, Self::Error> {
        Self::try_new(lexeme)
    }
}

impl TryFrom<f64> for JsonNumber {
    type Error = IoError;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::from_f64(value).ok_or_else(|| IoError::malformed("JSON numbers must be finite"))
    }
}

impl AsRef<str> for JsonNumber {
    #[inline]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for JsonNumber {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.lexeme)
    }
}

impl PartialEq for JsonNumber {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.lexeme == other.lexeme
    }
}

impl Eq for JsonNumber {}

impl Hash for JsonNumber {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.lexeme.hash(state);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Integer {
    Negative(i64),
    Nonnegative(u64),
    Other,
}

/// Owned JSON document data. Objects compare independently of insertion order;
/// arrays compare in order, and numbers compare their lexemes.
#[derive(Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum JsonValue {
    #[default]
    /// JSON null.
    Null,
    /// JSON Boolean.
    Bool(bool),
    /// Validated number retaining its exact lexeme.
    Number(JsonNumber),
    /// Decoded UTF-8 string.
    String(String),
    /// Ordered sequence of JSON values.
    Array(Vec<JsonValue>),
    /// Members stored in ascending UTF-8 key order.
    Object(JsonObject),
}

impl JsonValue {
    /// Reads one complete JSON value under the document, metadata and nesting limits.
    /// Preserves the legacy reader's normalization: integer `-0` becomes `0`, and
    /// exponents use lowercase `e` with an explicit sign. Construction preserves lexemes.
    pub fn read(reader: impl std::io::Read, limits: crate::io::Limits) -> Result<Self, IoError> {
        let mut lexer = super::lexer::Lexer::new(reader, limits);
        let mut state = super::parse::State::new(limits);
        let value = super::parse::application(&mut lexer, &mut state)?;
        lexer.end()?;
        Ok(value)
    }

    /// Writes exact number lexemes and sorted object members in the requested layout.
    pub fn write(
        &self,
        writer: impl std::io::Write,
        format: super::JsonFormat,
    ) -> Result<(), IoError> {
        let mut formatter = super::format::Formatter::new(writer, format);
        formatter.value(self)?;
        formatter.flush()
    }

    #[inline]
    /// Whether this value is JSON null.
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    #[inline]
    /// The decoded string, or `None` for another value kind.
    pub const fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value.as_str()),
            _ => None,
        }
    }

    #[inline]
    /// The Boolean, or `None` for another value kind.
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }

    #[inline]
    /// The ordered array, or `None` for another value kind.
    pub const fn as_array(&self) -> Option<&Vec<Self>> {
        match self {
            Self::Array(value) => Some(value),
            _ => None,
        }
    }

    #[inline]
    /// The key-sorted object, or `None` for another value kind.
    pub const fn as_object(&self) -> Option<&JsonObject> {
        match self {
            Self::Object(value) => Some(value),
            _ => None,
        }
    }

    #[inline]
    /// The validated number, or `None` for another value kind.
    pub const fn as_number(&self) -> Option<&JsonNumber> {
        match self {
            Self::Number(value) => Some(value),
            _ => None,
        }
    }

    #[inline]
    /// The mutable array, or `None` for another value kind.
    pub const fn as_array_mut(&mut self) -> Option<&mut Vec<Self>> {
        match self {
            Self::Array(value) => Some(value),
            _ => None,
        }
    }

    #[inline]
    /// The mutable object, or `None` for another value kind.
    pub const fn as_object_mut(&mut self) -> Option<&mut JsonObject> {
        match self {
            Self::Object(value) => Some(value),
            _ => None,
        }
    }

    #[inline]
    /// Exact signed integer conversion of a number; other kinds return `None`.
    pub const fn as_i64(&self) -> Option<i64> {
        match self.as_number() {
            Some(number) => number.as_i64(),
            None => None,
        }
    }

    #[inline]
    /// Exact unsigned integer conversion of a number; other kinds return `None`.
    pub const fn as_u64(&self) -> Option<u64> {
        match self.as_number() {
            Some(number) => number.as_u64(),
            None => None,
        }
    }

    #[inline]
    /// Finite binary64 conversion of a number; other kinds return `None`.
    pub const fn as_f64(&self) -> Option<f64> {
        match self.as_number() {
            Some(number) => number.as_f64(),
            None => None,
        }
    }

    /// Looks up an object member. Missing members and nonobjects return `None`.
    #[inline]
    pub fn get(&self, name: &str) -> Option<&Self> {
        self.as_object()?.get(name)
    }

    #[inline]
    /// Looks up a mutable object member; missing members and nonobjects return `None`.
    pub fn get_mut(&mut self, name: &str) -> Option<&mut Self> {
        self.as_object_mut()?.get_mut(name)
    }
}

impl Index<&str> for JsonValue {
    type Output = Self;

    /// Missing members and nonobjects index to `Null`.
    #[inline]
    fn index(&self, name: &str) -> &Self {
        self.get(name).unwrap_or(&Self::Null)
    }
}

impl Index<usize> for JsonValue {
    type Output = Self;

    /// Out-of-range indices and nonarrays index to `Null`.
    #[inline]
    fn index(&self, index: usize) -> &Self {
        self.as_array()
            .and_then(|items| items.get(index))
            .unwrap_or(&Self::Null)
    }
}

impl IndexMut<&str> for JsonValue {
    /// Inserts a missing member as `Null`, promoting `Null` to an object.
    /// Panics when the value is neither an object nor `Null`.
    fn index_mut(&mut self, name: &str) -> &mut Self {
        if self.is_null() {
            *self = Self::Object(JsonObject::new());
        }
        self.as_object_mut()
            .expect("string indexing requires an object or null")
            .entry(name.to_owned())
            .or_default()
    }
}

impl IndexMut<usize> for JsonValue {
    /// Panics on a nonarray or out-of-range index.
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self {
        &mut self
            .as_array_mut()
            .expect("integer indexing requires an array")[index]
    }
}

macro_rules! value_from {
    ($($source:ty => $variant:ident),+ $(,)?) => {
        $(impl From<$source> for JsonValue {
            #[inline]
            fn from(value: $source) -> Self {
                Self::$variant(value)
            }
        })+
    };
}

value_from!(bool => Bool, JsonNumber => Number, String => String,
    Vec<JsonValue> => Array, JsonObject => Object);

impl From<&str> for JsonValue {
    #[inline]
    fn from(value: &str) -> Self {
        Self::String(value.to_owned())
    }
}

impl From<()> for JsonValue {
    #[inline]
    fn from((): ()) -> Self {
        Self::Null
    }
}

impl TryFrom<f64> for JsonValue {
    type Error = IoError;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        JsonNumber::try_from(value).map(Self::Number)
    }
}

macro_rules! integer_from {
    ($($integer:ty),+ $(,)?) => {
        $(impl From<$integer> for JsonNumber {
            fn from(value: $integer) -> Self {
                Self::validated(value.to_string())
            }
        }

        impl From<$integer> for JsonValue {
            #[inline]
            fn from(value: $integer) -> Self {
                Self::Number(JsonNumber::from(value))
            }
        })+
    };
}

integer_from!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

fn validate_number(lexeme: &str) -> Result<(), IoError> {
    let bytes = lexeme.as_bytes();
    let mut cursor = usize::from(bytes.first() == Some(&b'-'));

    match bytes.get(cursor) {
        Some(b'0') => cursor += 1,
        Some(b'1'..=b'9') => {
            cursor += 1;
            while bytes.get(cursor).is_some_and(u8::is_ascii_digit) {
                cursor += 1;
            }
        }
        _ => return Err(IoError::malformed("invalid JSON number lexeme")),
    }

    if bytes.get(cursor) == Some(&b'.') {
        cursor += 1;
        let start = cursor;

        while bytes.get(cursor).is_some_and(u8::is_ascii_digit) {
            cursor += 1;
        }

        if cursor == start {
            return Err(IoError::malformed("invalid JSON number fraction"));
        }
    }

    if matches!(bytes.get(cursor), Some(b'e' | b'E')) {
        cursor += 1;

        if matches!(bytes.get(cursor), Some(b'+' | b'-')) {
            cursor += 1;
        }

        let start = cursor;
        while bytes.get(cursor).is_some_and(u8::is_ascii_digit) {
            cursor += 1;
        }

        if cursor == start {
            return Err(IoError::malformed("invalid JSON number exponent"));
        }
    }

    if cursor != bytes.len() {
        return Err(IoError::malformed("trailing bytes in JSON number"));
    }

    Ok(())
}
