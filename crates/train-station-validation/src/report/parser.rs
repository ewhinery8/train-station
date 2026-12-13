//! Bounded JSON parser.
use std::mem::size_of;

use crate::ValidationError;
use crate::report::codec::{
    JSON_INTEGER_MAX, JsonNumber, JsonValue, MAX_IDENTIFIER, MAX_TEXT, hex_digit,
};
use crate::worker::ProtocolLimits;
pub(super) struct Parser<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) offset: usize,
    pub(super) nesting: usize,
    pub(super) allocated: usize,
    pub(super) limits: ProtocolLimits,
}

impl Parser<'_> {
    pub(super) fn skip_ws(&mut self) {
        while let Some(byte) = self.peek() {
            if byte == b' ' || byte == b'\n' || byte == b'\r' || byte == b'\t' {
                self.offset += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.offset).copied()
    }

    fn bump(&mut self) -> Result<u8, ValidationError> {
        let byte = self
            .peek()
            .ok_or_else(|| ValidationError::codec("truncated JSON"))?;
        self.offset += 1;
        Ok(byte)
    }

    fn expect(&mut self, wanted: u8) -> Result<(), ValidationError> {
        let got = self.bump()?;
        if got != wanted {
            return Err(ValidationError::codec("unexpected JSON byte"));
        }
        Ok(())
    }

    fn charge(&mut self, amount: usize) -> Result<(), ValidationError> {
        self.allocated = self
            .allocated
            .checked_add(amount)
            .ok_or_else(|| ValidationError::codec("decoded allocation overflow"))?;

        if self.allocated > self.limits.max_decoded_alloc() {
            return Err(ValidationError::codec(
                "decoded allocation exceeds protocol limit",
            ));
        }

        Ok(())
    }

    pub(super) fn parse_value(&mut self) -> Result<JsonValue, ValidationError> {
        self.skip_ws();
        match self
            .peek()
            .ok_or_else(|| ValidationError::codec("truncated JSON"))?
        {
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'"' => Ok(JsonValue::String(self.parse_string()?)),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => Ok(JsonValue::Number(self.parse_number()?)),
            _ => Err(ValidationError::codec("invalid JSON value")),
        }
    }

    fn parse_literal(
        &mut self,
        literal: &[u8],
        value: JsonValue,
    ) -> Result<JsonValue, ValidationError> {
        for expected in literal {
            if self.bump()? != *expected {
                return Err(ValidationError::codec("invalid JSON literal"));
            }
        }
        Ok(value)
    }

    fn parse_array(&mut self) -> Result<JsonValue, ValidationError> {
        self.expect(b'[')?;
        self.enter()?;
        self.skip_ws();
        let mut items = Vec::new();

        if self.peek() == Some(b']') {
            self.offset += 1;
            self.nesting -= 1;
            return Ok(JsonValue::Array(items));
        }

        loop {
            self.reserve(&mut items)?;
            items.push(self.parse_value()?);
            self.skip_ws();

            match self.bump()? {
                b']' => {
                    self.nesting -= 1;
                    return Ok(JsonValue::Array(items));
                }
                b',' => {}
                _ => return Err(ValidationError::codec("invalid array separator")),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, ValidationError> {
        self.expect(b'{')?;
        self.enter()?;
        self.skip_ws();
        let mut fields = Vec::new();

        if self.peek() == Some(b'}') {
            self.offset += 1;
            self.nesting -= 1;
            return JsonValue::object(fields);
        }

        loop {
            self.skip_ws();

            if fields.len() == 256 {
                return Err(ValidationError::codec("object exceeds property limit"));
            }

            self.reserve(&mut fields)?;
            let key = self.parse_string()?;

            if fields.iter().any(|(existing, _)| existing == &key) {
                return Err(ValidationError::codec("duplicate object key"));
            }

            self.skip_ws();
            self.expect(b':')?;
            let value = self.parse_value()?;
            fields.push((key, value));

            self.skip_ws();
            match self.bump()? {
                b'}' => {
                    self.nesting -= 1;
                    return JsonValue::object(fields);
                }
                b',' => {}
                _ => return Err(ValidationError::codec("invalid object separator")),
            }
        }
    }

    fn enter(&mut self) -> Result<(), ValidationError> {
        self.nesting += 1;

        if self.nesting > self.limits.max_nesting() {
            return Err(ValidationError::codec(
                "JSON nesting exceeds protocol limit",
            ));
        }

        Ok(())
    }

    fn reserve<T>(&mut self, values: &mut Vec<T>) -> Result<(), ValidationError> {
        if values.len() == values.capacity() {
            let growth = values.capacity().max(1);
            self.charge(
                growth
                    .checked_mul(size_of::<T>())
                    .ok_or_else(|| ValidationError::codec("allocation overflow"))?,
            )?;
            values
                .try_reserve_exact(growth)
                .map_err(|_| ValidationError::codec("JSON allocation failed"))?;
        }
        Ok(())
    }

    fn parse_string(&mut self) -> Result<String, ValidationError> {
        self.expect(b'"')?;
        let mut out = String::new();
        let mut characters = 0;

        loop {
            let byte = self.bump()?;
            let character = match byte {
                b'"' => return Ok(out),
                b'\\' => self.parse_escape()?,
                0..=0x1F => return Err(ValidationError::codec("unescaped control in string")),
                byte if byte < 0x80 => byte as char,
                byte => self.parse_utf8(byte)?,
            };

            characters += 1;
            if characters > MAX_TEXT {
                return Err(ValidationError::codec("string exceeds character limit"));
            }

            let needed = out.len() + character.len_utf8();
            if needed > out.capacity() {
                let capacity = needed
                    .max(out.capacity().saturating_mul(2))
                    .min(MAX_TEXT * 4);
                self.charge(capacity - out.capacity())?;
                out.try_reserve_exact(capacity - out.len())
                    .map_err(|_| ValidationError::codec("string allocation failed"))?;
            }

            out.push(character);
        }
    }

    fn parse_utf8(&mut self, first: u8) -> Result<char, ValidationError> {
        let width = if first & 0xE0 == 0xC0 {
            2
        } else if first & 0xF0 == 0xE0 {
            3
        } else if first & 0xF8 == 0xF0 {
            4
        } else {
            return Err(ValidationError::codec("invalid utf-8 in string"));
        };

        let mut buf = [first, 0, 0, 0];
        for slot in buf.iter_mut().take(width).skip(1) {
            *slot = self.bump()?;
        }

        std::str::from_utf8(&buf[..width])
            .ok()
            .and_then(|text| text.chars().next())
            .ok_or_else(|| ValidationError::codec("invalid utf-8 in string"))
    }

    fn parse_escape(&mut self) -> Result<char, ValidationError> {
        match self.bump()? {
            b'"' => Ok('"'),
            b'\\' => Ok('\\'),
            b'/' => Ok('/'),
            b'b' => Ok('\u{0008}'),
            b'f' => Ok('\u{000C}'),
            b'n' => Ok('\n'),
            b'r' => Ok('\r'),
            b't' => Ok('\t'),
            b'u' => self.parse_hex_escape(),
            _ => Err(ValidationError::codec("invalid string escape")),
        }
    }

    fn hex_quad(&mut self) -> Result<u32, ValidationError> {
        let mut code = 0;
        for _ in 0..4 {
            code = (code << 4)
                | hex_digit(self.bump()?)
                    .ok_or_else(|| ValidationError::codec("invalid unicode escape"))?;
        }

        Ok(code)
    }

    fn parse_hex_escape(&mut self) -> Result<char, ValidationError> {
        let mut code = self.hex_quad()?;
        if (0xD800..=0xDBFF).contains(&code) {
            self.expect(b'\\')?;
            self.expect(b'u')?;

            let low = self.hex_quad()?;

            if !(0xDC00..=0xDFFF).contains(&low) {
                return Err(ValidationError::codec("invalid surrogate pair"));
            }

            code = 0x10000 + ((code - 0xD800) << 10) + low - 0xDC00;
        }

        char::from_u32(code).ok_or_else(|| ValidationError::codec("invalid unicode scalar"))
    }

    fn parse_number(&mut self) -> Result<JsonNumber, ValidationError> {
        let start = self.offset;

        if self.peek() == Some(b'-') {
            self.offset += 1;
        }

        match self.peek() {
            Some(b'0') => self.offset += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.offset += 1;
                }
            }
            _ => return Err(ValidationError::codec("invalid number")),
        }

        if self.peek() == Some(b'.') {
            self.offset += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(ValidationError::codec("invalid number fraction"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.offset += 1;
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.offset += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.offset += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(ValidationError::codec("invalid number exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.offset += 1;
            }
        }

        let raw = std::str::from_utf8(&self.bytes[start..self.offset])
            .map_err(|_| ValidationError::codec("invalid number encoding"))?;

        if raw.len() > MAX_IDENTIFIER {
            return Err(ValidationError::codec("number lexeme exceeds bound"));
        }

        let float: f64 = raw
            .parse()
            .map_err(|_| ValidationError::codec("non-finite JSON number"))?;

        if !float.is_finite() {
            return Err(ValidationError::codec("non-finite JSON number"));
        }

        let integer = parse_optional_integer(raw);
        self.charge(raw.len())?;

        Ok(JsonNumber {
            raw: raw.to_string(),
            integer,
            float,
        })
    }
}

// Integer classification uses decimal digits, never rounded f64 values.
fn parse_optional_integer(raw: &str) -> Option<i64> {
    let negative = raw.starts_with('-');
    let unsigned = raw.strip_prefix('-').unwrap_or(raw);
    let (mantissa, exponent) = unsigned.split_once(['e', 'E']).unwrap_or((unsigned, "0"));

    let mut digits = [0u8; MAX_IDENTIFIER];
    let mut count = 0;
    for byte in mantissa.bytes().filter(|byte| *byte != b'.') {
        digits[count] = byte;
        count += 1;
    }

    let first = digits[..count].iter().position(|&byte| byte != b'0');
    let Some(first) = first else {
        return Some(0);
    };

    let fraction = mantissa.split_once('.').map_or(0, |(_, part)| part.len());
    let power = exponent.parse::<i32>().ok()?.checked_sub(fraction as i32)?;

    let mut end = count;
    let zeros = if power < 0 {
        let remove = usize::try_from(power.unsigned_abs()).ok()?;
        if remove > count
            || digits[count - remove..count]
                .iter()
                .any(|&byte| byte != b'0')
        {
            return None;
        }
        end -= remove;
        0
    } else {
        power as usize
    };

    // 2^53 - 1 has 16 digits, so a longer integer cannot be in range.
    if end.saturating_sub(first).checked_add(zeros)? > 16 {
        return None;
    }

    let mut integer = 0i64;
    for &byte in &digits[first..end] {
        integer = integer * 10 + i64::from(byte - b'0');
    }

    for _ in 0..zeros {
        integer = integer.checked_mul(10)?;
    }

    if integer > JSON_INTEGER_MAX {
        return None;
    }

    Some(if negative { -integer } else { integer })
}
