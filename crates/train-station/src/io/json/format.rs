//! Shared compact and two-space JSON formatting without a serialization dependency.
use std::collections::btree_map;
use std::fmt::{self, Write as _};
use std::io::Write;
use std::slice;

use crate::io::{IoError, JsonFormat, JsonValue};

pub(in crate::io) fn write_escaped(writer: &mut impl Write, text: &str) -> Result<(), IoError> {
    let mut start = 0;
    for (position, byte) in text.bytes().enumerate() {
        let escape: &[u8] = match byte {
            b'"' => b"\\\"",
            b'\\' => b"\\\\",
            8 => b"\\b",
            12 => b"\\f",
            b'\n' => b"\\n",
            b'\r' => b"\\r",
            b'\t' => b"\\t",
            0..=31 => {
                writer.write_all(&text.as_bytes()[start..position])?;
                const HEX: &[u8; 16] = b"0123456789abcdef";
                writer.write_all(&[
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(byte >> 4) as usize],
                    HEX[(byte & 15) as usize],
                ])?;
                start = position + 1;
                continue;
            }
            _ => continue,
        };

        writer.write_all(&text.as_bytes()[start..position])?;
        writer.write_all(escape)?;
        start = position + 1;
    }

    writer.write_all(&text.as_bytes()[start..])?;
    Ok(())
}

pub(in crate::io) fn write_string(writer: &mut impl Write, text: &str) -> Result<(), IoError> {
    writer.write_all(b"\"")?;
    write_escaped(writer, text)?;
    writer.write_all(b"\"")?;
    Ok(())
}

#[derive(Debug)]
pub(in crate::io) struct Formatter<W> {
    writer: W,
    pretty: bool,
    depth: usize,
}

impl<W: Write> Formatter<W> {
    pub(in crate::io) const fn new(writer: W, format: JsonFormat) -> Self {
        Self {
            writer,
            pretty: matches!(format, JsonFormat::Pretty),
            depth: 0,
        }
    }

    pub(in crate::io) fn raw(&mut self, bytes: &[u8]) -> Result<(), IoError> {
        self.writer.write_all(bytes)?;
        Ok(())
    }

    pub(in crate::io) fn string(&mut self, text: &str) -> Result<(), IoError> {
        write_string(&mut self.writer, text)
    }

    pub(in crate::io) fn display(&mut self, value: impl fmt::Display) -> Result<(), IoError> {
        write!(self.writer, "{value}")?;
        Ok(())
    }

    pub(in crate::io) fn begin_object(&mut self) -> Result<(), IoError> {
        self.raw(b"{")?;
        self.depth += 1;
        Ok(())
    }

    pub(in crate::io) fn begin_array(&mut self) -> Result<(), IoError> {
        self.raw(b"[")?;
        self.depth += 1;
        Ok(())
    }

    pub(in crate::io) fn member(
        &mut self,
        populated: &mut bool,
        name: &str,
    ) -> Result<(), IoError> {
        self.element(populated)?;
        self.string(name)?;
        self.raw(if self.pretty { b": " } else { b":" })
    }

    pub(in crate::io) fn element(&mut self, populated: &mut bool) -> Result<(), IoError> {
        if *populated {
            self.raw(b",")?;
        }
        *populated = true;
        self.indent()
    }

    pub(in crate::io) fn end_object(&mut self, populated: bool) -> Result<(), IoError> {
        self.end(populated, b"}")
    }

    pub(in crate::io) fn end_array(&mut self, populated: bool) -> Result<(), IoError> {
        self.end(populated, b"]")
    }

    pub(in crate::io) fn value(&mut self, value: &JsonValue) -> Result<(), IoError> {
        #[derive(Debug)]
        enum Frame<'a> {
            Value(&'a JsonValue),
            Array(slice::Iter<'a, JsonValue>, bool),
            Object(btree_map::Iter<'a, String, JsonValue>, bool),
        }

        let mut pending = vec![Frame::Value(value)];
        while let Some(frame) = pending.pop() {
            match frame {
                Frame::Value(value) => match value {
                    JsonValue::Null => self.raw(b"null")?,
                    JsonValue::Bool(value) => self.raw(if *value { b"true" } else { b"false" })?,
                    JsonValue::Number(value) => self.raw(value.as_str().as_bytes())?,
                    JsonValue::String(value) => self.string(value)?,
                    JsonValue::Array(items) => {
                        self.begin_array()?;
                        pending.push(Frame::Array(items.iter(), false));
                    }
                    JsonValue::Object(members) => {
                        self.begin_object()?;
                        pending.push(Frame::Object(members.iter(), false));
                    }
                },
                Frame::Array(mut items, mut populated) => match items.next() {
                    Some(item) => {
                        self.element(&mut populated)?;
                        pending.push(Frame::Array(items, populated));
                        pending.push(Frame::Value(item));
                    }
                    None => self.end_array(populated)?,
                },
                Frame::Object(mut members, mut populated) => match members.next() {
                    Some((name, value)) => {
                        self.member(&mut populated, name)?;
                        pending.push(Frame::Object(members, populated));
                        pending.push(Frame::Value(value));
                    }
                    None => self.end_object(populated)?,
                },
            }
        }

        Ok(())
    }

    pub(in crate::io) fn float32(&mut self, value: f32) -> Result<(), IoError> {
        self.float(value, (4, f64::from(value).to_bits()))
    }

    pub(in crate::io) fn float64(&mut self, value: f64) -> Result<(), IoError> {
        self.float(value, (8, value.to_bits()))
    }

    fn float(
        &mut self,
        value: impl fmt::Debug,
        representation: (usize, u64),
    ) -> Result<(), IoError> {
        let mut text = NumberText {
            bytes: [0; 64],
            length: 0,
        };
        write!(text, "{value:?}").expect("finite float Debug fits 64 bytes");
        let text = std::str::from_utf8(&text.bytes[..text.length]).expect("numeric Debug is ASCII");
        self.decimal(text, representation)
    }

    pub(in crate::io) fn flush(&mut self) -> Result<(), IoError> {
        self.writer.flush()?;
        Ok(())
    }

    fn decimal(&mut self, text: &str, (width, pattern): (usize, u64)) -> Result<(), IoError> {
        let unsigned = text.strip_prefix('-').unwrap_or(text);
        if unsigned.len() != text.len() {
            self.raw(b"-")?;
        }

        let (mantissa, power) =
            unsigned
                .split_once('e')
                .map_or((unsigned, 0), |(digits, exponent)| {
                    (
                        digits,
                        exponent.parse::<i32>().expect("float Debug exponent"),
                    )
                });
        let point = mantissa.find('.').unwrap_or(mantissa.len()) as i32;

        let mut digits = [0u8; 64];
        let mut length = 0;
        for byte in mantissa.bytes().filter(|byte| *byte != b'.') {
            digits[length] = byte;
            length += 1;
        }

        let first = digits[..length].iter().position(|digit| *digit != b'0');
        let Some(first) = first else {
            return self.raw(b"0.0");
        };

        let exponent = power + point - first as i32 - 1;

        while digits[length - 1] == b'0' {
            length -= 1;
        }

        let digits = &mut digits[first..length];

        // Rust's shortest formatter breaks decimal midpoint ties upward. The frozen writer
        // selects the even decimal significand, so lower the odd upper candidate at a tie.
        if digits[digits.len() - 1] & 1 != 0 && midpoint(pattern, digits, exponent) {
            let last = digits.len() - 1;
            digits[last] -= 1;
        }

        let fixed = if width == 4 { -6..=12 } else { -5..=15 };

        if !fixed.contains(&exponent) {
            self.raw(&digits[..1])?;
            if digits.len() > 1 {
                self.raw(b".")?;
                self.raw(&digits[1..])?;
            }
            return self.display(format_args!("e{exponent:+}"));
        }

        if exponent < 0 {
            self.raw(b"0.")?;
            for _ in 0..-exponent - 1 {
                self.raw(b"0")?;
            }
            return self.raw(digits);
        }

        let whole = exponent as usize + 1;
        let written = whole.min(digits.len());
        self.raw(&digits[..written])?;

        for _ in written..whole {
            self.raw(b"0")?;
        }
        self.raw(b".")?;
        self.raw(if written == digits.len() {
            b"0"
        } else {
            &digits[written..]
        })
    }

    fn end(&mut self, populated: bool, closing: &[u8]) -> Result<(), IoError> {
        self.depth -= 1;
        if populated {
            self.indent()?;
        }
        self.raw(closing)
    }

    fn indent(&mut self) -> Result<(), IoError> {
        if self.pretty {
            self.raw(b"\n")?;
            for _ in 0..self.depth {
                self.raw(b"  ")?;
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
struct NumberText {
    bytes: [u8; 64],
    length: usize,
}

impl fmt::Write for NumberText {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let end = self.length + text.len();
        self.bytes[self.length..end].copy_from_slice(text.as_bytes());
        self.length = end;
        Ok(())
    }
}

fn midpoint(pattern: u64, digits: &[u8], exponent: i32) -> bool {
    let significand = digits
        .iter()
        .fold(0u64, |value, digit| value * 10 + u64::from(digit - b'0'));

    let mut numerator = 2 * significand - 1;
    let power = exponent + 1 - digits.len() as i32;

    if power < 0 {
        for _ in 0..-power {
            if !numerator.is_multiple_of(5) {
                return false;
            }
            numerator /= 5;
        }
    } else {
        for _ in 0..power {
            let Some(product) = numerator.checked_mul(5) else {
                return false;
            };
            numerator = product;
        }
    }

    let mut binary = pattern & ((1u64 << 52) - 1);
    let encoded_exponent = ((pattern >> 52) & 2047) as i32;
    let mut binary_exponent = -1074;
    if encoded_exponent != 0 {
        binary |= 1u64 << 52;
        binary_exponent = encoded_exponent - 1023 - 52;
    }

    let zeros = binary.trailing_zeros();
    binary >>= zeros;
    binary_exponent += zeros as i32;

    binary == numerator && binary_exponent == power - 1
}
