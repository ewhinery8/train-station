//! Element token decoding directly into little-endian codec bytes.
use std::io::Read;

use crate::io::binary::hex_digit;
use crate::io::{IoError, IoErrorKind};

use super::lexer::Lexer;
use super::schema::{BITS_PREFIX, Kind, Token};

/// Exactly `2 * width` lowercase hex digits, most significant nibble first.
fn hex_bytes(text: &str, width: usize, out: &mut Vec<u8>) -> Option<()> {
    let digits = text.as_bytes();

    if digits.len() != 2 * width {
        return None;
    }

    for pair in digits.as_chunks::<2>().0 {
        out.push(hex_digit(pair[0])? << 4 | hex_digit(pair[1])?);
    }

    Some(())
}

/// `bits:` plus exactly `2 * width` lowercase hex digits as the big-endian written pattern.
fn bits(text: &str, width: usize) -> Option<u128> {
    let digits = text.strip_prefix(BITS_PREFIX)?;

    if digits.len() != 2 * width {
        return None;
    }

    digits.bytes().try_fold(0u128, |value, digit| {
        Some(value << 4 | u128::from(hex_digit(digit)?))
    })
}

/// Canonical decimal: optional `-` (signed only), no `+`, no leading zeros, no `-0`.
fn canonical(text: &str, signed: bool) -> bool {
    let digits = if signed {
        text.strip_prefix('-').unwrap_or(text)
    } else {
        text
    };
    let negative = digits.len() != text.len();
    !digits.is_empty()
        && digits.bytes().all(|digit| digit.is_ascii_digit())
        && (digits == "0" && !negative || digits.as_bytes()[0] != b'0')
}

pub(super) fn element<R: Read>(
    lexer: &mut Lexer<R>,
    token: Token,
    out: &mut Vec<u8>,
) -> Result<(), IoError> {
    let mut element = Element { token, out };

    match lexer.peek()? {
        Some(b't' | b'f') => {
            let value = lexer.boolean()?;
            if token != Token::Builtin(Kind::Bool) {
                return Err(lexer.error("boolean token is not valid for this dtype"));
            }

            element.out.push(u8::from(value));
            Ok(())
        }
        Some(b'"') => {
            let text = lexer.string(lexer.token_limit())?;
            element.text(&text).map_err(|message| lexer.error(message))
        }
        Some(b'-' | b'0'..=b'9') => {
            let text = lexer.number(lexer.token_limit())?;
            let integer = text
                .parse::<u64>()
                .map(i128::from)
                .ok()
                .or_else(|| text.parse::<i64>().map(i128::from).ok());

            match integer {
                Some(value) => element.integer(value),
                None => element.decimal(&text),
            }
            .map_err(|message| lexer.number_error(message))
        }
        Some(b'[') => {
            lexer.begin(b'[')?;

            let component = match token {
                Token::Builtin(Kind::C64) => Kind::F32,
                Token::Builtin(Kind::C128) => Kind::F64,
                _ => return Err(lexer.number_error("array token is not valid for this dtype")),
            };
            let mut started = true;
            for _ in 0..2 {
                if !lexer.next(&mut started, b']')? {
                    return Err(lexer.error("complex token needs exactly [real, imaginary]"));
                }
                self::element(lexer, Token::Builtin(component), element.out)?;
            }

            if lexer.next(&mut started, b']')? {
                lexer.skip()?;
                return Err(lexer.number_error("complex token needs exactly [real, imaginary]"));
            }

            Ok(())
        }
        Some(b'{') => {
            lexer.begin(b'{')?;
            let mut started = true;
            if lexer.next(&mut started, b'}')? {
                let _ = lexer.string(lexer.token_limit())?;
            }

            Err(lexer.error("number token is not valid for this dtype"))
        }
        Some(b'n') => {
            lexer.null()?;
            Err(lexer.error(
                "invalid type: null, expected a version-1 element token for the declared dtype",
            ))
        }
        _ => Err(IoError::new(
            IoErrorKind::MalformedData,
            "invalid element token",
        )),
    }
}

struct Element<'a> {
    token: Token,
    out: &'a mut Vec<u8>,
}

impl Element<'_> {
    fn integer(&mut self, value: i128) -> Result<(), &'static str> {
        macro_rules! narrow {
            ($type:ty) => {
                self.out.extend_from_slice(
                    &<$type>::try_from(value)
                        .map_err(|_| "integer outside dtype range")?
                        .to_le_bytes(),
                )
            };
        }
        match self.token {
            Token::Builtin(Kind::I8) => narrow!(i8),
            Token::Builtin(Kind::I16) => narrow!(i16),
            Token::Builtin(Kind::I32) => narrow!(i32),
            Token::Builtin(Kind::U8) => narrow!(u8),
            Token::Builtin(Kind::U16) => narrow!(u16),
            Token::Builtin(Kind::U32) => narrow!(u32),
            Token::Builtin(Kind::F32) => self.out.extend_from_slice(&(value as f32).to_le_bytes()),
            Token::Builtin(Kind::F64) => self.out.extend_from_slice(&(value as f64).to_le_bytes()),
            _ => return Err("integer token is not valid for this dtype"),
        }
        Ok(())
    }

    fn decimal(&mut self, lexeme: &str) -> Result<(), &'static str> {
        match self.token {
            Token::Builtin(Kind::F32) => {
                let value = lexeme.parse::<f32>().map_err(|_| "bad number")?;

                if !value.is_finite() {
                    return Err("decimal overflows binary32; use a bits token");
                }

                self.out.extend_from_slice(&value.to_le_bytes());
            }
            Token::Builtin(Kind::F64) => {
                let value = lexeme.parse::<f64>().map_err(|_| "bad number")?;

                if !value.is_finite() {
                    return Err("decimal overflows binary64; use a bits token");
                }

                self.out.extend_from_slice(&value.to_le_bytes());
            }
            _ => return Err("number token is not valid for this dtype"),
        }
        Ok(())
    }

    fn push_bits(&mut self, text: &str, width: usize) -> Result<(), &'static str> {
        let pattern = bits(text, width).ok_or("malformed or noncanonical bits token")?;
        self.out.extend_from_slice(&pattern.to_le_bytes()[..width]);
        Ok(())
    }

    fn text(&mut self, text: &str) -> Result<(), &'static str> {
        macro_rules! decimal {
            ($type:ty, $signed:expr) => {{
                if !canonical(text, $signed) {
                    return Err("noncanonical decimal string");
                }
                let value = text
                    .parse::<$type>()
                    .map_err(|_| "integer outside dtype range")?;
                self.out.extend_from_slice(&value.to_le_bytes());
                Ok(())
            }};
        }
        match self.token {
            Token::Builtin(Kind::I64) => decimal!(i64, true),
            Token::Builtin(Kind::I128) => decimal!(i128, true),
            Token::Builtin(Kind::U64) => decimal!(u64, false),
            Token::Builtin(Kind::U128) => decimal!(u128, false),
            Token::Builtin(Kind::F32) => self.push_bits(text, 4),
            Token::Builtin(Kind::F64) => self.push_bits(text, 8),
            Token::Builtin(Kind::F16 | Kind::Bf16) => self.push_bits(text, 2),
            Token::Hex(width) => {
                hex_bytes(text, width, self.out).ok_or("malformed or noncanonical hex token")
            }
            Token::Builtin(_) => Err("string token is not valid for this dtype"),
        }
    }
}
