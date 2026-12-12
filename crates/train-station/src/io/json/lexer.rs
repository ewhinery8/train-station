//! Buffered RFC 8259 pull lexer. Tokens are bounded before extending their storage.
use std::fmt;
use std::io::{BufRead, BufReader, Read};

use crate::io::limits::{at_least, exceeded};
use crate::io::{IoError, IoErrorKind, Limits};

/// A token longer than the bound its caller passed. The caller that knows which limit the bound
/// came from names it with [`retag`]; otherwise the bound is the document's `encoded_bytes`.
#[derive(Debug)]
struct TokenOverflow {
    maximum: usize,
    reached: usize,
}

impl fmt::Display for TokenOverflow {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "encoded_bytes limit {} exceeded: {}",
            self.maximum,
            at_least(self.reached)
        )
    }
}

impl std::error::Error for TokenOverflow {}

/// Names a token overflow after the limit `name`, of which `used` bytes were spent before the
/// token began. Other errors pass through unchanged.
pub(in crate::io) fn retag(error: IoError, name: &str, used: usize) -> IoError {
    match std::error::Error::source(&error)
        .and_then(|source| source.downcast_ref::<TokenOverflow>())
    {
        Some(overflow) => exceeded(
            name,
            used.saturating_add(overflow.maximum),
            at_least(used.saturating_add(overflow.reached)),
        ),
        None => error,
    }
}

pub(in crate::io) struct Lexer<R: Read> {
    input: BufReader<R>,
    limits: Limits,
    consumed: usize,
    line: usize,
    column: usize,
    depth: usize,
}

impl<R: Read> Lexer<R> {
    pub(in crate::io) fn new(reader: R, limits: Limits) -> Self {
        Self {
            input: BufReader::with_capacity(limits.buffer_capacity(), reader),
            limits,
            consumed: 0,
            line: 1,
            column: 0,
            depth: 0,
        }
    }

    pub(in crate::io) fn error(&self, message: impl fmt::Display) -> IoError {
        IoError::malformed(format!(
            "{message} at line {} column {}",
            self.line, self.column
        ))
    }

    /// Reader-backed semantic failures include the parser's one-byte lookahead.
    pub(in crate::io) fn number_error(&mut self, message: impl fmt::Display) -> IoError {
        let (line, column) = match self.byte() {
            Ok(Some(b'\n')) => (self.line + 1, 0),
            Err(error) => return error,
            Ok(Some(_)) => (self.line, self.column + 1),
            Ok(None) => (self.line, self.column),
        };
        IoError::malformed(format!("{message} at line {line} column {column}"))
    }

    #[inline]
    pub(in crate::io) const fn token_limit(&self) -> usize {
        self.limits.spec().encoded_bytes
    }

    fn byte(&mut self) -> Result<Option<u8>, IoError> {
        loop {
            match self.input.fill_buf() {
                Ok(bytes) => return Ok(bytes.first().copied()),
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error.into()),
            }
        }
    }

    fn take(&mut self) -> Result<Option<u8>, IoError> {
        let Some(byte) = self.byte()? else {
            return Ok(None);
        };

        if self.consumed == self.limits.spec().encoded_bytes {
            return Err(exceeded(
                "encoded_bytes",
                self.limits.spec().encoded_bytes,
                at_least(self.consumed + 1),
            ));
        }

        self.input.consume(1);
        self.consumed += 1;

        if byte == b'\n' {
            self.line += 1;
            self.column = 0;
        } else {
            self.column += 1;
        }

        Ok(Some(byte))
    }

    pub(in crate::io) fn peek(&mut self) -> Result<Option<u8>, IoError> {
        while matches!(self.byte()?, Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.take()?;
        }
        self.byte()
    }

    pub(in crate::io) fn begin(&mut self, opening: u8) -> Result<(), IoError> {
        if self.peek()? != Some(opening) {
            let numeric = matches!(self.peek()?, Some(b'-' | b'0'..=b'9'));
            if matches!(self.peek()?, Some(b'{' | b'[')) {
                self.take()?;
            } else {
                self.skip()?;
            }
            return Err(if numeric {
                self.number_error("invalid container type")
            } else {
                self.error("invalid container type")
            });
        }

        self.take()?;
        if self.depth == 127 {
            return Err(self.error("recursion limit exceeded"));
        }

        self.depth += 1;
        self.limits.check_depth(self.depth)
    }

    /// Returns false after consuming the closing delimiter.
    pub(in crate::io) fn next(&mut self, first: &mut bool, closing: u8) -> Result<bool, IoError> {
        let byte = self.peek()?;
        if byte == Some(closing) {
            self.take()?;
            self.depth -= 1;
            return Ok(false);
        }

        if !*first {
            if self.take()? != Some(b',') {
                return Err(self.error(if closing == b']' {
                    "expected `,` or `]`"
                } else {
                    "expected `,` or `}`"
                }));
            }

            if self.peek()? == Some(closing) {
                self.take()?;
                return Err(self.error("trailing comma"));
            }
        }

        *first = false;
        if self.peek()?.is_none() {
            return Err(self.error(if closing == b']' {
                "EOF while parsing a list"
            } else {
                "EOF while parsing an object"
            }));
        }

        Ok(true)
    }

    pub(in crate::io) fn colon(&mut self) -> Result<(), IoError> {
        self.peek()?;
        if self.take()? != Some(b':') {
            return Err(self.error("expected `:`"));
        }
        Ok(())
    }

    fn append(bytes: &mut Vec<u8>, addition: &[u8], maximum: usize) -> Result<(), IoError> {
        if addition.len() > maximum.saturating_sub(bytes.len()) {
            return Err(IoError::with_source(
                IoErrorKind::Limit,
                TokenOverflow {
                    maximum,
                    reached: bytes.len().saturating_add(addition.len()),
                },
            ));
        }

        bytes.extend_from_slice(addition);
        Ok(())
    }

    pub(in crate::io) fn string(&mut self, maximum: usize) -> Result<String, IoError> {
        if self.peek()? != Some(b'"') {
            let numeric = matches!(self.peek()?, Some(b'-' | b'0'..=b'9'));
            self.wrong_scalar()?;
            return Err(if numeric {
                self.number_error("expected a string")
            } else {
                self.error("expected a string")
            });
        }

        self.take()?;
        let mut bytes = Vec::new();
        loop {
            match self.take()? {
                Some(b'"') => break,
                Some(b'\\') => {
                    let escaped = match self.take()? {
                        Some(b'"') => b'"',
                        Some(b'\\') => b'\\',
                        Some(b'/') => b'/',
                        Some(b'b') => 8,
                        Some(b'f') => 12,
                        Some(b'n') => b'\n',
                        Some(b'r') => b'\r',
                        Some(b't') => b'\t',
                        Some(b'u') => {
                            let mut scalar = u32::from(self.hex_quad()?);

                            if (0xd800..=0xdbff).contains(&scalar) {
                                if self.take()? != Some(b'\\') || self.take()? != Some(b'u') {
                                    return Err(self.error("unexpected end of hex escape"));
                                }

                                let low = u32::from(self.hex_quad()?);
                                if !(0xdc00..=0xdfff).contains(&low) {
                                    return Err(self.error("lone leading surrogate in hex escape"));
                                }

                                scalar = 0x10000 + ((scalar - 0xd800) << 10) + low - 0xdc00;
                            }

                            let character = char::from_u32(scalar).ok_or_else(|| {
                                self.error("lone leading surrogate in hex escape")
                            })?;

                            Self::append(
                                &mut bytes,
                                character.encode_utf8(&mut [0; 4]).as_bytes(),
                                maximum,
                            )?;
                            continue;
                        }
                        None => return Err(self.error("EOF while parsing a string")),
                        _ => return Err(self.error("invalid escape")),
                    };
                    Self::append(&mut bytes, &[escaped], maximum)?;
                }
                Some(0..=31) => {
                    return Err(self.error(
                        "control character (\\u0000-\\u001F) found while parsing a string",
                    ));
                }
                Some(byte) => Self::append(&mut bytes, &[byte], maximum)?,
                None => return Err(self.error("EOF while parsing a string")),
            }
        }

        String::from_utf8(bytes).map_err(|_| self.error("invalid unicode code point"))
    }

    fn hex_quad(&mut self) -> Result<u16, IoError> {
        let mut value = 0;
        for _ in 0..4 {
            let digit = match self.take()? {
                Some(byte @ b'0'..=b'9') => byte - b'0',
                Some(byte @ b'a'..=b'f') => byte - b'a' + 10,
                Some(byte @ b'A'..=b'F') => byte - b'A' + 10,
                _ => return Err(self.error("invalid escape")),
            };
            value = value * 16 + u16::from(digit);
        }
        Ok(value)
    }

    pub(in crate::io) fn number(&mut self, maximum: usize) -> Result<String, IoError> {
        self.peek()?;
        let mut bytes = Vec::new();
        if self.byte()? == Some(b'-') {
            self.take()?;
            Self::append(&mut bytes, b"-", maximum)?;
        }

        match self.take()? {
            Some(b'0') => {
                Self::append(&mut bytes, b"0", maximum)?;
                if self.byte()?.is_some_and(|byte| byte.is_ascii_digit()) {
                    self.take()?;
                    return Err(self.error("invalid number"));
                }
            }
            Some(digit @ b'1'..=b'9') => {
                Self::append(&mut bytes, &[digit], maximum)?;
                self.digits(&mut bytes, maximum)?;
            }
            None => return Err(self.error("EOF while parsing a value")),
            _ => return Err(self.error("invalid number")),
        }

        if self.byte()? == Some(b'.') {
            self.take()?;
            Self::append(&mut bytes, b".", maximum)?;
            self.required_digits(&mut bytes, maximum)?;
        }

        if matches!(self.byte()?, Some(b'e' | b'E')) {
            let byte = self.take()?.expect("peeked byte");
            Self::append(&mut bytes, &[byte], maximum)?;
            if matches!(self.byte()?, Some(b'+' | b'-')) {
                let byte = self.take()?.expect("peeked byte");
                Self::append(&mut bytes, &[byte], maximum)?;
            }
            self.required_digits(&mut bytes, maximum)?;
        }

        Ok(String::from_utf8(bytes).expect("number bytes are ASCII"))
    }

    fn digits(&mut self, bytes: &mut Vec<u8>, maximum: usize) -> Result<(), IoError> {
        while self.byte()?.is_some_and(|byte| byte.is_ascii_digit()) {
            let byte = self.take()?.expect("peeked byte");
            Self::append(bytes, &[byte], maximum)?;
        }
        Ok(())
    }

    fn required_digits(&mut self, bytes: &mut Vec<u8>, maximum: usize) -> Result<(), IoError> {
        if !self.byte()?.is_some_and(|byte| byte.is_ascii_digit()) {
            let ended = self.take()?.is_none();
            return Err(self.error(if ended {
                "EOF while parsing a value"
            } else {
                "invalid number"
            }));
        }

        self.digits(bytes, maximum)
    }

    fn wrong_scalar(&mut self) -> Result<(), IoError> {
        if matches!(self.peek()?, Some(b'{' | b'[')) {
            self.take()?;
            Ok(())
        } else {
            self.skip()
        }
    }

    pub(in crate::io) fn unsigned(&mut self) -> Result<u64, IoError> {
        if !matches!(self.peek()?, Some(b'-' | b'0'..=b'9')) {
            self.wrong_scalar()?;
            return Err(self.error("expected a nonnegative integer"));
        }

        let number = self.number(self.limits.spec().encoded_bytes)?;
        number
            .parse()
            .or_else(|error| if number == "-0" { Ok(0) } else { Err(error) })
            .map_err(|_| self.number_error("expected a nonnegative integer"))
    }

    /// Slice-backed format fields report a numeric error before lookahead.
    pub(in crate::io) fn unsigned_exact(&mut self) -> Result<u64, IoError> {
        if !matches!(self.peek()?, Some(b'-' | b'0'..=b'9')) {
            self.wrong_scalar()?;
            return Err(self.error("expected a nonnegative integer"));
        }

        let number = self.number(self.limits.spec().encoded_bytes)?;
        number
            .parse()
            .or_else(|error| if number == "-0" { Ok(0) } else { Err(error) })
            .map_err(|_| self.error("expected a nonnegative integer"))
    }

    pub(in crate::io) fn boolean(&mut self) -> Result<bool, IoError> {
        let value = match self.peek()? {
            Some(b't') => {
                self.literal(b"true")?;
                true
            }
            Some(b'f') => {
                self.literal(b"false")?;
                false
            }
            _ => {
                self.wrong_scalar()?;
                return Err(self.error("expected a boolean"));
            }
        };

        Ok(value)
    }

    pub(in crate::io) fn null(&mut self) -> Result<(), IoError> {
        self.peek()?;
        self.literal(b"null")
    }

    fn literal(&mut self, literal: &[u8]) -> Result<(), IoError> {
        for expected in literal {
            if self.take()? != Some(*expected) {
                return Err(self.error("expected ident"));
            }
        }
        Ok(())
    }

    pub(in crate::io) fn end(&mut self) -> Result<(), IoError> {
        if self.peek()?.is_some() {
            self.take()?;
            return Err(self.error("trailing characters"));
        }

        Ok(())
    }

    /// Discards a value without constructing its tree. Container keys alone are retained to
    /// reject duplicate decoded names, including in a payload encountered during preflight.
    pub(in crate::io) fn skip(&mut self) -> Result<(), IoError> {
        match self.peek()? {
            Some(b'[' | b'{') => {
                let object = self.peek()? == Some(b'{');
                self.begin(if object { b'{' } else { b'[' })?;
                let mut first = true;
                let mut keys = std::collections::BTreeSet::new();
                while self.next(&mut first, if object { b'}' } else { b']' })? {
                    if object {
                        let key = self
                            .string(self.limits.spec().name_bytes)
                            .map_err(|error| retag(error, "name_bytes", 0))?;
                        if !keys.insert(key) {
                            return Err(self.error("duplicate member name"));
                        }

                        self.colon()?;
                    }

                    self.skip()?;
                }

                Ok(())
            }
            Some(b'"') => self.string(self.limits.spec().encoded_bytes).map(drop),
            Some(b'-' | b'0'..=b'9') => self.number(self.limits.spec().encoded_bytes).map(drop),
            Some(b't' | b'f') => self.boolean().map(drop),
            Some(b'n') => self.null(),
            None => Err(self.error("EOF while parsing a value")),
            _ => {
                self.take()?;
                Err(self.error("expected value"))
            }
        }
    }
}
