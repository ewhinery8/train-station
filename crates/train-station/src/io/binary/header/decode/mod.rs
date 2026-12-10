//! Pull decoding of header rows under their admitted policy bounds.
use std::io::Read;

use crate::io::binary::header::{METADATA_KEY, RawHeader, RawTensor};
use crate::io::json::lexer::Lexer;
use crate::io::limits::limit;
use crate::io::{IoError, IoErrorKind, Limits};

/// Parses only the admitted header, retaining no payload tokens.
pub(in crate::io::binary) fn parse(bytes: &[u8], limits: &Limits) -> Result<RawHeader, IoError> {
    if bytes.first() != Some(&b'{') {
        return Err(IoError::malformed(
            "safetensors header does not begin with `{`",
        ));
    }

    let end = bytes
        .iter()
        .rposition(|byte| *byte != b' ')
        .map_or(0, |position| position + 1);

    if bytes[..end].last() != Some(&b'}') {
        return Err(IoError::malformed(
            "safetensors header has content after the closing brace other than spaces",
        ));
    }
    let mut lexer = Lexer::new(&bytes[..end], *limits);
    let result = root(&mut lexer, limits).and_then(|header| lexer.end().map(|()| header));

    result.map_err(|error| match error.kind() {
        IoErrorKind::MalformedData => {
            IoError::malformed(format!("invalid safetensors header: {error}"))
        }
        _ => error,
    })
}

fn root<R: Read>(lexer: &mut Lexer<R>, limits: &Limits) -> Result<RawHeader, IoError> {
    lexer.begin(b'{')?;
    let mut header = RawHeader::default();
    let mut first = true;

    while lexer.next(&mut first, b'}')? {
        // The reserved root member is exempt from the entry-name length bound.
        let key = name(lexer, limits.spec().name_bytes.max(METADATA_KEY.len()))?;
        if key == METADATA_KEY {
            if header.metadata.is_some() {
                return Err(lexer.error("repeated __metadata__ member"));
            }
            lexer.colon()?;
            header.metadata = Some(strings(lexer, limits)?);
        } else {
            if header.tensors.len() >= limits.spec().entries {
                return Err(limit("header entry count exceeds policy"));
            }
            limits.check_name(&key)?;
            lexer.colon()?;
            header.tensors.push(fields(lexer, key, limits)?);
        }
    }

    Ok(header)
}

fn strings<R: Read>(
    lexer: &mut Lexer<R>,
    limits: &Limits,
) -> Result<Vec<(String, String)>, IoError> {
    lexer.begin(b'{')?;
    let mut pairs = Vec::new();
    let mut first = true;

    while lexer.next(&mut first, b'}')? {
        let key = name(lexer, limits.spec().name_bytes)?;
        lexer.colon()?;
        let value = text(lexer, limits.spec().metadata_bytes)?;
        pairs.push((key, value));
    }

    Ok(pairs)
}

fn name<R: Read>(lexer: &mut Lexer<R>, maximum: usize) -> Result<String, IoError> {
    lexer.string(maximum).map_err(|error| {
        if error.kind() == IoErrorKind::Limit && error.to_string() == "decoded token exceeds policy"
        {
            limit("decoded name exceeds policy")
        } else {
            error
        }
    })
}

fn text<R: Read>(lexer: &mut Lexer<R>, maximum: usize) -> Result<String, IoError> {
    if matches!(lexer.peek()?, Some(b'{' | b'[')) {
        return Err(lexer.error("expected a string"));
    }
    // Slice-backed header type errors stop before the numeric lookahead byte.
    if matches!(lexer.peek()?, Some(b'-' | b'0'..=b'9')) {
        lexer.skip()?;
        return Err(lexer.error("expected a string"));
    }

    lexer.string(maximum)
}

fn fields<R: Read>(
    lexer: &mut Lexer<R>,
    name: String,
    limits: &Limits,
) -> Result<RawTensor, IoError> {
    lexer.begin(b'{')?;
    let (mut dtype, mut shape, mut range) = (None, None, None);
    let mut first = true;
    while lexer.next(&mut first, b'}')? {
        let key = lexer.string(limits.spec().encoded_bytes)?;

        let repeated = match key.as_str() {
            "dtype" => {
                lexer.colon()?;
                dtype
                    .replace(text(lexer, limits.spec().encoded_bytes)?)
                    .is_some()
            }
            "shape" => {
                lexer.colon()?;
                shape.replace(dimensions(lexer, limits)?).is_some()
            }
            "data_offsets" => {
                lexer.colon()?;
                range.replace(offsets(lexer)?).is_some()
            }
            _ => return Err(lexer.error("unknown tensor member")),
        };

        if repeated {
            return Err(lexer.number_error("repeated tensor member"));
        }
    }

    match (dtype, shape, range) {
        (Some(dtype), Some(shape), Some(range)) => Ok(RawTensor {
            name,
            dtype,
            shape,
            range,
        }),
        _ => Err(lexer.error("tensor needs dtype, shape and data_offsets")),
    }
}

fn dimensions<R: Read>(lexer: &mut Lexer<R>, limits: &Limits) -> Result<Vec<u64>, IoError> {
    lexer.begin(b'[')?;
    let mut shape = Vec::new();
    let mut first = true;

    while lexer.next(&mut first, b']')? {
        if shape.len() >= limits.spec().rank {
            return Err(limit("rank exceeds policy"));
        }
        shape.push(lexer.unsigned_exact()?);
    }

    Ok(shape)
}

fn offsets<R: Read>(lexer: &mut Lexer<R>) -> Result<(u64, u64), IoError> {
    lexer.begin(b'[')?;
    let mut first = true;

    if !lexer.next(&mut first, b']')? {
        return Err(lexer.error("data_offsets needs two unsigned integers"));
    }

    let start = lexer.unsigned_exact()?;
    if !lexer.next(&mut first, b']')? {
        return Err(lexer.error("data_offsets needs two unsigned integers"));
    }

    let end = lexer.unsigned_exact()?;
    if lexer.next(&mut first, b']')? {
        return Err(lexer.number_error("data_offsets needs two unsigned integers"));
    }

    Ok((start, end))
}

#[cfg(test)]
mod tests;
