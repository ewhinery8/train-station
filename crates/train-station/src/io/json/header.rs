//! Closed dtype, codec and shape descriptor grammar.
use std::io::Read;

use crate::io::{IoError, IoErrorKind};

use super::lexer::Lexer;
use super::parse::{State, first, key};
use super::schema::{CODEC_OBJECT_FIELDS, DTYPE_OBJECT_FIELDS, Kind, MAX_SHAPE_DIMENSION};

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum DtypeField {
    Builtin(Kind),
    Custom { name: String, version: String },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct CodecField {
    pub(super) name: String,
    pub(super) version: String,
    pub(super) wire_width: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) enum Encoding {
    Values,
    Hex,
}

pub(super) fn dtype<R: Read>(
    lexer: &mut Lexer<R>,
    state: &mut State,
) -> Result<DtypeField, IoError> {
    if lexer.peek()? == Some(b'"') {
        let name = lexer.string(state.limits.spec().encoded_bytes)?;
        return Kind::from_spelling(&name)
            .map(DtypeField::Builtin)
            .ok_or_else(|| {
                IoError::new(IoErrorKind::UnsupportedCodec, "unknown built-in dtype name")
            });
    }

    lexer.begin(b'{')?;
    let (mut started, mut seen, mut name, mut version) = (true, 0, None, None);
    while lexer.next(&mut started, b'}')? {
        let index = key(lexer, &DTYPE_OBJECT_FIELDS)?;
        first(lexer, &mut seen, index)?;
        lexer.colon()?;
        let text = state.text(lexer, false)?;

        if index == 0 {
            name = Some(text);
        } else {
            version = Some(text);
        }
    }

    match (name, version) {
        (Some(name), Some(_)) if Kind::from_spelling(&name).is_some() => {
            Err(lexer.error("built-in dtypes use the string form with values encoding"))
        }
        (Some(name), Some(version)) => Ok(DtypeField::Custom { name, version }),
        _ => Err(lexer.error("custom dtype needs name and version")),
    }
}

pub(super) fn codec<R: Read>(
    lexer: &mut Lexer<R>,
    state: &mut State,
) -> Result<CodecField, IoError> {
    lexer.begin(b'{')?;
    let (mut started, mut seen, mut name, mut version, mut width) = (true, 0, None, None, None);
    while lexer.next(&mut started, b'}')? {
        let index = key(lexer, &CODEC_OBJECT_FIELDS)?;
        first(lexer, &mut seen, index)?;
        lexer.colon()?;

        match index {
            0 => name = Some(state.text(lexer, false)?),
            1 => version = Some(state.text(lexer, false)?),
            _ => {
                width =
                    Some(usize::try_from(lexer.unsigned()?).map_err(|error| lexer.error(error))?)
            }
        }
    }

    match (name, version, width) {
        (Some(name), Some(version), Some(wire_width)) => Ok(CodecField {
            name,
            version,
            wire_width,
        }),
        _ => Err(lexer.error("codec needs name, version and wire_width")),
    }
}

pub(super) fn shape<R: Read>(
    lexer: &mut Lexer<R>,
    state: &mut State,
) -> Result<Vec<usize>, IoError> {
    lexer.begin(b'[')?;
    let (mut started, mut shape) = (true, Vec::new());
    while lexer.next(&mut started, b']')? {
        let dimension = lexer.unsigned()?;

        if shape.len() == state.limits.spec().rank {
            return Err(IoError::new(IoErrorKind::Limit, "rank exceeds policy"));
        }
        if dimension > MAX_SHAPE_DIMENSION {
            return Err(lexer.number_error("dimension exceeds the interchange integer range"));
        }

        shape.push(usize::try_from(dimension).map_err(|error| lexer.error(error))?);
    }

    Ok(shape)
}
