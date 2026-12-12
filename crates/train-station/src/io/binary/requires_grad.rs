//! The `train_station.requires_grad` declaration: the entries saved while they required
//! gradients. The format is specified in docs/file-formats.md in the repository.
use crate::io::limits::limit;
use crate::io::{IoError, Limits};

use super::header::{Field, FieldValue};
use super::profile::{bounded_name, json_string, parse_text};

pub(in crate::io) const REQUIRES_GRAD_KEY: &str = "train_station.requires_grad";

/// The `__metadata__` field for `names`, or `None` when no entry requires gradients, so plain
/// data keeps its bytes. Names are written in ascending byte order as a compact JSON array.
pub(super) fn field(mut names: Vec<&str>) -> Option<Field> {
    if names.is_empty() {
        return None;
    }

    names.sort_unstable();
    let mut text = String::from("[");
    for (position, name) in names.iter().enumerate() {
        if position != 0 {
            text.push(',');
        }
        json_string(&mut text, name);
    }
    text.push(']');

    Some(Field {
        key: REQUIRES_GRAD_KEY.to_owned(),
        value: FieldValue::Text(text),
    })
}

/// Name-sorted entry names from the declaration text: a JSON array of distinct strings.
pub(super) fn parse(text: &str, limits: &Limits) -> Result<Vec<String>, IoError> {
    let mut names = parse_text(text, ("requires_grad", limits), |lexer| {
        lexer.begin(b'[')?;
        let mut names = Vec::new();
        let mut first = true;

        while lexer.next(&mut first, b']')? {
            if names.len() >= limits.spec().entries {
                return Err(limit("requires_grad entry count exceeds policy"));
            }

            names.push(bounded_name(lexer, limits.spec().name_bytes)?);
        }

        Ok(names)
    })?;

    names.sort_unstable();
    if names.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(IoError::malformed("repeated requires_grad name"));
    }

    Ok(names)
}
