//! Metadata accounting and bounded owned JSON parsing.
use std::io::Read;

use crate::io::limits::{at_least, exceeded};
use crate::io::{IoError, JsonNumber, JsonObject, JsonValue, Limits};

use super::lexer::{Lexer, retag};
use super::metadata::{JsonMetadata, NODE};
use super::schema::{METADATA_FIELDS, SOURCE_FIELDS};

pub(in crate::io) struct State {
    pub(super) limits: Limits,
    budget: usize,
}

impl State {
    pub(in crate::io) fn new(limits: Limits) -> Self {
        Self {
            limits,
            budget: limits.spec().metadata_bytes,
        }
    }

    pub(in crate::io) fn charge(&mut self, bytes: usize) -> Result<(), IoError> {
        let limit = self.limits.spec().metadata_bytes;
        self.budget = self.budget.checked_sub(bytes).ok_or_else(|| {
            exceeded(
                "metadata_bytes",
                limit,
                at_least((limit - self.budget).saturating_add(bytes)),
            )
        })?;
        Ok(())
    }

    /// Names a token that outgrew the remaining metadata budget.
    fn overflow(&self, error: IoError) -> IoError {
        retag(
            error,
            "metadata_bytes",
            self.limits.spec().metadata_bytes - self.budget,
        )
    }

    pub(in crate::io) fn text<R: Read>(
        &mut self,
        lexer: &mut Lexer<R>,
        charged: bool,
    ) -> Result<String, IoError> {
        let maximum = if charged {
            self.limits.spec().name_bytes.min(self.budget)
        } else {
            self.limits.spec().name_bytes
        };

        let text = lexer.string(maximum).map_err(|error| {
            if charged && self.budget < self.limits.spec().name_bytes {
                self.overflow(error)
            } else {
                retag(error, "name_bytes", 0)
            }
        })?;

        if charged {
            self.charge(text.len())?;
        }

        Ok(text)
    }
}

pub(in crate::io) fn key<R: Read>(lexer: &mut Lexer<R>, names: &[&str]) -> Result<usize, IoError> {
    // Closed schema names never need a token larger than the longest admitted spelling.
    let name = lexer.string(lexer.token_limit())?;
    names
        .iter()
        .position(|known| *known == name)
        .ok_or_else(|| lexer.error("unknown member name"))
}

pub(in crate::io) fn first<R: Read>(
    lexer: &mut Lexer<R>,
    seen: &mut u32,
    index: usize,
) -> Result<(), IoError> {
    if *seen & (1 << index) != 0 {
        return Err(lexer.number_error("duplicate member name"));
    }
    *seen |= 1 << index;
    Ok(())
}

pub(in crate::io) fn metadata<R: Read>(
    lexer: &mut Lexer<R>,
    state: &mut State,
) -> Result<JsonMetadata, IoError> {
    lexer.begin(b'{')?;
    state.charge(NODE)?;
    let (mut started, mut seen, mut metadata) = (true, 0, JsonMetadata::new());

    while lexer.next(&mut started, b'}')? {
        let name = lexer
            .string(state.budget)
            .map_err(|error| state.overflow(error))?;
        let index = METADATA_FIELDS
            .iter()
            .position(|known| *known == name)
            .ok_or_else(|| lexer.number_error("unknown member name"))?;

        first(lexer, &mut seen, index)?;
        state.charge(METADATA_FIELDS[index].len())?;
        lexer.colon()?;

        match index {
            0 => metadata.name = Some(state.text(lexer, true)?),
            1 => {
                lexer.begin(b'[')?;
                state.charge(NODE)?;
                let mut started = true;
                while lexer.next(&mut started, b']')? {
                    metadata.tags.push(state.text(lexer, true)?);
                }
            }
            2 => source(lexer, state, &mut metadata)?,
            _ => metadata.application = Some(application(lexer, state)?),
        }
    }

    Ok(metadata)
}

fn source<R: Read>(
    lexer: &mut Lexer<R>,
    state: &mut State,
    metadata: &mut JsonMetadata,
) -> Result<(), IoError> {
    lexer.begin(b'{')?;
    state.charge(NODE)?;
    let (mut started, mut seen) = (true, 0);

    while lexer.next(&mut started, b'}')? {
        let name = lexer
            .string(state.budget)
            .map_err(|error| state.overflow(error))?;
        let index = SOURCE_FIELDS
            .iter()
            .position(|known| *known == name)
            .ok_or_else(|| lexer.number_error("unknown member name"))?;

        first(lexer, &mut seen, index)?;
        state.charge(SOURCE_FIELDS[index].len())?;
        lexer.colon()?;

        if index == 0 {
            metadata.source_device = Some(state.text(lexer, true)?);
        } else {
            state.charge(NODE)?;
            metadata.tracking = Some(lexer.boolean()?);
        }
    }

    Ok(())
}

/// Application strings are charged by decoded length; all other nodes cost eight bytes.
pub(in crate::io) fn application<R: Read>(
    lexer: &mut Lexer<R>,
    state: &mut State,
) -> Result<JsonValue, IoError> {
    match lexer.peek()? {
        Some(b'"') => {
            let text = lexer
                .string(state.budget)
                .map_err(|error| state.overflow(error))?;
            state.charge(text.len())?;
            Ok(JsonValue::String(text))
        }
        Some(b'[') => {
            lexer.begin(b'[')?;
            state.charge(NODE)?;
            let (mut started, mut items) = (true, Vec::new());
            while lexer.next(&mut started, b']')? {
                items.push(application(lexer, state)?);
            }
            Ok(JsonValue::Array(items))
        }
        Some(b'{') => {
            lexer.begin(b'{')?;
            state.charge(NODE)?;
            let (mut started, mut members) = (true, JsonObject::new());
            while lexer.next(&mut started, b'}')? {
                let name = lexer
                    .string(state.budget)
                    .map_err(|error| state.overflow(error))?;
                if members.contains_key(&name) {
                    return Err(lexer.number_error("duplicate member name"));
                }
                state.charge(name.len())?;
                lexer.colon()?;
                members.insert(name, application(lexer, state)?);
            }
            Ok(JsonValue::Object(members))
        }
        Some(b't' | b'f') => {
            state.charge(NODE)?;
            lexer.boolean().map(JsonValue::Bool)
        }
        Some(b'n') => {
            state.charge(NODE)?;
            lexer.null()?;
            Ok(JsonValue::Null)
        }
        Some(b'-' | b'0'..=b'9') => {
            state.charge(NODE)?;
            let text = lexer
                .number(state.budget)
                .map_err(|error| state.overflow(error))?;

            let normalized_length = if text.parse::<u64>().is_ok() || text.parse::<i64>().is_ok() {
                if text == "-0" { 1 } else { text.len() }
            } else {
                text.len()
                    + usize::from(text.find(['e', 'E']).is_some_and(|position| {
                        !matches!(text.as_bytes().get(position + 1), Some(b'+' | b'-'))
                    }))
            };

            state.charge(normalized_length)?;
            let text = canonical_number(text);
            JsonNumber::try_new(text).map(JsonValue::Number)
        }
        _ => {
            lexer.skip()?;
            unreachable!("skip fails on an invalid scalar")
        }
    }
}

fn canonical_number(mut text: String) -> String {
    if let Ok(value) = text.parse::<u64>() {
        return value.to_string();
    }
    if let Ok(value) = text.parse::<i64>() {
        return value.to_string();
    }

    if let Some(position) = text.find(['e', 'E']) {
        text.replace_range(position..position + 1, "e");
        if !matches!(text.as_bytes().get(position + 1), Some(b'+' | b'-')) {
            text.insert(position + 1, '+');
        }
    }

    text
}
