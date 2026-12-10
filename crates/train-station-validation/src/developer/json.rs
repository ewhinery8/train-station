//! Completed JSON export and import probes; persistence has no matched LibTorch owner.
use std::cell::RefCell;
use std::hint::black_box;
use std::io::Cursor;

use train_station::io::{JsonFormat, JsonOptions, LoadContext, TensorIo};
use train_station::{Tensor, default_runtime};

use crate::developer::binary::{ObservedWriter, codec};
use crate::{ValidationError, ValidationErrorKind};

/// Repetitions of the many-small-tensor workload per timed call.
const MANY: usize = 1024;

thread_local! {
    /// Documents prepared by the warm-up calls, so timed import excludes export.
    static DOCUMENTS: RefCell<Vec<(String, String)>> = const { RefCell::new(Vec::new()) };
}

/// Modes 0..=5 run once, 6..=11 repeat `MANY` times. Within a block: 0 compact string,
/// 1 pretty string, 2 compact stream, 3 pretty stream, 4 compact import, 5 pretty import.
pub(crate) fn apply(input: &Tensor, mode: u32) -> Result<Tensor, ValidationError> {
    if mode > 11 {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "unknown json probe mode",
        ));
    }

    let format = if mode.is_multiple_of(2) {
        JsonFormat::Compact
    } else {
        JsonFormat::Pretty
    };
    let operation = (mode % 6) as usize;
    let repeat = if mode < 6 { 1 } else { MANY };
    let options = JsonOptions::default().with_format(format);
    let mut output = None;
    for _ in 0..repeat {
        match operation {
            0 | 1 => {
                black_box(input.to_json_with(&options).map_err(codec)?);
            }
            2 | 3 => input.write_json(ObservedWriter, &options).map_err(codec)?,
            _ => output = Some(import(input, format)?),
        }
    }
    Ok(output.unwrap_or_else(|| input.clone()))
}

fn import(input: &Tensor, format: JsonFormat) -> Result<Tensor, ValidationError> {
    let key = format!("{:?}{format:?}", input.shape());
    let document = DOCUMENTS.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some((_, text)) = cache.iter().find(|(known, _)| *known == key) {
            return Ok(text.clone());
        }

        let text = input
            .to_json_with(&JsonOptions::default().with_format(format))
            .map_err(codec)?;
        cache.push((key, text.clone()));
        Ok::<_, ValidationError>(text)
    })?;

    let runtime = default_runtime()
        .map_err(|error| ValidationError::operation(error.kind(), error.to_string()))?;
    Tensor::read_json(Cursor::new(document), &LoadContext::new(&runtime)).map_err(codec)
}

#[cfg(test)]
mod tests;
