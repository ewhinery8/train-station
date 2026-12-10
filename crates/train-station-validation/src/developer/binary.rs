//! Completed binary archive export/import probes beside the JSON ones;
//! persistence has no matched LibTorch owner.
use std::cell::RefCell;
use std::fs;
use std::hint::black_box;
use std::io::{self, Cursor, Write};
use std::path::PathBuf;

use train_station::io::{
    Archive, ArchiveOptions, Durability, JsonOptions, Limits, LoadContext, TensorIo, write_archive,
};
use train_station::{Tensor, default_runtime};

use crate::{ValidationError, ValidationErrorKind};

/// Repetitions of the many-small-tensor workload per timed call.
const MANY: usize = 1024;
/// Modes below this run once; the same modes plus this offset repeat `MANY` times.
const BASE_MODES: u32 = 32;
/// Entries in the selected-versus-all archive.
const ENTRIES: usize = 16;

/// Inputs prepared by warm-up calls so timed work excludes preparation, keyed by shape.
struct Prepared {
    key: String,
    json: String,
    archive: Vec<u8>,
    digested: Vec<u8>,
    multiple: Vec<u8>,
    json_path: PathBuf,
    archive_path: PathBuf,
}
thread_local! {
    static PREPARED: RefCell<Vec<Prepared>> = const { RefCell::new(Vec::new()) };
}

impl Drop for Prepared {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.json_path);
        let _ = fs::remove_file(&self.archive_path);
    }
}

/// Modes (before the repeat offset): 0 JSON stream export, 1 binary stream export, 2 binary
/// stream export with digests, 3 JSON import, 4 binary import, 5 binary import verifying
/// digests, 6 `to_binary`, 7 binary file save, 8 JSON file save, 9 binary file load, 10 JSON
/// file load, 11 binary file save with digests, 12 durable binary save, 13 durable JSON save,
/// 14 load one of sixteen entries (digests verified), 15 load all sixteen, 16 `to_json` owned
/// `String`.
pub(crate) fn apply(input: &Tensor, mode: u32) -> Result<Tensor, ValidationError> {
    if mode >= 2 * BASE_MODES {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "unknown binary probe mode",
        ));
    }

    let operation = mode % BASE_MODES;
    let repeat = if mode < BASE_MODES { 1 } else { MANY };
    let mut output = None;

    for _ in 0..repeat {
        output = run(input, operation)?.or(output);
    }

    Ok(output.unwrap_or_else(|| input.clone()))
}

fn run(input: &Tensor, operation: u32) -> Result<Option<Tensor>, ValidationError> {
    let plain = ArchiveOptions::default();
    let digests = ArchiveOptions::default().with_digests(true);
    let json = JsonOptions::default();

    Ok(match operation {
        0 => {
            input.write_json(ObservedWriter, &json).map_err(codec)?;
            None
        }
        1 | 2 => {
            let options = if operation == 1 { &plain } else { &digests };
            input.write_binary(ObservedWriter, options).map_err(codec)?;
            None
        }
        6 => {
            black_box(input.to_binary(&plain).map_err(codec)?);
            None
        }
        16 => {
            black_box(input.to_json_with(&json).map_err(codec)?);
            None
        }
        8 | 13 => {
            let durability = if operation == 8 {
                Durability::Flush
            } else {
                Durability::Sync
            };
            let path = prepared(input, |prepared| prepared.json_path.clone())?;
            input
                .save_json(&path, &json.with_durability(durability))
                .map_err(codec)?;
            None
        }
        7 | 11 | 12 => {
            let options = match operation {
                7 => plain,
                11 => digests,
                _ => plain.with_durability(Durability::Sync),
            };
            let path = prepared(input, |prepared| prepared.archive_path.clone())?;
            input.save_binary(&path, &options).map_err(codec)?;
            None
        }
        _ => Some(import(input, operation)?),
    })
}

fn import(input: &Tensor, operation: u32) -> Result<Tensor, ValidationError> {
    let runtime = default_runtime()
        .map_err(|error| ValidationError::operation(error.kind(), error.to_string()))?;
    let context = LoadContext::new(&runtime);
    prepared(input, |prepared| match operation {
        3 => Tensor::from_json(&prepared.json, &context),
        4 => Tensor::from_binary(&prepared.archive, &context),
        5 => Tensor::from_binary(&prepared.digested, &context),
        9 => Tensor::load_binary(&prepared.archive_path, &context),
        10 => Tensor::load_json(&prepared.json_path, &context),
        _ => select(&prepared.multiple, operation == 14, &context),
    })?
    .map_err(codec)
}

/// Opens the sixteen-entry archive and loads one entry or all of them.
fn select(
    bytes: &[u8],
    one: bool,
    context: &LoadContext<'_>,
) -> Result<Tensor, train_station::io::IoError> {
    let mut archive = Archive::open(Cursor::new(bytes), Limits::default())?;
    let mut loaded = if one {
        archive.load(&["w07"], context)?
    } else {
        archive.load_all(context)?
    };

    Ok(loaded
        .pop()
        .map(|(_, tensor)| tensor)
        .expect("at least one entry"))
}

/// Runs `body` over the prepared inputs for this input's shape, preparing them first if needed.
fn prepared<T>(input: &Tensor, body: impl FnOnce(&Prepared) -> T) -> Result<T, ValidationError> {
    let key = format!("{:?}", input.shape());
    PREPARED.with(|cache| {
        let mut cache = cache.borrow_mut();

        if let Some(found) = cache.iter().find(|known| known.key == key) {
            return Ok(body(found));
        }

        let directory = std::env::temp_dir();
        let stem = format!("archive-probe-{}-{}", std::process::id(), cache.len());
        let plain = ArchiveOptions::default();
        let digests = ArchiveOptions::default().with_digests(true);
        let names: Vec<String> = (0..ENTRIES).map(|index| format!("w{index:02}")).collect();
        let entries: Vec<(&str, &Tensor)> =
            names.iter().map(|name| (name.as_str(), input)).collect();
        let mut multiple = Vec::new();
        write_archive(&mut multiple, &entries, &digests).map_err(codec)?;

        let built = Prepared {
            key,
            json: input.to_json().map_err(codec)?,
            archive: input.to_binary(&plain).map_err(codec)?,
            digested: input.to_binary(&digests).map_err(codec)?,
            multiple,
            json_path: directory.join(format!("{stem}.json")),
            archive_path: directory.join(format!("{stem}.safetensors")),
        };

        fs::write(&built.json_path, built.json.as_bytes()).map_err(io_error)?;
        fs::write(&built.archive_path, &built.archive).map_err(io_error)?;
        let result = body(&built);

        cache.push(built);
        Ok(result)
    })
}

/// Exposes each complete output span to the optimizer barrier.
pub(crate) struct ObservedWriter;
impl Write for ObservedWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        black_box(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(crate) fn codec(error: train_station::io::IoError) -> ValidationError {
    ValidationError::new(ValidationErrorKind::Codec, error.to_string())
}

fn io_error(error: io::Error) -> ValidationError {
    ValidationError::new(ValidationErrorKind::Setup, error.to_string())
}

#[cfg(test)]
mod tests;
