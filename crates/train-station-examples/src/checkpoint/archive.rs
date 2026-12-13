//! Archive helpers shared by every checkpoint format: write and read options, manifest field
//! access and parsing, and entry validation and loading.

use std::fs::File;
use std::path::Path;
use std::str::FromStr;

use train_station::io::{
    ApplicationFields, Archive, ArchiveOptions, ArchiveProfile, LoadContext, ProfileRequirement,
};
use train_station::{Runtime, Tensor, default_runtime};

use crate::error::{ExampleError, Mismatch};
use crate::optimizers::AdamW;

/// Binary archive options shared by every artifact: the Train Station profile with per-entry
/// SHA-256 digests, which loading requires.
pub(crate) fn write_options(fields: ApplicationFields) -> ArchiveOptions<'static> {
    ArchiveOptions::default()
        .with_profile(ArchiveProfile::TrainStationV1)
        .with_digests(true)
        .with_application(fields)
}

pub(crate) fn rejected(mismatch: Mismatch, message: impl Into<String>) -> ExampleError {
    ExampleError::Checkpoint(mismatch, message.into())
}

/// Read policy shared by every artifact: the Train Station profile with a digest on every entry.
fn read_context(runtime: &Runtime) -> LoadContext<'_> {
    LoadContext::new(runtime)
        .with_required_profile(ProfileRequirement::TrainStationV1)
        .with_required_digests(true)
}

pub(crate) fn open_archive(path: &Path) -> Result<Archive<File>, ExampleError> {
    let runtime = default_runtime()?;
    Ok(Archive::open_file_with(path, &read_context(&runtime))?)
}

pub(crate) fn field<'a>(archive: &'a Archive<File>, key: &str) -> Result<&'a str, ExampleError> {
    archive.metadata().application().get(key).ok_or_else(|| {
        rejected(
            Mismatch::Manifest,
            format!("manifest field `{key}` is missing"),
        )
    })
}

pub(crate) fn parsed<Value: FromStr>(
    archive: &Archive<File>,
    key: &str,
) -> Result<Value, ExampleError> {
    field(archive, key)?.parse().map_err(|_| {
        rejected(
            Mismatch::Manifest,
            format!("manifest field `{key}` is invalid"),
        )
    })
}

/// The optimizer's per-parameter step counts as comma-separated manifest text.
pub(crate) fn steps_text(optimizer: &AdamW) -> String {
    let steps: Vec<String> = optimizer.steps().iter().map(u64::to_string).collect();
    steps.join(",")
}

/// Reads the [`steps_text`] stored under `key`; it must hold exactly `count` step counts.
pub(crate) fn parsed_steps(
    archive: &Archive<File>,
    (key, count): (&str, usize),
) -> Result<Vec<u64>, ExampleError> {
    field(archive, key)?
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<u64>, _>>()
        .ok()
        .filter(|steps| steps.len() == count)
        .ok_or_else(|| rejected(Mismatch::Manifest, format!("`{key}` is invalid")))
}

pub(crate) fn expect_field(
    archive: &Archive<File>,
    key: &str,
    expected: &str,
) -> Result<(), ExampleError> {
    let found = field(archive, key)?;

    if found == expected {
        return Ok(());
    }

    let mismatch = if key == "example.version" {
        Mismatch::Version
    } else {
        Mismatch::Manifest
    };

    Err(rejected(
        mismatch,
        format!("`{key}` is `{found}`, this program needs `{expected}`"),
    ))
}

/// Header-only check of names, shapes and dtypes; no payload byte is read.
pub(crate) fn check_entries(
    archive: &Archive<File>,
    expected: &[(String, Vec<usize>)],
) -> Result<(), ExampleError> {
    if archive.entries().len() != expected.len() {
        return Err(rejected(
            Mismatch::EntryName,
            format!(
                "archive has {} entries, expected {}",
                archive.entries().len(),
                expected.len()
            ),
        ));
    }

    for (name, shape) in expected {
        let entry = archive
            .entry(name)
            .ok_or_else(|| rejected(Mismatch::EntryName, format!("entry `{name}` is missing")))?;

        if entry.shape() != shape.as_slice() {
            return Err(rejected(
                Mismatch::EntryShape,
                format!(
                    "entry `{name}` has shape {:?}, expected {shape:?}",
                    entry.shape()
                ),
            ));
        }

        if entry.dtype_name() != "f32" {
            return Err(rejected(
                Mismatch::EntryDtype,
                format!(
                    "entry `{name}` has dtype {}, expected f32",
                    entry.dtype_name()
                ),
            ));
        }
    }

    Ok(())
}

/// Header-only check that every entry in `parameters` was saved requiring gradients, so it loads
/// as a trainable leaf.
pub(crate) fn check_trainable(
    archive: &Archive<File>,
    parameters: impl IntoIterator<Item = impl AsRef<str>>,
) -> Result<(), ExampleError> {
    for name in parameters {
        let name = name.as_ref();
        if !archive
            .entry(name)
            .is_some_and(|entry| entry.requires_grad())
        {
            return Err(rejected(
                Mismatch::EntryRequiresGrad,
                format!("parameter `{name}` was not saved with requires_grad"),
            ));
        }
    }

    Ok(())
}

/// Loads exactly `expected`, in order, as fresh CPU leaves. With `restore_requires_grad` an entry
/// saved while it required gradients comes back as a trainable leaf; without it every entry is
/// plain data.
pub(crate) fn load_entries(
    archive: &mut Archive<File>,
    expected: &[(String, Vec<usize>)],
    restore_requires_grad: bool,
) -> Result<Vec<Tensor>, ExampleError> {
    let runtime = default_runtime()?;
    let context = read_context(&runtime).with_restore_requires_grad(restore_requires_grad);

    let names: Vec<&str> = expected.iter().map(|(name, _)| name.as_str()).collect();
    let loaded = archive.load(&names, &context)?;

    Ok(loaded.into_iter().map(|(_, tensor)| tensor).collect())
}
