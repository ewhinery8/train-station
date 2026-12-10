//! Writes deliberately wrong copies of a checkpoint so the tutorial and tests can show that each
//! kind of damage is rejected before the application model changes.
use std::fs;
use std::path::Path;

use train_station::io::{Archive, Limits, LoadContext, save_archive};
use train_station::{F64_DTYPE, Tensor, default_runtime};

use crate::checkpoint::write_options;
use crate::error::ExampleError;

/// One way to damage a checkpoint.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Alteration {
    /// An entry has another name.
    RenameEntry,
    /// The weight has the same element count in another shape.
    ReshapeWeight,
    /// The weight is F64 instead of F32.
    RetypeWeight,
    /// The manifest declares another format version.
    Version,
    /// The manifest declares another feature count.
    Dimension,
    /// The file ends in the middle of the payload.
    Truncate,
    /// One payload byte is flipped; the declared digest no longer matches.
    FlipByte,
}

impl Alteration {
    pub const ALL: [Self; 7] = [
        Self::RenameEntry,
        Self::ReshapeWeight,
        Self::RetypeWeight,
        Self::Version,
        Self::Dimension,
        Self::Truncate,
        Self::FlipByte,
    ];

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::RenameEntry => "renamed entry",
            Self::ReshapeWeight => "reshaped weight",
            Self::RetypeWeight => "F64 weight",
            Self::Version => "manifest version 2",
            Self::Dimension => "manifest features 5",
            Self::Truncate => "truncated file",
            Self::FlipByte => "flipped payload byte",
        }
    }
}

/// Where the entry alterations act. Only they need it: the byte and manifest alterations work
/// on any archive.
fn weight_of(entries: &[(String, Tensor)]) -> Result<usize, ExampleError> {
    entries
        .iter()
        .position(|(name, _)| name == "model.weight")
        .ok_or_else(|| ExampleError::Check("the source has no model.weight".into()))
}

/// Writes `destination` as a damaged copy of the checkpoint `source`. `Truncate`, `FlipByte` and
/// `Version` accept any archive written with the manifest keys of [`crate::artifact::Manifest`];
/// the entry alterations need a `model.weight` entry and `Dimension` a `model.features` field.
pub fn tamper(
    source: &Path,
    destination: &Path,
    alteration: Alteration,
) -> Result<(), ExampleError> {
    if matches!(alteration, Alteration::Truncate | Alteration::FlipByte) {
        let mut bytes = fs::read(source)?;
        if alteration == Alteration::Truncate {
            bytes.truncate(bytes.len() / 2);
        } else if let Some(last) = bytes.last_mut() {
            *last ^= 0x01;
        }

        fs::write(destination, bytes)?;
        return Ok(());
    }

    let mut archive = Archive::open_file(source, Limits::default())?;
    let mut fields = archive.metadata().application().clone();
    let runtime = default_runtime()?;
    let mut entries = archive.load_all(&LoadContext::new(&runtime))?;

    match alteration {
        Alteration::RenameEntry => {
            let weight = weight_of(&entries)?;
            entries[weight].0 = "model.kernel".into();
        }
        Alteration::ReshapeWeight => {
            let weight = weight_of(&entries)?;
            entries[weight].1 = entries[weight].1.reshape(&[2, 2])?;
        }
        Alteration::RetypeWeight => {
            let weight = weight_of(&entries)?;
            entries[weight].1 = entries[weight].1.cast(&F64_DTYPE)?;
        }
        Alteration::Version => {
            fields.insert("example.version", "2")?;
        }
        Alteration::Dimension => {
            fields.insert("model.features", "5")?;
        }
        Alteration::Truncate | Alteration::FlipByte => unreachable!("handled above"),
    }

    let borrowed: Vec<(&str, &Tensor)> = entries
        .iter()
        .map(|(name, tensor)| (name.as_str(), tensor))
        .collect();
    save_archive(destination, &borrowed, &write_options(fields))?;
    Ok(())
}
