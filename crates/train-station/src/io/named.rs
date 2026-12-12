//! One-call persistence of named tensor collections, such as a model's parameters.
use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::path::Path;

use crate::io::{Archive, ArchiveOptions, IoError, LoadContext, save_archive};
use crate::{Tensor, default_runtime};

/// Atomically replaces the file at `path` with a safetensors-compatible archive of the named
/// tensors, with the default [`ArchiveOptions`] (`torch.save(model.state_dict())`,
/// `safetensors.torch.save_file`).
///
/// `entries` is a slice, array, `Vec` or iterator of `(name, &tensor)` pairs. For digests,
/// application fields, the portable profile or durability, use [`save_archive`].
///
/// # Errors
/// The errors of [`save_archive`].
///
/// # Examples
///
/// ```
/// use train_station::Tensor;
/// use train_station::io::{load_named, save_named};
///
/// let weight = Tensor::from_slice(&[1.0_f32, 2.0])?.requires_grad(true)?;
/// let bias = Tensor::from_slice(&[0.5_f32])?;
/// let path = std::env::temp_dir().join("train_station_named_doc.safetensors");
///
/// save_named(&path, [("weight", &weight), ("bias", &bias)])?;
/// let loaded = load_named(&path)?;
/// assert_eq!(loaded["weight"].to_vec::<f32>()?, [1.0, 2.0]);
/// assert!(loaded["weight"].tracks_grad());
/// std::fs::remove_file(&path)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn save_named<'t, E>(
    path: impl AsRef<Path>,
    entries: impl IntoIterator<Item = E>,
) -> Result<(), IoError>
where
    E: Borrow<(&'t str, &'t Tensor)>,
{
    let entries: Vec<(&str, &Tensor)> = entries.into_iter().map(|entry| *entry.borrow()).collect();
    save_archive(path, &entries, &ArchiveOptions::default())
}

/// Loads every entry of the archive file at `path` onto the calling thread's runtime with the
/// default read limits, keyed by name (`safetensors.torch.load_file`).
///
/// # Errors
/// The errors of [`load_named_with`], and [`IoErrorKind::Tensor`](crate::io::IoErrorKind::Tensor)
/// if the calling thread has no runtime and cannot create one.
pub fn load_named(path: impl AsRef<Path>) -> Result<BTreeMap<String, Tensor>, IoError> {
    let runtime = default_runtime()?;
    load_named_with(path, &LoadContext::new(&runtime))
}

/// Loads every entry of the archive file at `path` with `context`, keyed by name. To inspect
/// entries or load only some, open an [`Archive`].
///
/// # Errors
/// The errors of [`Archive::open_file_with`] and [`Archive::load_all`].
pub fn load_named_with(
    path: impl AsRef<Path>,
    context: &LoadContext<'_>,
) -> Result<BTreeMap<String, Tensor>, IoError> {
    let mut archive = Archive::open_file_with(path, context)?;
    Ok(archive.load_all(context)?.into_iter().collect())
}
