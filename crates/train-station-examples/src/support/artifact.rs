//! Named-Tensor model archives with an application manifest, for any model built on a
//! [`Parameters`]: weights and running statistics as archive entries, dimensions and
//! program identity as manifest text. Loading follows the checkpoint rules of
//! [`crate::checkpoint`]: the manifest and every entry's name, shape and dtype are validated from
//! the header before a payload byte is read, all Tensors are loaded into locals, and only then
//! does the store change, so a rejected file leaves the application model untouched.
use std::path::Path;

use train_station::Tensor;
use train_station::io::{ApplicationFields, save_archive};

use crate::checkpoint::{
    check_entries, check_trainable, expect_field, load_entries, open_archive, parsed_steps,
    write_options,
};
use crate::error::ExampleError;
use crate::store::Parameters;

pub const FORMAT: &str = "train-station-examples.model";
pub const VERSION: &str = "1";

/// Identity and dimensions a model file must agree with: the program that wrote it plus any
/// number of `key = value` application fields (widths, channel counts, activation names).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Manifest {
    fields: Vec<(String, String)>,
}

impl Manifest {
    pub fn new(program: &str) -> Self {
        Self {
            fields: vec![
                ("example.format".into(), FORMAT.into()),
                ("example.version".into(), VERSION.into()),
                ("example.kind".into(), program.into()),
            ],
        }
    }

    /// Adds one application field.
    #[must_use]
    pub fn with(mut self, key: &str, value: impl ToString) -> Self {
        self.fields.push((key.to_owned(), value.to_string()));
        self
    }

    /// Adds a list of integers as one field: a counter, a random key (`[seed, counter]`) or
    /// optimizer step counts. [`read_words`] reads it back from the header alone.
    #[must_use]
    pub fn with_words(self, key: &str, words: &[u64]) -> Self {
        let words: Vec<String> = words.iter().map(u64::to_string).collect();
        self.with(key, words.join(","))
    }

    fn application(&self) -> Result<ApplicationFields, ExampleError> {
        let mut fields = ApplicationFields::new();
        for (key, value) in &self.fields {
            fields.insert(key.as_str(), value.as_str())?;
        }
        Ok(fields)
    }
}

/// Writes every store entry plus `extras` (for example reference logits used to prove a reload).
pub fn save_model(
    path: &Path,
    manifest: &Manifest,
    (store, extras): (&Parameters, &[(&str, &Tensor)]),
) -> Result<(), ExampleError> {
    let mut entries = store.entries();
    entries.extend_from_slice(extras);
    save_archive(path, &entries, &write_options(manifest.application()?))?;
    Ok(())
}

/// Validates `path` against `manifest`, the store's names and shapes, the `extras`
/// `(name, shape)` list, and that every parameter was saved requiring gradients; then replaces
/// the store's values and returns the extras in order. Parameters come back as new trainable
/// leaves; buffers and extras load as they were saved.
pub fn load_model(
    path: &Path,
    manifest: &Manifest,
    (store, extras): (&mut Parameters, &[(&str, &[usize])]),
) -> Result<Vec<Tensor>, ExampleError> {
    let mut archive = open_archive(path)?;

    for (key, value) in &manifest.fields {
        expect_field(&archive, key, value)?;
    }

    let mut expected = store.entry_shapes();
    for (name, shape) in extras {
        expected.push(((*name).to_owned(), shape.to_vec()));
    }

    check_entries(&archive, &expected)?;
    check_trainable(&archive, store.names())?;
    let mut loaded = load_entries(&mut archive, &expected, true)?;
    let extra_tensors = loaded.split_off(loaded.len() - extras.len());
    store.assign(loaded)?;

    Ok(extra_tensors)
}

/// Reads the `count` integers (at least one) that a [`Manifest::with_words`] field holds in the
/// file at `path`. Only the header is read, so no Tensor is loaded and no model changes; a
/// missing or malformed field is rejected.
pub fn read_words(path: &Path, key: &str, count: usize) -> Result<Vec<u64>, ExampleError> {
    parsed_steps(&open_archive(path)?, (key, count))
}
