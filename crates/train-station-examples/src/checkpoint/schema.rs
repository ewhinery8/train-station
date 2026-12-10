//! The linear-regression checkpoint layout: format identity, entry names and shapes, and the
//! common manifest fields shared by the inference and training kinds.

use std::fs::File;

use train_station::io::{ApplicationFields, Archive};

use crate::checkpoint::expect_field;
use crate::error::ExampleError;
use crate::model::{FEATURES, OUTPUTS, PARAMETER_NAMES};

pub const FORMAT: &str = "train-station-examples.checkpoint";
pub const VERSION: &str = "1";
/// Identifies the sample stream a saved `GeneratorState` addresses. A different algorithm makes
/// the same key produce different batches, so a resume must refuse it.
pub const RNG_ALGORITHM: &str =
    "train_station GeneratorState counter stream, Box-Muller normal in F64, crate 0.4.0";
const MODEL_NAME: &str = "linear-regression";
const NORMALIZATION_KIND: &str = "standardize-per-feature";
pub(super) const OPTIMIZER_NAME: &str = "adamw";
pub(super) const KIND_INFERENCE: &str = "inference";
pub(super) const KIND_TRAINING: &str = "training";

/// Expected `(name, shape)` entries of an inference export.
pub(super) fn inference_entries() -> Vec<(String, Vec<usize>)> {
    vec![
        ("model.weight".into(), vec![FEATURES, OUTPUTS]),
        ("model.bias".into(), vec![OUTPUTS]),
        ("normalization.mean".into(), vec![FEATURES]),
        ("normalization.std".into(), vec![FEATURES]),
    ]
}

fn parameter_shapes() -> [Vec<usize>; 2] {
    [vec![FEATURES, OUTPUTS], vec![OUTPUTS]]
}

pub(super) fn optimizer_name(kind: &str, index: usize) -> String {
    format!("optimizer.{kind}.{}", PARAMETER_NAMES[index])
}

/// Expected entries of a training checkpoint: the inference entries plus the optimizer moments.
pub(super) fn training_entries(amsgrad: bool) -> Vec<(String, Vec<usize>)> {
    let mut entries = inference_entries();
    let kinds: &[&str] = if amsgrad {
        &["first_moment", "second_moment", "second_moment_max"]
    } else {
        &["first_moment", "second_moment"]
    };

    for kind in kinds {
        for (index, shape) in parameter_shapes().into_iter().enumerate() {
            entries.push((optimizer_name(kind, index), shape));
        }
    }

    entries
}

pub(super) fn insert_all(
    fields: &mut ApplicationFields,
    pairs: &[(&str, String)],
) -> Result<(), ExampleError> {
    for (key, value) in pairs {
        fields.insert(*key, value.as_str())?;
    }
    Ok(())
}

pub(super) fn common_fields(kind: &str) -> Result<ApplicationFields, ExampleError> {
    let mut fields = ApplicationFields::new();
    insert_all(
        &mut fields,
        &[
            ("example.format", FORMAT.into()),
            ("example.version", VERSION.into()),
            ("example.kind", kind.into()),
            ("model.name", MODEL_NAME.into()),
            ("model.features", FEATURES.to_string()),
            ("model.outputs", OUTPUTS.to_string()),
            ("normalization.kind", NORMALIZATION_KIND.into()),
        ],
    )?;
    Ok(fields)
}

/// Checks the fields every artifact carries against this application's model definition.
pub(super) fn check_common(archive: &Archive<File>, kind: &str) -> Result<(), ExampleError> {
    for (key, expected) in [
        ("example.format", FORMAT),
        ("example.version", VERSION),
        ("example.kind", kind),
        ("model.name", MODEL_NAME),
        ("normalization.kind", NORMALIZATION_KIND),
    ] {
        expect_field(archive, key, expected)?;
    }

    expect_field(archive, "model.features", &FEATURES.to_string())?;
    expect_field(archive, "model.outputs", &OUTPUTS.to_string())
}
