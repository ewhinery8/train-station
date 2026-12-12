//! Inference exports and full training checkpoints as named binary archives plus an application
//! manifest of string fields. Only Tensor values and text are stored: no Rust object, graph,
//! executable pointer or code. Loading validates the manifest and every entry's name, shape and
//! dtype from the archive header before reading any payload, builds all new state in locals, and
//! only then assigns it, so a rejected checkpoint leaves the application model untouched.
mod archive;
mod read;
mod schema;

pub(crate) use crate::checkpoint::archive::{
    check_entries, check_trainable, expect_field, field, load_entries, open_archive, parsed,
    parsed_steps, rejected, steps_text, write_options,
};
pub use crate::checkpoint::read::{load_inference, restore_checkpoint};
pub use crate::checkpoint::schema::{FORMAT, RNG_ALGORITHM, VERSION};

use std::path::Path;

use train_station::Tensor;
use train_station::io::save_archive;

use crate::checkpoint::schema::{
    KIND_INFERENCE, KIND_TRAINING, OPTIMIZER_NAME, common_fields, insert_all, optimizer_name,
};
use crate::error::ExampleError;
use crate::model::{LinearModel, Normalization};
use crate::training::TrainingState;

/// Writes the inference artifact: parameters and normalization, nothing that resumes training.
pub fn save_inference(
    path: &Path,
    model: &LinearModel,
    normalization: &Normalization,
) -> Result<(), ExampleError> {
    let entries = [
        ("model.weight", model.weight()),
        ("model.bias", model.bias()),
        ("normalization.mean", &normalization.mean),
        ("normalization.std", &normalization.std),
    ];
    save_archive(
        path,
        &entries,
        &write_options(common_fields(KIND_INFERENCE)?),
    )?;
    Ok(())
}

/// Writes the full training state. Call only at a completed update boundary: after
/// `TrainingState::update` returned and before the next batch is drawn.
pub fn save_checkpoint(path: &Path, state: &TrainingState) -> Result<(), ExampleError> {
    let settings = state.optimizer.settings();
    let mut fields = common_fields(KIND_TRAINING)?;

    insert_all(
        &mut fields,
        &[
            ("step", state.step.to_string()),
            ("data.batch", state.batch.to_string()),
            ("optimizer.name", OPTIMIZER_NAME.into()),
            (
                "optimizer.learning_rate",
                settings.learning_rate.to_string(),
            ),
            ("optimizer.beta1", settings.beta1.to_string()),
            ("optimizer.beta2", settings.beta2.to_string()),
            ("optimizer.epsilon", settings.epsilon.to_string()),
            ("optimizer.weight_decay", settings.weight_decay.to_string()),
            ("optimizer.amsgrad", settings.amsgrad.to_string()),
            ("optimizer.steps", steps_text(&state.optimizer)),
            ("rng.algorithm", RNG_ALGORITHM.into()),
            ("rng.seed", state.generator.seed().to_string()),
            ("rng.counter", state.generator.counter().to_string()),
        ],
    )?;

    let mut entries: Vec<(String, &Tensor)> = vec![
        ("model.weight".into(), state.model.weight()),
        ("model.bias".into(), state.model.bias()),
        ("normalization.mean".into(), &state.normalization.mean),
        ("normalization.std".into(), &state.normalization.std),
    ];

    let moments = [
        ("first_moment", state.optimizer.first_moment()),
        ("second_moment", state.optimizer.second_moment()),
        ("second_moment_max", state.optimizer.second_moment_max()),
    ];

    for (kind, tensors) in moments {
        for (index, tensor) in tensors.iter().enumerate() {
            entries.push((optimizer_name(kind, index), tensor));
        }
    }

    let borrowed: Vec<(&str, &Tensor)> = entries
        .iter()
        .map(|(name, tensor)| (name.as_str(), *tensor))
        .collect();

    save_archive(path, &borrowed, &write_options(fields))?;
    Ok(())
}
