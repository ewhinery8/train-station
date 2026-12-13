//! Loading the linear-regression artifacts: the inference export and the full training
//! checkpoint, each validated completely before any application state changes.

use std::path::Path;
use std::str::FromStr;

use train_station::{GeneratorState, Tensor};

use crate::checkpoint::schema::{
    KIND_INFERENCE, KIND_TRAINING, OPTIMIZER_NAME, RNG_ALGORITHM, check_common, inference_entries,
    training_entries,
};
use crate::checkpoint::{
    check_entries, check_trainable, expect_field, field, load_entries, open_archive, parsed,
    rejected,
};
use crate::error::{ExampleError, Mismatch};
use crate::model::{LinearModel, Normalization, PARAMETER_NAMES};
use crate::optimizers::{AdamW, AdamWSettings};
use crate::training::TrainingState;

/// Reads an inference artifact into untracked tensors: predictions need no gradients, so the
/// saved `requires_grad` of the parameters is not restored.
pub fn load_inference(path: &Path) -> Result<(LinearModel, Normalization), ExampleError> {
    let mut archive = open_archive(path)?;
    check_common(&archive, KIND_INFERENCE)?;
    let expected = inference_entries();
    check_entries(&archive, &expected)?;
    let mut tensors = load_entries(&mut archive, &expected, false)?.into_iter();

    let (weight, bias, mean, std) = (
        next_tensor(&mut tensors),
        next_tensor(&mut tensors),
        next_tensor(&mut tensors),
        next_tensor(&mut tensors),
    );

    Ok((
        LinearModel::from_tensors(weight, bias)?,
        Normalization { mean, std },
    ))
}

fn next_tensor(tensors: &mut std::vec::IntoIter<Tensor>) -> Tensor {
    tensors
        .next()
        .expect("load_entries returns one tensor per expected entry")
}

/// A fully validated checkpoint with every Tensor loaded; assigning it cannot fail.
struct Loaded {
    step: u64,
    generator: GeneratorState,
    model: LinearModel,
    optimizer: AdamW,
    normalization: Normalization,
}

/// `parse` accepts `NaN` and `inf`, so a manifest value must also lie in its mathematical
/// domain before it can drive an update.
fn settings_are_valid(settings: &AdamWSettings) -> bool {
    let unit = 0.0..1.0;
    settings.learning_rate.is_finite()
        && settings.learning_rate >= 0.0
        && unit.contains(&settings.beta1)
        && unit.contains(&settings.beta2)
        && settings.epsilon.is_finite()
        && settings.epsilon > 0.0
        && settings.weight_decay.is_finite()
        && settings.weight_decay >= 0.0
}

fn read_checkpoint(path: &Path, batch: usize) -> Result<Loaded, ExampleError> {
    let mut archive = open_archive(path)?;
    check_common(&archive, KIND_TRAINING)?;

    expect_field(&archive, "optimizer.name", OPTIMIZER_NAME)?;
    expect_field(&archive, "rng.algorithm", RNG_ALGORITHM)?;
    expect_field(&archive, "data.batch", &batch.to_string())?;

    let settings = AdamWSettings {
        learning_rate: parsed(&archive, "optimizer.learning_rate")?,
        beta1: parsed(&archive, "optimizer.beta1")?,
        beta2: parsed(&archive, "optimizer.beta2")?,
        epsilon: parsed(&archive, "optimizer.epsilon")?,
        weight_decay: parsed(&archive, "optimizer.weight_decay")?,
        amsgrad: parsed(&archive, "optimizer.amsgrad")?,
    };

    if !settings_are_valid(&settings) {
        return Err(rejected(
            Mismatch::Manifest,
            "optimizer settings are outside their domain",
        ));
    }

    let steps = field(&archive, "optimizer.steps")?
        .split(',')
        .map(u64::from_str)
        .collect::<Result<Vec<_>, _>>()
        .ok()
        .filter(|steps| steps.len() == PARAMETER_NAMES.len())
        .ok_or_else(|| rejected(Mismatch::Manifest, "`optimizer.steps` is invalid"))?;

    let step: u64 = parsed(&archive, "step")?;
    let generator = GeneratorState::new(parsed(&archive, "rng.seed")?)
        .with_counter(parsed(&archive, "rng.counter")?);

    let expected = training_entries(settings.amsgrad);
    check_entries(&archive, &expected)?;
    check_trainable(&archive, ["model.weight", "model.bias"])?;

    let mut tensors = load_entries(&mut archive, &expected, true)?.into_iter();
    let weight = next_tensor(&mut tensors);
    let bias = next_tensor(&mut tensors);
    let mean = next_tensor(&mut tensors);
    let std = next_tensor(&mut tensors);

    let mut take =
        |count: usize| -> Vec<Tensor> { (0..count).map(|_| next_tensor(&mut tensors)).collect() };
    let first = take(PARAMETER_NAMES.len());
    let second = take(PARAMETER_NAMES.len());

    let maximum = if settings.amsgrad {
        take(PARAMETER_NAMES.len())
    } else {
        Vec::new()
    };

    Ok(Loaded {
        step,
        generator,
        // The parameters were saved requiring gradients, so they load as new trainable leaves;
        // no old leaf is revived.
        model: LinearModel::from_tensors(weight, bias)?,
        optimizer: AdamW::from_parts(settings, steps, [first, second, maximum])?,
        normalization: Normalization { mean, std },
    })
}

/// Replaces `state` with the checkpoint at `path`. On any error `state` is unchanged.
pub fn restore_checkpoint(path: &Path, state: &mut TrainingState) -> Result<(), ExampleError> {
    let loaded = read_checkpoint(path, state.batch)?;

    state.step = loaded.step;
    state.generator = loaded.generator;
    state.model = loaded.model;
    state.optimizer = loaded.optimizer;
    state.normalization = loaded.normalization;

    Ok(())
}
