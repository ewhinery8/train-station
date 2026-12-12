//! You trained a model and need to keep it: to serve predictions, or to stop and continue later.
//! This program trains a CNN (a convolution, batch normalization with running statistics,
//! a linear head) with AdamW; saves an inference artifact (parameters and buffers) whose
//! parameters load back trainable (`requires_grad` is saved) and a training checkpoint (adds
//! optimizer state, gradients, random key and counters); resumes bit for bit; and shows a
//! damaged checkpoint refused. The training run itself is
//! `support/run.rs`. Guide: `docs/training.md#models-and-checkpoints`.
use std::fs;
use std::path::Path;
use std::vec::IntoIter;

use train_station::io::{Archive, Limits, LoadContext};
use train_station::{GeneratorState, Tensor, default_runtime};
use train_station_examples::artifact::{Manifest, load_model, read_words, save_model};
use train_station_examples::data::{Stream, bits};
use train_station_examples::models::Architecture;
use train_station_examples::optimizers::AdamW;
use train_station_examples::run::Run;
use train_station_examples::store::Initializer;
use train_station_examples::tamper::{Alteration, tamper};
use train_station_examples::{Arguments, ExampleError, Report, ensure, say};

const MODEL: Architecture = Architecture::Cnn;
const PAUSE_AFTER: u64 = 2;
const EPOCHS: u64 = 4;
/// Accuracy the model must gain over its untrained self by the first pause.
const LEARNED_MARGIN: f32 = 0.25;

/// What a file must agree with before anything is loaded from it.
fn identity() -> Manifest {
    Manifest::new("save_and_load_models").with("model", MODEL.name())
}

/// One checkpoint entry per parameter, named `<prefix>.<parameter>`.
fn named<'a>(prefix: &str, names: &[String], tensors: &'a [Tensor]) -> Vec<(String, &'a Tensor)> {
    names
        .iter()
        .map(|name| format!("{prefix}.{name}"))
        .zip(tensors)
        .collect()
}

/// The Tensor states beyond parameters and buffers: AdamW moments, then any gradients.
fn states<'a>(run: &'a Run, gradients: &'a [Tensor]) -> Vec<(String, &'a Tensor)> {
    let (names, optimizer) = (run.store.names(), &run.optimizer);
    let (first, second) = (optimizer.first_moment(), optimizer.second_moment());
    let mut states = named("adamw.first_moment", names, first);
    states.extend(named("adamw.second_moment", names, second));
    states.extend(named("gradient", names, gradients));
    states
}

/// Parameters and buffers, AdamW moments, gradients (only when paused inside an update), and
/// the integers: epoch, step, random key and AdamW step counts.
fn save_checkpoint(path: &Path, run: &Run) -> Result<(), ExampleError> {
    let gradients = run.accumulated(); // none unless paused between `backward` and the update
    let states = states(run, &gradients);
    let extras: Vec<(&str, &Tensor)> = states
        .iter()
        .map(|(name, tensor)| (name.as_str(), *tensor))
        .collect();

    // Integers go in the header as text. The key makes the next batch the same one; the AdamW
    // step counts set its bias correction; the epoch and step say where the loop continues.
    let key = run.stream.key();
    let manifest = identity()
        .with_words("progress", &[run.epoch, run.step])
        .with_words("key", &[key.seed(), key.counter()])
        .with_words("adamw.steps", run.optimizer.steps())
        .with_words("accumulated", &[u64::from(!gradients.is_empty())]);
    save_model(path, &manifest, (&run.store, &extras))
}

/// Builds a new run from the file. The live run is replaced only if this returns `Ok`.
fn restore_checkpoint(path: &Path) -> Result<Run, ExampleError> {
    let mut run = Run::new(MODEL, Initializer::Blank)?;
    let count = run.store.parameters().len();

    // Names and shapes the file must hold, taken from the blank run's own Tensors.
    let accumulated = read_words(path, "accumulated", 1)?[0] == 1;
    let saved = if accumulated { count } else { 0 }; // gradients in the file
    let like = states(&run, &run.store.parameters()[..saved]);
    let expected: Vec<(String, Vec<usize>)> = like
        .iter()
        .map(|(name, tensor)| (name.clone(), tensor.shape().to_vec()))
        .collect();
    let shapes: Vec<(&str, &[usize])> = expected
        .iter()
        .map(|(name, shape)| (name.as_str(), shape.as_slice()))
        .collect();

    // Validates the manifest, every name, shape and dtype and every digest, then fills the store.
    let mut loaded = load_model(path, &identity(), (&mut run.store, &shapes))?.into_iter();
    let next = |loaded: &mut IntoIter<Tensor>| loaded.by_ref().take(count).collect::<Vec<_>>();
    let (first, second) = (next(&mut loaded), next(&mut loaded));
    let steps = read_words(path, "adamw.steps", count)?;
    run.optimizer = AdamW::from_parts(run.optimizer.settings(), steps, [first, second, vec![]])?;

    for (parameter, gradient) in run.store.parameters().iter().zip(loaded) {
        parameter.set_grad(Some(gradient))?;
    }

    let progress = read_words(path, "progress", 2)?;
    let key = read_words(path, "key", 2)?;
    (run.epoch, run.step) = (progress[0], progress[1]);
    run.stream = Stream::from_key(GeneratorState::new(key[0]).with_counter(key[1]));
    Ok(run)
}

fn step_1_train(report: &mut Report) -> Result<Run, ExampleError> {
    say!(report, "step 1: build the model and train");

    let mut run = Run::new(MODEL, Initializer::random(7))?;
    say!(report, "parameters: {:?}", run.store.names());
    say!(report, "buffers: {:?}", run.store.buffer_names());

    let untrained = run.predict()?.1; // inference mode: changes no value
    run.train_until(PAUSE_AFTER)?;
    let accuracy = run.predict()?.1;
    say!(
        report,
        "epoch {}, accuracy {accuracy:.3} (untrained {untrained:.3})",
        run.epoch
    );
    ensure(
        accuracy >= untrained + LEARNED_MARGIN,
        "the model learned before it is saved",
    )?;
    Ok(run)
}

fn step_2_inference(report: &mut Report, dir: &Path, run: &mut Run) -> Result<(), ExampleError> {
    say!(report, "step 2: inference artifact");

    let path = dir.join("inference.tsb");
    save_model(&path, &identity(), (&run.store, &[]))?;
    let size = fs::metadata(&path)?.len();
    say!(report, "inference.tsb: {size} bytes");

    // The file records requires_grad: the parameters load as new trainable leaves, the
    // running statistics as plain values. No `requires_grad(true)` is needed after loading.
    let runtime = default_runtime()?;
    let loaded =
        Archive::open_file(&path, Limits::default())?.load_all(&LoadContext::new(&runtime))?;
    let trainable = loaded
        .iter()
        .filter(|(_, tensor)| tensor.tracks_grad())
        .count();
    say!(
        report,
        "loaded with requires_grad restored: {trainable} of {} Tensors (the parameters)",
        loaded.len()
    );
    ensure(
        trainable == run.store.names().len(),
        "every parameter, and nothing else, loads trainable",
    )?;

    let mut served = Run::new(MODEL, Initializer::Blank)?; // new objects with zero values
    load_model(&path, &identity(), (&mut served.store, &[]))?;
    let same = bits(&run.predict()?.0)? == bits(&served.predict()?.0)?;
    say!(report, "reloaded model, outputs bit-identical: {same}");
    ensure(same, "the reloaded model predicts like the trained one")
}

fn step_3_checkpoint(report: &mut Report, dir: &Path, run: &Run) -> Result<(), ExampleError> {
    say!(report, "step 3: training checkpoint");

    let path = dir.join("checkpoint.tsb");
    save_checkpoint(&path, run)?;
    let (size, key, steps) = (
        fs::metadata(&path)?.len(),
        run.stream.key(),
        run.optimizer.steps(),
    );
    let tensors = run.store.entries().len() + states(run, &[]).len();
    say!(report, "checkpoint.tsb: {size} bytes, {tensors} Tensors");
    say!(report, "key {key:?}, AdamW steps {steps:?}");
    Ok(())
}

fn step_4_resume(report: &mut Report, dir: &Path, run: &mut Run) -> Result<(), ExampleError> {
    say!(report, "step 4: resume");

    let mut resumed = restore_checkpoint(&dir.join("checkpoint.tsb"))?;
    run.train_until(EPOCHS)?; // the original run never stopped
    resumed.train_until(EPOCHS)?;
    let same = run.fingerprint()? == resumed.fingerprint()?;
    say!(report, "epoch {EPOCHS}, every value bit-identical: {same}");
    ensure(same, "a resumed run equals the uninterrupted run")
}

fn step_5_gradients(report: &mut Report, dir: &Path, run: &mut Run) -> Result<(), ExampleError> {
    say!(report, "step 5: pause inside gradient accumulation");

    let path = dir.join("paused.tsb");
    run.accumulate()?; // the first of two batches of the next update
    save_checkpoint(&path, run)?;
    run.accumulate()?;
    run.update()?;

    let mut kept = restore_checkpoint(&path)?;
    let saved = kept.accumulated().len();
    say!(report, "restored {saved} gradients, one per parameter");
    kept.accumulate()?;
    kept.update()?;

    let mut lost = restore_checkpoint(&path)?;
    lost.store.zero_gradients()?; // as if the gradients had not been saved
    lost.accumulate()?;
    lost.update()?;

    let reference = run.fingerprint()?;
    let (with, without) = (
        reference == kept.fingerprint()?,
        reference == lost.fingerprint()?,
    );
    say!(
        report,
        "equal to the uninterrupted run: with gradients {with}, without {without}"
    );
    ensure(with && !without, "gradients make the resume exact")
}

fn step_6_refused(report: &mut Report, dir: &Path, run: &Run) -> Result<(), ExampleError> {
    say!(report, "step 6: a damaged checkpoint is refused");

    let before = run.fingerprint()?;
    let damaged = dir.join("damaged.tsb");
    for alteration in [Alteration::FlipByte, Alteration::Version] {
        tamper(&dir.join("checkpoint.tsb"), &damaged, alteration)?;
        let error = restore_checkpoint(&damaged).err();
        let error = error.ok_or_else(|| ExampleError::Check("it must be refused".into()))?;
        say!(report, "{}: {error}", alteration.label());
    }
    fs::remove_file(damaged)?;
    ensure(run.fingerprint()? == before, "the live run is unchanged")
}

fn main() -> Result<(), ExampleError> {
    let arguments = Arguments::from_environment(env!("CARGO_BIN_NAME"))?;
    fs::create_dir_all(&arguments.output)?;
    let mut report = Report::new();
    let dir = arguments.output.as_path();

    let mut run = step_1_train(&mut report)?;
    step_2_inference(&mut report, dir, &mut run)?;
    step_3_checkpoint(&mut report, dir, &run)?;
    step_4_resume(&mut report, dir, &mut run)?;
    step_5_gradients(&mut report, dir, &mut run)?;
    step_6_refused(&mut report, dir, &run)?;

    say!(report, "artifacts: summary.txt and three .tsb files");
    report.finish(dir)
}
