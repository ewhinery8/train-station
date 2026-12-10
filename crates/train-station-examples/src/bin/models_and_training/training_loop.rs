//! You have labeled examples and a model and want one complete, readable supervised loop:
//! shuffled minibatches from a replayable key, forward and backward, a non-finite-gradient
//! policy, global-norm clipping, AdamW, validation under `no_grad` each epoch, metrics and
//! early stopping. `--model mlp|cnn|gru|transformer` picks the model and its generated task;
//! the loop is the same for all four. The run ends by proving, on a held-out test set no step
//! trained on or stopped on, that the model learned: an accuracy bar and a margin over the
//! untrained model, else it fails.
//! Guide: `docs/tutorials/models_and_training/training_loop.md`.
use train_station::{Tensor, no_grad};
use train_station_examples::data::{Sampler, Stream, accuracy, rows};
use train_station_examples::layers::Mode;
use train_station_examples::loop_policies::{
    EarlyStopping, NonFinitePolicy, StepOutcome, Verdict, finite_gradient_step,
};
use train_station_examples::losses::cross_entropy;
use train_station_examples::models::{Architecture, Model};
use train_station_examples::optimizers::{AdamW, AdamWSettings, clip_global_norm};
use train_station_examples::store::{Builder, Initializer, Parameters};
use train_station_examples::{Arguments, ExampleError, Point, Report, ensure, say};

// Every seed is fixed, so the run replays exactly.
const TRAIN_SEED: u64 = 11;
const VALIDATION_SEED: u64 = 12;
const INIT_SEED: u64 = 13;
const SHUFFLE_SEED: u64 = 14;
const TEST_SEED: u64 = 15;

// The data and the work budget: every count is finite.
const TRAIN: usize = 512;
const VALIDATION: usize = 128;
const TEST: usize = 256;
const BATCH: usize = 32;
const EPOCHS: u64 = 30;

// The stable defaults: AdamW, global-norm clipping, early stopping on validation loss.
const LEARNING_RATE: f32 = 0.01;
const WEIGHT_DECAY: f32 = 0.01;
const MAX_GRADIENT_NORM: f32 = 1.0;
const PATIENCE: usize = 5;
const MIN_IMPROVEMENT: f32 = 1e-4;

/// The trained model must beat the untrained one's test accuracy by at least this much.
const MARGIN: f32 = 0.25;

/// Minimum held-out accuracy of `architecture`: below the lowest test accuracy measured on three
/// seeds (mlp 0.965, cnn 0.980, gru 1.000, transformer 1.000), and never below 0.9.
const fn accuracy_bar(architecture: Architecture) -> f32 {
    match architecture {
        Architecture::Mlp | Architecture::Cnn => 0.9,
        Architecture::Gru | Architecture::Transformer => 0.95,
    }
}

/// Inputs and I64 labels, one label per row of the model's logits.
struct Dataset {
    inputs: Tensor,
    labels: Tensor,
}

fn step_1_data(
    report: &mut Report,
    architecture: Architecture,
) -> Result<[Dataset; 3], ExampleError> {
    say!(
        report,
        "step 1: generated {} task, replayed exactly by its seed",
        architecture.name()
    );

    let generate = |seed, count| -> Result<Dataset, ExampleError> {
        let (inputs, labels) = architecture.samples(&mut Stream::new(seed), count)?;
        Ok(Dataset { inputs, labels })
    };
    let train = generate(TRAIN_SEED, TRAIN)?;
    let validation = generate(VALIDATION_SEED, VALIDATION)?;
    let test = generate(TEST_SEED, TEST)?;

    say!(
        report,
        "train inputs {:?} labels {:?}; validation inputs {:?}; test inputs {:?}",
        train.inputs.shape(),
        train.labels.shape(),
        validation.inputs.shape(),
        test.inputs.shape()
    );
    Ok([train, validation, test])
}

/// One shuffled pass of full batches. Returns the mean training loss and the skipped updates.
fn train_epoch(
    (model, store, optimizer): (&Model, &mut Parameters, &mut AdamW),
    (data, sampler): (&Dataset, &mut Sampler),
) -> Result<(f32, usize), ExampleError> {
    let mut total = Tensor::scalar(0.0f32)?;
    let mut skipped = 0;

    for indices in sampler.epoch()? {
        let inputs = rows(&data.inputs, &indices)?;
        let labels = rows(&data.labels, &indices)?;
        let logits = model.forward(store, (&inputs, Mode::Train))?;
        let loss = cross_entropy(&logits, &labels.reshape(&[labels.numel()])?)?;
        loss.backward()?;

        // A non-finite gradient skips the update; otherwise clip, then step.
        let gradients = store.gradients();
        let outcome = finite_gradient_step(NonFinitePolicy::Skip, &gradients, |gradients| {
            let mut clipped = gradients.to_vec();
            clip_global_norm(&mut clipped, MAX_GRADIENT_NORM)?;
            optimizer.step(store.parameters_mut(), &clipped)
        })?;
        skipped += usize::from(outcome == StepOutcome::Skipped);

        store.zero_gradients()?;
        total = total.add(&loss.detach())?;
    }

    // Observation boundary: one scalar per epoch.
    Ok((
        total.item::<f32>()? / sampler.batches_per_epoch() as f32,
        skipped,
    ))
}

/// Validation loss and accuracy in inference mode with no graph recorded.
fn validate(
    (model, store): (&Model, &mut Parameters),
    data: &Dataset,
) -> Result<(f32, f32), ExampleError> {
    let _guard = no_grad();
    let logits = model.forward(store, (&data.inputs, Mode::Inference))?;
    let labels = data.labels.reshape(&[data.labels.numel()])?;

    // Observation boundary: two scalars per epoch.
    Ok((
        cross_entropy(&logits, &labels)?.item::<f32>()?,
        accuracy(&logits, &labels)?,
    ))
}

/// The `--model NAME` option belongs to this program; the rest is the shared command line.
fn parse_command_line() -> Result<(Architecture, Arguments), ExampleError> {
    let mut rest = Vec::new();
    let mut architecture = Architecture::Mlp;
    let mut options = std::env::args().skip(1);

    while let Some(option) = options.next() {
        if option == "--model" {
            let name = options
                .next()
                .ok_or_else(|| ExampleError::Argument("--model needs a name".into()))?;
            architecture = Architecture::parse(&name)?;
        } else {
            rest.push(option);
        }
    }

    Ok((
        architecture,
        Arguments::parse(env!("CARGO_BIN_NAME"), rest)?,
    ))
}

fn main() -> Result<(), ExampleError> {
    let (architecture, arguments) = parse_command_line()?;
    let mut report = Report::new();

    let [train, validation, test] = step_1_data(&mut report, architecture)?;

    say!(report, "step 2: build the model and the optimizer");
    let mut builder = Builder::new(Initializer::random(INIT_SEED));
    let model = Model::new(architecture, &mut builder)?;
    let mut store = builder.finish();
    let settings = AdamWSettings {
        learning_rate: LEARNING_RATE,
        beta1: 0.9,
        beta2: 0.999,
        epsilon: 1e-8,
        weight_decay: WEIGHT_DECAY,
        amsgrad: false,
    };
    let mut optimizer = AdamW::new(settings, store.parameters())?;
    say!(
        report,
        "{} parameter tensors, {} elements; AdamW lr {LEARNING_RATE}, weight decay {WEIGHT_DECAY}, gradient norm <= {MAX_GRADIENT_NORM}",
        store.parameters().len(),
        store.parameter_elements()
    );
    let (_, untrained) = validate((&model, &mut store), &test)?;

    say!(
        report,
        "step 3: up to {EPOCHS} epochs of {} batches of {BATCH}, early stop after {PATIENCE} epochs without improvement",
        TRAIN / BATCH
    );
    let mut sampler = Sampler::new(SHUFFLE_SEED, TRAIN, BATCH);
    let mut stopping = EarlyStopping::new(PATIENCE, MIN_IMPROVEMENT)?;
    let name = architecture.name();

    for epoch in 1..=EPOCHS {
        let (train_loss, skipped) =
            train_epoch((&model, &mut store, &mut optimizer), (&train, &mut sampler))?;
        let (loss, score) = validate((&model, &mut store), &validation)?;
        say!(
            report,
            "epoch {epoch}: train {train_loss:.4}, validation {loss:.4}, accuracy {score:.3}, skipped {skipped}, shuffle counter {}",
            sampler.key().counter()
        );
        report.metric(
            &format!("{name}.validation_loss"),
            Point {
                step: epoch,
                value: loss,
            },
        )?;
        report.metric(
            &format!("{name}.validation_accuracy"),
            Point {
                step: epoch,
                value: score,
            },
        )?;

        if stopping.observe(loss) == Verdict::Stop {
            say!(
                report,
                "early stop: no improvement for {PATIENCE} epochs, best {:?}",
                stopping.best()
            );
            break;
        }
    }

    // The test set was used by no step above: not for training, not for stopping.
    say!(
        report,
        "step 4: held-out test accuracy of the final weights"
    );
    let (loss, trained) = validate((&model, &mut store), &test)?;
    let bar = accuracy_bar(architecture);
    say!(
        report,
        "test accuracy: untrained {untrained:.3}, trained {trained:.3} (loss {loss:.4}); bars: at least {bar} and {MARGIN} over untrained"
    );
    ensure(
        trained >= bar,
        &format!("{name} did not learn: test accuracy {trained:.3} is below {bar}"),
    )?;
    ensure(
        trained >= untrained + MARGIN,
        &format!(
            "{name} did not learn: test accuracy {trained:.3} is not {MARGIN} over untrained {untrained:.3}"
        ),
    )?;

    say!(report, "artifacts: summary.txt metrics.csv");
    report.finish(&arguments.output)
}
