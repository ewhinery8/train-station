//! You have a model and need a loss to measure it and an optimizer to improve it. Losses and
//! optimizers are ordinary functions and structs over Tensors here, not framework classes: this
//! program computes the common losses with hand-checkable numbers, runs five optimizers on the
//! same tiny problem, then shows gradient accumulation and global-norm clipping.
//! Guide: `docs/tutorials/models_and_training/losses_and_optimizers.md`.
use train_station::{Tensor, TensorError};
use train_station_examples::losses::{
    bce_with_logits_loss, cosine_loss, cross_entropy, huber_loss, kl_div_loss, l1_loss, mse_loss,
};
use train_station_examples::optimizers::{
    Adagrad, AdagradSettings, AdamW, AdamWSettings, RmsProp, RmsPropSettings, Sgd, SgdSettings,
    clip_global_norm, gradients_of, zero_gradients,
};
use train_station_examples::{Arguments, ExampleError, Point, Report, ensure, fixed, say};

/// Updates per optimizer and the spacing of the logged trajectory.
const UPDATES: u64 = 200;
const LOG_EVERY: u64 = 20;
/// `sum(w^2)` at the start, `w = [1, -2]`.
const INITIAL_LOSS: f32 = 5.0;
/// Every optimizer must end below this fraction of the initial loss.
const LEARNED_FRACTION: f32 = 0.01;

/// Observation boundary: the gradient a leaf received, as host values.
fn gradient_of(leaf: &Tensor) -> Result<Vec<f32>, ExampleError> {
    let gradient = leaf.grad();
    let gradient =
        gradient.ok_or_else(|| ExampleError::Check("the leaf has no gradient".into()))?;
    Ok(gradient.to_vec::<f32>()?)
}

fn leaf(values: &[f32]) -> Result<Tensor, TensorError> {
    Tensor::from_slice(values)?.requires_grad(true)
}

fn step_1_regression(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 1: regression losses");

    let prediction = leaf(&[1.0, 2.0, 3.0])?;
    let target = Tensor::from_slice(&[1.0f32, 1.0, 5.0])?;
    let loss = mse_loss(&prediction, &target)?;
    loss.backward()?;

    // Observation boundary: scalars and one gradient for display.
    say!(
        report,
        "mse_loss    {:.4} (hand: (0 + 1 + 4) / 3)",
        loss.item::<f32>()?
    );
    say!(
        report,
        "d mse_loss / d prediction = 2 (p - t) / 3 -> {}",
        fixed(&gradient_of(&prediction)?)
    );
    say!(
        report,
        "l1_loss     {:.4} (hand: (0 + 1 + 2) / 3)",
        l1_loss(&prediction, &target)?.item::<f32>()?
    );
    say!(
        report,
        "huber_loss  {:.4} (delta 1: quadratic near 0, linear beyond)",
        huber_loss(&prediction, &target, 1.0)?.item::<f32>()?
    );
    Ok(())
}

fn step_2_classification(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 2: classification and similarity losses");

    // Logits +-1000 would overflow a hand-written sigmoid; the logit form stays finite.
    let logits = Tensor::from_slice(&[1000.0f32, -1000.0])?;
    let labels = Tensor::from_slice(&[0.0f32, 1.0])?;
    let stable = bce_with_logits_loss(&logits, &labels)?.item::<f32>()?;
    say!(
        report,
        "bce_with_logits_loss at +-1000 -> {stable} (finite)"
    );
    ensure(stable.is_finite(), "the logit form is stable")?;

    let rows = Tensor::from_slice(&[2.0f32, 1.0, 0.0, 0.0, 1.0, 2.0, 1.0, 1.0, 1.0])?;
    let logits = rows.reshape(&[3, 3])?;
    let classes = Tensor::from_slice(&[0i64, 2, 1])?;
    let composed = cross_entropy(&logits, &classes)?.item::<f32>()?;
    let fused = logits.cross_entropy(&classes)?.item::<f32>()?;
    say!(
        report,
        "cross_entropy {composed:.4}; the core's fused cross_entropy {fused:.4}"
    );
    ensure((composed - fused).abs() < 1e-6, "composed equals fused")?;

    let log_probabilities = logits.log_softmax(1)?;
    let uniform = Tensor::full(&[3, 3], 1.0 / 3.0)?;
    say!(
        report,
        "kl_div_loss(log_probs, uniform) {:.4}",
        kl_div_loss(&log_probabilities, &uniform)?.item::<f32>()?
    );

    let (up, along) = (
        Tensor::from_slice(&[0.0f32, 1.0])?,
        Tensor::from_slice(&[0.0f32, 2.0])?,
    );
    say!(
        report,
        "cosine_loss of parallel vectors {:.4}",
        cosine_loss(&up, &along, 1e-8)?.item::<f32>()?
    );
    Ok(())
}

/// Minimizes `sum(w^2)` from `w = [1, -2]` with `step`, reports sparsely and fails unless the
/// loss ends below [`LEARNED_FRACTION`] of its starting value.
fn descend<S>(report: &mut Report, name: &str, mut step: S) -> Result<(), ExampleError>
where
    S: FnMut(&mut [Tensor], &[Option<Tensor>]) -> Result<(), TensorError>,
{
    let mut parameters = [leaf(&[1.0, -2.0])?];

    for count in 1..=UPDATES {
        let loss = parameters[0].square()?.sum()?;
        loss.backward()?;
        let gradients = gradients_of(&parameters);
        step(&mut parameters, &gradients)?;
        zero_gradients(&parameters)?;

        if count % LOG_EVERY == 0 {
            // Observation boundary: sparse logging, never every update of a long run.
            let value = loss.item::<f32>()?;
            report.metric(&format!("{name}.loss"), Point { step: count, value })?;
            say!(
                report,
                "{name:<13} update {count}: w = {}",
                fixed(&parameters[0].to_vec::<f32>()?)
            );
        }
    }

    // Observation boundary: the final loss, once per optimizer.
    let last = parameters[0].square()?.sum()?.item::<f32>()?;
    say!(report, "{name:<13} loss {INITIAL_LOSS:.4} -> {last:.6}");
    ensure(
        last < LEARNED_FRACTION * INITIAL_LOSS,
        "the optimizer minimizes the loss",
    )
}

fn step_3_optimizers(report: &mut Report) -> Result<(), ExampleError> {
    say!(
        report,
        "step 3: optimizers minimize sum(w^2) from w = [1, -2]"
    );
    let template = [leaf(&[1.0, -2.0])?];

    let momentum = SgdSettings {
        learning_rate: 0.1,
        momentum: 0.9,
        nesterov: false,
    };
    let mut sgd = Sgd::new(momentum, &template)?;
    descend(report, "sgd_momentum", |parameters, gradients| {
        sgd.step(parameters, gradients)
    })?;

    let mut nesterov = Sgd::new(
        SgdSettings {
            nesterov: true,
            ..momentum
        },
        &template,
    )?;
    descend(report, "nesterov", |parameters, gradients| {
        nesterov.step(parameters, gradients)
    })?;

    let adam = AdamWSettings {
        learning_rate: 0.1,
        beta1: 0.9,
        beta2: 0.999,
        epsilon: 1e-8,
        weight_decay: 0.01,
        amsgrad: false,
    };
    let mut adamw = AdamW::new(adam, &template)?;
    descend(report, "adamw", |parameters, gradients| {
        adamw.step(parameters, gradients)
    })?;

    let rms = RmsPropSettings {
        learning_rate: 0.1,
        alpha: 0.9,
        epsilon: 1e-8,
        weight_decay: 0.0,
        momentum: 0.0,
        centered: false,
    };
    let mut rmsprop = RmsProp::new(rms, &template)?;
    descend(report, "rmsprop", |parameters, gradients| {
        rmsprop.step(parameters, gradients)
    })?;

    let ada = AdagradSettings {
        learning_rate: 0.5,
        lr_decay: 0.0,
        initial_accumulator_value: 0.0,
        weight_decay: 0.0,
        epsilon: 1e-10,
    };
    let mut adagrad = Adagrad::new(ada, &template)?;
    descend(report, "adagrad", |parameters, gradients| {
        adagrad.step(parameters, gradients)
    })
}

fn step_4_accumulation_and_clipping(report: &mut Report) -> Result<(), ExampleError> {
    say!(
        report,
        "step 4: accumulate microbatches, then clip the global norm"
    );

    let inputs = Tensor::from_slice(&[1.0f32, 2.0, 3.0])?;
    let targets = Tensor::from_slice(&[2.0f32, 4.0, 7.0])?;
    let weight = leaf(&[1.0])?;

    // Two microbatches of 2 and 1 samples, each weighted by the full batch size of 3.
    for (start, length) in [(0, 2), (2, 1)] {
        let errors = inputs
            .narrow(0, start, length)?
            .mul(&weight)?
            .sub(&targets.narrow(0, start, length)?)?;
        errors.square()?.sum()?.div_scalar(3.0f32)?.backward()?;
    }

    let accumulated = gradient_of(&weight)?;
    say!(
        report,
        "accumulated gradient {} (full batch: 2 (-1 - 4 - 12) / 3)",
        fixed(&accumulated)
    );
    ensure(
        (accumulated[0] + 34.0 / 3.0).abs() < 1e-5,
        "accumulation equals the full-batch gradient",
    )?;

    let mut gradients = [
        Some(Tensor::from_slice(&[3.0f32, 0.0])?),
        Some(Tensor::from_slice(&[4.0f32])?),
    ];
    let norm = clip_global_norm(&mut gradients, 1.0)?;
    let clipped = gradients
        .iter()
        .flatten()
        .map(|gradient| gradient.to_vec::<f32>())
        .collect::<Result<Vec<_>, _>>()?;
    say!(
        report,
        "norm {:.1} clipped to 1 -> {clipped:?}",
        norm.item::<f32>()?
    );
    Ok(())
}

fn main() -> Result<(), ExampleError> {
    let arguments = Arguments::from_environment(env!("CARGO_BIN_NAME"))?;
    let mut report = Report::new();

    step_1_regression(&mut report)?;
    step_2_classification(&mut report)?;
    step_3_optimizers(&mut report)?;
    step_4_accumulation_and_clipping(&mut report)?;

    say!(report, "artifacts: summary.txt metrics.csv");
    report.finish(&arguments.output)
}
