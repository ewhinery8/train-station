//! You need derivatives to train, and you need to switch them off to predict. This program
//! shows both workflows side by side. Training: leaves, `backward`, accumulation, retained
//! history, `detach`, a safe parameter update and higher-order gradients. Inference: `no_grad`
//! versus `detach`, what each records, and what recording costs in live memory.
//! Guide: `docs/tutorials/basics/gradients.md`.
use train_station::{
    BackwardOptions, GradientOptions, Tensor, default_runtime, enable_grad, is_grad_enabled,
    no_grad,
};
use train_station_examples::{Arguments, ExampleError, Report, ensure, fixed, say};

/// Observation boundary: the published gradient of a leaf, if any, as host values.
fn gradient(leaf: &Tensor) -> Result<Option<Vec<f32>>, ExampleError> {
    Ok(leaf
        .grad()
        .map(|gradient| gradient.to_vec::<f32>())
        .transpose()?)
}

fn step_1_backward(report: &mut Report) -> Result<Tensor, ExampleError> {
    say!(report, "step 1: leaf, backward, accumulate, clear");

    let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0])?.requires_grad(true)?;
    x.square()?.sum()?.backward()?;
    say!(report, "x.grad() = 2x -> {:?}", gradient(&x)?);

    x.square()?.sum()?.backward()?;
    say!(
        report,
        "a second backward accumulates -> {:?}",
        gradient(&x)?
    );

    x.zero_grad()?;
    say!(report, "after zero_grad -> {:?}", gradient(&x)?);
    Ok(x)
}

fn step_2_history(report: &mut Report, x: &Tensor) -> Result<(), ExampleError> {
    say!(report, "step 2: history is consumed unless retained");

    let loss = x.square()?.sum()?;
    loss.backward()?;
    let error = loss.backward().err();
    let error = error.ok_or_else(|| ExampleError::Check("history is consumed".into()))?;
    say!(
        report,
        "second backward on one loss -> {:?} error",
        error.kind()
    );
    x.zero_grad()?;

    let retained = x.square()?.sum()?;
    for _ in 0..2 {
        retained.backward_with(BackwardOptions::new().with_retain(true))?;
    }
    say!(report, "retain(true) twice -> {:?}", gradient(x)?);
    x.zero_grad()?;

    // Intermediate values keep no gradient unless asked.
    let middle = x.mul_scalar(2.0f32)?;
    middle.retain_grad()?;
    middle.square()?.sum()?.backward()?;
    let kept = middle.grad().map(|gradient| gradient.to_vec::<f32>());
    say!(
        report,
        "retain_grad: middle.grad() = {:?}",
        kept.transpose()?
    );
    x.zero_grad()?;
    Ok(())
}

fn step_3_clone_and_detach(report: &mut Report, x: &Tensor) -> Result<(), ExampleError> {
    say!(
        report,
        "step 3: a clone is the same leaf, detach is a constant"
    );

    x.clone().square()?.sum()?.backward()?;
    say!(
        report,
        "gradient through a clone lands on x -> {:?}",
        gradient(x)?
    );
    x.zero_grad()?;

    x.mul(&x.detach())?.sum()?.backward()?;
    say!(report, "d/dx sum(x * detach(x)) = x -> {:?}", gradient(x)?);
    x.zero_grad()?;

    let copy = x.detach().requires_grad(true)?;
    copy.square()?.sum()?.backward()?;
    say!(
        report,
        "detach().requires_grad(true) is a new leaf -> {:?}",
        gradient(&copy)?
    );
    ensure(gradient(x)?.is_none(), "the original leaf received nothing")
}

fn step_4_update(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 4: update a parameter under no_grad");

    let mut weight = Tensor::from_slice(&[1.0f32, -2.0])?.requires_grad(true)?;
    weight.square()?.sum()?.backward()?;
    let step = weight
        .grad()
        .ok_or_else(|| ExampleError::Check("gradient".into()))?;
    let step = step.mul_scalar(0.1f32)?;

    let refused = weight.sub_(&step).err();
    let refused = refused.ok_or_else(|| ExampleError::Check("recording refuses it".into()))?;
    say!(
        report,
        "sub_ on a recording leaf -> {:?} error",
        refused.kind()
    );

    {
        let _guard = no_grad();
        weight.sub_(&step)?;
    }
    say!(
        report,
        "weight after the update -> {}",
        fixed(&weight.to_vec::<f32>()?)
    );
    Ok(())
}

fn step_5_higher_order(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 5: functional higher-order gradients");

    let point = Tensor::scalar(2.0f32)?.requires_grad(true)?;
    let cubic = point.mul(&point)?.mul(&point)?;
    let create = || GradientOptions::new().with_create_graph(true);

    let first = Tensor::gradients(&[&cubic], &[&point], create())?;
    let first = first[0]
        .clone()
        .ok_or_else(|| ExampleError::Check("dy/dx".into()))?;
    let second = Tensor::gradients(&[&first], &[&point], create())?;
    let second = second[0]
        .clone()
        .ok_or_else(|| ExampleError::Check("d2y/dx2".into()))?;

    say!(
        report,
        "y = x^3 at 2: dy/dx = {}, d2y/dx2 = {}",
        first.item::<f32>()?,
        second.item::<f32>()?
    );
    ensure(
        point.grad().is_none(),
        "Tensor::gradients publishes no slot",
    )
}

/// Six `tanh(x W)` layers on `[128, 128]` values; each layer a recorded graph would keep.
fn network(weight: &Tensor, input: &Tensor) -> Result<Tensor, ExampleError> {
    let mut hidden = input.clone();
    for _ in 0..6 {
        hidden = hidden.matmul(weight)?.tanh()?;
    }
    hidden.eval()?;
    Ok(hidden)
}

fn step_6_inference(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 6: inference records nothing");

    let runtime = default_runtime()?;
    let live = || runtime.memory_stats().requested_live_bytes();
    let weight = Tensor::full(&[128, 128], 0.01)?.requires_grad(true)?;
    let input = Tensor::full(&[128, 128], 1.0)?;

    let before = live();
    let recorded = network(&weight, &input)?;
    let recorded_bytes = live() - before;
    let recorded_tracked = recorded.tracks_grad();
    drop(recorded);

    let before = live();
    let guarded = {
        let _guard = no_grad();
        network(&weight, &input)?
    };
    let guarded_bytes = live() - before;
    drop(guarded);

    let before = live();
    let detached = network(&weight.detach(), &input)?;
    let detached_bytes = live() - before;

    say!(
        report,
        "recording: {recorded_bytes} live bytes, tracked: {recorded_tracked}"
    );
    say!(report, "no_grad: {guarded_bytes} live bytes");
    say!(
        report,
        "detached weight: {detached_bytes} live bytes, tracked: {}",
        detached.tracks_grad()
    );
    ensure(
        recorded_bytes > guarded_bytes,
        "recording keeps intermediate values alive",
    )?;
    ensure(guarded_bytes == detached_bytes, "no recording, no saves")
}

fn step_7_nesting(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 7: no_grad and enable_grad nest");

    let x = Tensor::from_slice(&[1.0f32, 2.0])?.requires_grad(true)?;
    let outer = is_grad_enabled();
    let (inside, restored) = {
        let _off = no_grad();
        let inside = x.mul(&x)?.tracks_grad();
        let _on = enable_grad();
        (inside, x.mul(&x)?.tracks_grad())
    };

    say!(
        report,
        "grad enabled {outer}; inside no_grad tracked {inside}; inside enable_grad {restored}"
    );
    ensure(
        is_grad_enabled() && !inside && restored,
        "guards restore the mode on drop",
    )
}

fn main() -> Result<(), ExampleError> {
    let arguments = Arguments::from_environment(env!("CARGO_BIN_NAME"))?;
    let mut report = Report::new();

    let x = step_1_backward(&mut report)?;
    step_2_history(&mut report, &x)?;
    step_3_clone_and_detach(&mut report, &x)?;
    step_4_update(&mut report)?;
    step_5_higher_order(&mut report)?;
    step_6_inference(&mut report)?;
    step_7_nesting(&mut report)?;

    say!(report, "artifacts: summary.txt");
    report.finish(&arguments.output)
}
