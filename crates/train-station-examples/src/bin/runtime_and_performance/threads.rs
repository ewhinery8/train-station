//! You have CPU threads of your own and want to use them with Tensors. `Tensor` and `Runtime` are
//! `!Send + !Sync`: a thread owns the Tensors it builds. Work crosses threads as `Transfer` packets
//! (immutable, completed values that share their storage) and, when gradients must survive the
//! crossing, as `GradientWork` and `GradientBatch`. Three cases on plain `std::thread` and
//! `std::sync::mpsc`: a loader feeding a trainer, data-parallel training and inference without
//! gradients. No timing is measured.
//! See `docs/performance.md#threads`.
use std::sync::mpsc;
use std::thread::{self, JoinHandle};

use train_station::gradtrack::{GradientBatch, GradientMerge};
use train_station::{Tensor, TensorError, Transfer, no_grad};
use train_station_examples::data::{Stream, bits, max_difference};
use train_station_examples::{Arguments, ExampleError, Report, ensure, say};

const WORKERS: usize = 4;
const ROWS: usize = 64;
const FEATURES: usize = 16;
const HIDDEN: usize = 32;
const OUTPUTS: usize = 4;
/// A split computation adds its sums in another order, so F32 results may differ in the last bits.
const TOLERANCE: f32 = 1e-5;

/// Waits for a thread. Errors are not `Send`, so a thread reports a failure as text.
fn finish<T>(handle: JoinHandle<Result<T, String>>) -> Result<T, ExampleError> {
    handle
        .join()
        .map_err(|_| ExampleError::Check("a thread panicked".to_owned()))?
        .map_err(ExampleError::Check)
}

fn text(error: impl ToString) -> String {
    error.to_string()
}

/// A tracked parameter the trainer owns.
fn parameter(stream: &mut Stream, shape: &[usize]) -> Result<Tensor, ExampleError> {
    Ok(stream.normal(shape, 0.3)?.requires_grad(true)?)
}

/// A fresh tracked leaf with the same values: the single-thread reference's parameter.
fn leaf(tensor: &Tensor) -> Result<Tensor, ExampleError> {
    Ok(tensor.detach().requires_grad(true)?)
}

/// Largest difference between each trainer gradient and its single-thread reference.
fn gradient_gap(pairs: &[(&Tensor, &Tensor)]) -> Result<f32, ExampleError> {
    let mut worst = 0.0f32;
    for (merged, single) in pairs {
        let (Some(merged), Some(single)) = (merged.grad(), single.grad()) else {
            return Err(ExampleError::Check(
                "a parameter received no gradient".to_owned(),
            ));
        };
        worst = worst.max(max_difference(&merged, &single)?);
    }
    Ok(worst)
}

/// Case 1. The loader draws batches in its own runtime and sends them; the trainer receives them.
/// A `Transfer` copies no payload bytes, so the trainer reads the loader's very address.
fn hand_over_batches(report: &mut Report) -> Result<(), ExampleError> {
    say!(
        report,
        "step 1: a loader thread prepares batches and hands them to the trainer"
    );

    // A bounded channel keeps the loader at most one batch ahead of the trainer.
    let (sender, receiver) = mpsc::sync_channel::<(Transfer, usize)>(1);
    let loader = thread::spawn(move || -> Result<(), String> {
        let mut stream = Stream::new(1);
        for _ in 0..4 {
            let batch = stream.normal(&[ROWS, FEATURES], 1.0).map_err(text)?;
            // Observation boundary: the address is read from the host view, not copied.
            let address = batch
                .host_read::<f32>()
                .map_err(text)?
                .as_ref()
                .as_ptr()
                .addr();
            sender
                .send((batch.transfer().map_err(text)?, address))
                .map_err(text)?;
        }
        Ok(())
    });

    let mut stream = Stream::new(1);
    let (mut same_address, mut intact) = (0, 0);
    for (packet, address) in receiver {
        let batch = packet.receive()?;
        same_address += usize::from(batch.host_read::<f32>()?.as_ref().as_ptr().addr() == address);
        intact += usize::from(bits(&batch)? == bits(&stream.normal(&[ROWS, FEATURES], 1.0)?)?);
    }
    finish(loader)?;

    say!(
        report,
        "4 batches: {same_address} read at the loader's address, {intact} equal to a local redraw"
    );
    ensure(
        same_address == 4 && intact == 4,
        "the handoff shares the payload and keeps its values",
    )
}

/// Case 2. Each worker computes the gradient of its shard of the batch with `GradientWork`; the
/// trainer merges the batches in capture order and publishes one gradient.
fn data_parallel_training(report: &mut Report) -> Result<(), ExampleError> {
    say!(
        report,
        "step 2: data-parallel training: {WORKERS} workers, one merged gradient"
    );

    let mut stream = Stream::new(2);
    let weight = parameter(&mut stream, &[OUTPUTS, FEATURES])?;
    let bias = parameter(&mut stream, &[OUTPUTS])?;
    let inputs = stream.normal(&[ROWS, FEATURES], 1.0)?;
    let targets = stream.normal(&[ROWS, OUTPUTS], 1.0)?;

    // Each shard loss is divided by the whole batch, so the shard gradients sum to the mean.
    let scale = ((ROWS * OUTPUTS) as f32).recip();
    let rows = ROWS / WORKERS;
    let (mut receipts, mut workers) = (Vec::new(), Vec::new());
    for worker in 0..WORKERS {
        // The work item is sendable; the receipt stays with the trainer. Both capture the
        // parameters as they are now.
        let (work, receipt) = Tensor::gradient_work(&[&weight, &bias])?;
        receipts.push(receipt);

        let start = (worker * rows) as i64;
        let shard = (
            inputs.narrow(0, start, rows)?.transfer()?,
            targets.narrow(0, start, rows)?.transfer()?,
        );
        workers.push(thread::spawn(move || -> Result<GradientBatch, String> {
            let loss = |parameters: &[Tensor]| {
                let (inputs, targets) = (shard.0.receive()?, shard.1.receive()?);
                let prediction = inputs.linear(&parameters[0], Some(&parameters[1]))?;
                prediction
                    .sub(&targets)?
                    .square()?
                    .sum()?
                    .mul(&Tensor::scalar(scale)?)
            };
            work.run(loss).map_err(text)
        }));
    }

    let batches = workers
        .into_iter()
        .map(finish)
        .collect::<Result<Vec<_>, _>>()?;
    ensure(
        weight.grad().is_none(),
        "no gradient is published before the merge",
    )?;
    GradientMerge::backward_all(receipts.into_iter().zip(batches).collect())?;

    // The single-thread reference: the same loss over the whole batch.
    let (reference_weight, reference_bias) = (leaf(&weight)?, leaf(&bias)?);
    let prediction = inputs.linear(&reference_weight, Some(&reference_bias))?;
    prediction
        .sub(&targets)?
        .square()?
        .sum()?
        .mul(&Tensor::scalar(scale)?)?
        .backward()?;

    let worst = gradient_gap(&[(&weight, &reference_weight), (&bias, &reference_bias)])?;
    say!(
        report,
        "merged against single-thread gradient: largest difference {worst:.1e} (limit {TOLERANCE:.0e})"
    );
    ensure(
        worst <= TOLERANCE,
        "the merged gradient equals the single-thread gradient",
    )
}

/// `relu(x w1^T + b1) w2^T + b2` over parameters `[w1, b1, w2, b2]`.
fn forward(inputs: &Tensor, weights: &[Tensor]) -> Result<Tensor, TensorError> {
    inputs
        .linear(&weights[0], Some(&weights[1]))?
        .relu()?
        .linear(&weights[2], Some(&weights[3]))
}

/// Case 3. Inference needs no gradients: each worker receives the parameters once, keeps them and
/// answers its slice of the request under `no_grad`; the trainer joins the answers in order.
fn parallel_inference(report: &mut Report) -> Result<(), ExampleError> {
    say!(
        report,
        "step 3: inference on {WORKERS} workers, each holding the parameters once"
    );

    let mut stream = Stream::new(3);
    let parameters = vec![
        parameter(&mut stream, &[HIDDEN, FEATURES])?,
        parameter(&mut stream, &[HIDDEN])?,
        parameter(&mut stream, &[OUTPUTS, HIDDEN])?,
        parameter(&mut stream, &[OUTPUTS])?,
    ];
    let request = stream.normal(&[ROWS, FEATURES], 1.0)?;
    let rows = ROWS / WORKERS;

    // The parameters cross once; every worker receives the same read-only snapshot. A tracked
    // tensor must be detached before it can cross a thread.
    let held = parameters
        .iter()
        .map(|tensor| tensor.detach().transfer())
        .collect::<Result<Vec<_>, _>>()?;
    let mut workers = Vec::new();
    for index in 0..WORKERS {
        let (held, slice) = (
            held.clone(),
            request.narrow(0, (index * rows) as i64, rows)?.transfer()?,
        );
        workers.push(thread::spawn(
            move || -> Result<(Transfer, bool), String> {
                let parameters = held
                    .iter()
                    .map(Transfer::receive)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(text)?;
                let _guard = no_grad();
                let output = forward(&slice.receive().map_err(text)?, &parameters).map_err(text)?;
                Ok((output.transfer().map_err(text)?, output.tracks_grad()))
            },
        ));
    }

    // Join in request order: the answers are already in order.
    let (mut parts, mut recorded) = (Vec::new(), 0);
    for worker in workers {
        let (packet, tracked) = finish(worker)?;
        parts.push(packet.receive()?);
        recorded += usize::from(tracked);
    }
    let combined = Tensor::concatenate(&parts.iter().collect::<Vec<_>>(), 0)?;

    // The same forward on one thread with the tracked parameters: it does record a graph.
    let single_thread = forward(&request, &parameters)?;
    let difference = max_difference(&combined, &single_thread)?;
    say!(
        report,
        "equal to the single-thread output: largest difference {difference:.1e}, bit-identical {}",
        bits(&combined)? == bits(&single_thread)?
    );
    say!(
        report,
        "outputs that recorded a graph: {recorded} of {WORKERS} on the workers; the single-thread tracked forward: {}",
        single_thread.tracks_grad()
    );
    ensure(
        difference <= TOLERANCE && recorded == 0 && single_thread.tracks_grad(),
        "inference matches and records nothing",
    )
}

fn main() -> Result<(), ExampleError> {
    let arguments = Arguments::from_environment(env!("CARGO_BIN_NAME"))?;
    let mut report = Report::new();
    say!(
        report,
        "figures are addresses, counts and gradient differences; no timing is measured"
    );

    hand_over_batches(&mut report)?;
    data_parallel_training(&mut report)?;
    parallel_inference(&mut report)?;

    say!(report, "artifacts: summary.txt");
    report.finish(&arguments.output)
}
