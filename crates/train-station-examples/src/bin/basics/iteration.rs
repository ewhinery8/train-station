//! You have a batch of samples or a sequence of time steps and want to loop over it in plain
//! Rust. `Tensor::iter` and `Tensor::iter_axis` yield views that copy no data, differentiate
//! when the source is tracked, and `collect_tensor` stacks the results back into one Tensor.
//! Guide: `docs/tutorials/basics/iteration.md`.
use train_station::{Tensor, TensorIteratorExt};
use train_station_examples::{Arguments, ExampleError, Report, ensure, fixed, say};

fn step_1_elements(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 1: iter() yields rank-0 elements");

    let values = Tensor::from_slice(&[3.0f32, 1.0, 2.0])?;
    let mut total = 0.0;
    for element in values.iter() {
        total += element.item::<f32>()?;
    }

    say!(report, "{} elements, sum {total}", values.iter().len());
    ensure(total == 6.0, "iteration visits every element once")
}

fn step_2_samples(report: &mut Report) -> Result<Tensor, ExampleError> {
    say!(report, "step 2: iter_axis(0) yields one sample at a time");

    let batch = Tensor::from_iter((1..=6).map(|value| value as f32), &[3, 2])?;
    for (index, sample) in batch.iter_axis(0)?.enumerate() {
        let norm = sample.square()?.sum()?.sqrt()?.item::<f32>()?;
        say!(
            report,
            "sample {index}: shape {:?} norm {norm:.3}",
            sample.shape()
        );
    }

    Ok(batch)
}

fn step_3_timesteps(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 3: iter_axis(1) walks a sequence step by step");

    // [batch 2, time 4, features 1]: a running average per sequence.
    let sequence = Tensor::from_iter((1..=8).map(|value| value as f32), &[2, 4, 1])?;
    let mut state = Tensor::zeros(&[2, 1])?;
    let mut states = Vec::new();

    for input in sequence.iter_axis(1)? {
        state = state.mul_scalar(0.5f32)?.add(&input.mul_scalar(0.5f32)?)?;
        states.push(state.clone());
    }

    let trace = states.into_iter().collect_tensor(1)?;
    say!(
        report,
        "inputs {:?} -> states {:?}",
        sequence.shape(),
        trace.shape()
    );
    say!(report, "last state {}", fixed(&state.to_vec::<f32>()?));
    Ok(())
}

fn step_4_collect(report: &mut Report, batch: &Tensor) -> Result<(), ExampleError> {
    say!(report, "step 4: collect_tensor stacks items on a new axis");

    // Items may be transformed, filtered or reordered before they are stacked.
    let reversed = batch.iter_axis(0)?.rev().collect_tensor(0)?;
    say!(
        report,
        "reversed rows {}",
        fixed(&reversed.to_vec::<f32>()?)
    );

    let doubled = batch.iter_axis(0)?.map(|row| row.mul_scalar(2.0f32));
    let doubled = doubled.collect_tensor(0)?;
    say!(report, "doubled rows {}", fixed(&doubled.to_vec::<f32>()?));
    Ok(())
}

fn step_5_zero_copy(report: &mut Report, batch: &Tensor) -> Result<(), ExampleError> {
    say!(report, "step 5: items copy no storage");

    let base = batch.host_read::<f32>()?.as_ref().as_ptr().addr();
    for (index, row) in batch.iter_axis(0)?.enumerate() {
        let address = row.host_read::<f32>()?.as_ref().as_ptr().addr();
        let expected = base + index * 2 * size_of::<f32>();
        say!(
            report,
            "row {index} starts {} bytes into the batch",
            address - base
        );
        ensure(
            address == expected,
            "a row is a view into the batch storage",
        )?;
    }
    Ok(())
}

fn step_6_gradients(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 6: tracked iteration still differentiates");

    let weights = Tensor::from_slice(&[1.0f32, 2.0, 3.0])?.requires_grad(true)?;

    // loss = sum(index * weight^2): each item's gradient lands at its own position.
    let mut loss = Tensor::scalar(0.0f32)?;
    for (index, weight) in weights.iter().enumerate() {
        loss = loss.add(&weight.square()?.mul_scalar(index as f32)?)?;
    }
    loss.backward()?;

    let gradient = weights
        .grad()
        .ok_or_else(|| ExampleError::Check("gradient".into()))?;
    say!(
        report,
        "d loss / d weights = 2 * index * weight -> {}",
        fixed(&gradient.to_vec::<f32>()?)
    );
    ensure(
        gradient.to_vec::<f32>()? == [0.0, 4.0, 12.0],
        "the gradient of each item",
    )
}

fn step_7_edges(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 7: empty and rank-0 Tensors");

    let empty = Tensor::zeros(&[0, 3])?;
    let scalar = Tensor::scalar(5.0f32)?;
    let no_rows = empty.iter_axis(0)?.len();
    let no_stack = empty.iter_axis(0)?.collect_tensor(0).err();
    let no_axis = scalar.iter_axis(0).err();

    say!(
        report,
        "empty [0, 3]: {} elements, {no_rows} rows",
        empty.iter().len()
    );
    say!(
        report,
        "a rank-0 Tensor yields itself once: {}",
        scalar.iter().len()
    );
    say!(
        report,
        "iter_axis of a rank-0 Tensor -> {:?}",
        no_axis.map(|error| error.kind())
    );
    say!(
        report,
        "collect_tensor of no items -> {:?}",
        no_stack.map(|error| error.kind())
    );
    Ok(())
}

fn main() -> Result<(), ExampleError> {
    let arguments = Arguments::from_environment(env!("CARGO_BIN_NAME"))?;
    let mut report = Report::new();

    step_1_elements(&mut report)?;
    let batch = step_2_samples(&mut report)?;
    step_3_timesteps(&mut report)?;
    step_4_collect(&mut report, &batch)?;
    step_5_zero_copy(&mut report, &batch)?;
    step_6_gradients(&mut report)?;
    step_7_edges(&mut report)?;

    say!(report, "artifacts: summary.txt");
    report.finish(&arguments.output)
}
