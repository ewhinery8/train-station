//! You have a few numbers and want to know how Tensors behave: how to create them, read their
//! shape and dtype, slice and combine them, reduce them, pick elements by index or mask, change
//! dtype, move between devices, draw replayable random values, and what a mistake looks like.
//! Every step prints what it did. Guide: `docs/tutorials/basics/tensors.md`.
use train_station::{
    Arange, BuiltinCpuProvider, CastMode, CastOptions, Distribution, F64_DTYPE, GeneratorState,
    I64_DTYPE, IndexSpec, ReduceOptions, Runtime, Tensor, default_runtime,
};
use train_station_examples::data::bits;
use train_station_examples::{Arguments, ExampleError, Report, ensure, fixed, say};

/// Observation boundary: an F32 Tensor as host text for display.
fn show(tensor: &Tensor) -> Result<String, ExampleError> {
    Ok(fixed(&tensor.to_vec::<f32>()?))
}

fn step_1_create(report: &mut Report) -> Result<Tensor, ExampleError> {
    say!(report, "step 1: create (F32 on the CPU by default)");

    let scalar = Tensor::scalar(2.5f32)?;
    let matrix = Tensor::from_iter((1..=6).map(|value| value as f32), &[2, 3])?;
    let classes = Tensor::from_slice(&[1i64, 2, 3])?;

    let (shape, dtype) = (scalar.shape(), scalar.dtype().name());
    say!(report, "scalar {shape:?} {dtype}, rank {}", scalar.rank());
    say!(
        report,
        "matrix {:?} {}",
        matrix.shape(),
        matrix.dtype().name()
    );
    say!(
        report,
        "classes {:?} {}",
        classes.shape(),
        classes.dtype().name()
    );

    let range = Tensor::arange(Arange::new(0.0f32, 5.0, 1.0))?;
    say!(report, "arange(0,5,1) {}", show(&range)?);
    say!(
        report,
        "linspace(0,1,5) {}",
        show(&Tensor::linspace(0.0, 1.0, 5)?)?
    );
    say!(report, "full([2], 7) {}", show(&Tensor::full(&[2], 7.0)?)?);

    Ok(matrix)
}

fn step_2_views(report: &mut Report, matrix: &Tensor) -> Result<(), ExampleError> {
    say!(report, "step 2: views share data, updates copy");

    let transposed = matrix.transpose(0, 1)?;
    say!(
        report,
        "transpose {:?} -> {}",
        transposed.shape(),
        show(&transposed)?
    );
    say!(report, "select row 1 -> {}", show(&matrix.select(0, 1)?)?);
    say!(
        report,
        "narrow columns 1..3 -> {}",
        show(&matrix.narrow(1, 1, 2)?)?
    );

    // `reshape` of a contiguous Tensor is a view of the same storage. `add_scalar_` rebinds the
    // view handle to a new value instead of writing through the shared storage.
    let mut view = matrix.reshape(&[3, 2])?;
    view.add_scalar_(100.0f32)?;
    say!(report, "view after add_scalar_(100) -> {}", show(&view)?);
    say!(report, "matrix is unchanged -> {}", show(matrix)?);
    ensure(
        matrix.to_vec::<f32>()?[0] == 1.0,
        "the base keeps its value",
    )
}

fn step_3_broadcasting(report: &mut Report, matrix: &Tensor) -> Result<(), ExampleError> {
    say!(report, "step 3: broadcasting and its errors");

    let row = Tensor::from_slice(&[10.0f32, 20.0, 30.0])?;
    let column = Tensor::from_slice(&[100.0f32, 200.0])?.unsqueeze(1)?;

    say!(report, "[2,3] + [3]   -> {}", show(&matrix.add(&row)?)?);
    say!(report, "[2,3] + [2,1] -> {}", show(&matrix.add(&column)?)?);

    // Methods return `Result`; the `+` operator would panic with the same message.
    let wrong = Tensor::from_slice(&[1.0f32, 2.0])?;
    let mismatch = matrix
        .add(&wrong)
        .err()
        .ok_or_else(|| ExampleError::Check("[2,3] + [2] cannot broadcast".into()))?;
    say!(report, "[2,3] + [2] -> {:?} error", mismatch.kind());
    Ok(())
}

fn step_4_reductions(report: &mut Report, matrix: &Tensor) -> Result<(), ExampleError> {
    say!(report, "step 4: reductions name their axes");

    let columns = matrix.sum_dims(&ReduceOptions::new([0isize], false))?;
    let row_means = matrix.mean_dims(&ReduceOptions::new([1isize], true))?;
    say!(report, "sum() {}", matrix.sum()?.item::<f32>()?);
    say!(
        report,
        "sum over axis 0 {:?} {}",
        columns.shape(),
        show(&columns)?
    );
    say!(
        report,
        "mean over axis 1, keepdim {:?} {}",
        row_means.shape(),
        show(&row_means)?
    );

    // exp(1000) overflows F32, so the stable form subtracts the maximum first.
    let huge = Tensor::from_slice(&[1000.0f32, 1000.0])?;
    say!(
        report,
        "logsumexp([1000, 1000]) {}",
        show(&huge.logsumexp_dim(0, false)?)?
    );
    ensure(
        huge.exp()?.sum()?.item::<f32>()?.is_infinite(),
        "the naive form overflows",
    )
}

fn step_5_indexing_and_masks(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 5: indexing and masks");

    let values = [
        4.0f32, -1.0, 7.0, 2.0, 0.0, 5.0, -3.0, 6.0, 9.0, 1.0, 8.0, -2.0,
    ];
    let scores = Tensor::from_slice(&values)?.reshape(&[3, 4])?;

    let window = scores.index(&[
        IndexSpec::Index(1),
        IndexSpec::Slice {
            start: Some(1),
            end: Some(3),
            step: 1,
        },
    ])?;
    say!(report, "scores[1, 1..3] -> {}", show(&window)?);

    let rows = scores.index_select(0, &Tensor::from_slice(&[2i64, 0])?)?;
    say!(report, "index_select rows [2, 0] -> {}", show(&rows)?);

    let columns = Tensor::from_slice(&[2i64, 1, 0])?.unsqueeze(1)?;
    let gathered = scores.gather(1, &columns)?;
    say!(
        report,
        "gather one column per row [2, 1, 0] -> {}",
        show(&gathered)?
    );

    let positive = scores.gt(&Tensor::scalar(0.0f32)?)?;
    let selected = scores.masked_select(&positive)?;
    say!(
        report,
        "masked_select(scores > 0) -> shape {:?} {}",
        selected.shape(),
        show(&selected)?
    );

    // Observation boundary: I64 indices for display.
    let best = scores.argmax(Some(1), false)?.to_vec::<i64>()?;
    say!(report, "argmax per row -> {best:?}");
    ensure(best == [2, 3, 0], "the largest score of each row")
}

fn step_6_dtypes(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 6: dtype conversion is explicit, never silent");

    let fractions = Tensor::from_slice(&[2.9f32, -2.9, 0.4])?;
    let wide = fractions.cast(&F64_DTYPE)?.square()?.sum()?;

    // Observation boundary: one F64 scalar.
    say!(
        report,
        "F32 -> F64, square, sum computes in {}: {:.6}",
        wide.dtype().name(),
        wide.to_vec::<f64>()?[0]
    );

    // A deferred result fails when it is realized, not when the cast is written.
    let refusal = fractions
        .cast(&I64_DTYPE)?
        .eval()
        .err()
        .ok_or_else(|| ExampleError::Check("an inexact cast must fail".into()))?;
    say!(
        report,
        "F32 -> I64 is exact by default, so 2.9 is refused ({:?}): {refusal}",
        refusal.kind()
    );

    // Choose the rounding rule yourself: `Truncate` drops the fraction toward zero.
    let options = CastOptions {
        mode: CastMode::Truncate,
    };
    let truncated = fractions.cast_with(&I64_DTYPE, options)?;

    // Observation boundary: I64 results for display.
    say!(report, "Truncate -> {:?}", truncated.to_vec::<i64>()?);
    Ok(())
}

fn step_7_devices(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 7: explicit device transfer");

    let runtime = default_runtime()?;
    let cpu = runtime.catalog().devices()[0];
    let value = Tensor::from_slice(&[1.0f32, 2.0])?;
    let same = value.to_device(&cpu)?;
    say!(
        report,
        "to_device(CPU) keeps the device id: {}",
        same.device().id() == value.device().id()
    );

    // A GPU is one more registered device; this host registers only the CPU, so any other
    // destination is refused.
    let other = Runtime::builder().install(BuiltinCpuProvider)?.build()?;
    let refusal = value.to_device(&other.catalog().devices()[0]).err();
    let refusal = refusal.ok_or_else(|| ExampleError::Check("an unregistered device".into()))?;
    say!(
        report,
        "a device of another runtime -> {:?} error",
        refusal.kind()
    );
    Ok(())
}

fn step_8_random_keys(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 8: random Tensors take a key");

    let key = GeneratorState::new(42).with_counter(0);
    let unit = Distribution::new(0.0, 1.0);
    let first = Tensor::uniform(&[2, 3], key, unit)?;
    let replay = Tensor::uniform(&[2, 3], key, unit)?;
    let next_key = key.advance(first.numel() as u64)?;
    let next = Tensor::uniform(&[2, 3], next_key, unit)?;

    ensure(
        bits(&first)? == bits(&replay)?,
        "the same key replays the same bits",
    )?;
    ensure(
        bits(&first)? != bits(&next)?,
        "an advanced key draws new values",
    )?;
    say!(
        report,
        "same key: identical bits; key advanced by {} samples: new values",
        first.numel()
    );
    Ok(())
}

fn main() -> Result<(), ExampleError> {
    let arguments = Arguments::from_environment(env!("CARGO_BIN_NAME"))?;
    let mut report = Report::new();

    let matrix = step_1_create(&mut report)?;
    step_2_views(&mut report, &matrix)?;
    step_3_broadcasting(&mut report, &matrix)?;
    step_4_reductions(&mut report, &matrix)?;
    step_5_indexing_and_masks(&mut report)?;
    step_6_dtypes(&mut report)?;
    step_7_devices(&mut report)?;
    step_8_random_keys(&mut report)?;

    say!(report, "artifacts: summary.txt");
    report.finish(&arguments.output)
}
