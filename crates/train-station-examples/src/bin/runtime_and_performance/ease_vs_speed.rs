//! You serve one step of a transformer-style block: normalize, feed forward, then add the result to
//! the input and gate it, `(x + update) * gate`. The same step is written three ways and compared
//! on counters and on time: (a) ease, plain Tensor calls with the defaults; (b) fast, the fused
//! library normalization and a `Fusion` compiled for the serving shape; (c) tuned, variant (b) on a
//! runtime configured as `runtime_configuration` describes. Step 6 then trains the same block
//! (forward, mean squared error, backward, one AdamW update) on the default pooled runtime and on
//! one whose ready cache is 0 bytes, so every buffer comes from and returns to the system: the time
//! and pool counters of the two show what buffer reuse saves. Timing depends on the machine and
//! the build profile, and nothing asserts on it. The block is `[64, 256]` rows through a
//! 256 -> 512 -> 256 feed forward.
//! See `docs/performance.md#ease-versus-speed`.
use std::sync::Arc;
use std::time::Instant;

use train_station::memory::{MemoryPolicy, RetentionMode};
use train_station::operation::TensorSpec;
use train_station::ops::{Add, Mul};
use train_station::plan::{Choice, CompileOptions, Dimension, Executable, Fusion, Specialization};
use train_station::runtime::{CPU_DEVICE, CpuExecutionOptions};
use train_station::{BuiltinCpuProvider, F32_DTYPE, Runtime, RuntimeBuilder, Tensor};
use train_station_examples::data::{Stream, bits};
use train_station_examples::layers::norm::layer_norm_composed;
use train_station_examples::losses::mse_loss;
use train_station_examples::optimizers::{AdamW, AdamWSettings, gradients_of, zero_gradients};
use train_station_examples::{Arguments, ExampleError, Report, ensure, say};

const ROWS: usize = 64;
const FEATURES: usize = 256;
const HIDDEN: usize = 512;
/// Runs discarded before timing, and timed runs. A debug build is checked, not timed.
const WARMUP: usize = if cfg!(debug_assertions) { 1 } else { 10 };
const REPETITIONS: usize = if cfg!(debug_assertions) { 3 } else { 50 };
/// The fused and the composed normalization round in two different orders.
const TOLERANCE: f32 = 1e-4;
const ADAMW: AdamWSettings = AdamWSettings {
    learning_rate: 1e-3,
    beta1: 0.9,
    beta2: 0.999,
    epsilon: 1e-8,
    weight_decay: 0.01,
    amsgrad: false,
};

/// The tensors of one serving step, built inside the runtime that runs it.
struct Block {
    input: Tensor,
    gate: Tensor,
    norm: (Tensor, Tensor),
    first: (Tensor, Tensor),
    second: (Tensor, Tensor),
}

impl Block {
    fn new() -> Result<Self, ExampleError> {
        let mut stream = Stream::new(7);
        // Realize every input now so a run contains only the step.
        let mut draw = |shape: &[usize], scale: f32| -> Result<Tensor, ExampleError> {
            let tensor = stream.normal(shape, scale)?;
            tensor.eval()?;
            Ok(tensor)
        };
        Ok(Self {
            input: draw(&[ROWS, FEATURES], 1.0)?,
            gate: draw(&[ROWS, FEATURES], 1.0)?,
            norm: (Tensor::ones(&[FEATURES])?, Tensor::zeros(&[FEATURES])?),
            first: (draw(&[HIDDEN, FEATURES], 0.1)?, draw(&[HIDDEN], 0.1)?),
            second: (draw(&[FEATURES, HIDDEN], 0.1)?, draw(&[FEATURES], 0.1)?),
        })
    }

    /// The feed-forward update of a normalized input: `relu(n w1^T + b1) w2^T + b2`.
    fn update(&self, normalized: &Tensor) -> Result<Tensor, ExampleError> {
        let hidden = normalized
            .linear(&self.first.0, Some(&self.first.1))?
            .relu()?;
        Ok(hidden.linear(&self.second.0, Some(&self.second.1))?)
    }

    /// (a) Ease: the readable composition of the normalization and plain calls for the tail.
    fn ease(&self) -> Result<Tensor, ExampleError> {
        let normalized = layer_norm_composed(&self.input, &self.norm.0, &self.norm.1)?;
        Ok(self
            .input
            .add(&self.update(&normalized)?)?
            .mul(&self.gate)?)
    }

    /// (b) Fast: the fused normalization and the compiled tail.
    fn fast(&self, tail: &Arc<Executable>) -> Result<Tensor, ExampleError> {
        let norm = (&self.norm.0, &self.norm.1);
        let normalized = self
            .input
            .layer_norm(&[FEATURES], Some(norm.0), Some(norm.1))?;
        let update = self.update(&normalized)?;
        Ok(tail.apply(&[&self.input, &update, &self.gate])?.remove(0))
    }
}

/// One training step of the block: the fused normalization and the same feed forward and tail,
/// mean squared error against a fixed target, backward, then one AdamW update.
struct Training {
    input: Tensor,
    gate: Tensor,
    target: Tensor,
    /// Normalization gain and shift, then the weight and bias of each linear layer.
    parameters: [Tensor; 6],
    optimizer: AdamW,
}

impl Training {
    fn new() -> Result<Self, ExampleError> {
        let Block {
            input,
            gate,
            norm,
            first,
            second,
        } = Block::new()?;
        let target = Stream::new(9).normal(&[ROWS, FEATURES], 1.0)?;
        target.eval()?;

        let trainable = |parameter: Tensor| parameter.requires_grad(true);
        let parameters = [
            trainable(norm.0)?,
            trainable(norm.1)?,
            trainable(first.0)?,
            trainable(first.1)?,
            trainable(second.0)?,
            trainable(second.1)?,
        ];
        let optimizer = AdamW::new(ADAMW, &parameters)?;
        Ok(Self {
            input,
            gate,
            target,
            parameters,
            optimizer,
        })
    }

    /// One step; returns the loss before the update. The updated parameters are realized, so a
    /// timed step includes the whole update.
    fn step(&mut self) -> Result<Tensor, ExampleError> {
        let [gain, shift, first, first_bias, second, second_bias] = &self.parameters;
        let normalized = self
            .input
            .layer_norm(&[FEATURES], Some(gain), Some(shift))?;
        let hidden = normalized.linear(first, Some(first_bias))?.relu()?;
        let update = hidden.linear(second, Some(second_bias))?;
        let output = self.input.add(&update)?.mul(&self.gate)?;
        let loss = mse_loss(&output, &self.target)?;
        loss.backward()?;

        let gradients = gradients_of(&self.parameters);
        self.optimizer.step(&mut self.parameters, &gradients)?;
        zero_gradients(&self.parameters)?;
        for parameter in &self.parameters {
            parameter.eval()?;
        }
        Ok(loss.detach())
    }
}

/// The output of one variant, its row of the results table and its pool traffic over the timed
/// runs.
struct Outcome {
    output: Vec<f32>,
    row: String,
    median: f64,
    /// Buffer requests served from the ready cache.
    hits: u64,
    /// Buffer requests served by a new system allocation.
    upstream: u64,
}

impl Outcome {
    /// `"<label>: after warm-up, N% of buffer requests reuse pooled memory; M new system
    /// allocations in K steps"`. Every request is either a hit or an upstream allocation.
    fn reuse(&self, label: &str) -> String {
        let requests = (self.hits + self.upstream).max(1);
        let percent = 100.0 * self.hits as f64 / requests as f64;
        format!(
            "{label}: after warm-up, {percent:.1}% of buffer requests reuse pooled memory; {} new system allocations in {REPETITIONS} steps",
            self.upstream
        )
    }
}

const HEADER: &str = "name     median      min      std  kernels plan hits pool miss pool MiB";

fn runtime_with(builder: RuntimeBuilder) -> Result<Runtime, ExampleError> {
    Ok(builder
        .dispatch_trace_limit(256)
        .install(BuiltinCpuProvider)?
        .build()?)
}

/// Times `run`: `WARMUP` discarded runs, then `REPETITIONS` timed ones. Each run is realized
/// inside the timer and read after it stops, so no run can be skipped.
fn measure(
    runtime: &Runtime,
    name: &str,
    mut run: impl FnMut() -> Result<Tensor, ExampleError>,
) -> Result<Outcome, ExampleError> {
    for _ in 0..WARMUP {
        run()?.eval()?;
    }
    runtime.clear_selected_paths();
    let output = run()?;
    output.eval()?;
    let kernels = runtime.selected_paths().len();

    let (plans, pool) = (runtime.plan_cache_stats(), runtime.memory_diagnostics());
    let mut times = Vec::with_capacity(REPETITIONS);
    for _ in 0..REPETITIONS {
        let started = Instant::now();
        let result = run()?;
        result.eval()?;
        times.push(started.elapsed().as_secs_f64() * 1e3);
        // Observation boundary: one scalar per run proves the result was produced.
        ensure(
            result.sum()?.item::<f32>()?.is_finite(),
            "every timed result is finite",
        )?;
    }

    times.sort_by(f64::total_cmp);
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    let variance = times.iter().map(|time| (time - mean).powi(2)).sum::<f64>() / times.len() as f64;
    let (hits, after) = (
        runtime.plan_cache_stats().hits - plans.hits,
        runtime.memory_diagnostics(),
    );
    let row = format!(
        "{name:<6} {:>8.3} {:>8.3} {:>8.3} {kernels:>8} {hits:>9} {:>9} {:>8}",
        times[times.len() / 2],
        times[0],
        variance.sqrt(),
        after.misses - pool.misses,
        runtime.memory_stats().backing_charge() >> 20
    );
    Ok(Outcome {
        output: output.to_vec::<f32>()?,
        row,
        median: times[times.len() / 2],
        hits: after.hits - pool.hits,
        upstream: after.upstream - pool.upstream,
    })
}

/// Defines `(activations + update) * gate` over `[batch, FEATURES]` and compiles it once for the
/// serving shape. Compilation reads layouts only: nothing runs.
fn compile_tail(runtime: &Runtime, block: &Block) -> Result<Arc<Executable>, ExampleError> {
    let mut builder = Fusion::builder(runtime);
    let representation = (F32_DTYPE.identity(), CPU_DEVICE);
    let plane = [Dimension::Runtime(0), Dimension::Fixed(FEATURES)];
    let activations = builder.input_dimensions(representation, &plane)?;
    let update = builder.input_dimensions(representation, &plane)?;
    let gate = builder.input_dimensions(representation, &plane)?;
    let sum = builder.operation_single(Add, &[activations, update])?;
    let gated = builder.operation_single(Mul, &[sum, gate])?;
    let fusion = builder.finish(&[gated])?;

    let layout = TensorSpec::new(
        F32_DTYPE.identity(),
        block.input.layout().clone(),
        CPU_DEVICE,
    );
    let exact = Specialization::Exact(Box::new([layout.clone(), layout.clone(), layout]));
    Ok(runtime.compile(&fusion, CompileOptions::new().specialize(exact))?)
}

/// Another batch size misses the compiled layout and runs the ordinary definition.
fn check_the_fallback(report: &mut Report, tail: &Arc<Executable>) -> Result<(), ExampleError> {
    let mut stream = Stream::new(8);
    let mut draw = || stream.normal(&[5, FEATURES], 1.0);

    let (activations, update, gate) = (draw()?, draw()?, draw()?);
    let explanation = tail.explain(&[&activations, &update, &gate])?;
    let plain = activations.add(&update)?.mul(&gate)?;
    let equal = bits(&tail.apply(&[&activations, &update, &gate])?[0])? == bits(&plain)?;
    say!(
        report,
        "another batch size (5 rows): {:?}, miss {:?}, equals the plain calls: {equal}",
        explanation.choice(),
        explanation.miss()
    );
    ensure(
        equal && explanation.choice() == Choice::Fallback,
        "a guard miss falls back to the plain result",
    )
}

/// Trains the block on the default runtime, whose ready cache reuses buffers, and on a runtime
/// whose ready cache is 0 bytes, so every buffer comes from and returns to the system.
fn compare_the_pool(report: &mut Report) -> Result<(), ExampleError> {
    say!(
        report,
        "step 6: a training step (forward, loss, backward, AdamW) with and without the ready cache"
    );
    let pooled_runtime = runtime_with(Runtime::builder())?;
    let pooled = pooled_runtime.enter(|| -> Result<Outcome, ExampleError> {
        let mut training = Training::new()?;
        measure(&pooled_runtime, "pooled", || training.step())
    })?;

    let unpooled_runtime =
        runtime_with(Runtime::builder().memory_policy(MemoryPolicy::bounded(usize::MAX, 0)?))?;
    let unpooled = unpooled_runtime.enter(|| -> Result<Outcome, ExampleError> {
        let mut training = Training::new()?;
        measure(&unpooled_runtime, "system", || training.step())
    })?;

    let difference = largest_difference(&pooled.output, &unpooled.output);
    say!(
        report,
        "both runtimes train to the same loss: relative difference {difference:.1e}"
    );
    ensure(
        difference <= TOLERANCE,
        "the pool does not change the result",
    )?;

    say!(report, "host: {HEADER}");
    for outcome in [&pooled, &unpooled] {
        say!(report, "host: {}", outcome.row);
    }
    say!(report, "host: {}", pooled.reuse("pooled"));
    say!(
        report,
        "host: {}",
        unpooled.reuse("system (ready cache 0 bytes)")
    );
    say!(
        report,
        "host: median step without the ready cache / with it: {:.2}x",
        unpooled.median / pooled.median
    );
    Ok(())
}

/// The profile is the directory the executable runs from, such as `debug` or `release`.
fn profile() -> String {
    let path = std::env::current_exe().unwrap_or_default();
    let directory = path.parent().and_then(|parent| parent.file_name());
    directory.map_or("unknown".to_owned(), |name| {
        name.to_string_lossy().into_owned()
    })
}

/// Largest `|a - b| / (1 + |b|)`.
fn largest_difference(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right).abs() / (1.0 + right.abs()))
        .fold(0.0, f32::max)
}

fn main() -> Result<(), ExampleError> {
    let arguments = Arguments::from_environment(env!("CARGO_BIN_NAME"))?;
    let mut report = Report::new();
    say!(
        report,
        "host: build profile {}; timings depend on this machine",
        profile()
    );
    say!(
        report,
        "step 1: (a) ease, the readable composition, default runtime"
    );
    let default = runtime_with(Runtime::builder())?;
    let ease = default.enter(|| -> Result<Outcome, ExampleError> {
        let block = Block::new()?;
        measure(&default, "ease", || block.ease())
    })?;

    say!(
        report,
        "step 2: (b) fast, fused normalization and a compiled tail"
    );
    let fast = default.enter(|| -> Result<Outcome, ExampleError> {
        let block = Block::new()?;
        let tail = compile_tail(&default, &block)?;
        check_the_fallback(&mut report, &tail)?;
        measure(&default, "fast", || block.fast(&tail))
    })?;

    // Give a request thread half of the default worker budget and a ready cache that holds its
    // working set, so warm runs allocate nothing. These are examples, not recommendations.
    let workers = (default.cpu_executor().worker_capacity() as u32 / 2).max(1);
    let pool = MemoryPolicy::bounded(64 << 20, 32 << 20)?.with_retention(RetentionMode::Fixed);
    say!(
        report,
        "step 3: (c) tuned, (b) with {workers} workers per call, 32 MiB ready"
    );
    let tuned_runtime = runtime_with(
        Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
            .memory_policy(pool),
    )?;
    let tuned = tuned_runtime.enter(|| -> Result<Outcome, ExampleError> {
        let block = Block::new()?;
        let tail = compile_tail(&tuned_runtime, &block)?;
        measure(&tuned_runtime, "tuned", || block.fast(&tail))
    })?;

    say!(report, "step 4: the variants compute the same block");
    let (first, second) = (
        largest_difference(&ease.output, &fast.output),
        largest_difference(&fast.output, &tuned.output),
    );
    say!(
        report,
        "largest relative difference: ease against fast {first:.1e}, fast against tuned {second:.1e} (limit {TOLERANCE:.0e})"
    );
    ensure(
        first <= TOLERANCE && second <= TOLERANCE,
        "all variants agree",
    )?;

    say!(
        report,
        "step 5: {WARMUP} warm-up runs discarded, {REPETITIONS} timed (ms)"
    );
    say!(report, "host: {HEADER}");
    for outcome in [&ease, &fast, &tuned] {
        say!(report, "host: {}", outcome.row);
    }
    say!(
        report,
        "kernels: dispatches of one run; plan hits and pool misses: counted over the timed runs"
    );
    compare_the_pool(&mut report)?;

    say!(report, "artifacts: summary.txt");
    report.finish(&arguments.output)
}
