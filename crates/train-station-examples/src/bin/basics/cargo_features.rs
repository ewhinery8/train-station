//! You add the library to your own `Cargo.toml` and want to know which Cargo features to turn on
//! and what each one changes. This program reports the features it was compiled with, then shows
//! each one at work: `parallel` (library helper threads), `io` (persistence) and `cuda` (the GPU
//! path), and why a feature never changes a result. The last step separates the build baseline
//! (set by `RUSTFLAGS`) from the CPU features the library detects at run time. Run it under
//! different Cargo invocations and compare. No figure is a time.
//! See `docs/tutorials/basics/cargo_features.md`.
use std::sync::Arc;

use train_station::io::{ArchiveOptions, LoadContext, TensorIo};
use train_station::{
    BuiltinCpuProvider, CpuExecutionOptions, CpuExecutor, CpuFeatures, CpuThreading, Runtime,
    Tensor, default_runtime,
};
use train_station_examples::data::{Stream, bits};
use train_station_examples::{Arguments, ExampleError, Report, ensure, say};

/// Step 1. `cfg!(feature = "...")` is decided when this binary is compiled, from the Cargo
/// command line: it reports what the build contains, not what the machine could do.
fn features_in_this_binary(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 1: features compiled into this binary");

    let on_off = |on: bool| if on { "on" } else { "off" };
    say!(
        report,
        "parallel {:<4} library helper threads split one large kernel across cores",
        on_off(cfg!(feature = "parallel"))
    );
    say!(
        report,
        "io       {:<4} train_station::io: JSON and binary persistence (this crate always enables it)",
        on_off(true)
    );
    say!(
        report,
        "cuda     {:<4} train_station::cuda: GPU providers, loader, PTX emitter",
        on_off(cfg!(feature = "cuda"))
    );
    // `validation` is an internal harness feature outside semver: an application never enables it.
    Ok(())
}

/// Step 2. With `parallel` a client may use helper threads; without it none is compiled. A
/// `CallerOnly` client never uses one, with or without the feature.
fn parallel_threads(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 2: parallel, library helper threads");

    // A budget of two workers keeps the printed numbers the same on every machine.
    let budget = CpuExecutionOptions::new().with_max_workers(2);
    let executor = Arc::new(CpuExecutor::try_new(budget.clone())?);
    let client = |options: CpuExecutionOptions| -> Result<Runtime, ExampleError> {
        Ok(Runtime::builder()
            .cpu_executor(Arc::clone(&executor))
            .cpu_execution(options)
            .install(BuiltinCpuProvider)?
            .build()?)
    };
    let helpers_allowed = client(budget.clone())?;
    let caller_only = client(budget.with_threading(CpuThreading::CallerOnly))?;

    // A limit counts the calling thread: 2 is the caller plus one helper, 1 is the caller alone.
    let limit = |runtime: &Runtime| executor.client_worker_limit(runtime.cpu_client());
    say!(
        report,
        "executor capacity {}; helpers-allowed limit {}, caller-only limit {}",
        executor.worker_capacity(),
        limit(&helpers_allowed),
        limit(&caller_only)
    );
    let expected = if cfg!(feature = "parallel") { 2 } else { 1 };
    ensure(
        limit(&helpers_allowed) == expected && limit(&caller_only) == 1,
        "without parallel every client is the caller alone; caller-only is one with it too",
    )?;

    // The default runtime sizes itself from this machine, so this line differs per host. Without
    // `parallel` the capacity is still reported, but no helper is compiled to use it.
    let runtime = default_runtime()?;
    let executor = runtime.cpu_executor();
    let default_limit = executor.client_worker_limit(runtime.cpu_client());
    say!(
        report,
        "default runtime on this machine: executor capacity {}, its client limit {default_limit}",
        executor.worker_capacity()
    );
    ensure(
        cfg!(feature = "parallel") || default_limit == 1,
        "a build without parallel runs every client on the caller alone",
    )
}

/// Step 3. The same seeded product on a helpers-allowed and a caller-only runtime: one checksum.
fn results_do_not_change(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 3: a feature never changes a result");

    let product = |runtime: &Runtime| -> Result<u64, ExampleError> {
        runtime.enter(|| -> Result<u64, ExampleError> {
            let mut stream = Stream::new(7);
            let (left, right) = (
                stream.normal(&[256, 256], 1.0)?,
                stream.normal(&[256, 256], 1.0)?,
            );
            let words = bits(&left.matmul(&right)?)?;
            // Fold every output bit pattern into one number.
            Ok(words.iter().fold(0u64, |sum, word| {
                sum.wrapping_mul(1_000_003).wrapping_add(u64::from(*word))
            }))
        })
    };
    let options = CpuExecutionOptions::new();
    let build = |options: &CpuExecutionOptions| -> Result<Runtime, ExampleError> {
        Ok(Runtime::builder()
            .cpu_execution(options.clone())
            .install(BuiltinCpuProvider)?
            .build()?)
    };
    let allowed = product(&build(&options)?)?;
    let alone = product(&build(
        &options.clone().with_threading(CpuThreading::CallerOnly),
    )?)?;

    say!(
        report,
        "256 x 256 seeded matmul, bit checksum {allowed:016x}"
    );
    say!(
        report,
        "same product, caller-only runtime, checksum {alone:016x}"
    );
    ensure(
        allowed == alone,
        "helper threads change who computes, never the bits",
    )
}

/// Step 4. `train_station::io` exists only when core `io` is on; a user's own Cargo.toml needs
/// `features = ["io"]` to write this step.
fn persistence(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 4: io, a tensor round trip");

    let runtime = default_runtime()?;
    let context = LoadContext::new(&runtime);
    let tensor = Tensor::from_slice(&[0.5f32, -1.25, 3.0])?;

    let text = tensor.to_json()?;
    let from_json = Tensor::from_json(&text, &context)?;
    let archive = tensor.to_binary(&ArchiveOptions::default())?;
    let from_binary = Tensor::from_binary(&archive, &context)?;
    say!(report, "JSON document: {text}");
    say!(report, "binary archive: {} bytes", archive.len());

    ensure(
        bits(&from_json)? == bits(&tensor)? && bits(&from_binary)? == bits(&tensor)?,
        "both formats reload the exact bits",
    )
}

/// Step 5. With `cuda` the module exists and opening a device may fail at run time; without it
/// the module is absent. Neither case stops the program.
#[cfg(feature = "cuda")]
fn gpu_path(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 5: cuda, open device 0");

    // The driver and NVRTC load here, at run time, so this binary starts on any machine.
    match train_station::cuda::CudaProvider::try_new(0, "cargo-features") {
        Ok(_provider) => say!(report, "CUDA device 0 opened"),
        Err(error) => say!(report, "no CUDA device: {error}"),
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn gpu_path(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 5: cuda, not compiled in");
    say!(
        report,
        "the cuda feature is off: train_station::cuda does not exist in this build"
    );
    Ok(())
}

/// Step 6. The build baseline is fixed when the binary is compiled; the library also detects the
/// CPU when the program starts and selects among the instruction sets compiled into it.
fn cpu_instruction_sets(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 6: build baseline versus run-time detection");

    say!(
        report,
        "build baseline (RUSTFLAGS): sse2 {}, avx2 {}, fma {}, avx512f {}",
        cfg!(target_feature = "sse2"),
        cfg!(target_feature = "avx2"),
        cfg!(target_feature = "fma"),
        cfg!(target_feature = "avx512f")
    );
    let detected = CpuFeatures::detect();
    say!(
        report,
        "detected on this CPU: sse2 {}, avx2 {}, fma {}, avx512f {}",
        detected.sse2(),
        detected.avx2(),
        detected.fma(),
        detected.avx512f()
    );
    // The default runtime requests AVX-512 off; a request is intersected with the detected set.
    let selected = default_runtime()?.cpu_features();
    say!(
        report,
        "selected by the default runtime: sse2 {}, avx2 {}, fma {}, avx512f {}",
        selected.sse2(),
        selected.avx2(),
        selected.fma(),
        selected.avx512f()
    );
    ensure(
        detected.restrict(selected) == selected,
        "the runtime never selects an instruction set the CPU lacks",
    )
}

fn main() -> Result<(), ExampleError> {
    let arguments = Arguments::from_environment(env!("CARGO_BIN_NAME"))?;
    let mut report = Report::new();

    features_in_this_binary(&mut report)?;
    parallel_threads(&mut report)?;
    results_do_not_change(&mut report)?;
    persistence(&mut report)?;
    gpu_path(&mut report)?;
    cpu_instruction_sets(&mut report)?;

    say!(report, "artifacts: summary.txt");
    report.finish(&arguments.output)
}
