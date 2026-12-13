//! You train and serve with the library and want to know what, if anything, you must configure.
//! The answer is nothing: the defaults work. This program starts there, then shows the two things
//! an application sharing a machine configures: THREADING (the equivalent of
//! `torch.set_num_threads`: a worker ceiling, a caller-only client, live narrowing) and MEMORY
//! POOLING (the equivalent of an allocator cache: backing and ready-cache bounds, idle trim,
//! `memory_stats`). A short last step covers the forward deferral policy. Every figure printed is
//! a limit, a count or a pool charge; none is a time and none is process RSS.
//! See `docs/getting-started.md#runtime-configuration`.
use std::sync::Arc;

use train_station::memory::{MemoryPolicy, RetentionMode};
use train_station::runtime::{CpuExecutionOptions, CpuExecutor, CpuThreading, DeferralPolicy};
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, RuntimeBuilder, Tensor};
use train_station_examples::{Arguments, ExampleError, Report, ensure, say};

const MIB: usize = 1 << 20;

fn build(builder: RuntimeBuilder) -> Result<Runtime, ExampleError> {
    Ok(builder.install(BuiltinCpuProvider)?.build()?)
}

/// `ones[n, n] x twos[n, n]` on `runtime`: every element is exactly `2n`.
fn product_is_exact(runtime: &Runtime, edge: usize) -> Result<bool, ExampleError> {
    runtime.enter(|| -> Result<bool, ExampleError> {
        let (ones, twos) = (
            Tensor::full(&[edge, edge], 1.0f32)?,
            Tensor::full(&[edge, edge], 2.0f32)?,
        );
        let product = ones.matmul(&twos)?;
        // Observation boundary: the product is copied to the host once.
        let values = product.to_vec::<f32>()?;
        Ok(values.iter().all(|value| *value == (2 * edge) as f32))
    })
}

/// `count` evaluated one-mebibyte tensors, all live until the vector drops.
fn burst(runtime: &Runtime, count: usize) -> Result<Vec<Tensor>, ExampleError> {
    runtime.enter(|| -> Result<Vec<Tensor>, ExampleError> {
        (0..count)
            .map(|_| {
                let tensor = Tensor::full(&[MIB / 4], 1.0f32)?;
                tensor.eval()?;
                Ok(tensor)
            })
            .collect()
    })
}

/// Adds one to a vector of ones `steps` times and observes the result once.
fn add_chain(runtime: &Runtime, steps: usize) -> Result<Vec<f32>, ExampleError> {
    runtime.enter(|| -> Result<Vec<f32>, ExampleError> {
        let one = Tensor::scalar(1.0f32)?;
        let mut value = Tensor::full(&[1024], 1.0f32)?;
        for _ in 0..steps {
            value = value.add(&one)?;
        }
        // Observation boundary: here a deferred chain must be complete.
        Ok(value.to_vec::<f32>()?)
    })
}

fn no_configuration(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 1: no configuration, training and inference");

    // No Runtime is named: constructors use the built-in CPU runtime of this thread.
    let inputs = Tensor::from_slice(&[1.0f32, 2.0, 3.0])?;
    let weights = Tensor::from_slice(&[0.5f32, -1.0, 2.0])?.requires_grad(true)?;

    let loss = weights.mul(&inputs)?.sum()?;
    loss.backward()?;
    // Observation boundary: scalar loss and gradient are copied to the host.
    let gradient = weights.grad().map(|gradient| gradient.to_vec::<f32>());
    let (loss, gradient) = (
        loss.to_vec::<f32>()?,
        gradient.transpose()?.unwrap_or_default(),
    );
    say!(
        report,
        "training: loss {loss:?}, gradient {gradient:?} (equals the inputs)"
    );

    let inference = weights.detach().mul(&inputs)?.sum()?.to_vec::<f32>()?;
    say!(report, "inference on the same weights: {inference:?}");

    let (memory, execution) = (MemoryPolicy::DEFAULT, CpuExecutionOptions::DEFAULT);
    let deferral = DeferralPolicy::default();
    say!(
        report,
        "defaults: ready cache {} MiB, retention {:?}, threading {:?}, deferral {} invocations or {} MiB",
        memory.cache_limit() / MIB,
        memory.retention(),
        execution.threading(),
        deferral.max_invocations(),
        deferral.max_bytes() / MIB
    );
    ensure(
        loss == [4.5] && inference == [4.5] && gradient == [1.0, 2.0, 3.0],
        "default training and inference agree with the closed form",
    )
}

fn cpu_budget(report: &mut Report) -> Result<(), ExampleError> {
    say!(
        report,
        "step 2: threading, one bounded CPU budget and two clients"
    );
    let budget = CpuExecutionOptions::new().with_max_workers(2);
    let executor = Arc::new(CpuExecutor::try_new(budget.clone())?);
    let client = |options: CpuExecutionOptions| {
        build(
            Runtime::builder()
                .cpu_executor(Arc::clone(&executor))
                .cpu_execution(options),
        )
    };

    // Counts include the calling thread: 2 means the caller plus one helper.
    let training = client(budget.clone())?;
    let caller_only = client(budget.clone().with_threading(CpuThreading::CallerOnly))?;
    let limit = |runtime: &Runtime| executor.client_worker_limit(runtime.cpu_client());
    say!(
        report,
        "executor capacity {}; training limit {}, caller-only limit {}",
        executor.worker_capacity(),
        limit(&training),
        limit(&caller_only)
    );
    // Without the `parallel` feature no helper is compiled, so a limit is the caller alone.
    let helpers = if cfg!(feature = "parallel") { 2 } else { 1 };
    ensure(
        executor.worker_capacity() == 2 && limit(&training) == helpers && limit(&caller_only) == 1,
        "clients narrow the executor budget and never widen it",
    )?;

    let started = executor.started_worker_count();
    let exact = product_is_exact(&caller_only, 192)?;
    ensure(
        exact && executor.started_worker_count() == started,
        "caller-only work is exact and starts no helper",
    )?;

    // Live narrowing: the next call plans and admits under the new ceiling; no rebuild.
    training.reconfigure_cpu_execution(&budget.with_max_workers(1))?;
    say!(
        report,
        "after reconfigure_cpu_execution(max 1): training limit {}",
        limit(&training)
    );
    ensure(
        limit(&training) == 1,
        "live narrowing applies to the next call",
    )
}

fn default_memory(report: &mut Report) -> Result<(), ExampleError> {
    say!(
        report,
        "step 3: memory pooling, the shared pool, ready cache and idle trim"
    );
    // One runtime owns one pool; every tensor it creates draws from it, and forks share it.
    let runtime = build(Runtime::builder())?;

    let live = burst(&runtime, 8)?;
    let loaded = runtime.memory_stats().backing_charge();
    drop(live);
    let cached = runtime.memory_stats().cached_charge();
    say!(
        report,
        "8 MiB live: backing charge {} MiB; after release: cached {} MiB",
        loaded / MIB,
        cached / MIB
    );

    // Trim is the application's call at an idle boundary, never inside a training loop.
    let retired = runtime.trim_memory();
    say!(report, "trim_memory retired {} MiB", retired / MIB);
    ensure(
        loaded == 8 * MIB && cached == 8 * MIB && retired == 8 * MIB,
        "released blocks stay ready for reuse and trim retires exactly them",
    )
}

fn memory_recipes(report: &mut Report) -> Result<(), ExampleError> {
    say!(
        report,
        "step 4: memory pooling, a hard cap and a throughput budget"
    );

    // Minimum footprint: nothing optional is kept and one MiB over the cap is refused.
    let cap = build(
        Runtime::builder()
            .memory_policy(MemoryPolicy::bounded(4 * MIB, 0)?)
            .packed_cache_limits(0, 0)
            .plan_cache_limit(0, 0),
    )?;
    let live = burst(&cap, 4)?;
    let refused = matches!(burst(&cap, 1), Err(ExampleError::Tensor(error)) if error.kind() == ErrorKind::Allocation);
    let at_cap = cap.memory_stats().backing_charge();
    drop(live);
    let after = cap.memory_stats();
    say!(
        report,
        "hard 4 MiB cap: charge {} MiB, a fifth MiB refused with Allocation: {refused}; after release backing {}, cached {}",
        at_cap / MIB,
        after.backing_charge(),
        after.cached_charge()
    );
    ensure(
        at_cap == 4 * MIB && refused && after.backing_charge() == 0,
        "the cap is hard and nothing is retained",
    )?;

    // Throughput: a small ready cache lets later bursts reuse blocks without new backing.
    // `Fixed` retention keeps ready blocks up to the cache limit; the default `Adaptive` follows demand.
    let policy = MemoryPolicy::bounded(8 * MIB, 2 * MIB)?.with_retention(RetentionMode::Fixed);
    let budget = build(Runtime::builder().memory_policy(policy))?;
    drop(burst(&budget, 6)?);
    let cached = budget.memory_stats().cached_charge();
    let warm = burst(&budget, 2)?;
    let backing = budget.memory_stats().backing_charge();
    drop(warm);
    say!(
        report,
        "8 MiB backing, 2 MiB ready: after a 6 MiB burst cached {} MiB; two warm MiB reuse it, backing {} MiB",
        cached / MIB,
        backing / MIB
    );

    ensure(
        cached == 2 * MIB && backing == 2 * MIB,
        "retention stays inside the budget",
    )
}

fn forward_deferral(report: &mut Report) -> Result<(), ExampleError> {
    say!(
        report,
        "step 5: forward deferral, a short look at when pending work is realized"
    );

    // Default: at most 64 pending invocations per result, so a chain of 100 adds is cut once.
    let expected = vec![101.0f32; 1024];
    let default = build(Runtime::builder())?;
    let default_values = add_chain(&default, 100)?;
    let cut = default.deferral_diagnostics();

    // Immediate: every call completes before it returns. Same values, no pending history.
    let immediate = build(Runtime::builder().deferral_policy(DeferralPolicy::immediate()))?;
    let immediate_values = add_chain(&immediate, 100)?;
    let forced = immediate.deferral_diagnostics().forced_realizations();
    say!(
        report,
        "100 adds: default forced {} realization(s), pending history at most {}; immediate forced {forced}",
        cut.forced_realizations(),
        cut.high_water_invocations()
    );

    ensure(
        default_values == expected && immediate_values == expected,
        "a policy never changes a value",
    )?;
    ensure(
        cut.high_water_invocations() <= 64 && forced > cut.forced_realizations(),
        "the policy bounds the pending history",
    )
}

fn main() -> Result<(), ExampleError> {
    let arguments = Arguments::from_environment(env!("CARGO_BIN_NAME"))?;
    let mut report = Report::new();
    say!(
        report,
        "figures are limits, counts and pool charges (not RSS); no timing is measured"
    );

    no_configuration(&mut report)?;
    cpu_budget(&mut report)?;
    default_memory(&mut report)?;
    memory_recipes(&mut report)?;
    forward_deferral(&mut report)?;

    say!(report, "artifacts: summary.txt");
    report.finish(&arguments.output)
}
