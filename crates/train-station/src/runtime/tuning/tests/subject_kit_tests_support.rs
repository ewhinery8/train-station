//! Fixtures for tiled, compiled-variant and transfer tests.
//!
//! The built-in kernels take whatever time they take and always write the right bits,
//! so a session over them cannot be steered to a chosen verdict. These fixtures run the
//! real tiled and variant paths under the fake clock and script, through the trial
//! hooks, how long each candidate "takes" and which candidate plants a wrong bit.

use std::cell::Cell;
use std::sync::Arc;

use super::super::record::{Candidate, Record};
use super::super::{TuningPolicy, TuningState};
use crate::ops::{Add, Mul, shared::tests::test_support::bits};
use crate::plan::{CompileOptions, Dimension, Executable, Fusion};
use crate::runtime::{
    CPU_DEVICE, CpuExecutionOptions, CpuExecutor,
    tuning::tests::kit_tests_support::{eager, fake_clock},
    tuning::tests::trial_hooks::{clear, script_cost, script_fault},
};
use crate::{BuiltinCpuProvider, F32_DTYPE, Runtime, Tensor};

/// Matches every value of a field.
pub(in super::super) const ANY: u32 = u32::MAX - 1;

/// Which candidates a script singles out: `(kernel_index, workers, tile_n)`.
pub(in super::super) type Mark = (u32, u32, u32);

/// Matches no candidate.
const NONE: u32 = u32::MAX - 2;

thread_local! {
    static FAST: Cell<Mark> = const { Cell::new((ANY, ANY, ANY)) };
    static SECOND: Cell<Mark> = const { Cell::new((NONE, NONE, NONE)) };
    static WRONG: Cell<Option<Mark>> = const { Cell::new(None) };
}

fn marked(mark: Mark, candidate: &Candidate) -> bool {
    let configuration = candidate.configuration;
    (mark.0 == ANY || mark.0 == candidate.kernel_index)
        && (mark.1 == ANY || mark.1 == configuration.workers())
        && (mark.2 == ANY || mark.2 == u32::from(configuration.tile_n()))
}

fn cost(candidate: &Candidate) -> u64 {
    if marked(FAST.get(), candidate) {
        400
    } else if marked(SECOND.get(), candidate) {
        700
    } else if candidate.is_source() {
        2000
    } else {
        1000
    }
}

fn fault(candidate: &Candidate) -> bool {
    WRONG.get().is_some_and(|mark| marked(mark, candidate))
}

/// Scripts the candidate that runs fastest, and optionally one that writes a wrong bit.
pub(in super::super) fn script(fast: Mark, wrong: Option<Mark>) {
    clear();
    FAST.set(fast);
    WRONG.set(wrong);
    script_cost(cost);
    if wrong.is_some() {
        script_fault(fault);
    }
}

/// Scripts a second-best candidate as well: the one a smaller grant falls back to.
#[cfg(feature = "parallel")]
pub(in super::super) fn script_second(fast: Mark, second: Mark) {
    script(fast, None);
    SECOND.set(second);
}

/// Removes the scripts so the next trial costs nothing on the fake clock.
pub(in super::super) fn unscript() {
    clear();
    FAST.set((ANY, ANY, ANY));
    SECOND.set((NONE, NONE, NONE));
    WRONG.set(None);
}

/// Runs `body` in a fresh process. A suite shares its process with other executors,
/// which can leave a trial grant smaller than the team a schedule needs; a child
/// process has the whole allowed CPU set to itself.
pub(in super::super) fn alone(name: &str, body: impl FnOnce()) {
    #[cfg(feature = "parallel")]
    {
        let flag = format!("TS_SUBJECT_KIT_{}", name.replace("::", "_"));
        let exact = format!("runtime::tuning::{name}");
        if crate::runtime::tests::support::isolate_quiet_process(&flag, &exact) {
            return;
        }
    }

    #[cfg(not(feature = "parallel"))]
    let _ = name;
    body();
}

/// A tuned runtime on a private two-worker executor and the fake clock. Two is the
/// widest team a suite that shares its process with other executors can always be granted.
pub(in super::super) fn tuned(policy: TuningPolicy) -> Runtime {
    let options = CpuExecutionOptions::new().with_max_workers(2);
    Runtime::builder()
        .tuning(policy)
        .tuning_clock(fake_clock)
        .cpu_executor(Arc::new(
            CpuExecutor::try_new(options.clone()).expect("executor"),
        ))
        .cpu_execution(options)
        .dispatch_trace_limit(64)
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .build()
        .expect("runtime")
}

pub(in super::super) fn gentle() -> TuningPolicy {
    eager().with_minimum_reuse(2)
}

/// The same installation with tuning off: the oracle for every published bit.
pub(in super::super) fn untuned() -> Runtime {
    let options = CpuExecutionOptions::new().with_max_workers(2);
    Runtime::builder()
        .tuning(TuningPolicy::new().with_mode(super::super::TuningMode::Disabled))
        .cpu_executor(Arc::new(
            CpuExecutor::try_new(options.clone()).expect("executor"),
        ))
        .cpu_execution(options)
        .dispatch_trace_limit(64)
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .build()
        .expect("runtime")
}

pub(in super::super) fn ramp(count: usize, scale: f32, shift: f32) -> Tensor {
    Tensor::from_iter(
        (0..count).map(|index| (index % 251) as f32 * scale + shift),
        &[count],
    )
    .expect("ramp")
}

/// A five-node chain, long enough for the schedule model to prefer the fused tiles.
#[cfg(feature = "parallel")]
pub(in super::super) fn chain(x: &Tensor, y: &Tensor, z: &Tensor) -> Tensor {
    x.add(y)
        .expect("add")
        .mul(z)
        .expect("mul")
        .sub(y)
        .expect("sub")
        .neg()
        .expect("neg")
        .relu()
        .expect("relu")
}

/// The chain's bits on an untuned runtime: the oracle of a fused run.
#[cfg(feature = "parallel")]
pub(in super::super) fn oracle(count: usize) -> Vec<u32> {
    let plain = untuned();
    plain.enter(|| {
        let (x, y, z) = operands(count);
        bits(&chain(&x, &y, &z))
    })
}

/// `(x + y) * z` on an untuned runtime: the oracle of the compiled definition.
pub(in super::super) fn product_oracle(count: usize) -> Vec<u32> {
    let plain = untuned();
    plain.enter(|| {
        let (x, y, z) = operands(count);
        bits(&x.add(&y).expect("add").mul(&z).expect("mul"))
    })
}

pub(in super::super) fn operands(count: usize) -> (Tensor, Tensor, Tensor) {
    (
        ramp(count, 0.25, -1.0),
        ramp(count, -0.5, 0.5),
        ramp(count, 0.125, 1.0),
    )
}

/// The fused executable of the chain on `count` elements, built by discovery.
#[cfg(feature = "parallel")]
pub(in super::super) fn fused(runtime: &Runtime, count: usize) -> Arc<Executable> {
    runtime.enter(|| {
        let (x, y, z) = operands(count);
        chain(&x, &y, &z)
            .executable()
            .expect("a fusable chain has an executable")
    })
}

/// Runs `executable` on fresh operands and returns the output bits.
#[cfg(feature = "parallel")]
pub(in super::super) fn run(
    runtime: &Runtime,
    executable: &Arc<Executable>,
    count: usize,
) -> Vec<u32> {
    runtime.enter(|| {
        let (x, y, z) = operands(count);
        let outputs = executable.run(runtime, &[&x, &y, &z]).expect("run");
        bits(&outputs[0])
    })
}

/// `(x + y) * z` over one runtime dimension per axis, compiled with guarded shapes.
pub(in super::super) fn compiled(runtime: &Runtime) -> Arc<Executable> {
    runtime.enter(|| {
        let mut builder = Fusion::builder(runtime);
        let dimensions = [Dimension::Runtime(0)];
        let inputs: Vec<_> = (0..3)
            .map(|_| {
                builder
                    .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &dimensions)
                    .expect("input")
            })
            .collect();

        let sum = builder.operation(Add, &inputs[..2]).expect("add")[0];
        let product = builder.operation(Mul, &[sum, inputs[2]]).expect("mul")[0];
        let definition = builder.finish(&[product]).expect("definition");
        runtime
            .compile(&definition, CompileOptions::new())
            .expect("compile")
    })
}

/// Applies a compiled definition to fresh operands and returns the output bits.
pub(in super::super) fn apply(
    runtime: &Runtime,
    executable: &Arc<Executable>,
    count: usize,
) -> Vec<u32> {
    runtime.enter(|| {
        let (x, y, z) = operands(count);
        let outputs = executable.apply(&[&x, &y, &z]).expect("apply");
        bits(&outputs[0])
    })
}

/// Calls `step` until one more session concludes or `limit` calls pass; the number of
/// calls made.
pub(in super::super) fn until_concluded(
    runtime: &Runtime,
    limit: usize,
    mut step: impl FnMut(),
) -> usize {
    let concluded = |runtime: &Runtime| {
        let stats = runtime.tuning_stats();
        stats.measured() + stats.inconclusive()
    };
    let before = concluded(runtime);

    for call in 1..=limit {
        step();
        if concluded(runtime) > before {
            return call;
        }
    }

    limit
}

/// Removes and returns every record so a test can change one and store it again.
pub(in super::super) fn take_records(state: &TuningState) -> Vec<Record> {
    state.table.borrow_mut().take_all()
}
