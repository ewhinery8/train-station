//! A construction kernel whose partition fails publishes nothing: every `eval` reports the same
//! `Execution` error and the stream recovers once the cause is gone. The real failure (128
//! consecutive rejected words) is unreachable through the public API, so a test-only constructor
//! fails one chosen sample through the same kernel, partition and failure-flag path. A second,
//! serial constructor does the same for the single-rank schedule randperm uses: it shuffles
//! first and fails a chosen decision afterwards, so earlier swaps exist but are never published.
use crate::ops::shared::tests::test_support::team_limit;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::kernel::DispatchMode;
use crate::operation::{OperationIdentity, OperationKey};
use crate::runtime::{CpuExecutionOptions, Provider};
use crate::{
    BuiltinCpuProvider, ErrorKind, I64_DTYPE, Runtime, RuntimeBuilder, Tensor, TensorError,
};

use super::super::construction::{Construct, apply, construction_operation, install};

/// Writes `index` for every sample, except that sample `fail_at` fails while `armed`.
#[derive(Clone, Debug)]
struct Attributes {
    count: usize,
    fail_at: usize,
    armed: Arc<AtomicBool>,
}

struct Failing(Attributes);

construction_operation!(Failing, Attributes, ContentFallible);

impl Construct for Failing {
    const ID: OperationIdentity = OperationIdentity {
        name: "failing_construction",
        version: "test-v1",
    };
    const KERNEL: &'static str = "failing_construction_cpu";
    fn layout(attributes: &Attributes) -> (&[usize], &'static crate::Dtype) {
        (std::slice::from_ref(&attributes.count), &I64_DTYPE)
    }

    fn key(attributes: &Attributes) -> OperationKey {
        let mut bytes = (attributes.count as u64).to_le_bytes().to_vec();
        bytes.extend((attributes.fail_at as u64).to_le_bytes());
        OperationKey::new(bytes)
    }

    /// # Safety
    /// `output` is exclusive packed I64 output and `[range.0, range.1)` is in bounds.
    unsafe fn write(
        attributes: &Attributes,
        output: *mut u8,
        range: (usize, usize),
    ) -> Result<(), TensorError> {
        for index in range.0..range.1 {
            if index == attributes.fail_at && attributes.armed.load(Ordering::Relaxed) {
                return Err(TensorError::new(ErrorKind::Execution, "planted failure"));
            }

            // SAFETY: the partition is exclusive packed I64.
            unsafe {
                output.cast::<i64>().add(index).write(index as i64);
            }
        }

        Ok(())
    }
}

struct FailingProvider;

impl Provider for FailingProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        install::<Failing>(builder)
    }
}

fn runtime(workers: u32) -> Runtime {
    let schedule = match workers {
        1 => "serial-scalar-cleanup",
        2 => "team2-scalar-cleanup",
        _ => "team4-scalar-cleanup",
    };
    Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .dispatch_trace_limit(4)
        .dispatch_mode(DispatchMode::force_schedule(
            (Failing::KERNEL.to_string(), Failing::ID.version),
            (schedule, workers),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .install(FailingProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn build(runtime: &Runtime, attributes: &Attributes) -> Tensor {
    runtime
        .enter(|| apply(Failing(attributes.clone())))
        .unwrap()
}

#[test]
fn a_failed_partition_publishes_nothing_and_every_eval_reports_the_same_error() {
    // 66,049 samples exceed the partition threshold, so a team of two or four splits them; the
    // failing sample is in the first, a middle and the last partition.
    let count = 66_049;
    for workers in [1, 2, 4] {
        if workers > 1 && (!cfg!(feature = "parallel") || workers > team_limit()) {
            continue;
        }
        for fail_at in [0, count / 2, count - 1] {
            let attributes = Attributes {
                count,
                fail_at,
                armed: Arc::new(AtomicBool::new(true)),
            };

            let runtime = runtime(workers);
            let delayed = build(&runtime, &attributes);

            for _ in 0..3 {
                let error = delayed.eval().expect_err("planted failure");
                assert_eq!(error.kind(), ErrorKind::Execution, "x{workers} {fail_at}");
            }

            assert_eq!(
                delayed.to_vec::<i64>().err().unwrap().kind(),
                ErrorKind::Execution
            );
            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.workers() == workers),
                "x{workers} {fail_at}"
            );

            // The same runtime still serves a sample whose cause is gone, and a fresh runtime
            // yields the exact values for the same operation key.
            attributes.armed.store(false, Ordering::Relaxed);
            let expected: Vec<i64> = (0..count as i64).collect();
            let retried = build(&runtime, &attributes);
            assert_eq!(retried.to_vec::<i64>().unwrap(), expected);
            let fresh = build(&self::runtime(workers), &attributes);
            assert_eq!(fresh.to_vec::<i64>().unwrap(), expected);
        }
    }
}

/// Serial constructor: writes the identity, performs `fail_at` swaps of the last element with
/// the first (a partial shuffle), then fails the next decision while `armed`.
#[derive(Clone, Debug)]
struct SerialAttributes {
    count: usize,
    fail_at: usize,
    armed: Arc<AtomicBool>,
}

struct SerialFailing(SerialAttributes);

construction_operation!(SerialFailing, SerialAttributes, ContentFallible);

impl Construct for SerialFailing {
    const ID: OperationIdentity = OperationIdentity {
        name: "serial_failing_construction",
        version: "test-v1",
    };
    const KERNEL: &'static str = "serial_failing_construction_cpu";
    const SERIAL: bool = true;
    fn layout(attributes: &SerialAttributes) -> (&[usize], &'static crate::Dtype) {
        (std::slice::from_ref(&attributes.count), &I64_DTYPE)
    }

    fn key(attributes: &SerialAttributes) -> OperationKey {
        let mut bytes = vec![2];
        bytes.extend((attributes.count as u64).to_le_bytes());
        bytes.extend((attributes.fail_at as u64).to_le_bytes());
        OperationKey::new(bytes)
    }

    /// # Safety
    /// `output` is exclusive packed I64 output and `[range.0, range.1)` is in bounds.
    unsafe fn write(
        attributes: &SerialAttributes,
        output: *mut u8,
        range: (usize, usize),
    ) -> Result<(), TensorError> {
        let output = output.cast::<i64>();
        for index in range.0..range.1 {
            // SAFETY: the serial partition is the whole exclusive packed I64 output.
            unsafe {
                output.add(index).write(index as i64);
            }
        }

        for decision in 0..range.1.saturating_sub(1) {
            if decision == attributes.fail_at && attributes.armed.load(Ordering::Relaxed) {
                return Err(TensorError::new(ErrorKind::Execution, "planted failure"));
            }

            let last = range.1 - 1 - decision;
            // SAFETY: both indices lie in the initialized output; swap handles equal pointers.
            unsafe {
                std::ptr::swap(output.add(last), output.add(0));
            }
        }

        Ok(())
    }
}

struct SerialFailingProvider;

impl Provider for SerialFailingProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        install::<SerialFailing>(builder)
    }
}

fn serial_runtime(workers: u32) -> Runtime {
    // A serial constructor declares one worker whatever team budget the runtime allows, so the
    // one-rank schedule is the only one that can be selected.
    Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .dispatch_trace_limit(4)
        .dispatch_mode(DispatchMode::force_schedule(
            (SerialFailing::KERNEL.to_string(), SerialFailing::ID.version),
            ("serial-scalar-cleanup", 1),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .install(SerialFailingProvider)
        .unwrap()
        .build()
        .unwrap()
}

/// What the kernel leaves behind when no decision fails: `count - 1` swaps of the last
/// element with the first.
fn partial_shuffle(count: usize, swaps: usize) -> Vec<i64> {
    let mut output: Vec<i64> = (0..count as i64).collect();
    for decision in 0..swaps {
        output.swap(count - 1 - decision, 0);
    }
    output
}

#[test]
fn a_serial_decision_failing_after_earlier_swaps_publishes_nothing_and_recovers() {
    let count = 40;
    for workers in [1, 2, 4] {
        if !cfg!(feature = "parallel") && workers > 1 {
            continue;
        }
        for fail_at in [0, 1, count / 2, count - 2] {
            let attributes = SerialAttributes {
                count,
                fail_at,
                armed: Arc::new(AtomicBool::new(true)),
            };

            let runtime = serial_runtime(workers);
            let build = |runtime: &Runtime| {
                runtime
                    .enter(|| apply(SerialFailing(attributes.clone())))
                    .unwrap()
            };

            let delayed = build(&runtime);

            for _ in 0..3 {
                let error = delayed.eval().expect_err("planted failure");
                assert_eq!(error.kind(), ErrorKind::Execution, "x{workers} {fail_at}");
            }

            assert_eq!(
                delayed.to_vec::<i64>().err().unwrap().kind(),
                ErrorKind::Execution
            );
            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .all(|path| path.workers() == 1),
                "x{workers} {fail_at}"
            );

            // The shuffle really had performed `fail_at` swaps before failing, so a published
            // partial result would differ from the identity; after the cause is gone the same
            // runtime and a fresh one yield the complete shuffle.
            attributes.armed.store(false, Ordering::Relaxed);
            let expected = partial_shuffle(count, count - 1);
            assert_ne!(partial_shuffle(count, fail_at), expected);
            assert_eq!(build(&runtime).to_vec::<i64>().unwrap(), expected);
            let fresh = build(&serial_runtime(workers));
            assert_eq!(fresh.to_vec::<i64>().unwrap(), expected);
        }
    }
}
