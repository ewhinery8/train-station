//! Admission cuts preserve values, gradient recording and deferred failures.

use std::rc::Rc;

use crate::consist::Consist;
use crate::execution::value::{ExecState, StorageState};
use crate::execution::{DeferredOutput, Value};
use crate::gradtrack::record_operation;
use crate::operation::InvocationAttributes;
use crate::runtime::{CpuExecutionOptions, DeferralPolicy};
use crate::{BuiltinCpuProvider, Runtime, Tensor, no_grad};

fn runtime() -> Runtime {
    Runtime::builder()
        .fusion(false)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn assert_bounded(tensor: &Tensor) {
    if tensor.value().fusion_pending() {
        let history = tensor.value().execution().unwrap().forward_history.get();
        assert!(history.invocations <= 64, "{}", history.invocations);
        assert!(history.bytes <= 16 * 1024 * 1024, "{}", history.bytes);
    }
}

#[test]
fn unobserved_untracked_accumulation_bounds_pending_depth_and_live_bytes() {
    let runtime = runtime();
    runtime.enter(|| {
        let _guard = no_grad();
        let increment = Tensor::scalar(1.0f32).unwrap();
        let mut current = Tensor::scalar(0.0f32).unwrap();
        let original = Rc::downgrade(current.value());

        for _ in 0..100_000 {
            current = current.add(&increment).unwrap();
            assert_bounded(&current);
            assert!(runtime.memory_stats().requested_live_bytes() <= 16 * 1024 * 1024);
        }

        assert!(original.upgrade().is_none());
        assert_eq!(current.to_vec::<f32>().unwrap(), [100_000.0]);
    });
}

/// Capture the already-registered Add with ordinary gradient recording, while
/// deliberately omitting forward admission to provide an unbounded control.
fn unbounded_add(left: &Tensor, right: &Tensor) -> Tensor {
    let runtime = left.value().runtime();
    let descriptor = runtime
        .catalog()
        .operation_for::<crate::ops::Add>()
        .unwrap();
    let attributes = InvocationAttributes::capture(&());

    let (execution, values) = Value::deferred_dispatch(
        (
            runtime,
            Consist::Two([Rc::clone(left.value()), Rc::clone(right.value())]),
        ),
        Consist::One([DeferredOutput {
            dtype: left.value().dtype(),
            layout: left.layout().clone(),
            device: *left.device(),
        }]),
        (
            descriptor.id(),
            attributes.clone(),
            runtime.catalog().numerics(),
        ),
    );
    execution.mark_tracked();
    let mut output = Tensor::from_value(values.into_iter().next().unwrap());

    record_operation(
        (
            descriptor.differentiation().unwrap(),
            attributes.into_saved(),
        ),
        &[left, right],
        std::slice::from_mut(&mut output),
    );

    output
}

#[test]
fn tracked_accumulation_matches_the_unbounded_forward_and_gradient_bits() {
    let run = |bounded| {
        let runtime = runtime();
        runtime.enter(|| {
            let increment = Tensor::scalar(1.0f32).unwrap().requires_grad(true).unwrap();
            let mut current = Tensor::scalar(0.0f32).unwrap();

            for _ in 0..100_000 {
                current = if bounded {
                    current.add(&increment).unwrap()
                } else {
                    unbounded_add(&current, &increment)
                };
                if bounded {
                    assert_bounded(&current);
                }
            }

            if !bounded {
                assert!(
                    current
                        .value()
                        .execution()
                        .unwrap()
                        .forward_history
                        .get()
                        .invocations
                        > 64
                );
            }

            let value = current.to_vec::<f32>().unwrap()[0];
            current.backward().unwrap();
            let gradient = increment.grad().unwrap().to_vec::<f32>().unwrap()[0];

            assert_eq!(value, 100_000.0);
            assert_eq!(gradient, 100_000.0);

            (value.to_bits(), gradient.to_bits())
        })
    };

    assert_eq!(run(true), run(false));
}

#[test]
fn automatic_cuts_leave_content_failures_for_the_first_observer() {
    let runtime = runtime();
    runtime.enter(|| {
        let numerator = Tensor::from_slice(&[7i64]).unwrap();
        let zero = Tensor::from_slice(&[0i64]).unwrap();
        let one = Tensor::from_slice(&[1i64]).unwrap();
        let mut current = numerator.fmod(&zero).unwrap();
        let first = Rc::downgrade(current.value());

        for _ in 0..200 {
            current = current.add(&one).unwrap();
            assert_bounded(&current);
        }

        assert!(first.upgrade().is_none(), "the failed history was cut");
        let error = current.to_vec::<i64>().unwrap_err();
        assert!(error.message().contains("fmod: division by zero"));
        assert_eq!(current.eval().err().unwrap().message(), error.message());
        assert_eq!(numerator.to_vec::<i64>().unwrap(), [7]);
    });
}

#[test]
fn repeated_edges_do_not_cut_a_region_of_64_invocations() {
    let runtime = runtime();
    runtime.enter(|| {
        let mut current = Tensor::scalar(0.0f32).unwrap();

        for _ in 0..64 {
            current = current.add(&current).unwrap();
            assert!(!current.value().is_ready());
            assert_bounded(&current);
        }

        current = current.add(&current).unwrap();
        assert!(current.value().is_ready());
        assert_eq!(current.to_vec::<f32>().unwrap(), [0.0]);
    });
}

#[test]
fn admission_preserves_a_64_operation_fusion_region() {
    let runtime = Runtime::builder()
        .fusion(true)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let mut current = Tensor::ones(&[1025]).unwrap();
        current.eval().unwrap();

        for _ in 0..64 {
            current = current.neg().unwrap();
        }

        assert!(!current.value().is_ready());
        assert_eq!(current.executable().unwrap().plan().operation_count(), 64);
        assert_eq!(current.to_vec::<f32>().unwrap(), vec![1.0; 1025]);
    });
}

#[test]
fn byte_pressure_cuts_before_the_invocation_limit() {
    let runtime = runtime();
    runtime.enter(|| {
        let mut current = Tensor::ones(&[262_144]).unwrap();
        current.eval().unwrap();
        let mut cut = false;

        for _ in 0..32 {
            current = current.neg().unwrap();
            cut |= current.value().is_ready();
            assert_bounded(&current);
        }

        assert!(cut);
        assert_eq!(current.to_vec::<f32>().unwrap(), vec![1.0; 262_144]);
    });
}

#[test]
fn deferred_views_and_executable_bindings_use_forward_admission() {
    let runtime = runtime();
    runtime.enter(|| {
        let leaf = Tensor::scalar(2.0f32).unwrap();
        let mut viewed = leaf.neg().unwrap();

        for _ in 0..1_000 {
            viewed = viewed.reshape(&[]).unwrap();
            assert_bounded(&viewed);
        }
        assert_eq!(viewed.to_vec::<f32>().unwrap(), [-2.0]);

        let source = leaf.neg().unwrap();
        let executable = source.executable().unwrap();
        let mut current = leaf;
        for _ in 0..1_000 {
            current = executable.run(&runtime, &[&current]).unwrap().remove(0);
            assert_bounded(&current);
        }
        assert_eq!(current.to_vec::<f32>().unwrap(), [2.0]);
    });
}

#[test]
fn retained_backing_counts_the_full_offset_window_capacity() {
    let runtime = runtime();
    runtime.enter(|| {
        let backing = Tensor::ones(&[4_194_305]).unwrap();
        backing.eval().unwrap();
        let window = backing.narrow(0, 4_194_304, 1).unwrap();
        let output = window.neg().unwrap();
        assert!(output.value().is_ready());
        assert_eq!(output.to_vec::<f32>().unwrap(), [-1.0]);
    });
}

#[test]
fn exact_limit_allows_shared_output_invocations_and_dropped_siblings() {
    let (kept, dropped) = super::deferred_split(super::ready_f32_scalar());
    let execution = kept.execution().unwrap();

    // A shared execution is one invocation even when both outputs are inputs.
    let root = super::deferred_binary(Rc::clone(&kept), Rc::clone(&dropped));
    root.execution()
        .unwrap()
        .bound_forward(DeferralPolicy::bounded(2, usize::MAX));
    assert_eq!(root.execution().unwrap().state(), ExecState::OnSheet);

    drop(root);
    drop(dropped);

    execution.bound_forward(DeferralPolicy::bounded(0, usize::MAX));

    assert!(matches!(
        *kept.storage.borrow(),
        StorageState::InTheClear(_)
    ));
}
