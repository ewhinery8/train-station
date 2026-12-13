use std::panic::{AssertUnwindSafe, catch_unwind};

use super::Runtime;
use crate::runtime::CpuExecutionOptions;
use crate::{BackwardOptions, BuiltinCpuProvider, Tensor};

fn runtime() -> Runtime {
    Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn square(runtime: &Runtime) {
    runtime.enter(|| {
        Tensor::scalar(2.0f32)
            .unwrap()
            .square()
            .unwrap()
            .eval()
            .unwrap();
    });
}

#[test]
fn scoped_trace_disabled_capture_is_lazy_and_does_not_retain_records() {
    let runtime = runtime();

    runtime.record_selected_path(|| panic!("disabled capture evaluated"));
    square(&runtime);
    assert!(runtime.selected_paths().is_empty());
    assert_eq!(runtime.inner.selected_paths.borrow().capacity(), 0);
    assert!(!runtime.dispatch_trace_truncated());

    runtime.with_dispatch_trace(1, || square(&runtime));
    assert_eq!(runtime.selected_paths().len(), 1);

    runtime.clear_selected_paths();
    square(&runtime);
    assert!(runtime.selected_paths().is_empty());
    assert!(!runtime.dispatch_trace_truncated());
}

#[test]
fn scoped_trace_nested_lower_limits_preserve_records_and_restore() {
    let runtime = runtime();

    runtime.with_dispatch_trace(2, || {
        square(&runtime);
        square(&runtime);
        runtime.with_dispatch_trace(1, || {
            runtime.record_selected_path(|| panic!("full nested capture evaluated"));
            assert_eq!(runtime.selected_paths().len(), 2);
            assert!(runtime.dispatch_trace_truncated());
            runtime.with_dispatch_trace(0, || square(&runtime));
            assert_eq!(runtime.inner.dispatch_trace_limit.get(), 1);
        });
        assert_eq!(runtime.inner.dispatch_trace_limit.get(), 2);
        assert_eq!(runtime.selected_paths().len(), 2);
    });

    assert_eq!(runtime.inner.dispatch_trace_limit.get(), 0);
    assert_eq!(runtime.selected_paths().len(), 2);
    assert!(runtime.dispatch_trace_truncated());

    runtime.clear_selected_paths();
    assert!(!runtime.dispatch_trace_truncated());
}

#[test]
fn scoped_trace_restores_on_error_and_panic_and_never_enters_a_domain() {
    let runtime = runtime();
    let other = self::runtime();

    let error = runtime.with_dispatch_trace(3, || Err::<(), _>("failure"));
    assert_eq!(error, Err("failure"));
    assert_eq!(runtime.inner.dispatch_trace_limit.get(), 0);

    let panic = catch_unwind(AssertUnwindSafe(|| {
        runtime.with_dispatch_trace(3, || {
            runtime.with_dispatch_trace(1, || panic!("nested unwind"));
        });
    }));
    assert!(panic.is_err());
    assert_eq!(runtime.inner.dispatch_trace_limit.get(), 0);

    runtime.enter(|| {
        other.with_dispatch_trace(3, || {
            assert_eq!(
                crate::runtime::default_runtime().unwrap().cpu_client(),
                runtime.cpu_client()
            );
        });
    });
}

#[test]
fn scoped_trace_clones_share_scope_and_forks_snapshot_the_active_cap() {
    let runtime = runtime();
    let clone = runtime.clone();

    let fork = runtime.with_dispatch_trace(1, || {
        assert_eq!(clone.inner.dispatch_trace_limit.get(), 1);
        square(&clone);
        runtime.fork()
    });

    assert_eq!(clone.inner.dispatch_trace_limit.get(), 0);
    assert_eq!(fork.inner.dispatch_trace_limit.get(), 1);
    assert!(fork.selected_paths().is_empty());
    assert_eq!(fork.cpu_client(), runtime.cpu_client());

    square(&fork);
    assert_eq!(fork.selected_paths().len(), 1);

    fork.with_dispatch_trace(0, || square(&fork));
    assert_eq!(fork.selected_paths().len(), 1);
    assert_eq!(fork.inner.dispatch_trace_limit.get(), 1);
}

fn multiplication(inputs: &[Tensor; 2], seed: &Tensor) -> [Vec<f32>; 3] {
    for input in inputs {
        input.zero_grad().unwrap();
    }

    let output = inputs[0].mul(&inputs[1]).unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(seed.clone()),
            retain: false,
        })
        .unwrap();

    [
        output.to_vec().unwrap(),
        inputs[0].grad().unwrap().to_vec().unwrap(),
        inputs[1].grad().unwrap().to_vec().unwrap(),
    ]
}

#[test]
fn scoped_trace_preserves_owner_inputs_outputs_gradients_and_captured_cost() {
    let runtime = runtime();
    let client = runtime.cpu_client();

    runtime.enter(|| {
        let inputs = [
            Tensor::from_iter([2.0f32, 3.0, -4.0], &[3])
                .unwrap()
                .requires_grad(true)
                .unwrap(),
            Tensor::from_iter([5.0f32, 6.0, 7.0], &[3])
                .unwrap()
                .requires_grad(true)
                .unwrap(),
        ];
        let seed = Tensor::from_iter([0.5f32, -2.0, 3.0], &[3]).unwrap();
        let plain = multiplication(&inputs, &seed);

        assert_eq!(
            plain,
            [
                vec![10.0, 18.0, -28.0],
                vec![2.5, -12.0, 21.0],
                vec![1.0, -6.0, -12.0]
            ]
        );
        assert!(runtime.selected_paths().is_empty());

        assert_eq!(
            runtime.with_dispatch_trace(64, || multiplication(&inputs, &seed)),
            plain
        );

        let paths = runtime.selected_paths();
        assert!(!paths.is_empty());
        assert!(
            paths
                .iter()
                .any(|path| path.name == "adjoint_pointwise_cpu")
        );

        runtime.clear_selected_paths();
        assert_eq!(
            runtime.with_dispatch_trace(64, || multiplication(&inputs, &seed)),
            plain
        );
        assert_eq!(runtime.selected_paths(), paths);

        assert_eq!(runtime.cpu_client(), client);
        assert_eq!(inputs[0].to_vec::<f32>().unwrap(), [2.0, 3.0, -4.0]);
        assert_eq!(inputs[1].to_vec::<f32>().unwrap(), [5.0, 6.0, 7.0]);
    });
}
