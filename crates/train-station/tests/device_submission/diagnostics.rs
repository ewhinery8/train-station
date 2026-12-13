//! Missing-device diagnostics must describe the failed call without executing it.
use std::sync::Arc;

use train_station::kernel::DispatchMode;
use train_station::operation::TensorSpec;
use train_station::ops::Div;
use train_station::plan::{Fusion, Plan};
use train_station::runtime::{CpuExecutionOptions, CpuThreading, DeviceIdentity};
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor, TensorError};

use super::{kernel, support};

const SECOND: DeviceIdentity = (support::FOREIGN).with_context("second");

#[test]
fn add_and_matmul_inference_preserve_context_and_reject_mixed_contexts() {
    use train_station::F32_DTYPE;
    use train_station::operation::Operation;
    use train_station::ops::{Add, Matmul};
    use train_station::tensor::Layout;

    let layout = Layout::from_shape(&[2, 2], 4).unwrap();
    let first = TensorSpec::new(F32_DTYPE.identity(), &layout, support::FOREIGN);
    let second = TensorSpec::new(F32_DTYPE.identity(), &layout, SECOND);
    let matmul = Matmul::new(false, false);

    for outputs in [
        Add::infer(&(), &[first, first]).unwrap(),
        Matmul::infer(&matmul, &[first, first]).unwrap(),
    ] {
        let train_station::operation::InferredOutputs::One(output) = outputs else {
            panic!("expected one output");
        };
        assert_eq!(output.device, support::FOREIGN);
        assert_eq!(output.shape(), &[2, 2]);
    }

    for error in [
        Add::infer(&(), &[first, second]).unwrap_err(),
        Matmul::infer(&matmul, &[first, second]).unwrap_err(),
    ] {
        assert_eq!(error.kind(), ErrorKind::Device);
    }
}

fn runtime(mode: DispatchMode) -> (Runtime, Arc<support::State>) {
    let state = Arc::new(support::State::default());
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .dispatch_mode(mode)
        .install(BuiltinCpuProvider)
        .unwrap();

    for identity in [support::FOREIGN, SECOND] {
        builder
            .register_device_backend(identity, support::Fake(Arc::clone(&state)))
            .unwrap();
    }

    kernel::install(&mut builder, Arc::clone(&state));
    (builder.build().unwrap(), state)
}

fn assert_error(error: TensorError, expected: (ErrorKind, &str), requested: &str) {
    assert_eq!(error.kind(), expected.0);
    assert!(error.message().contains(expected.1), "{error}");

    let (call, available) = error
        .message()
        .split_once("; available devices (registered): ")
        .expect("registered devices in diagnostic");
    let (_, requested_devices) = call
        .split_once("; requested devices: ")
        .expect("requested devices in diagnostic");

    assert!(requested_devices.contains(requested), "{error}");
    // The CPU has a unique name and prints short; the two controlled devices share a name, so
    // each prints every field.
    assert!(available.starts_with("[cpu, "), "{error}");

    for context in ["first", "second"] {
        assert!(
            available.contains(&format!("context: {context:?}")),
            "{error}"
        );
    }
}

#[test]
fn device_domain_rejection_names_call_in_eager_plan_and_fusion_without_evaluation() {
    let (runtime, state) = runtime(DispatchMode::Automatic);
    runtime.enter(|| {
        let device = runtime.catalog().lookup_device(support::FOREIGN).unwrap();
        let source = Tensor::from_slice(&[1.0f32])
            .unwrap()
            .to_device(device)
            .unwrap();

        // Evaluating this pair would launch a reader held by an unopened latch.
        let (pending, _sibling) = source.apply(kernel::Pair).unwrap();

        let check = |error| {
            assert_error(error, (ErrorKind::Device, "operation div@1.0.0"), "first");
            assert!(!state.output_ready.is_open());
        };

        check(pending.div(&pending).err().unwrap());

        let spec = TensorSpec::new(
            pending.dtype().identity(),
            pending.layout().clone(),
            pending.device().identity(),
        );

        // SAFETY: Div's unit attributes are fully resolved; metadata authoring
        // preserves all domain checks and has no discovery/effect to omit.
        check(
            unsafe { Plan::operation_for(&runtime, Div, &[spec.clone(), spec.clone()]) }
                .unwrap_err(),
        );

        let mut builder = Fusion::builder(&runtime);
        let slot = builder.input(spec).unwrap();
        check(builder.operation(Div, &[slot, slot]).unwrap_err());
    });
}

#[test]
fn missing_automatic_kernel_names_exact_context_and_caches_failure() {
    let (runtime, state) = runtime(DispatchMode::Automatic);
    runtime.enter(|| {
        for (identity, shape) in [(SECOND, &[1][..]), (support::FOREIGN, &[0][..])] {
            let device = runtime.catalog().lookup_device(identity).unwrap();
            let source = Tensor::zeros(shape).unwrap().to_device(device).unwrap();
            let (left, right) = source.apply(kernel::Pair).unwrap();

            let first = left.eval().err().unwrap();
            let second = right.eval().err().unwrap();

            assert_eq!(first.message(), second.message());
            assert!(first.message().contains("no eligible kernel"));
            assert_error(
                first,
                (ErrorKind::Device, "operation controlled-pair@1.0.0"),
                identity.context(),
            );
            assert!(!state.output_ready.is_open());
        }
    });
}

#[test]
fn forced_selection_errors_keep_reason_and_context_without_launching() {
    for (mode, identity, reason, kind) in [
        (
            DispatchMode::force("missing", "1.0.0"),
            support::FOREIGN,
            "forced kernel is not registered",
            ErrorKind::Catalog,
        ),
        (
            DispatchMode::force("controlled-pair", "1.0.0"),
            SECOND,
            "forced kernel is ineligible",
            ErrorKind::Catalog,
        ),
        (
            DispatchMode::force_schedule(("controlled-pair", "1.0.0"), ("missing", 1)),
            support::FOREIGN,
            "forced configuration is ineligible",
            ErrorKind::Catalog,
        ),
        // A force targeting another operation keeps the automatic selection
        // fallback, which must still fail for an unsupported context.
        (
            DispatchMode::force("add_cpu_scalar", "1.0.0"),
            SECOND,
            "no eligible kernel",
            ErrorKind::Device,
        ),
    ] {
        let (runtime, state) = runtime(mode);
        let spec = TensorSpec::new(
            train_station::F32_DTYPE.identity(),
            train_station::tensor::Layout::from_shape(&[1], 4).unwrap(),
            identity,
        );

        // SAFETY: Pair's unit attributes are resolved; metadata-only inference
        // and selection preserve the complete pure, content-total contract.
        let error = unsafe { Plan::operation_for(&runtime, kernel::Pair, &[spec]) }.unwrap_err();
        assert!(error.message().contains(reason), "{error}");
        assert_error(
            error,
            (kind, "operation controlled-pair@1.0.0"),
            identity.context(),
        );
        assert!(!state.output_ready.is_open());
    }
}

#[test]
fn cpu_selection_failure_keeps_classification_and_successful_work_still_executes() {
    let (runtime, _) = runtime(DispatchMode::Automatic);
    runtime.enter(|| {
        let source = Tensor::from_slice(&[1.0f32, -2.0]).unwrap();
        let (unsupported, _) = source.apply(kernel::Pair).unwrap();

        assert_error(
            unsupported.eval().err().unwrap(),
            (ErrorKind::Catalog, "operation controlled-pair@1.0.0"),
            "cpu",
        );

        assert_eq!(
            source.add(&source).unwrap().to_vec::<f32>().unwrap(),
            [2.0, -4.0]
        );
    });
}
