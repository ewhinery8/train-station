//! Public device authoring, copy/VJP and controlled last-access lifetime contracts.
mod constructors;
mod cpu_eligibility;
mod dependency;
mod diagnostics;
mod domain_reuse;
mod drop;
mod exact_fit;
mod generated;
mod generated_fixture;
mod generated_guards;
mod generated_schedules;
mod kernel;
mod mul;
mod peer;
mod pool_events;
mod pressure;
mod readback;
mod reentry;
mod release;
mod retention;
mod scratch;
mod support;
mod tuning;
mod tuning_ownership;
mod vjp;
mod zero;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use train_station::{
    AllocationRequest, BuiltinCpuProvider, CpuExecutionOptions, CpuThreading, DeviceFrame,
    ErrorKind, EventId, MemoryKind, Runtime, StreamId, Submission, SubmissionResources, Tensor,
};

use support::{FOREIGN, Fake, Finished, State};

fn runtime(state: &Arc<State>) -> (Runtime, train_station::DeviceInstance) {
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap();

    let device = builder
        .register_device_backend(FOREIGN, Fake(std::sync::Arc::clone(state)))
        .unwrap();
    kernel::install(&mut builder, std::sync::Arc::clone(state));

    (builder.build().unwrap(), device)
}

#[test]
fn builder_backend_inspection_requires_the_issuing_catalog() {
    let mut first = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    let mut other = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    let backend: Arc<dyn train_station::Device> = Arc::new(Fake(Arc::new(State::default())));
    let device = first
        .register_shared_device_backend(FOREIGN, Arc::clone(&backend))
        .unwrap();
    let foreign = other.register_device(FOREIGN).unwrap();

    assert_eq!(device.identity(), foreign.identity());
    assert_eq!(device.index(), foreign.index());
    assert!(Arc::ptr_eq(first.device_backend(device).unwrap(), &backend));
    assert!(first.device_backend(foreign).is_none());
    assert!(other.device_backend(device).is_none());
    assert!(other.device_backend(foreign).is_none());
}

#[test]
fn cpu_identity_and_unknown_context_are_checked_before_realization() {
    let state = Arc::new(State::default());
    let (runtime, device) = runtime(&state);
    runtime.enter(|| {
        let source = Tensor::from_iter([1.0f32, -0.0], &[2]).unwrap();
        let identity = source.to_device(runtime.cpu_device().unwrap()).unwrap();

        assert_eq!(
            source.host_read::<f32>().unwrap().as_ref().as_ptr(),
            identity.host_read::<f32>().unwrap().as_ref().as_ptr()
        );

        let other = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        assert_eq!(
            source
                .to_device(other.cpu_device().unwrap())
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Device
        );

        assert_eq!(
            source.to_device(&device).unwrap().to_vec::<f32>().unwrap(),
            [1.0, -0.0]
        );
    });
}

#[test]
fn exact_copy_domains_layouts_and_seeded_reverse_transfer() {
    let state = Arc::new(State::default());
    let (runtime, device) = runtime(&state);
    runtime.enter(|| {
        let cpu = runtime.cpu_device().unwrap();

        for shape in [&[][..], &[0, 3][..], &[2, 3][..]] {
            let count = shape.iter().product::<usize>();
            let values: Vec<f32> = (0..count)
                .map(|i| {
                    f32::from_bits(
                        [
                            0x80000000, 0x7fc12345, 1, 0x3f800000, 0xff800000, 0x7f800000,
                        ][i % 6],
                    )
                })
                .collect();

            let source = Tensor::from_iter(values.iter().copied(), shape).unwrap();
            let source = if shape.len() == 2 {
                source.transpose(0, 1).unwrap()
            } else {
                source
            };

            let moved = source.to_device(&device).unwrap();
            assert_eq!(moved.layout(), source.layout());

            assert_eq!(
                moved
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                source
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );

            assert_eq!(
                moved.host_read::<f32>().err().unwrap().kind(),
                if moved.layout().is_contiguous() {
                    ErrorKind::Device
                } else {
                    ErrorKind::Layout
                }
            );

            let _ = moved.to_device(cpu).unwrap();
        }

        let source = Tensor::from_iter([2.0f32, -3.0], &[2]).unwrap();
        let source = source.requires_grad(true).unwrap();
        let output = source.to_device(&device).unwrap().to_device(cpu).unwrap();
        let seed = Tensor::from_iter([0.25f32, -0.75], &[2]).unwrap();

        output
            .backward_with(train_station::BackwardOptions::new().with_seed(seed))
            .unwrap();

        assert_eq!(
            source.grad().unwrap().to_vec::<f32>().unwrap(),
            [0.25, -0.75]
        );

        let wide = Tensor::from_iter([1.25f64], &[1])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let cast = wide
            .cast(&train_station::F32_DTYPE)
            .unwrap()
            .to_device(&device)
            .unwrap()
            .to_device(cpu)
            .unwrap();

        cast.backward_with(
            train_station::BackwardOptions::new()
                .with_seed(Tensor::from_iter([0.125f32], &[1]).unwrap())
                .with_retain(false),
        )
        .unwrap();
        assert_eq!(wide.grad().unwrap().to_vec::<f64>().unwrap(), [0.125]);

        let flags = Tensor::from_bool_slice(&[true, false, true]).unwrap();
        assert_eq!(
            flags
                .to_device(&device)
                .unwrap()
                .to_vec::<train_station::Bool>()
                .unwrap(),
            flags.to_vec::<train_station::Bool>().unwrap()
        );

        let integers = Tensor::from_iter([i128::MIN, 7, i128::MAX], &[3]).unwrap();
        assert_eq!(
            integers
                .to_device(&device)
                .unwrap()
                .to_vec::<i128>()
                .unwrap(),
            [i128::MIN, 7, i128::MAX]
        );

        let foreign = source.to_device(&device).unwrap();
        assert!(
            foreign.square().is_err(),
            "foreign computation never falls back to CPU"
        );
    });
}

#[test]
fn pending_copy_keeps_staging_and_context_after_owner_destruction() {
    let state = Arc::new(State {
        async_first: true,
        ..State::default()
    });
    let (runtime, device) = runtime(&state);

    let output = runtime.enter(|| {
        Tensor::from_iter([3.0f32, -4.0], &[2])
            .unwrap()
            .to_device(&device)
            .unwrap()
    });

    drop(runtime);
    state.output_ready.wait();
    assert_eq!(
        output.host_read::<f32>().err().unwrap().kind(),
        ErrorKind::Device
    );
    assert_eq!(
        output.to_vec::<f64>().err().unwrap().kind(),
        ErrorKind::Dtype
    );
    assert_eq!(state.freed.load(Ordering::SeqCst), 0);

    let control = std::sync::Arc::clone(&state);
    let release = std::thread::spawn(move || {
        control.observation.wait();
        assert_eq!(control.freed.load(Ordering::SeqCst), 0);
        control.release_reader.open();
    });
    assert_eq!(output.to_vec::<f32>().unwrap(), [3.0, -4.0]);
    release.join().unwrap();
    drop(output);
    assert_eq!(
        state.allocated.load(Ordering::SeqCst),
        state.freed.load(Ordering::SeqCst)
    );
}

#[test]
fn last_pending_drop_drains_reader_even_on_terminal_failure() {
    for fail in [false, true] {
        let state = Arc::new(State {
            async_first: true,
            ..State::default()
        });
        state.fail.store(fail, Ordering::Release);
        let (runtime, device) = runtime(&state);

        let output = runtime.enter(|| {
            Tensor::from_iter([7.0f32], &[1])
                .unwrap()
                .to_device(&device)
                .unwrap()
        });

        drop(runtime);
        state.output_ready.wait();
        let sibling = output.clone();
        drop(output);
        assert_eq!(state.freed.load(Ordering::SeqCst), 0);

        let control = std::sync::Arc::clone(&state);
        let release = std::thread::spawn(move || {
            control.observation.wait();
            assert_eq!(control.freed.load(Ordering::SeqCst), 0);
            control.release_reader.open();
        });

        if fail {
            assert_eq!(sibling.eval().err().unwrap().kind(), ErrorKind::Execution);
        }
        drop(sibling);
        release.join().unwrap();

        assert_eq!(
            state.allocated.load(Ordering::SeqCst),
            state.freed.load(Ordering::SeqCst)
        );
    }
}

#[test]
fn submitted_kernel_retains_dropped_sibling_and_propagates_partial_failure() {
    for (fail, compiled) in [(false, false), (true, false), (false, true), (true, true)] {
        let state = Arc::new(State::default());
        state.fail.store(fail, Ordering::Release);
        let (runtime, device) = runtime(&state);

        let source = runtime.enter(|| {
            Tensor::from_iter([13.0f32, -8.0], &[2])
                .unwrap()
                .to_device(&device)
                .unwrap()
        });
        let pair = source.apply(kernel::Pair).unwrap();

        let (output, sibling) = if compiled {
            let artifact = pair.0.executable().unwrap();
            drop(pair);
            let mut outputs = artifact.run(&runtime, &[&source]).unwrap();
            let sibling = outputs.pop().unwrap();
            (outputs.pop().unwrap(), sibling)
        } else {
            pair
        };

        drop((source, runtime, sibling));

        let control = std::sync::Arc::clone(&state);
        let release = std::thread::spawn(move || {
            control.output_ready.wait();
            control.observation.wait();
            control.release_reader.open();
        });

        if fail {
            for _ in 0..2 {
                assert_eq!(output.eval().err().unwrap().kind(), ErrorKind::Execution);
            }
        } else {
            assert_eq!(output.to_vec::<f32>().unwrap(), [13.0, -8.0]);
        }

        release.join().unwrap();
        drop(output);

        assert_eq!(
            state.allocated.load(Ordering::SeqCst),
            state.freed.load(Ordering::SeqCst)
        );
    }
}

#[test]
fn independent_submission_retains_code_context_frame_and_predecessor_on_unwind() {
    struct Code(Arc<std::sync::atomic::AtomicUsize>);
    impl Drop for Code {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    for panic in [false, true] {
        let state = Arc::new(State::default());
        let (runtime, device) = runtime(&state);
        let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let request = AllocationRequest::new(64, 64, device).with_kind(MemoryKind::Device);

        let frame = DeviceFrame::acquire(
            runtime.pool(),
            runtime.catalog().device_backend(device).unwrap(),
            &[request],
        )
        .unwrap();

        let mut resources = SubmissionResources::new();
        resources.retain(frame);
        resources.retain(Code(std::sync::Arc::clone(&drops)));
        resources.retain(std::sync::Arc::clone(runtime.catalog()));

        // SAFETY: all synthetic work has the same controlled final-reader event;
        // owned resources have no execution/output backlink.
        let predecessor = unsafe {
            Submission::new(
                EventId::new(StreamId::new(device, 0), 1),
                Finished(std::sync::Arc::clone(&state)),
                SubmissionResources::new(),
            )
        };
        resources.retain(predecessor);

        // SAFETY: same last-access event; resources own independent frame and code.
        let submission = unsafe {
            Submission::new(
                EventId::new(StreamId::new(device, 0), 2),
                Finished(std::sync::Arc::clone(&state)),
                resources,
            )
        };

        drop(runtime);

        let control = std::sync::Arc::clone(&state);
        let code_drops = std::sync::Arc::clone(&drops);
        let release = std::thread::spawn(move || {
            control.observation.wait();
            assert_eq!(code_drops.load(Ordering::SeqCst), 0);
            assert_eq!(control.freed.load(Ordering::SeqCst), 0);
            control.retired.open();
        });

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _submission = submission;
            assert!(!panic, "controlled cancellation unwind");
        }));

        assert_eq!(result.is_err(), panic);
        release.join().unwrap();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(state.freed.load(Ordering::SeqCst), 1);
    }
}

#[test]
fn constructor_defaults_explicit_override_and_foreign_transfer_context() {
    let state = Arc::new(State::default());
    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    let device = builder
        .register_device_backend(FOREIGN, Fake(std::sync::Arc::clone(&state)))
        .unwrap();
    let runtime = builder.default_device(device).build().unwrap();
    runtime.enter(|| {
        let value = Tensor::from_iter([2.0f32], &[1]).unwrap();
        assert_eq!(value.device(), &device);

        let zeros = Tensor::zeros_with(
            &[2],
            train_station::TensorOptions::default().with_device(*runtime.cpu_device().unwrap()),
        )
        .unwrap();

        assert_eq!(zeros.device(), runtime.cpu_device().unwrap());
        assert_eq!(zeros.to_vec::<f32>().unwrap(), [0.0, 0.0]);

        let packet = value.transfer().unwrap();
        assert_eq!(packet.receive().unwrap().to_vec::<f32>().unwrap(), [2.0]);

        let (unrelated, _) = self::runtime(&state);
        unrelated.enter(|| assert_eq!(packet.receive().err().unwrap().kind(), ErrorKind::Transfer));

        let _no_grad = train_station::no_grad();
        let mut foreign = value.clone();
        assert_eq!(
            foreign
                .host_write::<f32, _>(|_| panic!("foreign host mutation"))
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Device
        );
    });
}

#[test]
fn arange_explicit_device_places_like_zeros_with_and_values_are_checked_first() {
    let state = Arc::new(State::default());
    let (runtime, device) = self::runtime(&state);
    runtime.enter(|| {
        let spec = train_station::Arange::new(1i64, 7, 2);
        let cpu = *runtime.cpu_device().unwrap();
        let options = train_station::TensorOptions::new(&train_station::I64_DTYPE);
        let moved = Tensor::arange_with(spec, options.with_device(device)).unwrap();

        assert_eq!(moved.device(), &device);
        assert_eq!(moved.shape(), [3]);
        assert_eq!(moved.to_vec::<i64>().unwrap(), [1, 3, 5]);

        let local = Tensor::arange_with(spec, options.with_device(cpu)).unwrap();
        assert_eq!(local.device(), &cpu);
        assert_eq!(local.to_vec::<i64>().unwrap(), [1, 3, 5]);

        // An empty range is placed too, and invalid values are refused before placement.
        let empty = train_station::Arange::new(7i64, 1, 2);
        let empty = Tensor::arange_with(empty, options.with_device(device)).unwrap();
        assert_eq!((empty.device(), empty.shape()), (&device, &[0][..]));

        let zero_step = train_station::Arange::new(1i64, 7, 0);
        let refused = Tensor::arange_with(zero_step, options.with_device(device));
        assert_eq!(refused.err().unwrap().kind(), ErrorKind::Shape);
    });
}

mod storage;

#[test]
fn allocation_request_builders_reach_the_registered_device_backend() {
    let state = Arc::new(State::default());
    let (runtime, device) = runtime(&state);
    let request = AllocationRequest::new(0, 1, *runtime.cpu_device().unwrap())
        .with_bytes(64)
        .with_alignment(64)
        .with_device(device)
        .with_kind(MemoryKind::Device);
    assert_eq!(request.bytes(), 64);
    assert_eq!(request.alignment(), 64);
    assert_eq!(request.device(), device);
    assert_eq!(request.kind(), MemoryKind::Device);

    let frame = DeviceFrame::acquire(
        runtime.pool(),
        runtime.catalog().device_backend(device).unwrap(),
        &[request],
    )
    .unwrap();
    assert_eq!(frame.allocation(0).unwrap().request(), request);
    assert_eq!(state.allocated.load(Ordering::SeqCst), 1);
    drop((frame, runtime));
    assert_eq!(state.freed.load(Ordering::SeqCst), 1);
}
