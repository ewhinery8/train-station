//! Bounded domain restoration; the validation candidate stays off by default.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use train_station::memory::{AllocationRequest, DeviceFrame, MemoryPolicy, RetentionMode};
use train_station::runtime::MemoryKind;
use train_station::{DeviceInstance, Runtime, Tensor, TensorOptions};

use super::support::State;

const LARGE_BYTES: usize = 64 * 1024 * 1024 + 64;

fn fixed_policy(runtime: &Runtime, bytes: usize) {
    runtime.set_memory_policy(
        MemoryPolicy::bounded(bytes, bytes)
            .unwrap()
            .with_retention(RetentionMode::Fixed),
    );
}

fn mixed_cycle(runtime: &Runtime, device: DeviceInstance, bytes: usize) {
    let backend = runtime.catalog().device_backend(device).unwrap();
    let mut addresses = [0; 2];

    runtime.enter(|| {
        for cycle in 0..3 {
            let host = Tensor::empty_with(
                &[bytes / 4],
                TensorOptions::default().with_device(*runtime.cpu_device().unwrap()),
            )
            .unwrap();
            assert_eq!(host.device(), runtime.cpu_device().unwrap());
            drop(host);

            for (index, kind) in [MemoryKind::PinnedHost, MemoryKind::Device]
                .into_iter()
                .enumerate()
            {
                let request = AllocationRequest::new(bytes, 64, device).with_kind(kind);
                let frame = DeviceFrame::acquire(runtime.pool(), backend, &[request]).unwrap();
                let handle = frame.allocation(0).unwrap();
                assert_eq!(handle.request(), request);
                if cycle == 0 {
                    addresses[index] = handle.address().addr();
                } else {
                    assert_eq!(handle.address().addr(), addresses[index]);
                }
                drop(frame);
            }

            assert_eq!(runtime.memory_stats().cached_charge(), bytes * 3);
            assert_eq!(runtime.memory_stats().installed_backing(), bytes * 3);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
        }
    });

    let counters = runtime.memory_diagnostics();
    assert_eq!(
        (counters.upstream, counters.misses, counters.header_allocs),
        (3, 3, 3)
    );
    assert_eq!((counters.hits, counters.takes, counters.returns), (6, 6, 9));
    assert_eq!(counters.header_destroys, 0);
    assert_eq!(counters.maintenance_opportunities, 0);
    assert_eq!(runtime.trim_memory(), bytes * 3);
    assert_eq!(runtime.memory_stats().backing_charge(), 0);
    assert_eq!(runtime.memory_diagnostics().header_destroys, 3);
}

#[test]
fn domain_mismatch_preserves_reusable_block() {
    let state = Arc::new(State::default());
    let (runtime, device) = super::runtime(&state);
    fixed_policy(&runtime, LARGE_BYTES * 3);

    // The incumbent already restores exact-size device/kind mismatches.
    mixed_cycle(&runtime, device, LARGE_BYTES);

    assert_eq!(state.allocated.load(Ordering::SeqCst), 2);
    assert_eq!(state.freed.load(Ordering::SeqCst), 2);
}

#[test]
fn domain_reuse_all_host_control() {
    for preserve in [false, true] {
        #[cfg(not(feature = "validation"))]
        if preserve {
            continue;
        }

        let state = Arc::new(State::default());
        let (runtime, _) = super::runtime(&state);
        fixed_policy(&runtime, 64);
        #[cfg(feature = "validation")]
        runtime
            .pool()
            .set_preserve_incompatible_for_validation(preserve);

        runtime.enter(|| {
            for _ in 0..8 {
                let value = Tensor::from_iter([3.0f32; 16], &[16]).unwrap();
                assert_eq!(value.to_vec::<f32>().unwrap(), [3.0; 16]);
                drop(value);
                assert_eq!(runtime.memory_stats().cached_charge(), 64);
            }
        });

        let counters = runtime.memory_diagnostics();
        assert_eq!((counters.upstream, counters.misses), (1, 1));
        assert_eq!((counters.hits, counters.takes, counters.returns), (7, 7, 8));
        assert_eq!(counters.header_destroys, 0);
        assert_eq!(runtime.trim_memory(), 64);
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
        assert_eq!(state.allocated.load(Ordering::SeqCst), 0);
    }
}

#[cfg(feature = "validation")]
#[test]
fn domain_mismatch_preserves_reusable_block_in_class_experiment() {
    let state = Arc::new(State::default());
    let (runtime, device) = super::runtime(&state);
    fixed_policy(&runtime, 64 * 3);
    runtime
        .pool()
        .set_preserve_incompatible_for_validation(true);

    mixed_cycle(&runtime, device, 64);
    assert_eq!(state.allocated.load(Ordering::SeqCst), 2);
    assert_eq!(state.freed.load(Ordering::SeqCst), 2);
}

#[cfg(feature = "validation")]
#[test]
fn domain_reuse_experiment_keeps_equal_label_backend_owners_disjoint() {
    use train_station::runtime::Device;

    use super::support::Fake;

    for bytes in [64, LARGE_BYTES] {
        let original = Arc::new(State::default());
        let alternate = Arc::new(State::default());
        let (runtime, device) = super::runtime(&original);
        fixed_policy(&runtime, bytes * 2);
        runtime
            .pool()
            .set_preserve_incompatible_for_validation(true);
        let backend = runtime.catalog().device_backend(device).unwrap();
        let other: Arc<dyn Device> = Arc::new(Fake(Arc::clone(&alternate)));
        let request = AllocationRequest::new(bytes, 64, device).with_kind(MemoryKind::Device);
        let mut addresses = [0; 2];

        for cycle in 0..3 {
            for (index, backend) in [backend, &other].into_iter().enumerate() {
                let frame = DeviceFrame::acquire(runtime.pool(), backend, &[request]).unwrap();
                let handle = frame.allocation(0).unwrap();
                assert_eq!(handle.request(), request);

                if cycle == 0 {
                    addresses[index] = handle.address().addr();
                } else {
                    assert_eq!(handle.address().addr(), addresses[index]);
                }

                drop(frame);
            }

            assert_ne!(addresses[0], addresses[1]);
        }

        let counters = runtime.memory_diagnostics();
        assert_eq!(
            (counters.upstream, counters.misses, counters.header_allocs),
            (2, 2, 2)
        );
        assert_eq!((counters.hits, counters.takes, counters.returns), (4, 4, 6));
        assert_eq!(counters.header_destroys, 0);
        assert_eq!(original.allocated.load(Ordering::SeqCst), 1);
        assert_eq!(alternate.allocated.load(Ordering::SeqCst), 1);
        assert_eq!(runtime.memory_stats().cached_charge(), bytes * 2);
        assert_eq!(runtime.memory_stats().backing_charge(), bytes * 2);

        // A third domain still evicts completed backing under the shared cap.
        let pinned = DeviceFrame::acquire(
            runtime.pool(),
            backend,
            &[(request).with_kind(MemoryKind::PinnedHost)],
        )
        .unwrap();
        assert_eq!(pinned.allocation(0).unwrap().kind(), MemoryKind::PinnedHost);
        assert_eq!(runtime.memory_diagnostics().upstream, 3);
        assert_eq!(runtime.memory_diagnostics().evictions, 1);
        assert_eq!(runtime.memory_stats().backing_charge(), bytes * 2);
        assert_eq!(runtime.memory_stats().cached_charge(), bytes);
        assert_eq!(runtime.memory_stats().requested_live_bytes(), bytes);
        drop(pinned);

        // Retained domains share the same hard ceiling and explicit drain.
        runtime.set_memory_policy(MemoryPolicy::bounded(0, 0).unwrap());
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
        assert_eq!(runtime.memory_stats().cached_charge(), 0);
        assert_eq!(runtime.memory_diagnostics().evictions, 3);
        assert_eq!(runtime.memory_diagnostics().header_destroys, 3);
        assert_eq!(original.freed.load(Ordering::SeqCst), 2);
        assert_eq!(alternate.freed.load(Ordering::SeqCst), 1);
    }
}

#[cfg(feature = "validation")]
#[test]
fn domain_reuse_experiment_completes_repeated_uploads_and_downloads() {
    for preserve in [false, true] {
        let state = Arc::new(State::default());
        let (runtime, device) = super::runtime(&state);
        fixed_policy(&runtime, 64 * 8);
        runtime
            .pool()
            .set_preserve_incompatible_for_validation(preserve);

        runtime.enter(|| {
            let mut warm_upstream = 0;
            for cycle in 0..8 {
                let values = [cycle as f32; 16];
                let host = Tensor::from_iter(values, &[16]).unwrap();
                let foreign = host.to_device(&device).unwrap();
                assert_eq!(foreign.device(), &device);
                assert_eq!(foreign.to_vec::<f32>().unwrap(), values);
                drop((foreign, host));

                let upstream = runtime.memory_diagnostics().upstream;
                if cycle == 0 {
                    warm_upstream = upstream;
                } else if preserve {
                    assert_eq!(upstream, warm_upstream);
                } else {
                    assert!(upstream > warm_upstream);
                }

                assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
                assert!(runtime.memory_stats().backing_charge() <= 64 * 8);
            }
        });

        runtime.trim_memory();
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
        assert_eq!(
            state.allocated.load(Ordering::SeqCst),
            state.freed.load(Ordering::SeqCst)
        );
    }
}

#[cfg(feature = "validation")]
#[test]
fn domain_reuse_experiment_handles_concurrent_remote_returns() {
    use std::sync::Barrier;

    let original = Arc::new(State::default());
    let alternate = Arc::new(State::default());
    let (runtime, device) = super::runtime(&original);
    let (other_runtime, other_device) = super::runtime(&alternate);
    fixed_policy(&runtime, 64 * 4);
    runtime
        .pool()
        .set_preserve_incompatible_for_validation(true);
    let backend = runtime.catalog().device_backend(device).unwrap();
    let other_backend = other_runtime
        .catalog()
        .device_backend(other_device)
        .unwrap();
    let request = AllocationRequest::new(64, 64, device).with_kind(MemoryKind::Device);
    let other_request = (request).with_device(other_device);
    let first = DeviceFrame::acquire(runtime.pool(), backend, &[request]).unwrap();
    let second = DeviceFrame::acquire(runtime.pool(), other_backend, &[other_request]).unwrap();
    let gate = Barrier::new(3);
    std::thread::scope(|scope| {
        let gate = &gate;

        scope.spawn(move || {
            gate.wait();
            drop(first);
        });

        scope.spawn(move || {
            gate.wait();
            drop(second);
        });

        gate.wait();
        for _ in 0..8 {
            for (backend, request) in [(backend, request), (other_backend, other_request)] {
                let frame = DeviceFrame::acquire(runtime.pool(), backend, &[request]).unwrap();
                assert_eq!(frame.allocation(0).unwrap().request(), request);
                drop(frame);
            }
        }
    });

    let counters = runtime.memory_diagnostics();
    assert!((2..=4).contains(&counters.upstream));
    assert_eq!(counters.header_destroys, 0);
    assert_eq!(counters.upstream, counters.header_allocs);
    assert_eq!(counters.misses, counters.upstream);
    assert_eq!(counters.hits + counters.misses, 18);
    assert_eq!(counters.returns, 18);

    let charge = counters.upstream as usize * 64;
    assert_eq!(runtime.memory_stats().cached_charge(), charge);
    assert_eq!(runtime.memory_stats().backing_charge(), charge);
    assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
    assert_eq!(runtime.trim_memory(), charge);
    assert_eq!(runtime.memory_stats().backing_charge(), 0);

    for state in [&original, &alternate] {
        assert_eq!(
            state.allocated.load(Ordering::SeqCst),
            state.freed.load(Ordering::SeqCst)
        );
    }
}

#[cfg(feature = "validation")]
#[test]
fn domain_reuse_experiment_preserves_pending_access_and_global_limits() {
    use train_station::ErrorKind;
    use train_station::runtime::{Device, EventId, StreamId, Submission, SubmissionResources};

    use super::support::{Fake, Finished};

    #[derive(Debug)]
    struct ReleaseOnDrop<'a>(&'a State);

    impl Drop for ReleaseOnDrop<'_> {
        fn drop(&mut self) {
            self.0.retired.open();
        }
    }

    for bytes in [64, LARGE_BYTES] {
        let state = Arc::new(State::default());
        let alternate = Arc::new(State::default());
        let (runtime, device) = super::runtime(&state);
        let _release = ReleaseOnDrop(&state);
        fixed_policy(&runtime, bytes);
        runtime
            .pool()
            .set_preserve_incompatible_for_validation(true);
        let backend = runtime.catalog().device_backend(device).unwrap();
        let other: Arc<dyn Device> = Arc::new(Fake(Arc::clone(&alternate)));
        let request = AllocationRequest::new(bytes, 64, device).with_kind(MemoryKind::Device);
        let frame = DeviceFrame::acquire(runtime.pool(), backend, &[request]).unwrap();
        let address = frame.allocation(0).unwrap().address();
        let stream = StreamId::new(device, 3);

        // SAFETY: no real accesses; this event models the frame's final access
        // and owns no frame, allocation or dependent execution.
        unsafe {
            frame.retire(Submission::new(
                EventId::new(stream, 1),
                Finished(Arc::clone(&state)),
                SubmissionResources::new(),
            ));
        }

        let pending = runtime.memory_stats();
        for (backend, kind) in [
            (backend, MemoryKind::PinnedHost),
            (&other, MemoryKind::Device),
        ] {
            let error = DeviceFrame::acquire(runtime.pool(), backend, &[(request).with_kind(kind)])
                .err()
                .unwrap();
            assert_eq!(error.kind(), ErrorKind::Allocation);
            assert_eq!(runtime.memory_stats(), pending);
            assert_eq!(runtime.trim_memory(), 0);
        }

        runtime.set_memory_policy(MemoryPolicy::bounded(0, 0).unwrap());
        assert_eq!(runtime.memory_stats(), pending);
        fixed_policy(&runtime, bytes);

        // SAFETY: the synthetic reuse follows the prior access on the same stream.
        let frame =
            unsafe { DeviceFrame::acquire_on(runtime.pool(), (backend, stream), &[request]) }
                .unwrap();

        assert_eq!(frame.allocation(0).unwrap().address(), address);
        drop(frame);
        assert!(!state.observation.is_open());
        assert_eq!(state.freed.load(Ordering::SeqCst), 0);
        assert_eq!(alternate.allocated.load(Ordering::SeqCst), 0);
        assert_eq!(runtime.memory_stats(), pending);

        state.retired.open();
        let frame = DeviceFrame::acquire(runtime.pool(), backend, &[request]).unwrap();
        assert_eq!(frame.allocation(0).unwrap().address(), address);
        assert!(state.observation.is_open());
        drop(frame);
        assert_eq!(runtime.trim_memory(), bytes);
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
        assert_eq!(runtime.memory_diagnostics().upstream, 1);
        assert_eq!(state.freed.load(Ordering::SeqCst), 1);
    }
}
