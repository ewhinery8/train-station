//! Quiescent pool event reconciliation across host and mock device backing.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use train_station::memory::{AllocationRequest, DeviceFrame, MemoryPolicy, RetentionMode};
use train_station::runtime::{Device, MemoryKind};
use train_station::{ErrorKind, Tensor, TensorOptions};

use super::support::{Fake, State};

#[test]
fn pool_diagnostics_match_cross_domain_events() {
    let bytes = 64 * 1024 * 1024 + 64;
    for host_first in [true, false] {
        let state = Arc::new(State::default());
        let (runtime, device) = super::runtime(&state);
        runtime.set_memory_policy(
            MemoryPolicy::bounded(bytes * 3, bytes * 3)
                .unwrap()
                .with_retention(RetentionMode::Fixed),
        );
        runtime.enter(|| {
            let host = *runtime.cpu_device().unwrap();
            let (origin, other) = if host_first {
                (host, device)
            } else {
                (device, host)
            };
            let options = TensorOptions::default().with_device(origin);
            let baseline = runtime.memory_diagnostics();
            drop(Tensor::empty_with(&[0], options).unwrap());
            assert_eq!(runtime.memory_diagnostics(), baseline);

            let cold = Tensor::empty_with(&[bytes / 4], options).unwrap();
            let installed = runtime.memory_diagnostics();
            assert_eq!(installed.upstream, baseline.upstream + 1);
            assert_eq!(installed.header_allocs, baseline.header_allocs + 1);
            assert_eq!(installed.misses, baseline.misses + 1);
            assert_eq!(installed.hits, baseline.hits);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), bytes);
            drop(cold);
            assert_eq!(runtime.memory_diagnostics().returns, baseline.returns + 1);

            drop(Tensor::empty_with(&[bytes / 4], options).unwrap());
            let warm = runtime.memory_diagnostics();
            assert_eq!((warm.hits, warm.takes, warm.returns), (1, 1, 2));
            assert_eq!((warm.upstream, warm.misses), (1, 1));

            let foreign =
                Tensor::empty_with(&[bytes / 4], TensorOptions::default().with_device(other))
                    .unwrap();
            let mismatch = runtime.memory_diagnostics();
            assert_eq!(mismatch.returns, warm.returns);
            assert_eq!(mismatch.hits, warm.hits);
            assert_eq!(mismatch.takes, warm.takes);
            assert_eq!(mismatch.misses, warm.misses + 1);
            assert_eq!(mismatch.upstream, warm.upstream + 1);
            assert_eq!(mismatch.header_destroys, 0);
            assert_eq!(runtime.memory_stats().cached_charge(), bytes);
            assert_eq!(runtime.memory_stats().installed_backing(), bytes * 2);

            // The mismatched block was reinserted, so its origin still gets a hit.
            drop(Tensor::empty_with(&[bytes / 4], options).unwrap());
            drop(foreign);
            let returned = runtime.memory_diagnostics();
            assert_eq!((returned.hits, returned.takes, returned.returns), (2, 2, 4));
            assert_eq!(returned.header_allocs, 2);
            assert_eq!(returned.maintenance_opportunities, 0);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
            assert_eq!(runtime.memory_stats().cached_charge(), bytes * 2);

            runtime.set_memory_policy(MemoryPolicy::bounded(bytes, bytes).unwrap());
            assert_eq!(runtime.memory_diagnostics().evictions, 1);
            assert_eq!(runtime.memory_stats().installed_backing(), bytes);
            assert_eq!(runtime.trim_memory(), bytes);
            let released = runtime.memory_diagnostics();
            assert_eq!(released.evictions, 2);
            assert_eq!(released.header_destroys, released.header_allocs);
            assert_eq!(released.returns, returned.returns);
            assert_eq!(runtime.memory_stats().backing_charge(), 0);
            assert_eq!(runtime.memory_stats().cached_charge(), 0);
            assert_eq!(state.allocated.load(Ordering::SeqCst), 1);
            assert_eq!(state.freed.load(Ordering::SeqCst), 1);
        });
    }
}

#[test]
fn backend_mismatch_is_a_miss_until_a_usable_block_is_bound() {
    let original = Arc::new(State::default());
    let replacement = Arc::new(State::default());
    let (runtime, device) = super::runtime(&original);
    let backend = runtime.catalog().device_backend(device).unwrap();
    let request = AllocationRequest::new(64, 64, device).with_kind(MemoryKind::Device);
    drop(DeviceFrame::acquire(runtime.pool(), backend, &[request]).unwrap());

    let before = runtime.memory_diagnostics();
    let alternate: Arc<dyn Device> = Arc::new(Fake(Arc::clone(&replacement)));
    let fresh = DeviceFrame::acquire(runtime.pool(), &alternate, &[request]).unwrap();

    let after = runtime.memory_diagnostics();
    assert_eq!(after.hits, before.hits);
    assert_eq!(after.takes, before.takes);
    assert_eq!(after.misses, before.misses + 1);
    assert_eq!(after.upstream, before.upstream + 1);
    assert_eq!(after.returns, before.returns);
    assert_eq!(after.header_destroys, before.header_destroys + 1);
    assert_eq!(original.freed.load(Ordering::SeqCst), 1);

    drop(fresh);
    assert_eq!(runtime.trim_memory(), 64);

    let retired = runtime.memory_diagnostics();
    assert_eq!(retired.header_allocs, retired.header_destroys);
    assert_eq!(replacement.freed.load(Ordering::SeqCst), 1);
    assert_eq!(runtime.memory_stats().backing_charge(), 0);
}

#[test]
fn device_cold_misses_offer_bounded_maintenance_and_refusals_do_not_install() {
    let state = Arc::new(State::default());
    let (runtime, device) = super::runtime(&state);
    runtime.set_memory_policy(MemoryPolicy::bounded(64, 0).unwrap());
    let backend = runtime.catalog().device_backend(device).unwrap();
    let request = AllocationRequest::new(64, 64, device).with_kind(MemoryKind::Device);

    for _ in 0..256 {
        drop(DeviceFrame::acquire(runtime.pool(), backend, &[request]).unwrap());
    }

    let before = runtime.memory_diagnostics();
    assert_eq!(
        (before.misses, before.upstream, before.header_allocs),
        (256, 256, 256)
    );
    assert_eq!(before.header_destroys, before.header_allocs);
    assert_eq!(
        (before.hits, before.takes, before.returns, before.evictions),
        (0, 0, 0, 0)
    );
    assert_eq!(before.maintenance_opportunities, 1);
    assert_eq!(before.slots_inspected, 0);

    runtime.set_memory_policy(MemoryPolicy::bounded(0, 0).unwrap());
    let refused = DeviceFrame::acquire(runtime.pool(), backend, &[request]);
    assert_eq!(refused.err().unwrap().kind(), ErrorKind::Allocation);

    let after = runtime.memory_diagnostics();
    assert_eq!(after.misses, before.misses + 1);
    assert_eq!(after.upstream, before.upstream);
    assert_eq!(after.header_allocs, before.header_allocs);
    assert_eq!(runtime.memory_stats().backing_charge(), 0);
    assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
    assert_eq!(state.allocated.load(Ordering::SeqCst), 256);
    assert_eq!(state.freed.load(Ordering::SeqCst), 256);
}
