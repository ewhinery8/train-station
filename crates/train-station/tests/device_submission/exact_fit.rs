//! Exact foreign backing uses the provider's declared charge before eviction.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use train_station::memory::{AllocationRequest, DeviceFrame, MemoryPolicy, RetentionMode};
use train_station::runtime::MemoryKind;
use train_station::{ErrorKind, Runtime};

use super::support::{FOREIGN, Fake, State};

fn fixed_policy(cap: usize) -> MemoryPolicy {
    MemoryPolicy::bounded(cap, cap)
        .unwrap()
        .with_retention(RetentionMode::Fixed)
}

#[test]
fn exact_fit_precedes_destructive_eviction_for_foreign_backing() {
    for kind in [
        MemoryKind::Device,
        MemoryKind::PinnedHost,
        MemoryKind::Managed,
    ] {
        for cap in [4100, 4099] {
            let state = Arc::new(State::default());
            let mut builder = Runtime::builder().memory_policy(fixed_policy(cap));
            let device = builder
                .register_device_backend(FOREIGN, Fake(Arc::clone(&state)))
                .unwrap();
            let runtime = builder.build().unwrap();

            let backend = runtime.catalog().device_backend(device).unwrap();
            let payload = AllocationRequest::new(4100, 64, device).with_kind(kind);
            let unrelated = (payload).with_bytes(64);

            let frame = DeviceFrame::acquire(runtime.pool(), backend, &[unrelated]).unwrap();
            let address = frame.allocation(0).unwrap().address();
            drop(frame);

            let before = runtime.memory_stats();
            let result = DeviceFrame::acquire(runtime.pool(), backend, &[payload]);

            if cap == 4100 {
                let frame = result.unwrap();
                let handle = frame.allocation(0).unwrap();

                assert_eq!(handle.request(), payload);
                assert_eq!(handle.capacity(), 4100);
                assert_eq!(handle.address().addr() % 64, 0);
                assert_eq!(runtime.memory_stats().backing_charge(), 4100);
                assert_eq!(runtime.memory_stats().requested_live_bytes(), 4100);
                assert_eq!(runtime.memory_diagnostics().evictions, 1);

                drop(frame);
                assert_eq!(runtime.memory_stats().backing_charge(), 0);
            } else {
                assert_eq!(result.err().unwrap().kind(), ErrorKind::Allocation);
                assert_eq!(runtime.memory_stats(), before);
                assert_eq!(runtime.memory_diagnostics().evictions, 0);
                assert_eq!(state.allocated.load(Ordering::SeqCst), 1);

                let warm = DeviceFrame::acquire(runtime.pool(), backend, &[unrelated]).unwrap();
                assert_eq!(warm.allocation(0).unwrap().address(), address);
            }

            runtime.trim_memory();
            assert_eq!(runtime.memory_stats().backing_charge(), 0);
            assert_eq!(
                state.allocated.load(Ordering::SeqCst),
                state.freed.load(Ordering::SeqCst)
            );
        }
    }
}

#[test]
fn exact_fit_precedes_destructive_eviction_keeps_foreign_warm_hits_across_policy_changes() {
    let state = Arc::new(State::default());
    let mut builder = Runtime::builder().memory_policy(fixed_policy(8192));
    let device = builder
        .register_device_backend(FOREIGN, Fake(Arc::clone(&state)))
        .unwrap();
    let runtime = builder.build().unwrap();
    let backend = runtime.catalog().device_backend(device).unwrap();
    let payload = AllocationRequest::new(4100, 64, device).with_kind(MemoryKind::Device);

    let frame = DeviceFrame::acquire(runtime.pool(), backend, &[payload]).unwrap();
    assert_eq!(frame.allocation(0).unwrap().capacity(), 5120);
    let address = frame.allocation(0).unwrap().address();
    drop(frame);

    let warm = DeviceFrame::acquire(runtime.pool(), backend, &[payload]).unwrap();
    assert_eq!(warm.allocation(0).unwrap().address(), address);
    assert_eq!(state.allocated.load(Ordering::SeqCst), 1);
    drop(warm);

    runtime.set_memory_policy(fixed_policy(4100));
    let exact = DeviceFrame::acquire(runtime.pool(), backend, &[payload]).unwrap();
    assert_eq!(exact.allocation(0).unwrap().request(), payload);
    assert_eq!(runtime.memory_stats().backing_charge(), 4100);
    drop(exact);

    runtime.set_memory_policy(fixed_policy(4099));
    assert!(DeviceFrame::acquire(runtime.pool(), backend, &[payload]).is_err());
    assert_eq!(runtime.memory_stats().backing_charge(), 0);

    runtime.set_memory_policy(fixed_policy(8192));
    let class = DeviceFrame::acquire(runtime.pool(), backend, &[payload]).unwrap();
    assert_eq!(class.allocation(0).unwrap().capacity(), 5120);
}
