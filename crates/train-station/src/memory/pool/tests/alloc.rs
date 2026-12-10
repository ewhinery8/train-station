use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::thread;

use super::super::{AllocationRequest, Pool};
use crate::error::ErrorKind;
use crate::memory::MemoryStats;
use crate::memory::pool::tests::support::*;

#[test]
fn preflight_charge_matches_fresh_and_reused_class_backing() {
    let pool = Pool::new();
    for (bytes, alignment) in [(0, 64), (33, 8), (1025, 64), (20800, 64), (20801, 128)] {
        let request = request(bytes, alignment);
        let before = pool.memory_stats();
        let charge = pool.checkout_charge(&request).unwrap();
        assert_eq!(
            pool.memory_stats(),
            before,
            "charge query allocates nothing"
        );

        for _ in 0..2 {
            let allocation = pool.checkout(&request).unwrap();
            assert_eq!(allocation.charge(), charge);
            drop(allocation);
        }
    }
}

#[cfg(feature = "validation")]
#[test]
fn preflight_charge_follows_direct_upstream_validation_mode() {
    let pool = Pool::new();
    let request = request(20800, 64);
    assert!(pool.checkout_charge(&request).unwrap() > request.bytes);
    pool.use_direct_upstream();
    assert_eq!(pool.checkout_charge(&request).unwrap(), request.bytes);
    let allocation = pool.checkout(&request).unwrap();
    assert_eq!(allocation.charge(), request.bytes);
}

#[test]
fn cached_blocks_retain_device_identity() {
    use crate::runtime::{CPU_DEVICE, Runtime};

    let pool = Pool::new();
    let mut builder = Runtime::builder();
    let first = builder.register_device(CPU_DEVICE).expect("CPU");
    let second = builder
        .register_device((CPU_DEVICE).with_context("other"))
        .expect("other context");
    let foreign = Runtime::builder()
        .register_device(CPU_DEVICE)
        .expect("foreign catalog");

    for device in [first, second, foreign] {
        let request = AllocationRequest {
            kind: crate::runtime::MemoryKind::Host,
            bytes: 256,
            alignment: 8,
            device,
        };
        let allocation = pool.checkout(&request).expect("device checkout");
        assert_eq!(allocation.device(), device);
        drop(allocation);
    }

    assert_eq!(pool.take_count(), 0);
    assert_eq!(pool.upstream_count(), 3);
}

#[test]
fn checkout_256_reuses_after_lease_drop() {
    let pool = Pool::new();
    let request = request(256, 8);
    let first = pool.checkout(&request).expect("first 256");
    let first_ptr = first.as_ptr();
    drop(first.into_lease());

    let second = pool.checkout(&request).expect("second 256");
    assert!(second.as_ptr() == first_ptr || pool.take_count() > 0);
    assert_eq!(pool.upstream_count(), 1);
    assert_eq!(pool.return_count(), 1);
}

#[test]
fn concurrent_checkout_return_no_double_free() {
    let pool = Pool::new();
    let request = request(256, 8);
    let left = Arc::clone(&pool);
    let right = Arc::clone(&pool);

    let handle = thread::spawn(move || {
        for _ in 0..512 {
            let allocation = left.checkout(&request).expect("left checkout");
            drop(allocation.into_lease());
        }
    });

    for _ in 0..512 {
        let allocation = right.checkout(&request).expect("right checkout");
        drop(allocation);
    }

    handle.join().expect("left thread");
}

#[test]
fn payload_at_least_64_bytes_is_cache_line_aligned() {
    let pool = Pool::new();
    for bytes in [64usize, 100, 256, 4097, 64 * 1024] {
        let allocation = pool
            .checkout(&request(bytes, 8))
            .unwrap_or_else(|_| panic!("checkout {bytes}"));
        assert_eq!(
            allocation.as_ptr().addr() % 64,
            0,
            "payload {bytes} base alignment"
        );
        drop(allocation);
    }

    let narrow = pool.checkout(&request(32, 4)).expect("small");
    assert_eq!(narrow.as_ptr().addr() % 4, 0);
}

#[test]
fn outstanding_lease_deallocates_after_pool_shutdown() {
    let pool = Pool::new();
    let allocation = pool
        .checkout(&request(256, 8))
        .expect("checkout before shutdown");
    drop(pool);
    drop(allocation);
}

#[test]
fn cache_saturation_never_exceeds_cap() {
    let cap = 64 * 1024;
    let pool = Pool::with_cache_cap(cap);
    let request = request(32 * 1024, 8);

    let live: Vec<_> = (0..8)
        .map(|_| pool.checkout(&request).expect("checked-out block"))
        .collect();

    assert_eq!(pool.cached_bytes(), 0);
    drop(live);
    assert_eq!(pool.cached_bytes(), cap);
    assert_eq!(pool.return_count(), 2);
    assert_eq!(pool.upstream_count(), 8);
}

#[test]
fn cached_take_moves_charge_without_double_backing() {
    let charge = 256;
    let pool = policy_pool(charge * 4, charge * 4);
    let request = request(charge, 8);

    let first = pool.checkout(&request).expect("fresh");
    assert_stats(&pool, MemoryStats::new(charge, charge, 0, charge));
    assert_eq!(pool.diagnostics().misses, 1);

    drop(first.into_lease());
    assert_stats(&pool, MemoryStats::new(charge, charge, charge, 0));
    assert_eq!(pool.diagnostics().peak_charged, charge);

    let second = pool.checkout(&request).expect("hit");
    assert_stats(&pool, MemoryStats::new(charge, charge, 0, charge));
    assert_eq!(pool.diagnostics().hits, 1);
    assert_eq!(pool.diagnostics().upstream, 1);
    assert_eq!(pool.diagnostics().peak_charged, charge);
    assert_eq!(pool.diagnostics().peak_installed, charge);

    drop(second);
    assert_stats(&pool, MemoryStats::new(charge, charge, charge, 0));

    let events = pool.diagnostics();
    assert_eq!((events.takes, events.returns), (1, 2));
    assert_eq!((events.header_allocs, events.header_destroys), (1, 0));
    assert_eq!(pool.trim_ready(), charge);
    assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));

    let retired = pool.diagnostics();
    assert_eq!((retired.evictions, retired.header_destroys), (1, 1));
    assert_eq!(retired.returns, events.returns);
}

#[test]
fn charge_is_layout_size_including_slack_and_class_rounding() {
    let pool = policy_pool(1 << 20, 1 << 20);
    let mut slack = pool.checkout(&request(16, 64)).expect("slack");
    assert_eq!((slack.capacity(), slack.as_ptr().addr() % 64), (16, 0));
    assert_eq!(layout_size(16, 64), 64);
    assert_stats(&pool, MemoryStats::new(64, 64, 0, 16));

    // SAFETY: exclusive checkout of the 16 requested bytes.
    unsafe { slack.as_mut_ptr().write(7) }
    // SAFETY: same exclusive checkout.
    assert_eq!(unsafe { slack.as_ptr().read() }, 7);

    let original = slack.as_ptr();
    drop(slack);
    assert_stats(&pool, MemoryStats::new(64, 64, 64, 0));

    let reused = pool.checkout(&request(16, 64)).expect("padded class reuse");
    assert_eq!(reused.as_ptr(), original);
    assert_eq!(reused.capacity(), 16);
    assert_eq!(pool.upstream_count(), 1);
    assert_stats(&pool, MemoryStats::new(64, 64, 0, 16));
    drop(reused);

    let rounded = pool.checkout(&request(100, 8)).expect("class");
    assert_eq!(rounded.capacity(), 128);
    assert_stats(&pool, MemoryStats::new(192, 192, 64, 100));
    drop(rounded);

    let before = pool.memory_stats().backing_charge();
    let exact = pool.checkout(&request(3, 4)).expect("waste bypass");
    assert_eq!(exact.capacity(), 3);
    assert_eq!(pool.memory_stats().requested_live_bytes(), 3);
    assert_eq!(
        pool.memory_stats().backing_charge() - before,
        layout_size(3, 4)
    );
    drop(exact);
    assert!(pool.checkout(&request(0, 8)).expect("empty").is_empty());
    assert_eq!(pool.diagnostics().upstream, 3);
    assert_eq!(pool.memory_stats().requested_live_bytes(), 0);
}

#[test]
fn reservation_releases_once_on_failure_overflow_and_unwind() {
    let pool = policy_pool(1 << 20, 0);
    pool.arm_alloc_failure();
    assert_eq!(
        allocation_error(pool.checkout(&request(256, 8))).kind(),
        ErrorKind::Allocation
    );
    assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
    assert_eq!(pool.diagnostics().upstream, 0);
    assert_eq!(pool.diagnostics().peak_installed, 0);
    assert_eq!(pool.diagnostics().peak_charged, 256);

    pool.arm_panic_after_reserve();
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        drop(pool.checkout(&request(256, 8)));
    }));
    assert!(panicked.is_err());
    assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));

    let held = pool.checkout(&request(64, 8)).expect("live");
    let charged = pool.memory_stats().backing_charge();
    let peak = pool.diagnostics().peak_charged;
    assert_eq!(
        pool.probe_reservation(usize::MAX).unwrap_err().kind(),
        ErrorKind::Allocation
    );
    assert_eq!(pool.memory_stats().installed_backing(), charged);
    assert_eq!(pool.diagnostics().peak_charged, peak);
    drop(held);
    assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
}
