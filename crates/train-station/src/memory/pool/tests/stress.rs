use std::io::Write;
use std::sync::Arc;
use std::thread;

use super::super::Pool;
use crate::memory::pool::tests::support::*;
use crate::memory::{MemoryStats, StorageLease};

#[test]
fn warm_header_reuses_without_churn() {
    writeln!(
        std::io::stderr().lock(),
        "Block header: {} bytes, alignment {} bytes",
        std::mem::size_of::<crate::memory::headers::Block>(),
        std::mem::align_of::<crate::memory::headers::Block>(),
    )
    .expect("write header dimensions");

    let pool = policy_pool(1 << 20, 1 << 20);
    let request = request(16, 64);
    let first = pool.checkout(&request).expect("first");
    let header = first.header_identity().expect("header");
    let payload = first.as_ptr();
    drop(first);

    assert_eq!(pool.diagnostics().header_allocs, 1);
    assert_eq!(pool.diagnostics().escaping_arcs, 0);
    assert_eq!(pool.return_count(), 1);

    for _ in 0..32 {
        let allocation = pool.checkout(&request).expect("warm");
        assert_eq!(allocation.header_identity(), Some(header));
        assert_eq!(allocation.as_ptr(), payload);
        assert_eq!(allocation.capacity(), 16);
        assert_stats(&pool, MemoryStats::new(64, 64, 0, 16));
        drop(allocation);
    }

    assert_eq!(pool.diagnostics().header_allocs, 1);
    assert_eq!(pool.upstream_count(), 1);
    assert!(pool.take_count() > 0);
    assert_eq!(pool.diagnostics().header_destroys, 0);
    assert_stats(&pool, MemoryStats::new(64, 64, 64, 0));
}

#[test]
fn try_unwrap_recovers_unique_published_header() {
    let pool = policy_pool(1 << 20, 1 << 20);
    let request = request(128, 8);
    let allocation = pool.checkout(&request).expect("checkout");
    let header = allocation.header_identity().expect("header");
    let lease = allocation.into_lease();

    assert_eq!(pool.diagnostics().escaping_arcs, 1);
    assert_eq!(pool.diagnostics().header_allocs, 1);

    let unique = match lease.try_unwrap() {
        Ok(allocation) => allocation,
        Err(_) => panic!("unique published block"),
    };
    assert_eq!(unique.header_identity(), Some(header));
    drop(unique);
    assert_eq!(pool.return_count(), 1);

    let again = pool.checkout(&request).expect("reuse after unwrap");
    assert_eq!(again.header_identity(), Some(header));
    assert_eq!(pool.take_count(), 1);
    assert_eq!(pool.diagnostics().header_allocs, 1);
    assert_eq!(pool.diagnostics().header_destroys, 0);
}

#[test]
fn outstanding_lease_blocks_try_unwrap_and_keeps_header() {
    let pool = policy_pool(1 << 20, 1 << 20);
    let allocation = pool.checkout(&request(64, 8)).expect("checkout");
    let header = allocation.header_identity().expect("header");
    let lease = allocation.into_lease();
    let reader = StorageLease::clone(&lease);

    let lease = match lease.try_unwrap() {
        Err(lease) => lease,
        Ok(_) => panic!("shared lease must not unwrap"),
    };
    drop(reader);

    let unique = match lease.try_unwrap() {
        Ok(allocation) => allocation,
        Err(_) => panic!("last reader"),
    };

    assert_eq!(unique.header_identity(), Some(header));
}

#[test]
fn zero_cache_destroys_headers_without_ready_reuse() {
    let pool = policy_pool(1 << 20, 0);
    let first = pool.checkout(&request(256, 8)).expect("first");
    drop(first);

    assert_eq!(pool.return_count(), 0);
    assert_eq!(pool.diagnostics().header_allocs, 1);
    assert_eq!(pool.diagnostics().header_destroys, 1);

    let second = pool.checkout(&request(256, 8)).expect("second");
    assert_eq!(pool.take_count(), 0);
    assert_eq!(pool.upstream_count(), 2);
    assert_eq!(pool.diagnostics().header_allocs, 2);
    drop(second);
    assert_eq!(pool.diagnostics().header_destroys, 2);
    assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
}

#[test]
fn pool_teardown_with_live_lease_destroys_one_header() {
    for checkout in 0..4 {
        let before = super::super::super::headers::live_header_count();
        let pool = Pool::new();
        let request = request(100, 8);

        let mut allocation = match checkout {
            0 => pool.checkout(&request),
            1 => pool.checkout_unique(&request),
            2 => pool.checkout_unique_exact(&request),
            _ => pool.checkout_unique_preferred(&request, crate::NumaLocation::Unknown),
        }
        .expect("live");
        let charge = allocation.charge();

        // SAFETY: exclusive checkout initializes its full capacity before publication.
        unsafe {
            allocation
                .as_mut_ptr()
                .write_bytes(0xab, allocation.capacity())
        };

        assert_stats(&pool, MemoryStats::new(charge, charge, 0, 100));
        let header = allocation.header_identity();
        let lease = allocation.into_lease();
        let reader = lease.clone();
        assert_eq!(reader.allocation().header_identity(), header);
        drop(lease);
        assert_stats(&pool, MemoryStats::new(charge, charge, 0, 100));
        assert_eq!(pool.diagnostics().header_destroys, 0);

        let cached = pool
            .checkout(&crate::memory::pool::tests::support::request(128, 8))
            .expect("cached");
        let cached_charge = cached.charge();
        drop(cached);
        assert_eq!(pool.return_count(), 1);
        assert_eq!(pool.diagnostics().header_allocs, 2);
        assert_stats(
            &pool,
            MemoryStats::new(
                charge + cached_charge,
                charge + cached_charge,
                cached_charge,
                100,
            ),
        );

        let owner = Arc::downgrade(&pool);
        drop(pool);
        assert!(owner.upgrade().is_none());
        // SAFETY: the final clone retains initialized backing through original-provider teardown.
        assert_eq!(unsafe { reader.as_ptr().read() }, 0xab);
        assert_eq!(
            super::super::super::headers::live_header_count(),
            before + 1
        );
        drop(reader);
        assert_eq!(super::super::super::headers::live_header_count(), before);
    }
}

#[test]
fn unique_checkout_outlives_pool_before_promotion() {
    let before = super::super::super::headers::live_header_count();
    let pool = policy_pool(4096, 0);
    let mut allocation = pool.checkout_unique(&request(65, 64)).expect("unique");
    let header = allocation.header_identity();

    // SAFETY: unique checkout initializes the full allocation before promotion.
    unsafe {
        allocation
            .as_mut_ptr()
            .write_bytes(0x73, allocation.capacity())
    };

    assert_stats(&pool, MemoryStats::new(128, 128, 0, 65));
    let owner = Arc::downgrade(&pool);
    drop(pool);
    assert!(owner.upgrade().is_none());

    // SAFETY: original backing remains owned independently of the expired pool.
    assert_eq!(unsafe { allocation.as_ptr().read() }, 0x73);

    let lease = allocation.into_lease();
    let reader = lease.clone();
    assert_eq!(reader.allocation().header_identity(), header);
    drop(lease);
    assert_eq!(
        super::super::super::headers::live_header_count(),
        before + 1
    );
    drop(reader);
    assert_eq!(super::super::super::headers::live_header_count(), before);
}

#[test]
fn class_rounded_and_exact_blocks_preserve_charge_identity() {
    let pool = policy_pool(1 << 20, 1 << 20);
    let rounded = pool.checkout(&request(100, 8)).expect("class");
    assert_eq!(rounded.capacity(), 128);
    let rounded_header = rounded.header_identity();
    drop(rounded);

    let reused = pool.checkout(&request(100, 8)).expect("reuse class");
    assert_eq!(reused.header_identity(), rounded_header);
    assert_eq!(pool.upstream_count(), 1);
    drop(reused);

    let exact = pool.checkout(&request(3, 4)).expect("waste bypass");
    assert_eq!(exact.capacity(), 3);
    let charge = layout_size(3, 4);
    assert_eq!(pool.memory_stats().backing_charge(), 128 + charge);
    drop(exact);
}

#[test]
fn concurrent_return_take_preserves_single_header_owner() {
    let pool = Pool::new();
    let request = request(256, 8);

    thread::scope(|scope| {
        for _ in 0..4 {
            let pool = &pool;
            scope.spawn(move || {
                for _ in 0..256 {
                    let allocation = pool.checkout(&request).expect("checkout");
                    drop(allocation.into_lease());
                }
            });
        }
    });

    assert!(pool.take_count() > 0);
    assert!(pool.diagnostics().header_allocs >= 1);
    assert!(pool.diagnostics().escaping_arcs > 0);
    // Upstream may exceed one under contention; header destroys never exceed allocs.
    assert!(pool.diagnostics().header_destroys <= pool.diagnostics().header_allocs);
}

#[test]
fn header_counters_separate_from_payload_and_arc() {
    let pool = policy_pool(1 << 20, 1 << 20);
    let request = request(64, 8);
    let first = pool.checkout(&request).expect("first");
    assert_eq!(pool.diagnostics().header_allocs, 1);
    assert_eq!(pool.upstream_count(), 1);
    assert_eq!(pool.diagnostics().escaping_arcs, 0);

    let lease = first.into_lease();
    assert_eq!(pool.diagnostics().escaping_arcs, 1);
    drop(lease);
    assert_eq!(pool.diagnostics().header_allocs, 1);
    assert_eq!(pool.diagnostics().header_destroys, 0);

    let second = pool.checkout(&request).expect("hit");
    assert_eq!(pool.take_count(), 1);
    assert_eq!(pool.diagnostics().header_allocs, 1);
    assert_eq!(pool.upstream_count(), 1);
    drop(second);
}

#[test]
fn geometric_classes_reuse_through_the_cache_and_trim_large_first() {
    let (count, bowl_bytes, probe_at) = super::super::siding::class_geometry();
    assert_eq!(probe_at, 256);
    assert_eq!(bowl_bytes % 64, 0);
    assert_eq!(count, 81, "bowl count");

    let pool = policy_pool(8 * 1024 * 1024, 8 * 1024 * 1024);
    let samples = [1024usize, 4096, 4097, 5120, 64 * 1024, 1024 * 1024];

    for bytes in samples {
        let first = pool.checkout(&request(bytes, 8)).expect("class");
        let class_bytes = first.capacity();
        assert!(class_bytes >= bytes);
        let unused = class_bytes - bytes;

        if bytes >= 4096 {
            assert!(
                unused * 5 <= class_bytes,
                "waste {unused} of class {class_bytes} for {bytes}"
            );
        }

        drop(first);
        let hits = pool.diagnostics().hits;
        let second = pool.checkout(&request(bytes, 8)).expect("reuse");
        assert!(pool.diagnostics().hits > hits, "hit for {bytes}");
        assert_eq!(second.as_ptr().addr() % 64, 0);
        drop(second);
    }

    let over = pool.prepared(&request(256 * 1024 * 1024, 64));
    assert_eq!(
        over.0,
        256 * 1024 * 1024,
        "256 MiB is outside the finite class ceiling"
    );

    let trim = policy_pool(8 * 1024 * 1024, 8 * 1024 * 1024);
    let small = trim.checkout(&request(1024, 64)).expect("small");
    let large = trim.checkout(&request(64 * 1024, 64)).expect("large");
    let small_charge = small.capacity();
    drop(small);
    drop(large);

    let cached = trim.cached_bytes();
    trim.set_limits(8 * 1024 * 1024, small_charge);
    assert_eq!(trim.cached_bytes(), small_charge);
    assert!(cached > small_charge);
}
