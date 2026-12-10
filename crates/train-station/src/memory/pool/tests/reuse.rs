use std::thread;

use crate::error::ErrorKind;
use crate::memory::pool::tests::support::*;
use crate::memory::{Allocation, MemoryPolicy, MemoryStats};
use crate::runtime::Runtime;

#[test]
fn eviction_frees_incompatible_cache_before_rejecting() {
    let charge = 256;
    let pool = policy_pool(charge, charge);
    let cached = pool.checkout(&request(charge, 8)).expect("align 8");
    drop(cached);
    assert_stats(&pool, MemoryStats::new(charge, charge, charge, 0));

    let evicted = pool.checkout(&request(charge, 64)).expect("align 64");
    assert_eq!(evicted.as_ptr().addr() % 64, 0);
    assert_eq!(pool.take_count(), 1);
    assert_eq!(pool.diagnostics().evictions, 0);
    assert_stats(&pool, MemoryStats::new(charge, charge, 0, charge));
    drop(evicted);
}

#[test]
fn lowered_limits_keep_live_blocks_and_then_admit_a_fit() {
    let charge = 4096;
    let pool = policy_pool(charge * 4, charge * 4);
    let mut live = Vec::new();

    for value in 1u8..=3 {
        let mut allocation = pool.checkout(&request(charge, 8)).expect("live");
        // SAFETY: exclusive 4096-byte checkout.
        unsafe { allocation.as_mut_ptr().write(value) }
        live.push(allocation);
    }

    pool.set_limits(charge, 0);
    assert_eq!(
        allocation_error(pool.checkout(&request(charge, 8))).kind(),
        ErrorKind::Allocation
    );

    for (allocation, value) in live.iter().zip(1u8..=3) {
        // SAFETY: the same exclusive checkouts still own the written bytes.
        assert_eq!(unsafe { allocation.as_ptr().read() }, value);
    }

    assert_stats(
        &pool,
        MemoryStats::new(charge * 3, charge * 3, 0, charge * 3),
    );

    let last = live.pop().expect("last");
    drop(live);
    assert_eq!(pool.return_count(), 0);
    assert_stats(&pool, MemoryStats::new(charge, charge, 0, charge));
    assert!(pool.checkout(&request(charge, 8)).is_err());
    // SAFETY: the remaining checkout was not evicted.
    assert_eq!(unsafe { last.as_ptr().read() }, 3);
    drop(last);
    assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));

    let mut again = pool.checkout(&request(charge, 8)).expect("fits");
    // SAFETY: exclusive checkout after the live set was released.
    unsafe { again.as_mut_ptr().write(9) }
    // SAFETY: same exclusive checkout.
    assert_eq!(unsafe { again.as_ptr().read() }, 9);
    assert_eq!(pool.take_count(), 0);
    assert_eq!(pool.upstream_count(), 4);

    for charge in [4096, (64 << 20) + 4096] {
        crate::memory::pool::tests::policy::check_lowered_return_limits(charge);
    }
}

#[test]
fn lowered_cache_retains_one_real_block() {
    let charge = 4096;
    let pool = policy_pool(charge * 4, charge * 4);
    let mut first = pool.checkout(&request(charge, 8)).expect("first");
    let mut second = pool.checkout(&request(charge, 8)).expect("second");

    // SAFETY: both checkouts are exclusive and nonempty.
    unsafe {
        first.as_mut_ptr().write(1);
        second.as_mut_ptr().write(2);
    }

    let first_ptr = first.as_ptr();
    let second_ptr = second.as_ptr();
    pool.set_limits(charge * 4, charge);
    drop(first);
    drop(second);

    assert_eq!(pool.cached_bytes(), charge);
    assert_eq!(pool.return_count(), 1);

    let reused = pool.checkout(&request(charge, 8)).expect("reused");
    assert!(reused.as_ptr() == first_ptr || reused.as_ptr() == second_ptr);
    // SAFETY: the retained block still holds the byte written before caching.
    let marker = unsafe { reused.as_ptr().read() };
    assert!(marker == 1 || marker == 2);

    let fresh = pool.checkout(&request(charge, 8)).expect("fresh");
    assert_eq!(pool.take_count(), 1);
    assert_eq!(pool.upstream_count(), 3);
    drop(reused);
    drop(fresh);
}

#[test]
fn replace_drains_cached_excess_under_both_ceilings() {
    let charge = 4096;
    let pool = policy_pool(charge * 4, charge * 4);
    let mut live = pool.checkout(&request(charge, 8)).expect("live");
    // SAFETY: exclusive checkout before replacement.
    unsafe { live.as_mut_ptr().write(7) }

    let cached_a = pool.checkout(&request(charge, 8)).expect("cached a");
    let cached_b = pool.checkout(&request(charge, 8)).expect("cached b");
    drop(cached_a);
    drop(cached_b);

    assert_eq!(pool.cached_bytes(), charge * 2);
    assert_eq!(pool.memory_stats().installed_backing(), charge * 3);

    pool.set_limits(charge * 2, charge);
    assert_eq!(pool.cached_bytes(), charge);
    assert_eq!(pool.memory_stats().installed_backing(), charge * 2);
    assert!(pool.diagnostics().evictions >= 1);

    // SAFETY: live block remains valid and readable after ready-slot drain.
    assert_eq!(unsafe { live.as_ptr().read() }, 7);

    let reused = pool
        .checkout(&request(charge, 8))
        .expect("warm under limit");
    assert_eq!(pool.take_count(), 1);
    assert_eq!(pool.memory_stats().installed_backing(), charge * 2);
    assert_eq!(
        allocation_error(pool.checkout(&request(charge, 8))).kind(),
        ErrorKind::Allocation
    );

    drop(reused);
    drop(live);

    assert_eq!(pool.cache_limit(), charge);
    // One ready block may remain under the new cache ceiling.
    assert_eq!(pool.cached_bytes(), charge);
    assert_eq!(pool.memory_stats().installed_backing(), charge);
    assert_eq!(pool.memory_stats().requested_live_bytes(), 0);
}

#[test]
fn replace_to_zero_cache_drains_retained_blocks() {
    let charge = 4096;
    let pool = policy_pool(charge * 4, charge * 4);
    let mut first = pool.checkout(&request(charge, 8)).expect("first");
    let mut second = pool.checkout(&request(charge, 8)).expect("second");

    // SAFETY: exclusive checkouts before caching.
    unsafe {
        first.as_mut_ptr().write(3);
        second.as_mut_ptr().write(4);
    }

    drop(first);
    drop(second);
    assert_eq!(pool.cached_bytes(), charge * 2);

    pool.set_limits(charge * 4, 0);
    assert_eq!(pool.cache_limit(), 0);
    assert_eq!(pool.cached_bytes(), 0);
    assert_eq!(pool.memory_stats().installed_backing(), 0);
    assert!(pool.diagnostics().evictions >= 2);

    let again = pool
        .checkout(&request(charge, 8))
        .expect("upstream after drain");
    assert_eq!(pool.take_count(), 0);
    assert_eq!(pool.upstream_count(), 3);
    drop(again);
    assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
}

#[test]
fn concurrent_replace_rejects_stale_reservations_keeps_live() {
    let charge = 4096;
    let pool = policy_pool(charge * 8, charge * 8);
    let mut held = Vec::new();

    for value in 1u8..=2 {
        let mut allocation = pool.checkout(&request(charge, 8)).expect("held");
        // SAFETY: exclusive checkout retained across replacement.
        unsafe { allocation.as_mut_ptr().write(value) }
        held.push(allocation);
    }

    let precache_a = pool.checkout(&request(charge, 8)).expect("precache a");
    let precache_b = pool.checkout(&request(charge, 8)).expect("precache b");
    drop(precache_a);
    drop(precache_b);
    assert_eq!(pool.cached_bytes(), charge * 2);

    let request = request(charge, 8);
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            let pool = &pool;
            handles.push(scope.spawn(move || {
                for _ in 0..128 {
                    if let Ok(allocation) = pool.checkout(&request) {
                        drop(allocation);
                    }
                }
            }));
        }

        pool.set_limits(charge * 2, 0);

        for handle in handles {
            handle.join().expect("worker");
        }
    });

    for (allocation, value) in held.iter().zip(1u8..=2) {
        // SAFETY: held checkouts were never retired by replacement.
        assert_eq!(unsafe { allocation.as_ptr().read() }, value);
    }

    assert_eq!(pool.cache_limit(), 0);
    assert_eq!(pool.cached_bytes(), 0);
    assert!(pool.memory_stats().installed_backing() >= charge * 2);

    drop(held);
    assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
    let first = pool.checkout(&request).expect("fits after release");
    let second = pool.checkout(&request).expect("second fits");
    assert_eq!(
        allocation_error(pool.checkout(&request)).kind(),
        ErrorKind::Allocation
    );
    drop(first);
    drop(second);
    assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
}

#[test]
fn zero_cache_checks_out_direct_upstream() {
    let pool = policy_pool(1 << 20, 0);
    let first = pool.checkout(&request(256, 8)).expect("first");
    drop(first);
    let second = pool.checkout(&request(256, 8)).expect("second");
    assert_eq!(pool.cached_bytes(), 0);
    assert_eq!(pool.return_count(), 0);
    assert_eq!(pool.take_count(), 0);
    assert_eq!(pool.upstream_count(), 2);
    assert_eq!(pool.cache_limit(), 0);
    drop(second);
    assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
}

#[test]
fn concurrent_limit_pressure_holds_at_most_two_blocks() {
    let charge = 4096;
    let pool = policy_pool(charge * 2, 0);
    let request = request(charge, 8);

    thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            let pool = &pool;
            handles.push(scope.spawn(move || pool.checkout(&request).ok()));
        }

        let mut live = Vec::new();
        for handle in handles {
            if let Some(allocation) = handle.join().expect("thread") {
                live.push(allocation);
            }
        }

        assert_eq!(live.len(), 2);
        assert_eq!(pool.memory_stats().installed_backing(), charge * 2);

        let mut previous = None;
        for allocation in &mut live {
            assert_ne!(Some(allocation.as_ptr()), previous);
            previous = Some(allocation.as_ptr());
            // SAFETY: this thread owns the checkout exclusively.
            unsafe { allocation.as_mut_ptr().write(1) }
            // SAFETY: same exclusive checkout.
            assert_eq!(unsafe { allocation.as_ptr().read() }, 1);
        }
        drop(live);
    });

    assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
    let again = pool.checkout(&request).expect("after release");
    drop(again);
}

#[test]
fn exact_large_blocks_reuse_until_the_cache_cap_retires_them() {
    let bytes = 80 * 1024 * 1024;
    let pool = policy_pool(bytes * 4, bytes * 4);
    let first = pool.checkout(&request(bytes, 64)).expect("large");
    let address = first.as_ptr() as usize;
    drop(first);

    assert_eq!(pool.upstream_count(), 1);
    assert!(pool.cached_bytes() >= bytes);

    let mismatched = pool
        .checkout(&request(bytes + 4096, 64))
        .expect("different size");
    assert_eq!(
        pool.upstream_count(),
        2,
        "exact list returned the wrong size"
    );
    drop(mismatched);

    let second = pool.checkout(&request(bytes, 64)).expect("reused");
    assert_eq!(second.as_ptr() as usize, address);
    assert_eq!(pool.take_count(), 1);
    assert_eq!(pool.upstream_count(), 2);
    drop(second);

    pool.set_limits(bytes * 4, 0);
    assert_eq!(pool.cached_bytes(), 0);

    let retired = pool.checkout(&request(bytes, 64)).expect("after retire");
    assert_eq!(pool.take_count(), 1, "retired block stayed visible");
    assert_eq!(pool.upstream_count(), 3);
    drop(retired);

    let cold = policy_pool(bytes * 2, 0);
    let started = std::time::Instant::now();
    for _ in 0..3 {
        let mut block = cold.checkout(&request(bytes, 64)).expect("cold");
        touch_pages(&mut block, bytes);
        drop(block);
    }
    let cold_ns = started.elapsed().as_nanos();

    let warm = policy_pool(bytes * 2, bytes * 2);
    let mut prime = warm.checkout(&request(bytes, 64)).expect("prime");
    touch_pages(&mut prime, bytes);
    drop(prime);
    let started = std::time::Instant::now();
    for _ in 0..3 {
        let mut block = warm.checkout(&request(bytes, 64)).expect("warm");
        touch_pages(&mut block, bytes);
        drop(block);
    }
    let warm_ns = started.elapsed().as_nanos();

    assert!(warm.take_count() >= 1);

    std::fs::write(
        "/tmp/ts93h-large.txt",
        format!("cold_ns={cold_ns} warm_ns={warm_ns}\n"),
    )
    .expect("timing note");
}

fn touch_pages(allocation: &mut Allocation, bytes: usize) {
    let ptr = allocation.as_mut_ptr();
    let mut offset = 0;
    while offset < bytes {
        // SAFETY: `allocation` exclusively owns `bytes` host bytes, and `offset` stays below that length.
        unsafe { ptr.add(offset).write(1) };
        offset = offset.saturating_add(4096);
    }
}

#[test]
fn runtime_installs_policy_and_forks_share_stats() {
    let runtime = Runtime::builder().build().expect("default runtime");
    assert_eq!(
        runtime.pool().backing_limit(),
        MemoryPolicy::DEFAULT.backing_limit()
    );
    assert_eq!(
        runtime.pool().cache_limit(),
        MemoryPolicy::DEFAULT.cache_limit()
    );

    let fork = runtime.fork();
    let allocation = runtime.pool().checkout(&request(128, 8)).expect("checkout");
    assert!(runtime.same_pool(&fork));
    assert_eq!(runtime.memory_stats(), fork.memory_stats());
    assert!(runtime.memory_stats().backing_charge() > 0);
    drop(allocation);

    let tight = Runtime::builder()
        .memory_policy(MemoryPolicy::bounded(64, 0).expect("override"))
        .build()
        .expect("tight runtime");
    assert_eq!(tight.pool().cache_limit(), 0);
    assert_eq!(
        allocation_error(tight.pool().checkout(&request(256, 8))).kind(),
        ErrorKind::Allocation
    );
    let small = tight.pool().checkout(&request(32, 8)).expect("fits");
    assert_eq!(tight.memory_stats().requested_live_bytes(), 32);
    drop(small);
}

#[test]
fn trimming_a_class_retires_its_ready_blocks_and_nothing_else() {
    let (small, large) = (64 * 1024, 256 * 1024);
    let pool = policy_pool(8 * 1024 * 1024, 8 * 1024 * 1024);

    let ready: Vec<_> = (0..3)
        .map(|_| pool.checkout(&request(small, 64)).expect("small"))
        .collect();
    let other = pool.checkout(&request(large, 64)).expect("large");
    let live = pool.checkout(&request(small, 64)).expect("live small");
    drop(ready);
    drop(other);

    let cached = pool.cached_bytes();
    assert!(cached >= 3 * small + large, "{cached}");
    pool.trim_class(small, 64);
    assert_eq!(pool.cached_bytes(), cached - 3 * small);
    pool.trim_class(small, 64);
    assert_eq!(
        pool.cached_bytes(),
        cached - 3 * small,
        "a second trim is a no-op"
    );

    let again = pool
        .checkout(&request(large, 64))
        .expect("the other class stays ready");
    assert_eq!(pool.take_count(), 1, "served from the cache");
    assert_eq!(live.as_ptr().addr() % 64, 0, "a live block is untouched");
    drop((again, live));
}

#[test]
fn live_policy_change_drains_ready_and_reports_live_excess() {
    let charge = 4096;
    let runtime = Runtime::builder()
        .memory_policy(MemoryPolicy::bounded(charge * 8, charge * 8).expect("policy"))
        .build()
        .expect("runtime");
    let fork = runtime.fork();
    let mut live = runtime.pool().checkout(&request(charge, 64)).expect("live");
    // SAFETY: exclusive checkout kept across every limit change below.
    unsafe { live.as_mut_ptr().write(0x5a) }

    drop(
        runtime
            .pool()
            .checkout(&request(charge, 64))
            .expect("ready"),
    );
    assert!(runtime.memory_stats().cached_charge() > 0);

    // Lowering the cache ceiling to zero retires the ready block now; nothing is over backing.
    let lowered = MemoryPolicy::bounded(charge * 8, 0).expect("lowered cache");
    assert_eq!(runtime.set_memory_policy(lowered), 0);
    assert_eq!(runtime.memory_stats().cached_charge(), 0);
    assert_eq!(fork.pool().cache_limit(), 0);

    // Lowering backing below the live charge reports the excess and refuses new work.
    let below = MemoryPolicy::bounded(charge / 2, 0).expect("below live");
    let charged = runtime.memory_stats().backing_charge();
    assert_eq!(fork.set_memory_policy(below), charged - charge / 2);
    assert_eq!(runtime.pool().backing_limit(), charge / 2);
    assert_eq!(
        allocation_error(runtime.pool().checkout(&request(64, 8))).kind(),
        ErrorKind::Allocation
    );
    assert_eq!(runtime.memory_stats().backing_charge(), charged);

    // SAFETY: the live checkout was never revoked.
    assert_eq!(unsafe { live.as_ptr().read() }, 0x5a);
    drop(live);
    assert_eq!(runtime.memory_stats().backing_charge(), 0);

    // Raising admits future work and re-enables retention.
    let raised = MemoryPolicy::bounded(charge * 4, charge * 2).expect("raised");
    assert_eq!(runtime.set_memory_policy(raised), 0);
    drop(
        runtime
            .pool()
            .checkout(&request(charge, 64))
            .expect("admitted"),
    );
    assert!(runtime.memory_stats().cached_charge() > 0);
}

#[test]
fn live_policy_change_refuses_cache_above_backing_before_any_effect() {
    let runtime = Runtime::builder().build().expect("runtime");
    assert_eq!(
        MemoryPolicy::bounded(1024, 2048)
            .expect_err("cache above backing")
            .kind(),
        ErrorKind::Allocation
    );
    assert_eq!(
        runtime.pool().backing_limit(),
        MemoryPolicy::DEFAULT.backing_limit()
    );
    assert_eq!(
        runtime.pool().cache_limit(),
        MemoryPolicy::DEFAULT.cache_limit()
    );
}
