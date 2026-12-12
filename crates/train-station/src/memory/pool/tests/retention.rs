use std::sync::Arc;
use std::thread;

use super::super::siding::{READY_SLOTS, SLOTS_PER_OPPORTUNITY, retention_floor};
use super::super::{AllocationRequest, MAINTENANCE_STRIDE, Pool};
use crate::memory::pool::tests::support::*;
use crate::memory::{Allocation, MemoryPolicy, MemoryStats};
use crate::runtime::{BuiltinCpuProvider, Runtime};

#[test]
fn retention_floor_saturates_and_slot_table_is_finite() {
    assert_eq!(READY_SLOTS, (81 + 1) * 32);
    assert_eq!(SLOTS_PER_OPPORTUNITY, 8);
    assert_eq!(retention_floor(100, 10, 4), 20);
    assert_eq!(retention_floor(50, 100, 100), 50);
    assert_eq!(retention_floor(8, 0, 0), 0);
    assert_eq!(retention_floor(100, usize::MAX, 0), 100);
    assert_eq!(retention_floor(100, usize::MAX / 2 + 1, usize::MAX), 100);
    assert_eq!(
        retention_floor(usize::MAX, usize::MAX, usize::MAX),
        usize::MAX
    );
}

#[test]
fn non_multiple_skips_maintenance_and_miss_gate_ignores_hits() {
    let cache = 4096;
    let pool = policy_pool(1 << 20, cache);
    let stride = MAINTENANCE_STRIDE as usize;

    for _ in 0..stride - 1 {
        drop(pool.checkout(&request(3, 4)).expect("waste miss"));
    }
    assert_eq!(pool.diagnostics().maintenance_opportunities, 0);
    assert_eq!(pool.diagnostics().slots_inspected, 0);
    assert_eq!(pool.retention_cursor(), 0);
    assert_eq!(pool.retention_target(), cache);

    drop(pool.checkout(&request(3, 4)).expect("boundary miss"));
    let stats = pool.diagnostics();
    assert_eq!(stats.misses, MAINTENANCE_STRIDE);
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.takes, 0);
    assert_eq!(stats.returns, 0);
    assert_eq!(stats.maintenance_opportunities, 1);
    assert_eq!(stats.slots_inspected, 0);
    assert_eq!(pool.retention_cursor(), 0);
    assert_eq!(pool.retention_target(), cache / 2);
}

#[test]
fn one_opportunity_inspects_at_most_eight_slots() {
    let charge = 64;
    let blocks = 32;
    let cache = charge * blocks;
    let pool = policy_pool(cache * 4, cache);
    let request = request(charge, 64);

    let filled: Vec<_> = (0..blocks)
        .map(|_| pool.checkout(&request).expect("fill"))
        .collect();
    drop(filled);

    assert_eq!(pool.cached_bytes(), cache);
    assert_eq!(pool.diagnostics().maintenance_opportunities, 0);

    let returns = pool.return_count();
    let cycles = (MAINTENANCE_STRIDE as usize) - (returns as usize) - 1;

    recycle(&pool, &request, cycles);
    assert_eq!(pool.diagnostics().maintenance_opportunities, 0);
    assert_eq!(pool.retention_cursor(), 0);
    assert_eq!(pool.retention_target(), cache);

    recycle(&pool, &request, 1);
    let stats = pool.diagnostics();
    assert_eq!(stats.maintenance_opportunities, 1);
    assert_eq!(stats.slots_inspected, SLOTS_PER_OPPORTUNITY as u64);
    assert!(stats.slots_inspected <= SLOTS_PER_OPPORTUNITY as u64);
    assert_eq!(pool.retention_cursor(), SLOTS_PER_OPPORTUNITY);
    assert!(pool.retention_target() < cache);
}

#[test]
fn over_target_return_keeps_active_block() {
    let charge = 4096;
    let blocks = 8;
    let cache = charge * (blocks + 1);
    let pool = policy_pool(cache * 4, cache);
    let ready = request(charge, 64);

    let filled: Vec<_> = (0..blocks)
        .map(|_| pool.checkout(&ready).expect("fill"))
        .collect();
    drop(filled);

    let misses = pool.diagnostics().misses;
    let pad = usize::try_from(MAINTENANCE_STRIDE - misses).expect("pad");

    for _ in 0..pad {
        drop(pool.checkout(&request(3, 4)).expect("align"));
    }

    assert_eq!(pool.diagnostics().maintenance_opportunities, 1);
    assert_eq!(
        pool.diagnostics().slots_inspected,
        SLOTS_PER_OPPORTUNITY as u64
    );

    let cached = pool.cached_bytes();
    assert_eq!(cached, charge * blocks);
    assert!(pool.retention_target() < cached);

    let destroys = pool.diagnostics().header_destroys;
    let mut odd = pool.checkout(&request(1024, 64)).expect("fits hard cap");

    // SAFETY: exclusive 1024-byte checkout above the soft target.
    unsafe { odd.as_mut_ptr().write(9) }
    // SAFETY: same exclusive checkout.
    assert_eq!(unsafe { odd.as_ptr().read() }, 9);
    let active_pointer = odd.as_ptr();
    drop(odd);

    assert_eq!(pool.cached_bytes(), cached + 1024);
    assert_eq!(pool.diagnostics().header_destroys, destroys);

    let active = pool.checkout(&request(1024, 64)).expect("active reuse");
    assert_eq!(active.as_ptr(), active_pointer);
    // SAFETY: the same retained payload still contains its initialized byte.
    assert_eq!(unsafe { active.as_ptr().read() }, 9);
    assert_eq!(pool.diagnostics().maintenance_opportunities, 1);
    assert_eq!(
        pool.diagnostics().slots_inspected,
        SLOTS_PER_OPPORTUNITY as u64
    );
}

#[test]
fn idle_trim_returns_retired_charge_and_forks_share_it() {
    let charge = 4096;

    let runtime = Runtime::builder()
        .memory_policy(MemoryPolicy::bounded(charge * 8, charge * 4).expect("policy"))
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .build()
        .expect("runtime");

    let pool = runtime.pool();
    let held: Vec<_> = (0..3)
        .map(|_| pool.checkout(&request(charge, 64)).expect("cache"))
        .collect();
    let expected = held.iter().map(Allocation::charge).sum();
    drop(held);

    assert_eq!(pool.cached_bytes(), expected);
    let fork = runtime.fork();
    let retired = runtime.trim_memory();
    assert_eq!(retired, expected);
    assert_eq!(pool.cached_bytes(), 0);
    assert_eq!(fork.memory_stats().cached_charge(), 0);
    assert_eq!(runtime.memory_stats().installed_backing(), 0);
    assert_eq!(runtime.memory_stats().backing_charge(), 0);
    assert_eq!(pool.diagnostics().header_destroys, 3);
    assert_ne!(retired, 0);
}

#[test]
fn concurrent_trims_report_only_their_own_retirements() {
    let charge = 4096;
    let pool = policy_pool(charge * 8, charge * 4);

    let held: Vec<_> = (0..4)
        .map(|_| pool.checkout(&request(charge, 64)).expect("cache"))
        .collect();
    let expected: usize = held.iter().map(Allocation::charge).sum();
    drop(held);

    let headers = pool.diagnostics().header_allocs;
    let left = Arc::clone(&pool);
    let right = Arc::clone(&pool);

    let (first, second) = thread::scope(|scope| {
        let one = scope.spawn(move || left.trim_ready());
        let two = scope.spawn(move || right.trim_ready());
        (one.join().expect("trim"), two.join().expect("trim"))
    });

    assert_eq!(first + second, expected);
    assert_eq!(pool.cached_bytes(), 0);
    assert_eq!(pool.memory_stats().installed_backing(), 0);
    assert_eq!(pool.memory_stats().backing_charge(), 0);
    assert_eq!(pool.diagnostics().header_destroys, headers);
}

#[test]
fn live_data_survives_trim_and_limits_below_usage() {
    let charge = 4096;
    let pool = policy_pool(charge * 4, charge * 4);
    let mut live = pool.checkout(&request(charge, 64)).expect("live");

    // SAFETY: exclusive checkout retained across trim and limit replacement.
    unsafe { live.as_mut_ptr().write(0x3c) }

    drop(pool.checkout(&request(charge, 64)).expect("ready"));
    pool.set_limits(charge / 2, 0);
    assert!(pool.checkout(&request(charge, 64)).is_err());
    assert_eq!(pool.trim_ready(), 0);

    // SAFETY: the live checkout was not retired.
    assert_eq!(unsafe { live.as_ptr().read() }, 0x3c);
    assert_eq!(pool.memory_stats().installed_backing(), live.charge());
    assert_eq!(pool.backing_limit(), charge / 2);

    drop(live);
    assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));

    pool.set_limits(charge * 4, charge);
    let again = pool.checkout(&request(charge, 64)).expect("after restore");
    drop(again);
}

#[test]
fn zero_cache_trim_does_not_retain() {
    let pool = policy_pool(1 << 20, 0);
    drop(pool.checkout(&request(256, 8)).expect("direct"));
    assert_eq!(pool.trim_ready(), 0);
    assert_eq!(pool.return_count(), 0);
    assert_eq!(pool.cached_bytes(), 0);
    drop(pool.checkout(&request(256, 8)).expect("again"));
    assert_eq!(pool.take_count(), 0);
    assert_eq!(pool.upstream_count(), 2);
    assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
}

#[test]
fn burst_then_small_work_then_trim_then_regrowth() {
    let large_bytes = 64 * 1024 * 1024;
    let small_bytes = 1024;
    let cache = large_bytes;
    let backing = large_bytes * 2;
    let pool = policy_pool(backing, cache);
    let large = request(large_bytes, 64);
    let small = request(small_bytes, 64);

    let burst = pool.checkout(&large).expect("burst");
    assert_eq!(burst.capacity(), large_bytes);
    drop(burst);

    let burst_cached = pool.cached_bytes();
    assert_eq!(burst_cached, large_bytes);

    recycle(&pool, &small, 512);
    let steady = counted_recycle(&pool, &small, 1000);
    let small_cached = pool.cached_bytes();
    assert!(small_cached < burst_cached, "retained backing contracts");
    assert!(steady.hits > steady.misses, "steady reuse");
    assert_eq!((pool.backing_limit(), pool.cache_limit()), (backing, cache));

    let before_trim = pool.cached_bytes();
    let retired = pool.trim_ready();
    assert_eq!(retired, before_trim);
    assert_eq!(pool.cached_bytes(), 0);
    assert_eq!(pool.memory_stats().installed_backing(), 0);
    align_misses(&pool);

    let mut grown = pool.checkout(&large).expect("regrowth");
    // SAFETY: exclusive regrowth checkout.
    unsafe { grown.as_mut_ptr().write(4) }
    let grown_ptr = grown.as_ptr();
    drop(grown);

    let again = pool.checkout(&large).expect("reused");
    assert_eq!(again.as_ptr(), grown_ptr);
    // SAFETY: hit returned the same payload.
    assert_eq!(unsafe { again.as_ptr().read() }, 4);
    assert_eq!((pool.backing_limit(), pool.cache_limit()), (backing, cache));
    drop(again);
}

#[test]
fn fewer_live_blocks_contract_without_a_size_change() {
    let bytes = 64 * 1024 * 1024;
    let blocks = 4;
    let cache = bytes * blocks;
    let pool = policy_pool(cache * 2, cache);
    let request = request(bytes, 64);

    let burst: Vec<_> = (0..blocks)
        .map(|_| pool.checkout(&request).expect("concurrent"))
        .collect();
    assert!(burst.iter().all(|block| block.capacity() == bytes));
    drop(burst);

    let burst_cached = pool.cached_bytes();
    assert_eq!(burst_cached, cache);

    recycle(&pool, &request, 2048);
    let later = pool.cached_bytes();
    assert!(later < burst_cached, "concurrency fell, size did not");
    assert!(later <= bytes * 2);
    assert!(pool.diagnostics().hits > pool.diagnostics().misses);
    assert_eq!(pool.cache_limit(), cache);
}

#[test]
fn fixed_and_adaptive_share_order_and_record_churn() {
    let adaptive = profile(false);
    let fixed = profile(true);

    assert!(adaptive.small_cached < adaptive.burst_cached);
    assert_eq!(fixed.small_cached, fixed.burst_cached);
    assert!(adaptive.small_cached < fixed.small_cached);
    assert!(adaptive.steady_hits > adaptive.steady_misses);
    assert_eq!(fixed.steady_hits, 0);
    assert!(fixed.header_destroys > adaptive.header_destroys);
    assert_eq!(adaptive.backing_limit, fixed.backing_limit);
    assert_eq!(adaptive.cache_limit, fixed.cache_limit);
    assert!(adaptive.alt_hits + adaptive.alt_misses > 0);
    assert!(
        adaptive.alt_hits > adaptive.alt_misses / 4,
        "alternating misses {} hits {}",
        adaptive.alt_misses,
        adaptive.alt_hits
    );
}

#[test]
fn concurrent_checkout_return_trim_and_limit_replacement() {
    let charge = 4096;
    let backing = charge * 32;
    let cache = charge * 8;
    let pool = policy_pool(backing, cache);
    let mut live = pool.checkout(&request(charge, 64)).expect("live");
    // SAFETY: exclusive checkout kept across concurrent trim and limit changes.
    unsafe { live.as_mut_ptr().write(0xab) }

    let workers = Arc::clone(&pool);

    thread::scope(|scope| {
        let checkout = Arc::clone(&workers);
        scope.spawn(move || {
            let request = request(charge, 64);
            for _ in 0..300 {
                if let Ok(mut block) = checkout.checkout(&request) {
                    // SAFETY: this thread's exclusive checkout.
                    unsafe { block.as_mut_ptr().write(1) }
                    drop(block);
                }
            }
        });
        let trimming = Arc::clone(&workers);
        scope.spawn(move || {
            for _ in 0..40 {
                let _ = trimming.trim_ready();
            }
        });
        let limits = Arc::clone(&workers);
        scope.spawn(move || {
            for turn in 0..30 {
                if turn % 2 == 0 {
                    limits.set_limits(backing, cache);
                } else {
                    limits.set_limits(backing, cache / 2);
                }
            }
            limits.set_limits(backing, cache);
        });
    });

    // SAFETY: concurrent trim and limit replacement do not retire `live`.
    assert_eq!(unsafe { live.as_ptr().read() }, 0xab);
    assert!(pool.diagnostics().header_destroys <= pool.diagnostics().header_allocs);
    assert!(pool.memory_stats().installed_backing() >= live.charge());

    drop(live);
    let _ = pool.trim_ready();
    assert_eq!(pool.cached_bytes(), 0);
    assert_eq!(pool.memory_stats().installed_backing(), 0);
    assert_eq!(pool.memory_stats().backing_charge(), 0);
    assert_eq!(
        pool.diagnostics().header_destroys,
        pool.diagnostics().header_allocs
    );
    assert_eq!(pool.backing_limit(), backing);
    assert_eq!(pool.cache_limit(), cache);
}

struct Profile {
    burst_cached: usize,
    small_cached: usize,
    header_destroys: u64,
    steady_hits: u64,
    steady_misses: u64,
    alt_hits: u64,
    alt_misses: u64,
    backing_limit: usize,
    cache_limit: usize,
}

fn profile(freeze: bool) -> Profile {
    let large_bytes = 64 * 1024 * 1024;
    let pool = policy_pool(large_bytes * 2, large_bytes);

    if freeze {
        pool.freeze_retention();
    }

    let large = request(large_bytes, 64);
    let small = request(1024, 64);
    let mid = request(4096, 64);

    drop(pool.checkout(&large).expect("burst"));
    let burst_cached = pool.cached_bytes();

    recycle(&pool, &small, 512);
    let steady = counted_recycle(&pool, &small, 1000);
    let small_cached = pool.cached_bytes();

    let before = pool.diagnostics();

    for _ in 0..3 {
        recycle(&pool, &mid, 600);
        recycle(&pool, &small, 600);
    }
    let after = pool.diagnostics();

    Profile {
        burst_cached,
        small_cached,
        header_destroys: after.header_destroys,
        steady_hits: steady.hits,
        steady_misses: steady.misses,
        alt_hits: after.hits - before.hits,
        alt_misses: after.misses - before.misses,
        backing_limit: pool.backing_limit(),
        cache_limit: pool.cache_limit(),
    }
}

struct Counted {
    hits: u64,
    misses: u64,
}

fn recycle(pool: &Arc<Pool>, request: &AllocationRequest, times: usize) {
    for _ in 0..times {
        drop(pool.checkout(request).expect("recycle"));
    }
}

fn counted_recycle(pool: &Arc<Pool>, request: &AllocationRequest, times: usize) -> Counted {
    let hits = pool.diagnostics().hits;
    let misses = pool.diagnostics().misses;
    recycle(pool, request, times);

    Counted {
        hits: pool.diagnostics().hits - hits,
        misses: pool.diagnostics().misses - misses,
    }
}

fn align_misses(pool: &Arc<Pool>) {
    let misses = pool.diagnostics().misses % MAINTENANCE_STRIDE;
    let pad = usize::try_from((MAINTENANCE_STRIDE - 1 - misses) % MAINTENANCE_STRIDE).expect("pad");

    for _ in 0..pad {
        drop(pool.checkout(&request(3, 4)).expect("pad"));
    }

    assert_eq!(
        pool.diagnostics().misses % MAINTENANCE_STRIDE,
        MAINTENANCE_STRIDE - 1
    );
}
