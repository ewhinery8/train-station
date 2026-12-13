//! Counter regressions for reuse during adaptive ready-cache contraction.

use std::sync::atomic::Ordering;

use crate::memory::pool::siding::SLOTS_PER_OPPORTUNITY;
use crate::memory::pool::tests::support::{policy_pool, request};

#[test]
fn sweep_retires_injected_stale_block_and_keeps_active_block() {
    let pool = policy_pool(32768, 16384);
    drop(pool.checkout(&request(4096, 64)).expect("stale block"));

    let stale_index = pool
        .classes
        .iter()
        .rev()
        .enumerate()
        .find_map(|(class, bowl)| {
            bowl.slots()
                .iter()
                .position(|slot| !slot.load(Ordering::Relaxed).is_null())
                .map(|slot| class * bowl.slots().len() + slot)
        })
        .expect("stale ready slot");

    for _ in 0..3 {
        pool.accounts.policy.revise_retention(2048);
    }
    assert_eq!(pool.retention_target(), 2048);

    let mut active = pool.checkout(&request(1024, 64)).expect("active block");
    let active_pointer = active.as_ptr();

    // SAFETY: this exclusive checkout owns the initialized byte.
    unsafe { active.as_mut_ptr().write(0xa5) };
    drop(active);
    assert_eq!(pool.cached_bytes(), 5120);
    let before = pool.diagnostics();

    // Inject the sweep position so one bounded opportunity encounters stale backing.
    pool.slot_cursor.store(stale_index, Ordering::Relaxed);
    pool.offer_maintenance(0, 1024);
    let after = pool.diagnostics();
    assert_eq!(pool.cached_bytes(), 1024);
    assert_eq!(after.evictions - before.evictions, 1);
    assert_eq!(after.header_destroys - before.header_destroys, 1);
    assert_eq!(after.slots_inspected - before.slots_inspected, 1);
    assert!(after.slots_inspected - before.slots_inspected <= SLOTS_PER_OPPORTUNITY as u64);

    let active = pool
        .checkout(&request(1024, 64))
        .expect("retained active block");
    assert_eq!(active.as_ptr(), active_pointer);

    // SAFETY: the same retained payload still contains its initialized byte.
    assert_eq!(unsafe { active.as_ptr().read() }, 0xa5);
}

#[test]
fn adaptive_small_phase_matches_fixed_allocations_and_contracts() {
    let (adaptive_allocations, adaptive_cached) = small_phase(false, true);
    let (fixed_allocations, fixed_cached) = small_phase(true, true);

    assert_eq!(fixed_allocations, 2);
    assert!(adaptive_allocations <= fixed_allocations + 4);
    assert_eq!(adaptive_cached, 128);
    assert_eq!(fixed_cached, 8 * 4096 + 128);
}

#[test]
fn small_phase_without_stale_backing_keeps_two_payloads() {
    assert_eq!(small_phase(false, false), (2, 128));
    assert_eq!(small_phase(true, false), (2, 128));
}

fn small_phase(fixed: bool, burst: bool) -> (u64, usize) {
    let pool = policy_pool(131072, 65536);

    if fixed {
        pool.freeze_retention();
    }

    if burst {
        let stale: Vec<_> = (0..8)
            .map(|_| pool.checkout(&request(4096, 64)).expect("burst"))
            .collect();
        drop(stale);
    }

    let before = pool.diagnostics();

    for _ in 0..32768 {
        let first = pool.checkout(&request(64, 64)).expect("first small block");
        let second = pool.checkout(&request(64, 64)).expect("second small block");
        drop((first, second));
    }

    let after = pool.diagnostics();
    let cached = pool.cached_bytes();

    assert_eq!((pool.backing_limit(), pool.cache_limit()), (131072, 65536));
    assert!(cached <= pool.cache_limit());
    assert_eq!(pool.trim_ready(), cached);
    assert_eq!(pool.memory_stats().backing_charge(), 0);
    assert_eq!(pool.cached_bytes(), 0);

    (after.upstream - before.upstream, cached)
}
