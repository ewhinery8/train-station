//! Shared policy admission under concurrent publication, return and trim.

use std::sync::Barrier;
use std::thread;

use crate::memory::policy::{MemoryPolicy, RetentionMode};
use crate::memory::pool::Pool;
use crate::memory::pool::tests::support::{
    CacheReturnGate, assert_live_markers, assert_stats, marked_blocks, request,
};
use crate::memory::{Allocation, MemoryStats};

#[test]
fn concurrent_checkout_return_trim_and_limit_replacement_keeps_complete_policies() {
    let charge = 4096;
    let high = MemoryPolicy::bounded(charge * 16, charge * 16)
        .expect("high")
        .with_retention(RetentionMode::Fixed);
    let low = MemoryPolicy::bounded(charge * 4, 0).expect("low");
    let pool = Pool::from_policy(high);
    // Every successful snapshot read by backing/cache admission, reuse,
    // contraction and draining is checked, including reservation revalidation.
    pool.accounts.policy.expect_policies([high, low]);

    let mut live = pool.checkout(&request(charge, 64)).expect("live");
    // SAFETY: this exclusive checkout stays live throughout reconfiguration.
    unsafe { live.as_mut_ptr().write(0xab) }

    let start = Barrier::new(4);

    thread::scope(|scope| {
        for policy in [high, low] {
            let pool = &pool;
            let start = &start;
            scope.spawn(move || {
                start.wait();
                for _ in 0..128 {
                    pool.set_policy(policy);
                }
            });
        }

        let checkout_pool = &pool;
        let checkout_start = &start;
        scope.spawn(move || {
            checkout_start.wait();
            for _ in 0..256 {
                if let Ok(block) = checkout_pool.checkout(&request(charge, 64)) {
                    drop(block);
                }
                checkout_pool.trim_ready();
            }
        });

        let returning = pool.checkout(&request(charge, 64)).expect("returning");
        start.wait();
        drop(returning);

        for _ in 0..256 {
            if let Ok(block) = pool.checkout(&request(charge, 64)) {
                drop(block);
            }
        }
    });

    let snapshot = pool.accounts.policy.snapshot();
    assert!([high, low].contains(&snapshot.policy()));
    assert_eq!(snapshot.retention_target(), snapshot.policy().cache_limit());
    assert_admitted_capacity(&pool, snapshot.policy(), charge);

    // SAFETY: the live block was never available to trim or admission.
    assert_eq!(unsafe { live.as_ptr().read() }, 0xab);
    drop(live);
    pool.trim_ready();
    assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));

    pool.set_policy(low);
    assert_admitted_capacity(&pool, low, 0);
    pool.set_policy(high);
    assert_admitted_capacity(&pool, high, 0);
    assert!(
        pool.cached_bytes() > 0,
        "retention regrows after the increase"
    );
    pool.trim_ready();
    assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
}

fn assert_admitted_capacity(pool: &std::sync::Arc<Pool>, policy: MemoryPolicy, live: usize) {
    let charge = 4096;

    let blocks: Vec<_> = (0..(policy.backing_limit() - live) / charge)
        .map(|_| pool.checkout(&request(charge, 64)).expect("admitted block"))
        .collect();

    assert_eq!(pool.memory_stats().backing_charge(), policy.backing_limit());
    assert_eq!(
        pool.memory_stats().installed_backing(),
        policy.backing_limit()
    );
    assert!(pool.checkout(&request(charge, 64)).is_err());
    assert!(blocks.iter().all(|block| block.charge() == charge));
    assert_eq!(
        blocks.iter().map(Allocation::charge).sum::<usize>() + live,
        policy.backing_limit()
    );

    drop(blocks);
    assert!(pool.cached_bytes() <= policy.cache_limit());
}

pub(in super::super) fn check_lowered_return_limits(charge: usize) {
    let high = MemoryPolicy::bounded(charge * 6, charge * 6)
        .expect("high")
        .with_retention(RetentionMode::Fixed);
    let low = MemoryPolicy::bounded(charge * 4, charge * 4)
        .expect("low")
        .with_retention(RetentionMode::Fixed);
    let pool = Pool::from_policy(high);
    let mut live = marked_blocks(&pool, charge);
    pool.set_policy(low);
    assert_live_markers(&live);

    for remaining in (0usize..6).rev() {
        drop(live.pop().expect("return one block"));
        let installed = remaining.max(4) * charge;
        assert_stats(
            &pool,
            MemoryStats::new(
                installed,
                installed,
                4usize.saturating_sub(remaining) * charge,
                remaining * charge,
            ),
        );
        assert_live_markers(&live);
        if remaining >= 4 {
            assert!(pool.checkout(&request(charge, 64)).is_err());
        }
    }

    assert_eq!(pool.return_count(), 4, "the two excess returns retired");

    pool.set_policy(high);
    let upstream = pool.upstream_count();
    let live = marked_blocks(&pool, charge);
    assert_eq!(pool.upstream_count() - upstream, 2);
    assert_eq!(pool.take_count(), 4);
    assert_live_markers(&live);
    drop(live);
    assert_stats(
        &pool,
        MemoryStats::new(charge * 6, charge * 6, charge * 6, 0),
    );
    assert_eq!(pool.trim_ready(), charge * 6);
    assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
}

#[test]
fn lowered_limits_keep_live_blocks_and_then_admit_a_fit_across_publication() {
    for charge in [4096, (64 << 20) + 4096] {
        for cached_blocks in [0, 4] {
            let high = MemoryPolicy::bounded(charge * 6, charge * 6)
                .expect("high")
                .with_retention(RetentionMode::Fixed);
            let low = MemoryPolicy::bounded(charge * 4, charge * cached_blocks)
                .expect("low")
                .with_retention(RetentionMode::Fixed);
            let pool = Pool::from_policy(high);
            let mut live = marked_blocks(&pool, charge);

            pool.cache_return_gate
                .set(CacheReturnGate::new())
                .expect("one publication gate");
            let gate = pool.cache_return_gate.get().expect("publication gate");
            let returning = live.pop().expect("returning block");

            let reserved = thread::scope(|scope| {
                let worker = scope.spawn(move || drop(returning));
                gate.reserved.wait();
                pool.set_policy(low);
                let reserved = pool.memory_stats();
                gate.resume.wait();
                worker.join().expect("return completed");
                reserved
            });

            assert_eq!(
                reserved,
                MemoryStats::new(charge * 6, charge * 6, charge, charge * 5)
            );
            assert_stats(
                &pool,
                MemoryStats::new(charge * 5, charge * 5, 0, charge * 5),
            );
            assert_live_markers(&live);

            drop(live.pop().expect("second excess return"));
            assert_stats(
                &pool,
                MemoryStats::new(charge * 4, charge * 4, 0, charge * 4),
            );
            assert_live_markers(&live);
            drop(live);
            let cached = charge * cached_blocks;
            assert_stats(&pool, MemoryStats::new(cached, cached, cached, 0));

            pool.set_policy(high);
            let live = marked_blocks(&pool, charge);
            assert_live_markers(&live);
            drop(live);
            assert_stats(
                &pool,
                MemoryStats::new(charge * 6, charge * 6, charge * 6, 0),
            );
            assert_eq!(pool.trim_ready(), charge * 6);
            assert_stats(&pool, MemoryStats::new(0, 0, 0, 0));
        }
    }
}
