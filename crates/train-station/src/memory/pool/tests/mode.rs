//! Retention mode: adaptive stays the default, fixed never revises the target
//! and the hard cache limit still bounds retention.
use std::sync::Arc;

use super::super::{MAINTENANCE_STRIDE, Pool};
use crate::memory::pool::tests::support::*;
use crate::memory::{MemoryPolicy, RetentionMode};
use crate::runtime::{BuiltinCpuProvider, Runtime};

const CACHE: usize = 4096;

fn mode_pool(mode: RetentionMode) -> Arc<Pool> {
    Pool::from_policy(
        MemoryPolicy::bounded(1 << 20, CACHE)
            .expect("policy")
            .with_retention(mode),
    )
}

/// One maintenance opportunity with no demand: adaptive halves the target.
fn cross_boundary(pool: &Arc<Pool>) {
    for _ in 0..MAINTENANCE_STRIDE {
        drop(pool.checkout(&request(3, 4)).expect("waste miss"));
    }
}

#[test]
fn default_is_adaptive_and_fixed_never_revises_the_target() {
    let adaptive = Pool::from_policy(MemoryPolicy::DEFAULT);
    assert_eq!(
        adaptive.retention_target(),
        MemoryPolicy::DEFAULT.cache_limit()
    );

    let adaptive = mode_pool(RetentionMode::Adaptive);
    cross_boundary(&adaptive);
    assert_eq!(adaptive.retention_target(), CACHE / 2);

    let fixed = mode_pool(RetentionMode::Fixed);
    cross_boundary(&fixed);
    cross_boundary(&fixed);
    assert!(fixed.diagnostics().maintenance_opportunities >= 2);
    assert_eq!(fixed.retention_target(), CACHE);
}

#[test]
fn fixed_retention_is_still_bounded_by_the_cache_limit() {
    let pool = mode_pool(RetentionMode::Fixed);
    let request = request(CACHE / 2, 64);

    let live: Vec<_> = (0..4)
        .map(|_| pool.checkout(&request).expect("live"))
        .collect();
    drop(live);

    let cached = pool.cached_bytes();
    assert!(cached > 0 && cached <= CACHE, "cached {cached}");
    assert!(pool.memory_stats().backing_charge() <= 1 << 20);
}

#[test]
fn live_mode_switch_applies_to_the_shared_pool() {
    let runtime = Runtime::builder()
        .memory_policy(MemoryPolicy::bounded(1 << 20, CACHE).expect("policy"))
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .build()
        .expect("runtime");

    let fork = runtime.fork();
    let fixed = MemoryPolicy::bounded(1 << 20, CACHE)
        .expect("policy")
        .with_retention(RetentionMode::Fixed);
    assert_eq!(fork.set_memory_policy(fixed), 0);

    cross_boundary(runtime.pool());
    assert_eq!(runtime.pool().retention_target(), CACHE);

    let adaptive = fixed.with_retention(RetentionMode::Adaptive);
    assert_eq!(runtime.set_memory_policy(adaptive), 0);
    cross_boundary(runtime.pool());
    assert!(runtime.pool().retention_target() < CACHE);
}
