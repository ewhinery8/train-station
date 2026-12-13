//! Budget arithmetic and cold/warm backing lifecycle.

use train_station::Runtime;
use train_station::memory::{MemoryPolicy, RetentionMode};
use train_station::runtime::{TuningMode, TuningPolicy};

use crate::{MIB, allocation_refused, build, burst, expect_chain};

#[test]
fn bounded_recipe_bursts_shrink_trim_and_regrow() {
    let policy = MemoryPolicy::bounded(256 * MIB, 64 * MIB).unwrap();
    assert_eq!(
        (policy.backing_limit(), policy.cache_limit()),
        (256 * MIB, 64 * MIB)
    );
    assert_eq!(policy.retention(), RetentionMode::Adaptive);
    let runtime = build(Runtime::builder().memory_policy(policy));

    // Burst: 16 live mebibytes are charged, requested and not yet cached.
    let live = burst(&runtime, 16, 1);
    let stats = runtime.memory_stats();
    assert_eq!(stats.backing_charge(), 16 * MIB);
    assert_eq!(stats.requested_live_bytes(), 16 * MIB);
    assert_eq!(stats.cached_charge(), 0);

    // Release: ready retention is a subset of the charge, within the cache cap.
    drop(live);
    let stats = runtime.memory_stats();
    assert_eq!(stats.requested_live_bytes(), 0);
    assert_eq!(stats.cached_charge(), 16 * MIB);
    assert_eq!(stats.backing_charge(), stats.cached_charge());
    assert!(stats.cached_charge() <= policy.cache_limit());

    // Smaller workload: warm reuse takes ready blocks and adds no backing.
    let small = burst(&runtime, 2, 1);
    assert_eq!(runtime.memory_stats().backing_charge(), 16 * MIB);
    assert_eq!(runtime.memory_stats().cached_charge(), 14 * MIB);
    drop(small);

    // Idle trim is application driven and retires every ready block.
    assert_eq!(runtime.trim_memory(), 16 * MIB);
    let stats = runtime.memory_stats();
    assert_eq!((stats.backing_charge(), stats.cached_charge()), (0, 0));
    assert_eq!(runtime.trim_memory(), 0);

    // Regrowth: the same burst is admitted again and retained again.
    drop(burst(&runtime, 16, 1));
    assert_eq!(runtime.memory_stats().cached_charge(), 16 * MIB);

    // Cold and warm plan runs agree; the plan is retained within its 8 MiB bound.
    expect_chain(&runtime, 256);
    expect_chain(&runtime, 256);
    let plans = runtime.plan_cache_stats();
    assert_eq!((plans.entries, plans.generations, plans.hits), (1, 1, 1));
    assert!(plans.retained_bytes > 0 && plans.retained_bytes <= 8 * MIB);
}

#[test]
fn minimum_footprint_recipe_retains_nothing_optional_and_fails_before_effects() {
    let cap = 4 * MIB;
    let runtime = build(
        Runtime::builder()
            .memory_policy(MemoryPolicy::bounded(cap, 0).unwrap())
            .packed_cache_limits(0, 0)
            .plan_cache_limit(0, 0)
            .tuning(TuningPolicy::DEFAULT.with_mode(TuningMode::Disabled)),
    );
    assert_eq!(runtime.tuning_policy().mode(), TuningMode::Disabled);

    // Exact limit: the cap is admitted, nothing is cached on release, and no trim is needed.
    let live = burst(&runtime, 4, 1);
    assert_eq!(runtime.memory_stats().backing_charge(), cap);

    // One over: refused before any effect, live bytes untouched.
    allocation_refused(&runtime, 1);
    let stats = runtime.memory_stats();
    assert_eq!(
        (stats.backing_charge(), stats.requested_live_bytes()),
        (cap, cap)
    );
    assert!(
        live.iter()
            .all(|tensor| tensor.to_vec::<f32>().unwrap()[0] == 1.0)
    );
    drop(live);
    let stats = runtime.memory_stats();
    assert_eq!((stats.backing_charge(), stats.cached_charge()), (0, 0));
    assert_eq!(runtime.trim_memory(), 0);

    // Optional plan, pack and tuning retention stay empty while results stay exact.
    for _ in 0..2 {
        expect_chain(&runtime, 256);
    }
    let plans = runtime.plan_cache_stats();
    assert_eq!((plans.entries, plans.retained_bytes, plans.hits), (0, 0, 0));
    assert_eq!(runtime.packed_cache_stats().entries, 0);
    let tuning = runtime.tuning_stats();
    assert_eq!((tuning.sessions(), tuning.trial_runs()), (0, 0));
    let stats = runtime.memory_stats();
    assert_eq!((stats.backing_charge(), stats.cached_charge()), (0, 0));
}

#[test]
fn first_touch_lifecycle_counts_each_budget_scope_once() {
    let fixed = MemoryPolicy::bounded(8 * MIB, 4 * MIB)
        .unwrap()
        .with_retention(RetentionMode::Fixed);
    let runtime = build(Runtime::builder().memory_policy(fixed));
    let empty = runtime.memory_stats();
    assert_eq!((empty.backing_charge(), empty.installed_backing()), (0, 0));
    assert_eq!(
        (empty.cached_charge(), empty.requested_live_bytes()),
        (0, 0)
    );
    assert_eq!(runtime.memory_diagnostics().peak_installed, 0);

    // Allocate and write every page: one charge per scope, installed once.
    let live = burst(&runtime, 4, 1);
    let stats = runtime.memory_stats();
    assert_eq!(stats.backing_charge(), 4 * MIB);
    assert_eq!(stats.installed_backing(), stats.backing_charge());
    assert_eq!(
        (stats.requested_live_bytes(), stats.cached_charge()),
        (4 * MIB, 0)
    );
    let cold = runtime.memory_diagnostics();
    assert_eq!(cold.misses, 4);
    assert_eq!((cold.peak_installed, cold.peak_charged), (4 * MIB, 4 * MIB));

    // First read of the written pages.
    assert!(live.iter().all(|tensor| {
        tensor
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| *value == 1.0)
    }));

    // Release: ready blocks are a subset of the installed backing, not an addition.
    drop(live);
    let stats = runtime.memory_stats();
    assert_eq!(
        (stats.backing_charge(), stats.cached_charge()),
        (4 * MIB, 4 * MIB)
    );
    assert_eq!(stats.requested_live_bytes(), 0);

    // Warm reuse takes ready blocks: no new misses, no new backing, no new peak.
    drop(burst(&runtime, 4, 1));
    let warm = runtime.memory_diagnostics();
    assert_eq!(warm.misses, cold.misses);
    assert!(warm.hits > cold.hits);
    assert_eq!(warm.peak_installed, 4 * MIB);
    assert_eq!(runtime.memory_stats().backing_charge(), 4 * MIB);

    // Trim retires exactly the ready blocks; peaks are high-water marks and stay.
    assert_eq!(runtime.trim_memory(), 4 * MIB);
    let stats = runtime.memory_stats();
    assert_eq!((stats.backing_charge(), stats.installed_backing()), (0, 0));
    assert_eq!(runtime.memory_diagnostics().peak_installed, 4 * MIB);

    // Plan retention is its own scope: clearing it leaves every pool charge unchanged,
    // and packed storage is leased from the pool, so it is inside the installed backing.
    expect_chain(&runtime, 256);
    assert!(runtime.plan_cache_stats().retained_bytes > 0);
    let pool = runtime.memory_stats();
    assert!(runtime.packed_cache_stats().cache_bytes <= pool.installed_backing());
    runtime.clear_plan_cache();
    assert_eq!(runtime.plan_cache_stats().retained_bytes, 0);
    assert_eq!(runtime.memory_stats(), pool);
}
