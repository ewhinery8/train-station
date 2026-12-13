//! Reentrant native-entry destruction after eviction and preparation invalidation.
use std::sync::atomic::Ordering;

use crate::BuiltinCpuProvider;
use crate::ops::shared::tests::test_support::bits;
use crate::plan::{
    CompileLimits, CompileOptions, PlanCacheStats, SpecializationPolicy,
    compile::tests::lifetime::{Probe, native},
    compile::tests::{add_mul, builder_with, ordinary, ramp},
};
use crate::runtime::{CpuExecutionOptions, CpuFeatures, CpuPreparation, CpuThreading};

#[test]
fn evicted_entry_drop_can_read_runtime_cache_stats() {
    for epoch_change in [false, true] {
        let probe = Probe::default();
        let mut builder = builder_with(CpuThreading::CallerOnly, CpuFeatures::detect())
            .plan_cache_limit(2, 8 * 1024 * 1024)
            .install(BuiltinCpuProvider)
            .unwrap();
        native(&probe, false)(&mut builder);
        let runtime = builder.build().unwrap();
        runtime.enter(|| {
            let definition = add_mul(&runtime, 2, false);
            let options = |min_elements| {
                CompileOptions::new().limits(CompileLimits {
                    min_elements,
                    ..CompileLimits::DEFAULT
                })
            };

            let victim = runtime.compile(&definition, options(1)).unwrap();
            let held = runtime.compile(&definition, options(2)).unwrap();

            assert_eq!(probe.generated.load(Ordering::SeqCst), 2);
            let before = runtime.plan_cache_stats();
            assert_eq!(before.entries, 2);

            drop(victim);
            assert_eq!(probe.drops.load(Ordering::SeqCst), 0);
            probe.inspect_cache_on_drop.store(true, Ordering::SeqCst);

            if epoch_change {
                runtime
                    .reconfigure_cpu_execution(
                        &CpuExecutionOptions::new()
                            .with_max_workers(2)
                            .with_threading(CpuThreading::CallerOnly)
                            .with_preparation(CpuPreparation::Disabled),
                    )
                    .unwrap();
            }

            let replacement = runtime
                .compile(
                    &definition,
                    CompileOptions::new().policy(SpecializationPolicy::Disabled),
                )
                .unwrap();
            let after = runtime.plan_cache_stats();
            let expected = if epoch_change {
                PlanCacheStats {
                    entries: 0,
                    retained_bytes: 0,
                    misses: before.misses + 1,
                    ..before
                }
            } else {
                assert_eq!(after.entries, 2);
                assert_eq!(after.evictions, before.evictions + 1);
                after
            };

            assert_eq!(probe.drops.load(Ordering::SeqCst), 1);
            assert_eq!(
                probe
                    .cache_stats_on_drop
                    .each_ref()
                    .map(|stats| stats.get().copied()),
                [Some(expected), None]
            );

            runtime.clear_plan_cache();
            let (x, y, z) = (
                ramp(&[2, 3], 0.25),
                ramp(&[2, 3], -0.5),
                ramp(&[2, 3], 0.125),
            );

            assert_eq!(
                bits(&held.apply(&[&x, &y, &z]).unwrap()[0]),
                ordinary(&x, &y, &z)
            );
            assert_eq!(probe.drops.load(Ordering::SeqCst), 1);

            runtime.clear_plan_cache();
            let cleared = runtime.plan_cache_stats();
            assert_eq!((cleared.entries, cleared.retained_bytes), (0, 0));

            drop(held);
            assert_eq!(probe.drops.load(Ordering::SeqCst), 2);
            assert_eq!(
                probe
                    .cache_stats_on_drop
                    .each_ref()
                    .map(|stats| stats.get().copied()),
                [Some(expected), Some(cleared)]
            );

            drop(replacement);
            runtime.clear_plan_cache();
            assert_eq!(probe.drops.load(Ordering::SeqCst), 2);
        });

        drop(runtime);
        assert_eq!(probe.drops.load(Ordering::SeqCst), 2);
    }
}
