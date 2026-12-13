//! Bounded planning rejects unsupported metadata before copying it.
use super::runtime;
use crate::runtime::{CpuExecutionOptions, CpuFeatures};
use crate::{BuiltinCpuProvider, Runtime, Tensor};

#[test]
fn high_rank_and_wide_arity_boundaries_complete_the_expression() {
    for rank in [64, 65, 129] {
        let mut shape = vec![1; rank];
        shape[rank - 1] = 1025;

        for enabled in [false, true] {
            let runtime = runtime(enabled, 1, CpuFeatures::detect());
            runtime.enter(|| {
                let x = Tensor::ones(&shape).unwrap();
                let output = x.neg().unwrap().neg().unwrap();
                let output = if enabled && rank == 64 {
                    output
                        .executable()
                        .unwrap()
                        .run(&runtime, &[&x])
                        .unwrap()
                        .remove(0)
                } else {
                    output
                };

                assert_eq!(output.to_vec::<f32>().unwrap(), vec![1.0; 1025]);
                assert_eq!(
                    runtime
                        .selected_paths()
                        .iter()
                        .any(|path| path.name == "interpreted_tile"),
                    enabled && rank == 64
                );
            });
        }
    }

    for enabled in [false, true] {
        let runtime = runtime(enabled, 1, CpuFeatures::detect());
        runtime.enter(|| {
            let x = Tensor::ones(&[1]).unwrap();
            let joined = Tensor::concatenate(&vec![&x; 1025], 0).unwrap();

            // This admission returns before cloning Inputs::Many. Ordinary
            // evaluation still traverses every repeated input edge.
            assert!(
                joined
                    .value()
                    .execution()
                    .unwrap()
                    .fusion_snapshot()
                    .is_none()
            );

            let output = joined.neg().unwrap().neg().unwrap();
            assert_eq!(output.to_vec::<f32>().unwrap(), vec![1.0; 1025]);
        });
    }
}

#[derive(Debug)]
struct RefreshSecond(std::sync::Arc<std::sync::atomic::AtomicUsize>);
// SAFETY: never returns a replacement or executes Tensor work. The second
// metadata visit refreshes the public executor snapshot to test applicability.
unsafe impl crate::plan::Lowering for RefreshSecond {
    fn lower(
        &self,
        _: crate::plan::Region<'_>,
        runtime: &crate::Runtime,
    ) -> Result<Option<crate::plan::Plan>, crate::TensorError> {
        if self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 1 {
            runtime.cpu_executor().refresh_topology()?;
        }
        Ok(None)
    }
}

#[test]
fn stale_batch_callback_declines_before_replacing_either_recipe() {
    let visits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let options = crate::runtime::CpuExecutionOptions::new().with_max_workers(2);
    let executor =
        std::sync::Arc::new(crate::runtime::CpuExecutor::isolated(options.clone()).unwrap());

    let mut builder = crate::Runtime::builder()
        .cpu_executor(executor)
        .cpu_execution(options)
        .install(crate::BuiltinCpuProvider)
        .unwrap();

    builder
        .register_lowering(
            crate::plan::LoweringSpec {
                identity: crate::plan::LoweringIdentity {
                    name: "refresh_second",
                    version: "1",
                },
                provider: crate::runtime::ProviderIdentity::of::<RefreshSecond>("1"),
                priority: 1,
            },
            RefreshSecond(std::sync::Arc::clone(&visits)),
        )
        .unwrap();

    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        let x = Tensor::from_slice(&vec![1.0f32; 262145]).unwrap();
        let first = x.neg().unwrap().neg().unwrap();
        let second = x.square().unwrap().neg().unwrap();

        assert!(!crate::execution::tiled::batch::batch(first.value(), second.value()).unwrap());

        let can_batch = runtime
            .cpu_executor()
            .client_worker_limit(runtime.cpu_client())
            >= 2;

        assert_eq!(
            visits.load(std::sync::atomic::Ordering::Relaxed),
            if can_batch { 2 } else { 0 }
        );

        for output in [&first, &second] {
            assert!(
                output
                    .value()
                    .execution()
                    .unwrap()
                    .fusion_snapshot()
                    .is_some()
            );
        }

        assert_eq!(first.to_vec::<f32>().unwrap(), vec![1.0; 262145]);
        assert_eq!(second.to_vec::<f32>().unwrap(), vec![-1.0; 262145]);
    });
}

#[test]
fn stale_replay_inside_planning_restores_the_suppression_guard() {
    let options = crate::runtime::CpuExecutionOptions::new().with_max_workers(1);
    let executor =
        std::sync::Arc::new(crate::runtime::CpuExecutor::isolated(options.clone()).unwrap());

    let runtime = crate::Runtime::builder()
        .cpu_executor(std::sync::Arc::clone(&executor))
        .cpu_execution(options)
        .dispatch_trace_limit(16)
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let x = Tensor::from_slice(&vec![2.0f32; 1025]).unwrap();
        let source = x.neg().unwrap().neg().unwrap().square().unwrap();
        let executable = source.executable().unwrap();
        let replay = executable.run(&runtime, &[&x]).unwrap();

        executor.refresh_topology().unwrap();
        assert!(!executable.is_current(&runtime));
        runtime.clear_selected_paths();

        runtime
            .plan_fusion(|| {
                assert_eq!(replay[0].to_vec::<f32>().unwrap(), vec![4.0; 1025]);
                assert!(runtime.plan_fusion(|| ()).is_none());
            })
            .unwrap();

        assert_eq!(runtime.selected_paths().len(), 3);
        assert!(
            runtime
                .selected_paths()
                .iter()
                .all(|path| path.name != "interpreted_tile")
        );
        assert!(runtime.plan_fusion(|| ()).is_some());
    });
}

#[test]
fn independent_ready_regions_share_one_team_and_smaller_grants_fall_back() {
    for workers in [1, 2, 4] {
        let runtime = runtime(true, workers, CpuFeatures::detect());
        runtime.enter(|| {
            let x = Tensor::ones(&[262145]).unwrap();
            let left = x.neg().unwrap().neg().unwrap();
            let right = x.square().unwrap().neg().unwrap();

            let left = left
                .executable()
                .unwrap()
                .run(&runtime, &[&x])
                .unwrap()
                .remove(0);
            let right = right
                .executable()
                .unwrap()
                .run(&runtime, &[&x])
                .unwrap()
                .remove(0);

            let output = left.add(&right).unwrap();
            drop(left);
            drop(right);

            assert_eq!(output.to_vec::<f32>().unwrap(), vec![0.0; 262145]);
            let paths = runtime.selected_paths();

            if workers > 1 && cfg!(feature = "parallel") {
                assert_eq!(
                    paths
                        .iter()
                        .filter(|path| path.name == "interpreted_tile_batch")
                        .count(),
                    2
                );
            }
        });
    }
}

#[test]
fn scratch_add_mul_add_has_fewer_checkouts_than_unfused() {
    let execute = |fusion| {
        let runtime = runtime(fusion, 1, CpuFeatures::detect());
        runtime.enter(|| {
            let x = Tensor::ones(&[65537]).unwrap();
            let y = Tensor::ones(&[65537]).unwrap();

            x.eval().unwrap();
            y.eval().unwrap();

            let checkouts = || {
                let stats = runtime.pool().diagnostics();
                stats.hits + stats.misses
            };
            let before = checkouts();

            let source = x.add(&y).unwrap().mul(&y).unwrap().add(&x).unwrap();
            let output = if fusion {
                let artifact = source.executable().unwrap();
                assert_eq!(artifact.plan().operation_count(), 3);
                artifact.run(&runtime, &[&x, &y]).unwrap().remove(0)
            } else {
                source
            };

            assert_eq!(output.to_vec::<f32>().unwrap(), vec![3.0; 65537]);
            if fusion {
                assert!(
                    runtime
                        .selected_paths()
                        .iter()
                        .any(|path| path.name == "interpreted_tile")
                );
            }

            checkouts() - before
        })
    };

    let whole = execute(false);
    let scratch = execute(true);

    assert_eq!(whole, 3);
    assert_eq!(scratch, 2);
}

#[test]
fn every_finite_tile_candidate_binds_fresh_addresses_and_smaller_grants() {
    // The wide tile candidates are AVX2 schedules; ARM64 hosts list fewer.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    let options = CpuExecutionOptions::new().with_max_workers(2);
    let executor =
        std::sync::Arc::new(crate::runtime::CpuExecutor::isolated(options.clone()).unwrap());

    let runtime = Runtime::builder()
        // This fixture mutates private schedules to force every finite candidate.
        .plan_cache_limit(0, 0)
        .cpu_executor(std::sync::Arc::clone(&executor))
        .cpu_execution(options)
        .dispatch_trace_limit(64)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let n = 65537;
        let x = Tensor::from_iter((0..n).map(|index| (index % 13) as f32 * 0.125), &[n]).unwrap();
        let y = Tensor::ones(&[n]).unwrap();

        let source = x
            .add(&y)
            .unwrap()
            .neg()
            .unwrap()
            .neg()
            .unwrap()
            .mul(&y)
            .unwrap();

        let mut executable = source.executable().unwrap();
        let candidates = executable.plan().tiled_configurations().to_vec();
        assert!(candidates.iter().any(|candidate| candidate.tile_n() == 512));
        // A 1024-element tile with two scratch slots needs 20 KiB, half an L1 of 40 KiB;
        // hosts that report a smaller L1 (or none, which assumes 32 KiB) list only 512.
        let l1 = runtime
            .cpu_hardware()
            .cache_groups()
            .iter()
            .filter(|group| group.level() == 1)
            .filter_map(|group| group.size_bytes())
            .min()
            .unwrap_or(32 * 1024);
        assert_eq!(
            candidates
                .iter()
                .any(|candidate| candidate.tile_n() == 1024),
            l1 >= 40 * 1024
        );

        for configuration in candidates {
            std::sync::Arc::get_mut(&mut executable)
                .unwrap()
                .plan
                .configuration = configuration;

            let result = executable.run(&runtime, &[&x, &y]).unwrap();
            assert_eq!(
                result[0].to_vec::<f32>().unwrap(),
                (0..n)
                    .map(|index| (index % 13) as f32 * 0.125 + 1.0)
                    .collect::<Vec<_>>()
            );

            let path = *runtime.selected_paths().last().unwrap();
            assert_eq!(path.tile_n(), configuration.tile_n());
            assert_eq!(path.workers(), configuration.workers());
        }

        runtime.clear_selected_paths();
        executor
            .scoped_with(
                crate::runtime::AdmissionRequest::new(
                    runtime.cpu_client(),
                    1,
                    crate::runtime::AdmissionPriority::Production,
                ),
                |_| {
                    let result = executable.run(&runtime, &[&x, &y]).unwrap();
                    result[0].eval().unwrap();
                    let path = *runtime.selected_paths().last().unwrap();
                    assert_eq!(path.name, "interpreted_tile");
                    assert_eq!(
                        path.workers(),
                        1,
                        "existing grant binds a complete serial tile candidate"
                    );
                },
            )
            .unwrap();

        executor.set_capacity(1).unwrap();

        let result = executable.run(&runtime, &[&x, &y]).unwrap();
        result[0].eval().unwrap();
        assert_eq!(runtime.selected_paths().last().unwrap().workers(), 1);
    });
}
