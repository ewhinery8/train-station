//! Force-only half Div pilot. Production body-call counts and exact allocation tails are probed
//! by the core lib's `ops::div::packed_tests::packed_half_actual_body_and_exact_tail_spans`.
//! The schedules are compared with `strided-direct-serial` on the same completed workload,
//! including conversion cost, tiny/tail/offset cases and ordinary/subnormal/exceptional values.

use train_station::kernel::{DispatchMode, IsaLane, TailStrategy};
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, Runtime};

use crate::common::{HALVES, bits, half, spectrum, staged};

fn tiers() -> Vec<(&'static str, IsaLane)> {
    let features = CpuFeatures::detect();
    let mut tiers = vec![("div_cpu_scalar", IsaLane::Scalar)];

    for (name, lane, available) in [
        ("div_cpu_sse", IsaLane::Sse, features.sse2()),
        (
            "div_cpu_avx2",
            IsaLane::Avx2,
            features.avx2() && features.fma(),
        ),
        ("div_cpu_avx512", IsaLane::Avx512, features.avx512f()),
    ] {
        if available {
            tiers.push((name, lane));
        }
    }

    tiers
}

fn runtime(kernel: &str, schedule: &str, workers: u32) -> Runtime {
    Runtime::builder()
        .cpu_features(train_station::runtime::CpuFeatures::ALL)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .dispatch_mode(
            DispatchMode::force_schedule((kernel, "1.0.0"), (schedule, workers))
                .require_configuration_version("1.0.0"),
        )
        .dispatch_trace_limit(8)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

#[test]
fn packed_half_schedules_match_staged_quotients_and_report_the_bound_path() {
    for dtype in HALVES {
        let pattern = spectrum(dtype);
        for (kernel, lane) in tiers() {
            let width = lane.width();
            for count in [1, width.saturating_sub(1).max(1), width + 1, 2049] {
                let left: Vec<_> = (0..count + 1)
                    .map(|index| pattern[index % pattern.len()])
                    .collect();
                let right: Vec<_> = (0..count + 1)
                    .map(|index| pattern[(index * 5 + 2) % pattern.len()])
                    .collect();

                for offset in [0, 1] {
                    let expected = bits(&staged(
                        &half(&left, &[count + 1], dtype)
                            .narrow(0, offset, count)
                            .unwrap(),
                        &half(&right, &[count + 1], dtype)
                            .narrow(0, offset, count)
                            .unwrap(),
                        dtype,
                    ));

                    for (schedule, tail) in [
                        (
                            "half-packed-serial-scalar-cleanup",
                            TailStrategy::ScalarCleanup,
                        ),
                        ("half-packed-serial-masked-edge", TailStrategy::MaskedEdge),
                    ] {
                        if tail == TailStrategy::MaskedEdge
                            && !matches!(lane, IsaLane::Avx2 | IsaLane::Avx512)
                        {
                            continue;
                        }

                        let runtime = runtime(kernel, schedule, 1);
                        let actual = runtime.enter(|| {
                            let left = half(&left, &[count + 1], dtype)
                                .narrow(0, offset, count)
                                .unwrap();
                            let right = half(&right, &[count + 1], dtype)
                                .narrow(0, offset, count)
                                .unwrap();
                            left.eval().unwrap();
                            right.eval().unwrap();
                            runtime.clear_selected_paths();
                            bits(&left.div(&right).unwrap())
                        });

                        assert_eq!(actual, expected, "{kernel}/{schedule}/{count}/{offset}");

                        let paths = runtime.selected_paths();
                        assert_eq!(paths.len(), 1);
                        let path = paths[0];
                        assert_eq!(path.name, kernel);
                        assert_eq!(path.configuration().name(), schedule);
                        assert_eq!(path.isa(), lane);
                        assert_eq!(path.workers(), 1);
                        assert_eq!(path.tile_n() as usize, width);
                        assert_eq!(path.tail(), tail);
                        assert_eq!(path.logical_bytes(), count as u64 * 6);
                    }
                }
            }
        }
    }
}

#[test]
fn packed_half_teams_preserve_the_staged_bits_and_report_the_granted_team() {
    const COUNT: usize = (1 << 18) + 37;
    for dtype in HALVES {
        let pattern = spectrum(dtype);
        let left: Vec<_> = (0..COUNT)
            .map(|index| pattern[index % pattern.len()])
            .collect();
        let right: Vec<_> = (0..COUNT)
            .map(|index| pattern[(index * 5 + 2) % pattern.len()])
            .collect();

        let expected = bits(&staged(
            &half(&left, &[COUNT], dtype),
            &half(&right, &[COUNT], dtype),
            dtype,
        ));

        for (kernel, lane) in tiers() {
            for (workers, schedule) in [
                (1, "half-packed-serial-scalar-cleanup"),
                (2, "half-packed-team2-scalar-cleanup"),
                (4, "half-packed-team4-scalar-cleanup"),
            ] {
                let runtime = runtime(kernel, schedule, workers);
                let hardware = runtime.cpu_executor().hardware();
                let cores = hardware
                    .physical_core_count()
                    .unwrap_or(hardware.logical_processor_count());
                let limit = runtime
                    .cpu_executor()
                    .client_worker_limit(runtime.cpu_client())
                    .min(cores as usize);

                if workers as usize > limit {
                    continue;
                }

                runtime.enter(|| {
                    let left = half(&left, &[COUNT], dtype);
                    let right = half(&right, &[COUNT], dtype);
                    left.eval().unwrap();
                    right.eval().unwrap();
                    runtime.clear_selected_paths();
                    assert_eq!(bits(&left.div(&right).unwrap()), expected);
                    let mut target = left.clone();
                    target.div_(&right).unwrap();
                    assert_eq!(bits(&target), expected);
                });

                let paths = runtime.selected_paths();
                assert_eq!(paths.len(), 2);
                assert!(
                    paths
                        .iter()
                        .all(|path| path.configuration().name() == schedule
                            && path.workers() == workers
                            && path.isa() == lane)
                );
            }
        }
    }
}

#[test]
fn unselected_pilot_and_ineligible_layouts_keep_the_scalar_incumbent() {
    let reference = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    for dtype in HALVES {
        for (kernel, _) in tiers() {
            let runtime = Runtime::builder()
                .cpu_features(train_station::runtime::CpuFeatures::ALL)
                .dispatch_mode(DispatchMode::force(kernel, "1.0.0"))
                .dispatch_trace_limit(8)
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            runtime.enter(|| {
                let left = half(&[0.1, -0.0, 1.0, -3.0, 4.0, 9.0], &[2, 3], dtype);
                let packed = half(&[3.0; 6], &[2, 3], dtype);
                let row = half(&[3.0; 3], &[3], dtype);
                let scalar = half(&[3.0], &[1], dtype);

                for (left, right) in [
                    (left.clone(), packed.clone()),
                    (left.clone(), row),
                    (left.clone(), scalar),
                    (
                        left.transpose(0, 1).unwrap(),
                        packed.transpose(0, 1).unwrap(),
                    ),
                ] {
                    // Compute the F32 control on its own runtime, where the half force is absent.
                    let expected = reference.enter(|| {
                        let first = half(&crate::common::f32_values(&left), left.shape(), dtype);
                        let second = half(&crate::common::f32_values(&right), right.shape(), dtype);
                        bits(&staged(&first, &second, dtype))
                    });

                    runtime.clear_selected_paths();
                    assert_eq!(bits(&left.div(&right).unwrap()), expected);

                    let paths = runtime.selected_paths();
                    assert_eq!(paths.len(), 1);
                    assert_eq!(paths[0].configuration().name(), "strided-direct-serial");
                    assert_eq!(paths[0].isa(), IsaLane::Scalar);
                    assert_eq!(paths[0].workers(), 1);
                }
            });
        }
    }
}

#[test]
fn automatic_half_div_preserves_the_incumbent_under_cpu_feature_masks() {
    for features in [CpuFeatures::NONE, CpuFeatures::ALL] {
        let runtime = Runtime::builder()
            .cpu_features(features)
            .dispatch_trace_limit(8)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            for dtype in HALVES {
                let left = half(&[6.0; 65], &[65], dtype);
                let right = half(&[3.0; 65], &[65], dtype);
                left.eval().unwrap();
                right.eval().unwrap();

                runtime.clear_selected_paths();
                let actual = left.div(&right).unwrap();
                assert_eq!(crate::common::f32_values(&actual), vec![2.0; 65]);

                let paths: Vec<_> = runtime
                    .selected_paths()
                    .into_iter()
                    .filter(|path| path.name.starts_with("div_cpu_"))
                    .collect();
                assert_eq!(paths.len(), 1);
                assert_eq!(paths[0].configuration().name(), "strided-direct-serial");
                assert_eq!(paths[0].isa(), IsaLane::Scalar);
                assert_eq!(paths[0].workers(), 1);
            }
        });
    }
}

#[test]
fn packed_half_schedule_declines_broadcast_and_nonpacked_layouts() {
    for dtype in HALVES {
        for (kernel, _) in tiers() {
            let runtime = runtime(kernel, "half-packed-serial-scalar-cleanup", 1);
            runtime.enter(|| {
                let left = half(&[6.0; 6], &[2, 3], dtype);
                let right = half(&[3.0; 6], &[2, 3], dtype);
                let row = half(&[3.0; 3], &[3], dtype);
                let scalar = half(&[3.0], &[1], dtype);

                for (left, right) in [
                    (left.clone(), row),
                    (left.clone(), scalar.clone()),
                    (left.clone(), scalar.expand(&[2, 3]).unwrap()),
                    (
                        left.transpose(0, 1).unwrap(),
                        right.transpose(0, 1).unwrap(),
                    ),
                ] {
                    let result = left
                        .div(&right)
                        .and_then(|output| output.eval().map(|_| ()));

                    assert!(
                        result.is_err(),
                        "{kernel} accepted a nonpacked half schedule"
                    );
                }
            });
        }
    }
}
