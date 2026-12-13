//! Bit equality for the portable incumbent and force-only integer candidates.

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

use crate::{Functional, cases, tensor, widened};

#[test]
fn integer_unary_candidates_match_portable_tables_with_teams_and_tails() {
    let probe = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let limit = probe.cpu_executor().client_worker_limit(probe.cpu_client());
    let cores = probe
        .cpu_executor()
        .hardware()
        .physical_core_count()
        .map_or(limit, |count| count as usize);
    let host = CpuFeatures::detect();
    for operation in ["abs", "neg", "sign", "square", "relu"] {
        for (suffix, available) in [
            ("portable", true),
            ("sse", host.sse2()),
            ("avx2", host.avx2() && host.fma()),
        ] {
            if !available || (suffix != "portable" && !cfg!(target_arch = "x86_64")) {
                continue;
            }
            for workers in [1, 2, 4] {
                if workers as usize > limit.min(cores) {
                    continue;
                }
                let schedule = match workers {
                    1 => "serial-scalar-cleanup",
                    2 => "team2-scalar-cleanup",
                    _ => "team4-scalar-cleanup",
                };
                let runtime = Runtime::builder()
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .fusion(false)
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                    .dispatch_mode(DispatchMode::force_schedule(
                        (format!("{operation}_int_cpu_{suffix}"), "1.0.0"),
                        (schedule, workers),
                    ))
                    .build()
                    .unwrap();
                runtime.enter(|| {
                    for case in cases() {
                        // Bool square promotes to I64 and Bool relu/abs/neg are refused.
                        if case.name == "bool" {
                            continue;
                        }
                        let (apply, expected): (Functional, Vec<i64>) = if operation == "relu" {
                            (
                                Tensor::relu,
                                case.values.iter().map(|&value| value.max(0)).collect(),
                            )
                        } else {
                            let row = case.rows.iter().find(|row| row.name == operation).unwrap();
                            (row.apply, row.value.unwrap().to_vec())
                        };
                        let lengths: Vec<_> = if workers == 1 {
                            (0..=33).chain([131_073, 131_105]).collect()
                        } else {
                            vec![131_073, 131_105]
                        };
                        for length in lengths {
                            let values: Vec<_> =
                                case.values.iter().copied().cycle().take(length).collect();
                            let wanted: Vec<_> =
                                expected.iter().copied().cycle().take(length).collect();
                            let input = tensor(case.dtype, &values, &[length]);
                            assert_eq!(
                                widened(&apply(&input).unwrap()),
                                wanted,
                                "{operation}, {}, {suffix}, team {workers}, length {length}",
                                case.name
                            );
                        }
                    }
                });
            }
        }
    }
}

#[test]
fn integer_unary_candidates_preserve_defaults_and_obey_runtime_feature_masks() {
    use train_station::ErrorKind;

    for (operation, apply) in [
        ("abs", Tensor::abs as Functional),
        ("neg", Tensor::neg),
        ("sign", Tensor::sign),
        ("square", Tensor::square),
        ("relu", Tensor::relu),
    ] {
        let runtime = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .fusion(false)
            .dispatch_trace_limit(8)
            .build()
            .unwrap();
        runtime.enter(|| {
            let input = Tensor::from_iter((-4096..4096).cycle().take(131_073), &[131_073]).unwrap();
            apply(&input).unwrap().to_vec::<i32>().unwrap();
            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.name == format!("{operation}_int_cpu_portable"))
            );
            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .all(|path| !path.name.ends_with("_int_cpu_avx2")
                        && !path.name.ends_with("_int_cpu_sse"))
            );
        });
        for suffix in ["sse", "avx2"] {
            let masked = Runtime::builder()
                .install(BuiltinCpuProvider)
                .unwrap()
                .fusion(false)
                .cpu_features(CpuFeatures::NONE)
                .dispatch_mode(DispatchMode::force_schedule(
                    (format!("{operation}_int_cpu_{suffix}"), "1.0.0"),
                    ("serial-scalar-cleanup", 1),
                ))
                .build()
                .unwrap();
            masked.enter(|| {
                let input = Tensor::from_slice(&[i32::MIN, -1, 0, i32::MAX]).unwrap();
                let result = apply(&input).and_then(|output| output.to_vec::<i32>());
                assert_eq!(result.unwrap_err().kind(), ErrorKind::Catalog);
            });
        }
    }
}
