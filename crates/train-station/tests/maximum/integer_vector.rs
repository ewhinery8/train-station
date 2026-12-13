//! Integer extrema candidates retain native ordering across widths and worker tails.

use std::fmt::Debug;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{Bool, BuiltinCpuProvider, Element, Runtime, SliceRange, Tensor};

#[test]
fn integer_extrema_candidates_match_portable_for_all_widths_teams_and_tails() {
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
    for operation in ["maximum", "minimum"] {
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
                    macro_rules! check {
                        ($($element:ty),*) => {$(
                            packed::<$element>((operation, workers), [<$element>::MIN, <$element>::MAX, 1],
                                |left, right, minimum| if minimum { left.min(right) } else { left.max(right) });
                        )*};
                    }
                    check!(i8, u8, i16, u16, i32, u32, i64, u64);
                    packed((operation, workers), [Bool(0), Bool(1), Bool(1)],
                        |left, right, minimum| Bool(if minimum { left.0.min(right.0) } else { left.0.max(right.0) }));
                });
            }
        }
    }
}

fn packed<E: Element + Eq + Debug>(
    (operation, workers): (&str, u32),
    values: [E; 3],
    choose: impl Fn(E, E, bool) -> E,
) {
    let lengths: Vec<_> = if workers == 1 {
        (0..=33).chain([131_073, 131_105]).collect()
    } else {
        vec![131_073, 131_105]
    };
    for length in lengths {
        let left: Vec<_> = values.into_iter().cycle().take(length + 1).collect();
        let right: Vec<_> = values.into_iter().rev().cycle().take(length).collect();
        let expected: Vec<_> = left[1..]
            .iter()
            .zip(&right)
            .map(|(&left, &right)| choose(left, right, operation == "minimum"))
            .collect();
        let left = Tensor::from_slice(&left)
            .unwrap()
            .slice(0, SliceRange::new(1, length + 1))
            .unwrap();
        let right = Tensor::from_slice(&right).unwrap();
        let output = if operation == "minimum" {
            left.minimum(&right)
        } else {
            left.maximum(&right)
        }
        .unwrap();
        assert_eq!(
            output.to_vec::<E>().unwrap(),
            expected,
            "{operation}, team {workers}, length {length}"
        );
    }
}

#[test]
fn integer_extrema_candidates_preserve_contiguous_inner_broadcast_and_strided_fallback() {
    let host = CpuFeatures::detect();
    for operation in ["maximum", "minimum"] {
        for (suffix, available) in [
            ("portable", true),
            ("sse", host.sse2()),
            ("avx2", host.avx2() && host.fma()),
        ] {
            if !available || (suffix != "portable" && !cfg!(target_arch = "x86_64")) {
                continue;
            }
            for strided in [false, true] {
                let schedule = if strided {
                    "strided-direct-serial"
                } else {
                    "serial-inner-scalar-cleanup"
                };
                let runtime = Runtime::builder()
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .fusion(false)
                    .dispatch_mode(DispatchMode::force_schedule(
                        (format!("{operation}_int_cpu_{suffix}"), "1.0.0"),
                        (schedule, 1),
                    ))
                    .build()
                    .unwrap();
                runtime.enter(|| {
                    let left =
                        Tensor::from_iter([u64::MAX, 1, u64::MAX - 1, 0, 7, 1 << 63], &[2, 3])
                            .unwrap();
                    let left = if strided {
                        left.transpose(0, 1).unwrap()
                    } else {
                        left
                    };
                    let right = Tensor::scalar(u64::MAX - 1).unwrap();
                    let expected: Vec<_> = left
                        .to_vec::<u64>()
                        .unwrap()
                        .into_iter()
                        .map(|value| {
                            if operation == "minimum" {
                                value.min(u64::MAX - 1)
                            } else {
                                value.max(u64::MAX - 1)
                            }
                        })
                        .collect();
                    let output = if operation == "minimum" {
                        left.minimum(&right)
                    } else {
                        left.maximum(&right)
                    }
                    .unwrap();
                    assert_eq!(output.to_vec::<u64>().unwrap(), expected);
                });
            }
        }
    }
}
