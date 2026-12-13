//! Exact scalar-bound conversion and open sides in the force-only SIMD candidates.

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

#[test]
fn integer_clamp_candidates_keep_exact_bounds_open_sides_teams_and_tails() {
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
                    (format!("clamp_int_cpu_{suffix}"), "1.0.0"),
                    (schedule, workers),
                ))
                .build()
                .unwrap();
            runtime.enter(|| {
                macro_rules! check {
                    ($($element:ty),*) => {$(
                        let pattern = [<$element>::MIN, <$element>::MAX, 1, 2];
                        let lengths: Vec<_> = if workers == 1 { vec![0, 1, 15, 16, 17, 31, 32, 33, 131_073] }
                            else { vec![131_073, 131_105] };
                        for length in lengths {
                            let values: Vec<$element> = pattern.into_iter().cycle().take(length).collect();
                            let input = Tensor::from_slice(&values).unwrap();
                            for mode in 0..4 {
                                let output = match mode {
                                    0 => input.clamp(1i64, 2i64),
                                    1 => input.clamp_min(1i64),
                                    2 => input.clamp_max(2i64),
                                    _ => input.clamp(2i64, 1i64),
                                }.unwrap();
                                let expected: Vec<_> = values.iter().map(|&value| match mode {
                                    0 => value.clamp(1, 2),
                                    1 => value.max(1),
                                    2 => value.min(2),
                                    _ => 1,
                                }).collect();
                                assert_eq!(output.to_vec::<$element>().unwrap(), expected,
                                    "{}, {suffix}, team {workers}, length {length}, mode {mode}", stringify!($element));
                            }
                        }
                    )*};
                }
                check!(i8, u8, i16, u16, i32, u32, i64, u64);
            });
        }
    }
}
