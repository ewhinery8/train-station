//! Forced-tier arithmetic, GEMM, reduction and encoding checks for the half dtypes.

use train_station::kernel::DispatchMode;
use train_station::{Bf16, BuiltinCpuProvider, F16, Runtime, Tensor};

use crate::support::{bits, half, tiers};

#[test]
fn half_forced_arithmetic_edges_and_gemm_schedules_are_bitwise_invariant() {
    let probe = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let limit = probe.cpu_executor().client_worker_limit(probe.cpu_client());

    for brain in [false, true] {
        let source: Vec<_> = (0..69)
            .map(|index| (index as f32 - 33.0) * 0.03125)
            .collect();

        for length in [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 67] {
            let expected = bits(
                &half(&source[1..length + 1], &[length], brain)
                    .square()
                    .unwrap(),
                brain,
            );

            for tier in tiers() {
                let name = format!("square_cpu_{tier}");
                let runtime = Runtime::builder()
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .dispatch_mode(DispatchMode::force(&name, "1.0.0"))
                    .build()
                    .unwrap();
                let actual = runtime.enter(|| {
                    let input = half(&source, &[69], brain)
                        .slice(0, train_station::SliceRange::new(1, length + 1))
                        .unwrap();
                    bits(&input.square().unwrap(), brain)
                });
                assert_eq!(actual, expected, "{tier}/{length}/offset=1");
            }
        }

        let left: Vec<_> = (0..7 * 65)
            .map(|index| ((index % 17) as f32 - 8.0) * 0.125)
            .collect();
        let right: Vec<_> = (0..65 * 19)
            .map(|index| ((index % 13) as f32 - 6.0) * 0.125)
            .collect();

        let expected = bits(
            &half(&left, &[7, 65], brain)
                .matmul(&half(&right, &[65, 19], brain))
                .unwrap(),
            brain,
        );

        for tier in tiers() {
            for (workers, schedule) in [
                (1, "serial-half-f32-tile"),
                (2, "team2-half-f32-tile"),
                (4, "team4-half-f32-tile"),
            ] {
                if workers > limit {
                    continue;
                }
                let kernel = format!("matmul_cpu_{tier}");
                let runtime = Runtime::builder()
                    .dispatch_trace_limit(8)
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .dispatch_mode(DispatchMode::force_schedule(
                        (&kernel, "1.0.0"),
                        (schedule, workers as u32),
                    ))
                    .build()
                    .unwrap();

                let actual = runtime.enter(|| {
                    bits(
                        &half(&left, &[7, 65], brain)
                            .matmul(&half(&right, &[65, 19], brain))
                            .unwrap(),
                        brain,
                    )
                });

                assert_eq!(actual, expected, "{tier}/{schedule}");
                assert!(
                    runtime
                        .selected_paths()
                        .iter()
                        .any(|path| path.configuration().name() == schedule
                            && path.workers() == workers as u32)
                );
            }
        }
    }
}

#[test]
fn half_forced_reduction_teams_keep_f32_w64_blocks() {
    let probe = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let limit = probe.cpu_executor().client_worker_limit(probe.cpu_client());
    let source: Vec<_> = (0..131075)
        .map(|index| ((index % 17) as f32 - 8.0) * 0.125)
        .collect();
    let expected = Tensor::from_slice(&source)
        .unwrap()
        .sum()
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0];

    // Complete 17-element periods cancel; the five-element tail sums to -3.75 exactly.
    assert_eq!(expected, -3.75);

    let mut checked = 0;
    for brain in [false, true] {
        // The result is one rounding of the canonical F32 total to the source half.
        let expected = if brain {
            Bf16::from_f32(expected).0
        } else {
            F16::from_f32(expected).0
        };

        for (workers, schedule) in [
            (1, "serial-reduction-tree"),
            (2, "team2-reduction-tree"),
            (4, "team4-reduction-tree"),
        ] {
            if workers > limit {
                continue;
            }

            for tier in tiers() {
                let name = format!("sum_cpu_{tier}");
                let runtime = Runtime::builder()
                    .dispatch_trace_limit(8)
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .dispatch_mode(DispatchMode::force_schedule(
                        (&name, "1.0.0"),
                        (schedule, workers as u32),
                    ))
                    .build()
                    .unwrap();

                let actual = runtime.enter(|| {
                    let input = half(&source, &[131075], brain);
                    let output = input.sum().unwrap();
                    assert_eq!(output.dtype(), input.dtype());
                    bits(&output, brain)[0]
                });

                assert_eq!(actual, expected, "{tier}/{schedule}");
                let paths = runtime.selected_paths();
                assert_eq!(paths.len(), 1);
                assert_eq!(paths[0].name, name);
                assert_eq!(paths[0].configuration().name(), schedule);
                assert_eq!(paths[0].workers(), workers as u32);
                assert_eq!(paths[0].isa(), train_station::kernel::IsaLane::Scalar);
                checked += 1;
            }
        }
    }

    assert!(checked > 0);
}

#[test]
fn half_matmul_reads_live_transposed_reversed_and_offset_views() {
    use train_station::{BF16_DTYPE, F16_DTYPE, F32_DTYPE, IndexSpec, SliceRange};

    for brain in [false, true] {
        let left: Vec<_> = (0..65 * 7)
            .map(|index| ((index % 19) as f32 - 9.0) * 0.125)
            .collect();
        let right: Vec<_> = (0..19 * 65)
            .map(|index| ((index % 11) as f32 - 5.0) * 0.125)
            .collect();

        let left = half(&left, &[65, 7], brain).transpose(0, 1).unwrap();
        let right = half(&right, &[19, 65], brain).transpose(0, 1).unwrap();

        let reverse = IndexSpec::Slice {
            start: None,
            end: None,
            step: -1,
        };

        let left = left
            .index(&[
                IndexSpec::Slice {
                    start: None,
                    end: None,
                    step: 1,
                },
                reverse,
            ])
            .unwrap();
        let right = right.index(&[reverse]).unwrap();
        let left = left.slice(0, SliceRange::new(1, 7)).unwrap();
        let right = right.slice(1, SliceRange::new(1, 19)).unwrap();

        let expected = left
            .cast(&F32_DTYPE)
            .unwrap()
            .matmul(&right.cast(&F32_DTYPE).unwrap())
            .unwrap()
            .cast(if brain { &BF16_DTYPE } else { &F16_DTYPE })
            .unwrap();

        assert_eq!(
            bits(&left.matmul(&right).unwrap(), brain),
            bits(&expected, brain)
        );
    }
}

fn decoded(bits: u16, fraction: u32, bias: i32) -> f64 {
    let exponent = (bits & 0x7fff) >> fraction;
    let mantissa = bits & ((1 << fraction) - 1);
    let maximum = if fraction == 10 { 31 } else { 255 };

    let magnitude = if exponent == maximum {
        if mantissa == 0 {
            f64::INFINITY
        } else {
            f64::NAN
        }
    } else if exponent == 0 {
        f64::from(mantissa) * 2f64.powi(1 - bias - fraction as i32)
    } else {
        (1.0 + f64::from(mantissa) / 2f64.powi(fraction as i32))
            * 2f64.powi(i32::from(exponent) - bias)
    };

    if bits & 0x8000 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

#[test]
fn exhaustive_encodings_and_direct_f64_midpoints() {
    for (fraction, bias, decode, encode) in [
        (
            10,
            15,
            (|bits| F16(bits).to_f32()) as fn(u16) -> f32,
            (|value| F16::from_f64(value).0) as fn(f64) -> u16,
        ),
        (
            7,
            127,
            (|bits| Bf16(bits).to_f32()) as fn(u16) -> f32,
            (|value| Bf16::from_f64(value).0) as fn(f64) -> u16,
        ),
    ] {
        for bits in 0..=u16::MAX {
            let expected = decoded(bits, fraction, bias);
            let actual = decode(bits);
            if expected.is_nan() {
                assert!(actual.is_nan());
                assert!(decode(encode(expected)).is_nan());
            } else {
                assert_eq!(
                    f64::from(actual).to_bits(),
                    expected.to_bits(),
                    "{bits:04x}"
                );
                assert_eq!(encode(expected), bits);
            }
        }

        let infinity = if fraction == 10 { 0x7c00 } else { 0x7f80 };
        for bits in 0..infinity - 1 {
            let midpoint =
                (decoded(bits, fraction, bias) + decoded(bits + 1, fraction, bias)) * 0.5;
            let even = bits + (bits & 1);
            assert_eq!(encode(midpoint), even);
            assert_eq!(encode(f64::from_bits(midpoint.to_bits() - 1)), bits);
            assert_eq!(encode(f64::from_bits(midpoint.to_bits() + 1)), bits + 1);
            assert_eq!(encode(-midpoint), even | 0x8000);
        }

        let max = decoded(infinity - 1, fraction, bias);
        let previous = decoded(infinity - 2, fraction, bias);
        let midpoint = max + (max - previous) * 0.5;
        assert_eq!(encode(midpoint), infinity);
        assert_eq!(encode(f64::from_bits(midpoint.to_bits() - 1)), infinity - 1);
    }
}

fn seeded_matmul(brain: bool) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let left: Vec<_> = (0..7 * 65)
        .map(|index| ((index % 17) as f32 - 8.0) * 0.125)
        .collect();
    let right: Vec<_> = (0..65 * 19)
        .map(|index| ((index % 13) as f32 - 6.0) * 0.125)
        .collect();

    let left = half(&left, &[7, 65], brain).requires_grad(true).unwrap();
    let right = half(&right, &[65, 19], brain).requires_grad(true).unwrap();
    let output = left.matmul(&right).unwrap();

    let seed: Vec<_> = (0..7 * 19)
        .map(|index| ((index % 7) as f32 - 3.0) * 0.25)
        .collect();

    output
        .backward_with(
            train_station::BackwardOptions::new()
                .with_seed(half(&seed, &[7, 19], brain))
                .with_retain(false),
        )
        .unwrap();

    (
        bits(&output, brain),
        bits(&left.grad().unwrap(), brain),
        bits(&right.grad().unwrap(), brain),
    )
}

#[test]
fn half_seeded_matmul_vjps_are_bitwise_invariant_across_available_isas_and_teams() {
    let probe = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let limit = probe.cpu_executor().client_worker_limit(probe.cpu_client());

    for brain in [false, true] {
        let expected = seeded_matmul(brain);
        let expected_batch = crate::batch_gradients::seeded_matmuls(brain);

        for tier in tiers() {
            for (workers, schedule) in [
                (1, "serial-half-f32-tile"),
                (2, "team2-half-f32-tile"),
                (4, "team4-half-f32-tile"),
            ] {
                if workers > limit {
                    continue;
                }

                let kernel = format!("matmul_cpu_{tier}");
                let runtime = Runtime::builder()
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .dispatch_trace_limit(16)
                    .dispatch_mode(DispatchMode::force_schedule(
                        (&kernel, "1.0.0"),
                        (schedule, workers as u32),
                    ))
                    .build()
                    .unwrap();

                assert_eq!(
                    runtime.enter(|| seeded_matmul(brain)),
                    expected,
                    "{tier}/{schedule}"
                );
                assert!(
                    runtime
                        .selected_paths()
                        .iter()
                        .filter(|path| path.name.starts_with("matmul"))
                        .count()
                        >= 3
                );
                assert!(
                    runtime
                        .selected_paths()
                        .iter()
                        .filter(|path| path.name.starts_with("matmul"))
                        .all(|path| path.workers() == workers as u32)
                );

                assert_eq!(
                    runtime.enter(|| crate::batch_gradients::seeded_matmuls(brain)),
                    expected_batch,
                    "batch reduction: {tier}/{schedule}"
                );
            }
        }
    }
}
