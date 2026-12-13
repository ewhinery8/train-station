//! Legal byte-offset views exercise local reads, native fallback, and VJP seeds.

#[cfg(feature = "parallel")]
use crate::ErrorKind;
use crate::kernel::DispatchMode;
#[cfg(feature = "parallel")]
use crate::ops::shared::tests::test_support::team_limit;
use crate::ops::{
    fmod::tests::test_support::{assert_bits, encoded_view, encodings, observe},
    shared::simd::Isa,
};
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

fn samples(numel: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let left = [
        -31.75,
        -5.25,
        -0.5,
        -0.0,
        0.0,
        0.5,
        5.25,
        31.75,
        f32::MAX,
        -f32::MAX,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0123),
        f32::from_bits(0x7fa0_4567),
    ];
    let right = [
        0.3,
        -2.0,
        3.0,
        -5.0,
        5.0,
        3.0,
        -2.0,
        0.3,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        -f32::from_bits(3),
        f32::INFINITY,
        -f32::INFINITY,
        f32::MAX,
        3.0,
        -2.0,
        2.0,
        -3.0,
    ];
    let seed = [1.0, -1.5, 0.25, -0.0, 0.0, -2.0, 0.5, 3.25];

    (
        (0..numel).map(|index| left[index % left.len()]).collect(),
        (0..numel).map(|index| right[index % right.len()]).collect(),
        (0..numel).map(|index| seed[index % seed.len()]).collect(),
    )
}

fn forward_kernels() -> Vec<&'static str> {
    let mut kernels = vec!["fmod_cpu_scalar"];

    for (isa, name) in [
        (Isa::Sse, "fmod_cpu_sse"),
        (Isa::Avx2, "fmod_cpu_avx2"),
        (Isa::Avx512, "fmod_cpu_avx512"),
    ] {
        if isa.host_available() {
            kernels.push(name);
        }
    }

    kernels
}

fn revision(kernel: &str) -> &str {
    match kernel {
        "fmod_cotangent_cpu_scalar" => "1.0.0",
        "fmod_cpu_scalar" => "1.0.0",
        _ => "1.0.0",
    }
}

fn forced(kernel: &str, schedule: (&str, u32)) -> Runtime {
    Runtime::builder()
        .cpu_features(crate::runtime::CpuFeatures::ALL)
        .dispatch_trace_limit(8)
        .dispatch_mode(DispatchMode::force_schedule(
            (kernel, revision(kernel)),
            schedule,
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn kernel_only(kernel: &str) -> Runtime {
    Runtime::builder()
        .cpu_features(crate::runtime::CpuFeatures::ALL)
        .dispatch_mode(DispatchMode::force(kernel, revision(kernel)))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn offset_triples() -> impl Iterator<Item = (usize, usize, usize)> {
    std::iter::once((0, 0, 0))
        .chain((1..=3).flat_map(|offset| [(offset, 0, 0), (0, offset, 0), (0, 0, offset)]))
        .chain(std::iter::once((1, 2, 3)))
}

#[cfg(feature = "parallel")]
fn team_numel(kernel: &str, workers: u32) -> usize {
    if workers == 4 && kernel != "fmod_cotangent_cpu_scalar" {
        32769
    } else {
        16385
    }
}

fn check_forward(left: &Tensor, right: &Tensor) {
    let output = left.fmod(right).unwrap();
    let dividends = observe(&left.expand(output.shape()).unwrap());
    let divisors = observe(&right.expand(output.shape()).unwrap());

    let expected: Vec<_> = dividends
        .iter()
        .zip(&divisors)
        .map(|(left, right)| left % right)
        .collect();

    assert_bits(&output.to_vec::<f32>().unwrap(), &expected);
}

fn cotangent_expected(seed: &Tensor, left: &Tensor, right: &Tensor) -> Vec<f32> {
    observe(seed)
        .iter()
        .zip(observe(left))
        .zip(observe(right))
        .map(|((seed, left), right)| (-seed) * (left / right).trunc())
        .collect()
}

fn check_cotangent(seed: &Tensor, left: &Tensor, right: &Tensor) {
    let expected = cotangent_expected(seed, left, right);
    let output = super::super::quotient::divisor_cotangent(seed, left, right).unwrap();
    assert_bits(&output.to_vec::<f32>().unwrap(), &expected);
}

#[test]
fn independently_offset_packed_inputs_preserve_full_groups_and_tails() {
    for kernel in forward_kernels() {
        let runtime = forced(kernel, ("serial-scalar-cleanup", 1));

        runtime.enter(|| {
            for numel in [
                0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 1023, 1024, 1025, 8191, 8192, 8193,
            ] {
                let (left, right, _) = samples(numel);

                for (left_offset, right_offset) in [
                    (0, 0),
                    (1, 0),
                    (2, 0),
                    (3, 0),
                    (0, 1),
                    (0, 2),
                    (0, 3),
                    (1, 2),
                    (3, 1),
                ] {
                    let left_view = encoded_view(&left, (&[numel], &[4]), left_offset);
                    let right_view = encoded_view(&right, (&[numel], &[4]), right_offset);
                    assert_eq!(encodings(&observe(&left_view)), encodings(&left));
                    assert_eq!(encodings(&observe(&right_view)), encodings(&right));
                    check_forward(&left_view, &right_view);
                }
            }
        });

        assert!(
            runtime
                .selected_paths()
                .iter()
                .all(|path| path.name == kernel)
        );
    }
}

#[test]
#[cfg(feature = "parallel")]
fn offset_teams_preserve_forward_and_independent_cotangent_operands() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_FMOD_OFFSET_TEAMS",
        "ops::fmod::tests::offset::offset_teams_preserve_forward_and_independent_cotangent_operands",
    ) {
        return;
    }

    let limit = team_limit();
    for (configuration, workers) in [("team2-scalar-cleanup", 2), ("team4-scalar-cleanup", 4)]
        .into_iter()
        .filter(|&(_, workers)| workers <= limit)
    {
        for kernel in forward_kernels()
            .into_iter()
            .chain(["fmod_cotangent_cpu_scalar"])
        {
            let numel = team_numel(kernel, workers);
            let runtime = forced(kernel, (configuration, workers));

            runtime.enter(|| {
                let (left, right, seed) = samples(numel);

                for (seed_offset, left_offset, right_offset) in offset_triples() {
                    let left = encoded_view(&left, (&[numel], &[4]), left_offset);
                    let right = encoded_view(&right, (&[numel], &[4]), right_offset);
                    let seed = encoded_view(&seed, (&[numel], &[4]), seed_offset);

                    if kernel == "fmod_cotangent_cpu_scalar" {
                        check_cotangent(&seed, &left, &right);
                    } else {
                        check_forward(&left, &right);
                    }
                }
            });

            if workers == 2 && kernel != "fmod_cotangent_cpu_scalar" {
                let rejected = forced(kernel, ("team4-scalar-cleanup", 4));
                rejected.enter(|| {
                    let (left, right, _) = samples(16385);
                    let output = encoded_view(&left, (&[16385], &[4]), 1)
                        .fmod(&encoded_view(&right, (&[16385], &[4]), 2))
                        .unwrap();

                    assert_eq!(
                        output.to_vec::<f32>().unwrap_err().kind(),
                        ErrorKind::Catalog
                    );
                });
            }

            let paths = runtime.selected_paths();
            assert!(!paths.is_empty());

            for path in paths {
                assert_eq!(path.name, kernel);
                assert_eq!(path.workers(), workers);
                assert_eq!(path.configuration().name(), configuration);
            }
        }
    }
}

#[test]
fn offset_general_layouts_and_broadcasts_follow_logical_order() {
    for kernel in forward_kernels() {
        let runtime = kernel_only(kernel);
        runtime.enter(|| {
            for (shape, strides, offset) in [
                (vec![3, 9], vec![4, 12], 1),
                (vec![17], vec![8], 2),
                (vec![17], vec![-4], 67),
                (
                    vec![1, 1, 1, 1, 1, 1, 1, 3, 9],
                    vec![0, 0, 0, 0, 0, 0, 0, 4, 12],
                    3,
                ),
            ] {
                let numel = shape.iter().product();
                let (left, right, _) = samples(numel);
                let left = encoded_view(&left, (&shape, &strides), offset);
                let right = encoded_view(&right, (&[numel], &[4]), 2)
                    .reshape(&shape)
                    .unwrap();

                check_forward(&left, &right);
            }

            let (left_values, right, _) = samples(27);
            let left = encoded_view(&left_values, (&[3, 9], &[36, 4]), 1);
            let row = encoded_view(&right[..9], (&[1, 9], &[36, 4]), 2);
            check_forward(&left, &row);

            let splat = encoded_view(&[-3.0], (&[1], &[4]), 3);
            check_forward(&left, &splat);

            let columns = encoded_view(&left_values[..3], (&[3, 1], &[4, 4]), 3);
            check_forward(&columns, &row);
        });
    }
}

#[test]
fn offset_cotangent_reads_seed_dividend_and_divisor_independently() {
    let runtime = kernel_only("fmod_cotangent_cpu_scalar");

    runtime.enter(|| {
        for numel in [0, 1, 7, 8, 9, 16, 17, 1023, 1024, 1025] {
            let (left, right, seed) = samples(numel);

            for (seed_offset, left_offset, right_offset) in offset_triples() {
                check_cotangent(
                    &encoded_view(&seed, (&[numel], &[4]), seed_offset),
                    &encoded_view(&left, (&[numel], &[4]), left_offset),
                    &encoded_view(&right, (&[numel], &[4]), right_offset),
                );
            }
        }

        let (left, right, seed) = samples(27);
        let shape = [3, 9];
        let left = encoded_view(&left, (&shape, &[4, 12]), 1);
        let right = encoded_view(&right[..9], (&[1, 9], &[36, 4]), 2)
            .expand(&shape)
            .unwrap();
        let seed = encoded_view(&seed, (&shape, &[72, 8]), 3);

        check_cotangent(&seed, &left, &right);

        for (shape, strides, offset) in [
            (vec![17], vec![-4], 67),
            (
                vec![1, 1, 1, 1, 1, 1, 1, 3, 9],
                vec![0, 0, 0, 0, 0, 0, 0, 4, 12],
                1,
            ),
        ] {
            let numel = shape.iter().product();
            let (left, right, seed) = samples(numel);

            check_cotangent(
                &encoded_view(&seed, (&shape, &strides), offset + 2),
                &encoded_view(&left, (&shape, &strides), offset),
                &encoded_view(&right, (&shape, &strides), offset + 1),
            );
        }

        let right = encoded_view(&[3.0], (&[1], &[4]), 1)
            .expand(&shape)
            .unwrap();
        check_cotangent(&seed, &left, &right);
    });
}

#[test]
fn actual_backward_preserves_offset_saved_leaves_and_varied_seed() {
    for kernel in forward_kernels() {
        let runtime = kernel_only(kernel);
        runtime.enter(|| {
            for (shape, strides) in [(vec![17], vec![4]), (vec![3, 9], vec![4, 12])] {
                let numel = shape.iter().product();
                let (left_values, right_values, seed_values) = samples(numel);

                for (seed_offset, left_offset, right_offset) in offset_triples() {
                    let left = encoded_view(&left_values, (&shape, &strides), left_offset)
                        .requires_grad(true)
                        .unwrap();
                    let right = encoded_view(&right_values, (&shape, &strides), right_offset)
                        .requires_grad(true)
                        .unwrap();
                    let seed = encoded_view(&seed_values, (&shape, &strides), seed_offset);

                    let expected = cotangent_expected(&seed, &left, &right);
                    let output = left.fmod(&right).unwrap();

                    output
                        .backward_with(BackwardOptions {
                            seed: Some(seed),
                            ..Default::default()
                        })
                        .unwrap();

                    assert_bits(&observe(&left.grad().unwrap()), &seed_values);
                    assert_bits(&observe(&right.grad().unwrap()), &expected);
                }
            }
        });
    }
}

/// A zero divisor of either sign is no failure: `fmod(x, 0)` is NaN, the divisor cotangent is
/// `-g * trunc(x / 0)`, and an in-place update publishes the same values as the out-of-place one.
#[test]
fn late_offset_zero_divisors_are_ieee_and_inplace_succeeds() {
    for kernel in forward_kernels() {
        let runtime = forced(kernel, ("serial-scalar-cleanup", 1));
        runtime.enter(|| {
            for numel in [8, 9, 16, 17, 1025] {
                let (left_values, mut right_values, _) = samples(numel);

                for zero in [0.0, -0.0] {
                    right_values[numel - 1] = zero;

                    let mut left = encoded_view(&left_values, (&[numel], &[4]), 1);
                    let right = encoded_view(&right_values, (&[numel], &[4]), 3);
                    check_forward(&left, &right);

                    let out = left.fmod(&right).unwrap().to_vec::<f32>().unwrap();
                    assert!(out[numel - 1].is_nan());

                    left.fmod_(&right).unwrap();
                    assert_bits(&observe(&left), &out);
                }
            }
        });
    }

    let (left_values, mut right_values, seed_values) = samples(27);

    for zero in [0.0, -0.0] {
        right_values[26] = zero;
        let left = encoded_view(&left_values, (&[3, 9], &[4, 12]), 1);
        let right = encoded_view(&right_values, (&[3, 9], &[72, 8]), 2);
        let seed = encoded_view(&seed_values, (&[3, 9], &[4, 12]), 3);

        check_forward(&left, &right);
        check_cotangent(&seed, &left, &right);
    }
}

#[test]
#[cfg(feature = "parallel")]
fn late_offset_team_and_cotangent_zero_divisors_are_ieee() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_FMOD_OFFSET_ERRORS",
        "ops::fmod::tests::offset::late_offset_team_and_cotangent_zero_divisors_are_ieee",
    ) {
        return;
    }

    let limit = team_limit();
    for (configuration, workers) in [
        ("serial-scalar-cleanup", 1),
        ("team2-scalar-cleanup", 2),
        ("team4-scalar-cleanup", 4),
    ]
    .into_iter()
    .filter(|&(_, workers)| workers <= limit)
    {
        for kernel in forward_kernels()
            .into_iter()
            .chain(["fmod_cotangent_cpu_scalar"])
        {
            let runtime = forced(kernel, (configuration, workers));

            runtime.enter(|| {
                for numel in if workers == 1 {
                    vec![8, 9, 16, 17]
                } else {
                    vec![team_numel(kernel, workers)]
                } {
                    let (left_values, mut right_values, seed_values) = samples(numel);

                    for zero in [0.0, -0.0] {
                        right_values[numel - 1] = zero;

                        let left = encoded_view(&left_values, (&[numel], &[4]), 1);
                        let right = encoded_view(&right_values, (&[numel], &[4]), 2);
                        let seed = encoded_view(&seed_values, (&[numel], &[4]), 3);

                        if kernel == "fmod_cotangent_cpu_scalar" {
                            check_cotangent(&seed, &left, &right);
                        } else {
                            check_forward(&left, &right);
                        }
                    }
                }
            });
        }
    }
}

#[test]
fn empty_offset_views_never_inspect_zero_divisors() {
    for kernel in forward_kernels() {
        let runtime = kernel_only(kernel);
        runtime.enter(|| {
            let left = encoded_view(&[], (&[0, 3], &[12, 4]), 1);
            let right = encoded_view(&[0.0, -0.0, 0.0], (&[1, 3], &[12, 4]), 3);

            let output = left.fmod(&right).unwrap();

            assert_eq!(output.shape(), &[0, 3]);
            assert!(output.to_vec::<f32>().unwrap().is_empty());
        });
    }

    let runtime = kernel_only("fmod_cotangent_cpu_scalar");
    runtime.enter(|| {
        let empty = encoded_view(&[], (&[0], &[4]), 1);
        let output = super::super::quotient::divisor_cotangent(&empty, &empty, &empty).unwrap();

        assert!(output.to_vec::<f32>().unwrap().is_empty());
    });
}
