//! Complex unary A: branch cuts, extreme magnitudes and conjugate-Wirtinger seeds.

#[cfg(feature = "parallel")]
use crate::ops::shared::tests::test_support::team_limit;
use std::f64::consts::{LN_2, LN_10, PI};

use crate::kernel::DispatchMode;
use crate::runtime::{CpuExecutionOptions, CpuFeatures};
use crate::{
    BackwardOptions, BuiltinCpuProvider, C64, C128, F32_DTYPE, F64_DTYPE, Runtime, SliceRange,
    Tensor, TensorError,
};

type Unary = fn(&Tensor) -> Result<Tensor, TensorError>;

const OPERATIONS: [(&str, Unary); 12] = [
    ("neg", Tensor::neg),
    ("abs", Tensor::abs),
    ("sqrt", Tensor::sqrt),
    ("rsqrt", Tensor::rsqrt),
    ("reciprocal", Tensor::reciprocal),
    ("exp", Tensor::exp),
    ("exp2", Tensor::exp2),
    ("expm1", Tensor::expm1),
    ("log", Tensor::log),
    ("log2", Tensor::log2),
    ("log10", Tensor::log10),
    ("log1p", Tensor::log1p),
];

fn tensor(values: &[C128], narrow: bool) -> Tensor {
    if narrow {
        let values: Vec<_> = values
            .iter()
            .map(|value| C64::new(value.re as f32, value.im as f32))
            .collect();
        Tensor::from_slice(&values).unwrap()
    } else {
        Tensor::from_slice(values).unwrap()
    }
}

fn values(tensor: &Tensor, narrow: bool) -> Vec<C128> {
    if narrow {
        tensor
            .to_vec::<C64>()
            .unwrap()
            .iter()
            .map(|value| C128::new(f64::from(value.re), f64::from(value.im)))
            .collect()
    } else {
        tensor.to_vec::<C128>().unwrap()
    }
}

fn close(actual: f64, expected: f64, epsilon: f64) {
    let tolerance = 16.0 * epsilon * expected.abs().max(1.0);
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tolerance,
        "{actual:e} against {expected:e}, tolerance {tolerance:e}"
    );
}

#[test]
fn logarithms_keep_finite_values_when_the_modulus_overflows_or_is_subnormal() {
    // Exact equal-component powers have log modulus (exponent + 1/2) * ln(2).
    // MAX = 2^1024 * (1 - 2^-53), avoiding an overflowing modulus in the oracle.
    let points = [
        (f64::MAX, 1024.5 * LN_2 + (-f64::EPSILON / 2.0).ln_1p()),
        (f64::from_bits(1), -1073.5 * LN_2),
        (f64::from_bits(2), -1072.5 * LN_2),
        (f64::MIN_POSITIVE / 2.0, -1022.5 * LN_2),
    ];

    for (magnitude, expected_real) in points {
        for real_sign in [-1.0, 1.0] {
            for imaginary_sign in [-1.0, 1.0] {
                let input = C128::new(real_sign * magnitude, imaginary_sign * magnitude);
                let argument = imaginary_sign
                    * if real_sign < 0.0 {
                        3.0 * PI / 4.0
                    } else {
                        PI / 4.0
                    };

                for (apply, divisor) in [
                    (Tensor::log as Unary, 1.0),
                    (Tensor::log2, LN_2),
                    (Tensor::log10, LN_10),
                ] {
                    let output = apply(&Tensor::from_slice(&[input]).unwrap())
                        .unwrap()
                        .to_vec::<C128>()
                        .unwrap()[0];
                    close(output.re, expected_real / divisor, f64::EPSILON);
                    close(output.im, argument / divisor, f64::EPSILON);
                }

                if magnitude == f64::MAX {
                    let output = Tensor::from_slice(&[input])
                        .unwrap()
                        .log1p()
                        .unwrap()
                        .to_vec::<C128>()
                        .unwrap()[0];
                    close(output.re, expected_real, f64::EPSILON);
                    close(output.im, argument, f64::EPSILON);
                }
            }
        }
    }
}

#[test]
fn logarithm_and_root_branch_cuts_preserve_both_imaginary_zero_signs() {
    for narrow in [false, true] {
        for imaginary in [0.0f64, -0.0] {
            let input = tensor(&[C128::new(-4.0, imaginary)], narrow);
            let logarithm = values(&input.log().unwrap(), narrow)[0];
            let root = values(&input.sqrt().unwrap(), narrow)[0];
            let epsilon = if narrow {
                f64::from(f32::EPSILON)
            } else {
                f64::EPSILON
            };

            close(logarithm.re, 4.0f64.ln(), epsilon);
            close(logarithm.im, PI.copysign(imaginary), epsilon);
            assert_eq!(root.re.to_bits(), 0.0f64.to_bits());
            assert_eq!(root.im, 2.0f64.copysign(imaginary));

            let zero = tensor(&[C128::new(0.0, imaginary)], narrow);
            let logarithm = values(&zero.log().unwrap(), narrow)[0];
            assert_eq!(logarithm.re, f64::NEG_INFINITY);
            assert_eq!(logarithm.im.to_bits(), imaginary.to_bits());
        }
    }
}

/// Analytic derivatives at 3 + 4i; the root is exactly 2 + i and |z| is exactly 5.
fn derivative(name: &str) -> C128 {
    match name {
        "neg" => C128::new(-1.0, 0.0),
        "sqrt" => C128::new(0.2, -0.1),
        "rsqrt" => C128::new(-0.008, 0.044),
        "reciprocal" => C128::new(0.0112, 0.0384),
        "exp" | "expm1" => C128::new(3.0f64.exp() * 4.0f64.cos(), 3.0f64.exp() * 4.0f64.sin()),
        "exp2" => {
            let magnitude = LN_2 * (3.0 * LN_2).exp();
            C128::new(
                magnitude * (4.0 * LN_2).cos(),
                magnitude * (4.0 * LN_2).sin(),
            )
        }
        "log" => C128::new(0.12, -0.16),
        "log2" => C128::new(0.12 / LN_2, -0.16 / LN_2),
        "log10" => C128::new(0.12 / LN_10, -0.16 / LN_10),
        "log1p" => C128::new(0.125, -0.125),
        _ => unreachable!("abs uses a real seed"),
    }
}

#[test]
fn every_unary_a_gradient_uses_the_primal_width_and_conjugated_derivative() {
    let seeds = [
        C128::new(0.0, 2.0),
        C128::new(-0.75, 1.25),
        C128::new(1.5, -0.25),
    ];

    for narrow in [false, true] {
        let epsilon = if narrow {
            f64::from(f32::EPSILON)
        } else {
            f64::EPSILON
        };

        for (name, apply) in OPERATIONS {
            let input = tensor(&[C128::new(3.0, 4.0); 3], narrow)
                .requires_grad(true)
                .unwrap();
            let output = apply(&input).unwrap();

            let (seed, expected) = if name == "abs" {
                let seed = if narrow {
                    Tensor::from_slice(&[2.0f32, -0.5, 1.25]).unwrap()
                } else {
                    Tensor::from_slice(&[2.0f64, -0.5, 1.25]).unwrap()
                };
                let real_dtype = if narrow { &F32_DTYPE } else { &F64_DTYPE };
                assert_eq!(output.dtype().identity(), real_dtype.identity());
                (
                    seed,
                    [2.0, -0.5, 1.25].map(|seed| C128::new(seed * 0.6, seed * 0.8)),
                )
            } else {
                assert_eq!(output.dtype().identity(), input.dtype().identity());
                let slope = derivative(name);
                let expected = seeds.map(|seed| {
                    C128::new(
                        seed.re * slope.re + seed.im * slope.im,
                        seed.im * slope.re - seed.re * slope.im,
                    )
                });
                (tensor(&seeds, narrow), expected)
            };

            output
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap();

            let gradient = input.grad().unwrap();
            assert_eq!(
                gradient.dtype().identity(),
                input.dtype().identity(),
                "{name}"
            );

            for (actual, expected) in values(&gradient, narrow).iter().zip(expected) {
                close(actual.re, expected.re, epsilon);
                close(actual.im, expected.im, epsilon);
            }
        }
    }
}

fn bits(tensor: &Tensor, narrow: bool) -> Vec<u64> {
    if tensor.dtype().caps().complex {
        values(tensor, narrow)
            .iter()
            .flat_map(|value| [value.re.to_bits(), value.im.to_bits()])
            .collect()
    } else if narrow {
        tensor
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|&value| f64::from(value).to_bits())
            .collect()
    } else {
        tensor
            .to_vec::<f64>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect()
    }
}

fn evaluate(apply: Unary, narrow: bool, window: std::ops::Range<usize>) -> (Vec<u64>, Vec<u64>) {
    let count = window.len();
    let storage: Vec<_> = (0..window.end)
        .map(|index| {
            let pattern = [
                C128::new(3.0, 4.0),
                C128::new(-2.0, -0.0),
                C128::new(0.25, 0.5),
            ];
            pattern[index % pattern.len()]
        })
        .collect();

    let input = tensor(&storage, narrow)
        .slice(0, SliceRange::new(window.start, window.end))
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let output = apply(&input).unwrap();
    let output_bits = bits(&output, narrow);

    let seed = if output.dtype().caps().complex {
        let seeds: Vec<_> = (0..count)
            .map(|index| C128::new((index % 3) as f64 / 4.0, 0.5 - (index % 5) as f64 / 4.0))
            .collect();
        tensor(&seeds, narrow)
    } else if narrow {
        Tensor::from_slice(
            &(0..count)
                .map(|index| (index % 5) as f32 / 4.0)
                .collect::<Vec<_>>(),
        )
        .unwrap()
    } else {
        Tensor::from_slice(
            &(0..count)
                .map(|index| (index % 5) as f64 / 4.0)
                .collect::<Vec<_>>(),
        )
        .unwrap()
    };
    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    (output_bits, bits(&input.grad().unwrap(), narrow))
}

fn cpu_tiers() -> Vec<CpuFeatures> {
    let host = CpuFeatures::detect();
    let mut tiers = vec![CpuFeatures::none()];

    if host.sse2() {
        tiers.push(CpuFeatures::none().with_sse2(true));
    }

    if host.avx2() && host.fma() {
        tiers.push(
            CpuFeatures::none()
                .with_sse2(true)
                .with_avx2(true)
                .with_fma(true),
        );
    }

    tiers
}

#[test]
fn unary_a_scalar_bodies_are_invariant_under_cpu_tiers_offsets_and_tails() {
    for (name, apply) in OPERATIONS {
        let kernel = format!("{name}_complex_cpu");
        let runtimes: Vec<_> = cpu_tiers()
            .into_iter()
            .map(|features| {
                Runtime::builder()
                    .fusion(false)
                    .cpu_features(features)
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
                    .dispatch_mode(DispatchMode::force(&kernel, "1.0.0"))
                    .dispatch_trace_limit(16)
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap()
            })
            .collect();

        for narrow in [false, true] {
            for count in [0, 1, 3, 7, 8, 9, 17] {
                for offset in [0, 1, 3] {
                    let mut baseline = None;

                    for runtime in &runtimes {
                        runtime.clear_selected_paths();
                        let result =
                            runtime.enter(|| evaluate(apply, narrow, offset..offset + count));

                        if count != 0 {
                            assert!(
                                runtime
                                    .selected_paths()
                                    .iter()
                                    .any(|path| path.name == kernel)
                            );
                        }

                        if let Some(expected) = &baseline {
                            assert_eq!(&result, expected, "{name}/{narrow}/{count}/{offset}");
                        } else {
                            baseline = Some(result);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn unary_a_team_schedules_preserve_serial_forward_and_seeded_vjp_bits() {
    // Four workers need enough issued traffic to be admitted by the common team budget.
    let count = 131_077;

    for (name, apply) in OPERATIONS {
        let kernel = format!("{name}_complex_cpu");
        for narrow in [false, true] {
            let mut baseline = None;

            for workers in [1, 2, 4]
                .into_iter()
                .filter(|&workers| workers <= team_limit())
            {
                let schedule = match workers {
                    1 => "serial-scalar-cleanup",
                    2 => "team2-scalar-cleanup",
                    _ => "team4-scalar-cleanup",
                };

                let runtime = Runtime::builder()
                    .fusion(false)
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                    .dispatch_mode(DispatchMode::force_schedule(
                        (kernel.as_str(), "1.0.0"),
                        (schedule, workers),
                    ))
                    .dispatch_trace_limit(16)
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap();

                let result = runtime.enter(|| evaluate(apply, narrow, 1..count + 1));

                assert!(
                    runtime
                        .selected_paths()
                        .iter()
                        .any(|path| path.name == kernel && path.workers() == workers)
                );

                if let Some(expected) = &baseline {
                    assert_eq!(&result, expected, "{name}/{narrow}/{workers}");
                } else {
                    baseline = Some(result);
                }
            }
        }
    }
}
