//! Complex unary B: imaginary cotangents and configuration invariance in both widths.

use crate::dtype::Complex;
use crate::kernel::DispatchMode;
#[cfg(feature = "parallel")]
use crate::ops::shared::tests::test_support::team_limit;
use crate::runtime::{CpuExecutionOptions, CpuFeatures};
use crate::{
    BackwardOptions, BuiltinCpuProvider, C64, C128, Runtime, SliceRange, Tensor, TensorError,
};

type Unary = fn(&Tensor) -> Result<Tensor, TensorError>;

const OPERATIONS: [(&str, Unary); 14] = [
    ("sin", Tensor::sin),
    ("cos", Tensor::cos),
    ("tan", Tensor::tan),
    ("asin", Tensor::asin),
    ("acos", Tensor::acos),
    ("atan", Tensor::atan),
    ("sinh", Tensor::sinh),
    ("cosh", Tensor::cosh),
    ("tanh", Tensor::tanh),
    ("asinh", Tensor::asinh),
    ("acosh", Tensor::acosh),
    ("atanh", Tensor::atanh),
    ("sigmoid", Tensor::sigmoid),
    ("silu", Tensor::silu),
];

fn tensor<C: Complex>(values: &[(f64, f64)]) -> Tensor {
    Tensor::from_iter(
        values
            .iter()
            .map(|&(real, imaginary)| C::from_parts(real, imaginary)),
        &[values.len()],
    )
    .unwrap()
}

/// Real-coordinate derivatives on the axes, without the production complex math helpers.
fn derivative(name: &str, coordinate: f64, imaginary_axis: bool) -> (f64, f64) {
    if imaginary_axis {
        let real = match name {
            "sin" => coordinate.cosh(),
            "cos" => return (0.0, -coordinate.sinh()),
            "tan" => coordinate.cosh().powi(-2),
            "asin" => (1.0 + coordinate * coordinate).sqrt().recip(),
            "acos" => -(1.0 + coordinate * coordinate).sqrt().recip(),
            "atan" | "atanh" => {
                let sign = if name == "atan" { -1.0 } else { 1.0 };
                (1.0 + sign * coordinate * coordinate).recip()
            }
            "sinh" => coordinate.cos(),
            "cosh" => return (0.0, coordinate.sin()),
            "tanh" => coordinate.cos().powi(-2),
            "asinh" => (1.0 - coordinate * coordinate).sqrt().recip(),
            "acosh" => return (0.0, -(1.0 + coordinate * coordinate).sqrt().recip()),
            "sigmoid" => 0.25 * (coordinate / 2.0).cos().powi(-2),
            _ => unreachable!("complex silu has no VJP"),
        };

        return (real, 0.0);
    }

    let real = match name {
        "sin" => coordinate.cos(),
        "cos" => -coordinate.sin(),
        "tan" => coordinate.cos().powi(-2),
        "asin" => (1.0 - coordinate * coordinate).sqrt().recip(),
        "acos" => -(1.0 - coordinate * coordinate).sqrt().recip(),
        "atan" | "atanh" => {
            let sign = if name == "atan" { 1.0 } else { -1.0 };
            (1.0 + sign * coordinate * coordinate).recip()
        }
        "sinh" => coordinate.cosh(),
        "cosh" => coordinate.sinh(),
        "tanh" => coordinate.cosh().powi(-2),
        "asinh" => (1.0 + coordinate * coordinate).sqrt().recip(),
        "acosh" => return (0.0, -(1.0 - coordinate * coordinate).sqrt().recip()),
        "sigmoid" => 0.25 * (coordinate / 2.0).cosh().powi(-2),
        _ => unreachable!("complex silu has no VJP"),
    };

    (real, 0.0)
}

fn imaginary_seeds<C: Complex>(epsilon: f64) {
    let coordinates = [0.25, 0.5, 0.75];
    let seeds = [0.5, -0.75, 1.25];

    for imaginary_axis in [false, true] {
        let points = coordinates.map(|coordinate| {
            if imaginary_axis {
                (0.0, coordinate)
            } else {
                (coordinate, 0.0)
            }
        });
        for (name, apply) in OPERATIONS.into_iter().filter(|(name, _)| *name != "silu") {
            let input = tensor::<C>(&points).requires_grad(true).unwrap();
            let output = apply(&input).unwrap();
            assert_eq!(output.dtype().identity(), C::descriptor().identity());

            output
                .backward_with(BackwardOptions {
                    seed: Some(tensor::<C>(&seeds.map(|seed| (0.0, seed)))),
                    retain: false,
                })
                .unwrap();

            let gradient = input.grad().unwrap();
            assert_eq!(gradient.dtype().identity(), input.dtype().identity());

            for (index, actual) in gradient.to_vec::<C>().unwrap().into_iter().enumerate() {
                let (real, imaginary) = derivative(name, coordinates[index], imaginary_axis);
                // i*s * conj(a+i*b) = s*b + i*s*a; the nonzero real result pins conjugation.
                let expected = (seeds[index] * imaginary, seeds[index] * real);
                let actual = actual.parts();
                for (actual, expected) in [(actual.0, expected.0), (actual.1, expected.1)] {
                    let tolerance = 16.0 * epsilon * expected.abs().max(1.0);
                    assert!(
                        actual.is_finite() && (actual - expected).abs() <= tolerance,
                        "{name}/{imaginary_axis}/{index}: {actual:e} != {expected:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn unary_b_imaginary_cotangents_use_conjugate_derivatives_and_primal_widths() {
    imaginary_seeds::<C64>(f64::from(f32::EPSILON));
    imaginary_seeds::<C128>(f64::EPSILON);
}

fn bits<C: Complex>(tensor: &Tensor) -> Vec<u64> {
    tensor
        .to_vec::<C>()
        .unwrap()
        .into_iter()
        .flat_map(|value| {
            let (real, imaginary) = value.parts();
            [real.to_bits(), imaginary.to_bits()]
        })
        .collect()
}

fn evaluate<C: Complex>(
    (name, apply): (&str, Unary),
    window: std::ops::Range<usize>,
) -> (Vec<u64>, Vec<u64>) {
    let pattern = [(0.25, 0.5), (-0.5, -0.0), (0.75, -0.25)];
    let storage: Vec<_> = (0..window.end)
        .map(|index| pattern[index % pattern.len()])
        .collect();

    let input = tensor::<C>(&storage)
        .slice(0, SliceRange::new(window.start, window.end))
        .unwrap();
    let input = if name == "silu" {
        input
    } else {
        input.requires_grad(true).unwrap()
    };

    let output = apply(&input).unwrap();
    let forward = bits::<C>(&output);

    if name == "silu" {
        return (forward, Vec::new());
    }

    let seeds: Vec<_> = (0..window.len())
        .map(|index| (0.0, 0.5 - (index % 5) as f64 / 4.0))
        .collect();
    output
        .backward_with(BackwardOptions {
            seed: Some(tensor::<C>(&seeds)),
            retain: false,
        })
        .unwrap();

    (forward, bits::<C>(&input.grad().unwrap()))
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
fn unary_b_cpu_tiers_offsets_and_tails_preserve_forward_and_seeded_vjp_bits() {
    for operation in OPERATIONS {
        let kernel = format!("{}_complex_cpu", operation.0);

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

        for count in [0, 1, 3, 7, 8, 9, 17] {
            for offset in [0, 1, 3] {
                let mut baseline = None;

                for runtime in &runtimes {
                    runtime.clear_selected_paths();
                    let result = runtime.enter(|| {
                        (
                            evaluate::<C64>(operation, offset..offset + count),
                            evaluate::<C128>(operation, offset..offset + count),
                        )
                    });

                    if count != 0 {
                        assert!(
                            runtime
                                .selected_paths()
                                .iter()
                                .any(|path| path.name == kernel)
                        );
                    }

                    if let Some(expected) = &baseline {
                        assert_eq!(&result, expected, "{}/{count}/{offset}", operation.0);
                    } else {
                        baseline = Some(result);
                    }
                }
            }
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn unary_b_team_schedules_preserve_serial_forward_and_seeded_vjp_bits() {
    let count = 131_077;

    for operation in OPERATIONS {
        let kernel = format!("{}_complex_cpu", operation.0);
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
                    (&kernel, "1.0.0"),
                    (schedule, workers),
                ))
                .dispatch_trace_limit(16)
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            let result = runtime.enter(|| {
                (
                    evaluate::<C64>(operation, 1..count + 1),
                    evaluate::<C128>(operation, 1..count + 1),
                )
            });

            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.name == kernel && path.workers() == workers)
            );

            if let Some(expected) = &baseline {
                assert_eq!(&result, expected, "{}/{workers}", operation.0);
            } else {
                baseline = Some(result);
            }
        }
    }
}
