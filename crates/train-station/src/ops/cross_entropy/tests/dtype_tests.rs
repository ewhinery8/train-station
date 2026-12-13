//! F64 and half cells: independent finite expectations, exceptional domains and configuration bits.

use std::fmt::Debug;

use crate::dtype::{Bf16, Element, F16};
use crate::runtime::CpuExecutionOptions;
use crate::{BackwardOptions, BuiltinCpuProvider, ErrorKind, Runtime, SliceRange, Tensor};

use crate::ops::{
    cross_entropy::kernels::typed_float::{Float, Storage},
    cross_entropy::{CrossEntropy, CrossEntropyOptions, Geometry, LossReduction},
};

trait Sample: Storage + Debug {
    const TOLERANCE: f64;
}
impl Sample for f64 {
    const TOLERANCE: f64 = 2e-13;
}
impl Sample for F16 {
    const TOLERANCE: f64 = 0.002;
}
impl Sample for Bf16 {
    const TOLERANCE: f64 = 0.016;
}

fn encode<S: Storage>(value: f64) -> S {
    S::narrow(S::Float::from_f64(value))
}
fn number<S: Storage>(value: S) -> f64 {
    value.widen().to_f64()
}
fn tensor<S: Storage>(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied().map(encode::<S>), shape).unwrap()
}
fn close<S: Sample>(actual: f64, expected: f64) -> bool {
    if expected.is_nan() {
        actual.is_nan()
    } else if expected.is_infinite() {
        actual == expected
    } else {
        (actual - expected).abs() <= S::TOLERANCE * (1.0 + expected.abs())
    }
}
fn check<S: Sample>(actual: &Tensor, expected: &[f64]) {
    assert_eq!(actual.dtype().identity(), S::descriptor().identity());
    let values = actual.to_vec::<S>().unwrap();
    assert_eq!(values.len(), expected.len());
    for (&actual, &expected) in values.iter().zip(expected) {
        assert!(
            close::<S>(number(actual), expected),
            "{actual:?} != {expected}"
        );
    }
}

fn finite<S: Sample>() {
    for classes in [1, 3, 17, 513, 1025] {
        // A spatial class axis exercises logical-to-storage addressing, including offset rows.
        let stored = Tensor::from_iter(
            (0..4 * (classes + 1)).map(|index| encode::<S>((index % 31) as f64 * 0.125 - 1.5)),
            &[2, 2, classes + 1],
        )
        .unwrap();
        let spatial = stored
            .slice(2, SliceRange::new(1, classes + 1))
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        let values: Vec<_> = spatial
            .to_vec::<S>()
            .unwrap()
            .into_iter()
            .map(number)
            .collect();
        let targets = [0i64, -100, classes as i64 - 1, 0];
        let target = Tensor::from_iter(targets, &[2, 2]).unwrap();
        let geometry = Geometry::bound(spatial.shape(), 4);

        for smoothing in [0.0, 0.2, 1.0, -1.0, f64::NAN] {
            for reduction in [LossReduction::None, LossReduction::Sum, LossReduction::Mean] {
                let options = CrossEntropyOptions::new()
                    .with_reduction(reduction)
                    .with_label_smoothing(smoothing);
                let source = spatial.clone().requires_grad(true).unwrap();
                let output = source.cross_entropy_with(&target, options).unwrap();
                let seeds: Vec<f64> = if reduction == LossReduction::None {
                    vec![0.375, -0.75, -0.5, 1.25]
                } else {
                    vec![-0.75]
                };
                let seed = tensor::<S>(&seeds, output.shape());
                let mut losses = vec![0.0; 4];
                let mut gradient = vec![0.0; values.len()];

                for row in 0..4 {
                    if targets[row] == -100 {
                        continue;
                    }
                    let maximum = (0..classes)
                        .map(|class| values[geometry.index(row, class)])
                        .fold(f64::NEG_INFINITY, f64::max);
                    let denominator: f64 = (0..classes)
                        .map(|class| (values[geometry.index(row, class)] - maximum).exp())
                        .sum();
                    let smoothing = if smoothing > 0.0 { smoothing } else { 0.0 };
                    let scale = seeds[if reduction == LossReduction::None {
                        row
                    } else {
                        0
                    }] / if reduction == LossReduction::Mean {
                        3.0
                    } else {
                        1.0
                    };

                    for class in 0..classes {
                        let index = geometry.index(row, class);
                        let log_probability = values[index] - maximum - denominator.ln();
                        let probability = (values[index] - maximum).exp() / denominator;
                        let expected_target = smoothing / classes as f64
                            + if class == targets[row] as usize {
                                1.0 - smoothing
                            } else {
                                0.0
                            };
                        losses[row] -= expected_target * log_probability;
                        gradient[index] = (probability - expected_target) * scale;
                    }
                }

                let expected = match reduction {
                    LossReduction::None => losses,
                    LossReduction::Sum => vec![losses.iter().sum()],
                    LossReduction::Mean => vec![losses.iter().sum::<f64>() / 3.0],
                };

                check::<S>(&output, &expected);

                output
                    .backward_with(BackwardOptions {
                        seed: Some(seed),
                        retain: false,
                    })
                    .unwrap();

                check::<S>(&source.grad().unwrap(), &gradient);
            }
        }
    }
}

#[test]
fn dtype_f64_half_finite_spatial_losses_and_nonuniform_seeded_vjp() {
    finite::<f64>();
    finite::<F16>();
    finite::<Bf16>();
}

fn edges<S: Sample>() {
    for reduction in [LossReduction::None, LossReduction::Sum, LossReduction::Mean] {
        for smoothing in [0.0, 0.2, 1.0] {
            let options = CrossEntropyOptions::new()
                .with_reduction(reduction)
                .with_label_smoothing(smoothing);

            for (values, shape, targets) in [
                (vec![], [0, 3], vec![]),
                (vec![], [2, 0], vec![-100i64, -100]),
                (
                    vec![0.0, -0.0, 0.0, 0.0, 0.0, -0.0],
                    [2, 3],
                    vec![-100, -100],
                ),
            ] {
                let input = tensor::<S>(&values, &shape).requires_grad(true).unwrap();
                let target = Tensor::from_slice(&targets).unwrap();
                let output = input.cross_entropy_with(&target, options).unwrap();
                let zero_classes_smoothed = shape[1] == 0 && smoothing > 0.0;
                let expected = if reduction == LossReduction::None {
                    vec![if zero_classes_smoothed { f64::NAN } else { 0.0 }; shape[0]]
                } else if reduction == LossReduction::Mean || zero_classes_smoothed {
                    vec![f64::NAN]
                } else {
                    vec![0.0]
                };

                check::<S>(&output, &expected);
                let seed = tensor::<S>(&vec![0.5; output.numel()], output.shape());
                output
                    .backward_with(BackwardOptions {
                        seed: Some(seed),
                        retain: false,
                    })
                    .unwrap();

                check::<S>(&input.grad().unwrap(), &vec![0.0; values.len()]);
            }
        }
    }

    for special in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for ignored in [false, true] {
            let input = tensor::<S>(&[special, special, special], &[1, 3])
                .requires_grad(true)
                .unwrap();
            let target = Tensor::from_slice(&[if ignored { -100i64 } else { 0 }]).unwrap();

            let loss = input
                .cross_entropy_with(
                    &target,
                    CrossEntropyOptions::new().with_reduction(LossReduction::Sum),
                )
                .unwrap();

            check::<S>(&loss, &[if ignored { 0.0 } else { f64::NAN }]);
            loss.backward().unwrap();
            check::<S>(&input.grad().unwrap(), &[f64::NAN; 3]);
        }
    }

    let input = tensor::<S>(&[-10000.0, 0.0], &[1, 2])
        .requires_grad(true)
        .unwrap();
    let loss = input
        .cross_entropy(&Tensor::from_slice(&[0i64]).unwrap())
        .unwrap();

    check::<S>(&loss, &[10000.0]);
    loss.backward().unwrap();
    check::<S>(&input.grad().unwrap(), &[-1.0, 1.0]);
}

#[test]
fn dtype_f64_half_empty_ignored_extreme_and_nonfinite_contracts() {
    edges::<f64>();
    edges::<F16>();
    edges::<Bf16>();
}

fn configurations<S: Sample>(runtime: &Runtime) {
    for classes in [1, 17, 513, 1025] {
        let packed = Tensor::from_iter(
            (0..4 * (classes + 1)).map(|index| encode::<S>((index % 29) as f64 * 0.125)),
            &[4, classes + 1],
        )
        .unwrap();
        let offset = packed.slice(1, SliceRange::new(1, classes + 1)).unwrap();
        let broadcast = offset
            .select(0, 0)
            .unwrap()
            .unsqueeze(0)
            .unwrap()
            .expand(&[4, classes])
            .unwrap();
        let spatial = packed
            .reshape(&[2, 2, classes + 1])
            .unwrap()
            .slice(2, SliceRange::new(1, classes + 1))
            .unwrap()
            .transpose(1, 2)
            .unwrap();

        for input in [offset, broadcast, spatial] {
            let shape = if input.rank() == 3 {
                &[2, 2][..]
            } else {
                &[4][..]
            };
            let target = Tensor::from_iter([0i64, -100, classes as i64 - 1, 0], shape).unwrap();

            for reduction in [LossReduction::None, LossReduction::Mean, LossReduction::Sum] {
                let operation = CrossEntropy(
                    CrossEntropyOptions::new()
                        .with_reduction(reduction)
                        .with_label_smoothing(0.2),
                );

                assert!(
                    crate::kernel::verify_multi_output(
                        runtime,
                        &operation,
                        &[input.clone(), target.clone()]
                    ) > 0
                );
            }
        }
    }
}

#[test]
fn dtype_f64_half_all_registered_configurations_preserve_both_output_bits() {
    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        configurations::<f64>(&runtime);
        configurations::<F16>(&runtime);
        configurations::<Bf16>(&runtime);
    });
}

#[test]
fn dtype_f64_half_expectation_checker_rejects_loss_and_gradient_faults() {
    for (actual, expected) in [(1.25, 1.0), (0.5, -0.5), (f64::NAN, 0.0)] {
        assert!(!close::<f64>(actual, expected));
        assert!(!close::<F16>(actual, expected));
        assert!(!close::<Bf16>(actual, expected));
    }
}

fn boundaries<S: Sample>() {
    let input = tensor::<S>(&[0.0, 1.0, -1.0], &[1, 3])
        .requires_grad(true)
        .unwrap();

    assert_eq!(
        input
            .cross_entropy(&Tensor::from_slice(&[0.0f32]).unwrap())
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );
    assert_eq!(
        input
            .cross_entropy(&Tensor::from_slice(&[0i64, 1]).unwrap())
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Shape
    );

    for target in [-1i64, 3] {
        let loss = input
            .cross_entropy(&Tensor::from_slice(&[target]).unwrap())
            .unwrap();
        assert_eq!(loss.to_vec::<S>().unwrap_err().kind(), ErrorKind::Index);
        assert!(input.grad().is_none());
    }

    let output = input
        .cross_entropy(&Tensor::from_slice(&[0i64]).unwrap())
        .unwrap();
    assert!(
        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_slice(&[0.5f32]).unwrap().reshape(&[]).unwrap()),
                retain: true
            })
            .is_err()
    );
    assert!(
        output
            .backward_with(BackwardOptions {
                seed: Some(tensor::<S>(&[0.5], &[1])),
                retain: true
            })
            .is_err()
    );
}

#[test]
fn dtype_f64_half_validate_targets_and_seed_boundaries_before_publication() {
    boundaries::<f64>();
    boundaries::<F16>();
    boundaries::<Bf16>();
}

fn retained<S: Sample>() {
    let input = tensor::<S>(&[0.0, 0.25, -0.5, 1.0, -1.0, 0.5], &[2, 3])
        .requires_grad(true)
        .unwrap();
    let mut target = Tensor::from_slice(&[0i64, 2]).unwrap();
    let options = CrossEntropyOptions::new().with_reduction(LossReduction::None);

    let (output, statistics) = input
        .apply_inputs(CrossEntropy(options), &[&target])
        .unwrap();

    assert_eq!(
        statistics.dtype().identity(),
        S::Float::descriptor().identity()
    );
    assert_eq!(statistics.shape(), &[2, 2]);

    let seed = tensor::<S>(&[0.375, -0.75], &[2]);
    output
        .backward_with(BackwardOptions {
            seed: Some(seed.clone()),
            retain: true,
        })
        .unwrap();

    let previous = input.grad().unwrap().to_vec::<S>().unwrap();
    input.zero_grad().unwrap();

    target
        .add_(&Tensor::from_slice(&[1i64, -1]).unwrap())
        .unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    let actual = input.grad().unwrap().to_vec::<S>().unwrap();
    for (actual, expected) in actual.into_iter().zip(previous) {
        assert_eq!(number(actual).to_bits(), number(expected).to_bits());
    }
}

#[test]
fn dtype_f64_half_retained_vjp_uses_original_targets_and_accumulator_precision_saves() {
    retained::<f64>();
    retained::<F16>();
    retained::<Bf16>();
}

fn forced<S: Sample>() {
    use crate::kernel::DispatchMode;
    use crate::ops::shared::simd::Isa;

    let mut reference = None;

    for (isa, suffix) in [
        (None, "scalar"),
        (Some(Isa::Sse), "sse"),
        (Some(Isa::Avx2), "avx2"),
    ] {
        if !Isa::optional_available(isa) {
            continue;
        }

        for workers in [1, 4] {
            let runtime = Runtime::builder()
                .dispatch_mode(DispatchMode::force(
                    format!("cross_entropy_cpu_{suffix}"),
                    "1.0.0",
                ))
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            let actual = runtime.enter(|| {
                let source = Tensor::from_iter(
                    (0..3 * 1025).map(|index| encode::<S>((index % 23) as f64 * 0.125)),
                    &[3, 1025],
                )
                .unwrap()
                .requires_grad(true)
                .unwrap();
                let target = Tensor::from_slice(&[0i64, -100, 1024]).unwrap();
                let output = source
                    .cross_entropy_with(
                        &target,
                        CrossEntropyOptions::new()
                            .with_reduction(LossReduction::None)
                            .with_label_smoothing(0.2),
                    )
                    .unwrap();

                output
                    .backward_with(BackwardOptions {
                        seed: Some(tensor::<S>(&[0.375, -0.75, 1.25], &[3])),
                        retain: false,
                    })
                    .unwrap();

                source
                    .grad()
                    .unwrap()
                    .to_vec::<S>()
                    .unwrap()
                    .into_iter()
                    .map(|value| number(value).to_bits())
                    .collect::<Vec<_>>()
            });

            if let Some(expected) = &reference {
                assert_eq!(&actual, expected);
            } else {
                reference = Some(actual);
            }
        }
    }
}

#[test]
fn dtype_f64_half_seeded_vjp_bits_match_forced_scalar_sse_avx2_and_worker_limits() {
    forced::<f64>();
    forced::<F16>();
    forced::<Bf16>();
}

#[test]
fn empty_requested_vjp_skips_saves_and_seed_access() {
    use crate::gradtrack::{Differentiation, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin};

    let options = CrossEntropyOptions::new();
    let demand = RequestedInputs::from_ordinals(&[]);
    let request = RequestedVjp::new(demand, &[], &[]);

    assert!(
        crate::ops::cross_entropy::backward::requested(&options, request)
            .unwrap()
            .is_empty()
    );

    let requested = CrossEntropy::REQUESTED.unwrap();
    for origin in [
        SavedOrigin::input(0),
        SavedOrigin::input(1),
        SavedOrigin::output(1),
    ] {
        assert_eq!((requested.save)(&options, demand, origin), SaveKind::None);
    }
}
