//! `softmax` and `log_softmax` against ATen: nonfinite and large rows, axes, views, rank zero,
//! empty extents and seeded gradients.
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor};

use super::{
    SEEDS, assert_scaled, assert_tensor, assert_tensor_scaled, backward, float_tensor, gradient,
    gradient_rows, leaf, matrix, refusal, rows, runtimes,
};

#[test]
fn rows_equal_aten_including_all_infinite_and_large_rows() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (name, values) in rows() {
                let input = float_tensor(&values, &[values.len()]);
                assert_tensor(&format!("softmax {name}"), &input.softmax(0).unwrap(), 4);
                assert_tensor_scaled(
                    &format!("log_softmax {name}"),
                    &input.log_softmax(0).unwrap(),
                    8,
                );
            }
        });
    }
}

#[test]
fn axes_views_rank_zero_empty_and_refusals_equal_aten() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let view = matrix().transpose(0, 1).unwrap();
            for dim in [0isize, 1, -1, -2] {
                assert_tensor(
                    &format!("softmax dim{dim}"),
                    &matrix().softmax(dim).unwrap(),
                    4,
                );
                assert_tensor_scaled(
                    &format!("log_softmax dim{dim}"),
                    &matrix().log_softmax(dim).unwrap(),
                    8,
                );
                assert_tensor(
                    &format!("softmax view dim{dim}"),
                    &view.softmax(dim).unwrap(),
                    4,
                );
                assert_tensor_scaled(
                    &format!("log_softmax view dim{dim}"),
                    &view.log_softmax(dim).unwrap(),
                    8,
                );
            }

            for dim in [2isize, -3] {
                assert_eq!(refusal(matrix().softmax(dim)), ErrorKind::Index);
                assert_eq!(refusal(matrix().log_softmax(dim)), ErrorKind::Index);
            }
            let scalar = float_tensor(&[2.5], &[]);
            for dim in [0isize, -1] {
                assert_tensor(
                    &format!("softmax rank0 dim{dim}"),
                    &scalar.softmax(dim).unwrap(),
                    0,
                );
                assert_tensor(
                    &format!("log_softmax rank0 dim{dim}"),
                    &scalar.log_softmax(dim).unwrap(),
                    0,
                );
            }

            let single = Tensor::zeros(&[0]).unwrap();
            let rows = Tensor::zeros(&[2, 0]).unwrap();
            let cols = Tensor::zeros(&[0, 3]).unwrap();

            for (name, tensor, dim) in [
                ("empty1", &single, 0),
                ("empty2 dim1", &rows, 1),
                ("empty3 dim0", &cols, 0),
            ] {
                let soft = tensor.softmax(dim).unwrap();
                assert_eq!(soft.shape(), tensor.shape(), "{name}");
                assert_tensor(&format!("softmax {name}"), &soft, 0);

                let log = tensor.log_softmax(dim).unwrap();
                assert_eq!(log.shape(), tensor.shape(), "{name}");
                assert_tensor(&format!("log_softmax {name}"), &log, 0);
            }
        });
    }
}

/// ATen's own sign for a zero gradient lane under an all-negative-zero seed depends on its code
/// path (`+0` on the contiguous last axis, `-0` on other axes: the dot product starts from `-0` in
/// the vectorised kernel only). This crate's canonical sum starts from `+0` on every axis, so the
/// gradient is `-0` there; the sign of finite zero lanes is compared up to that retained difference.
fn without_zero_sign(values: Vec<f32>) -> Vec<f32> {
    values
        .into_iter()
        .map(|value| if value == 0.0 { 0.0 } else { value })
        .collect()
}

#[test]
fn seeded_gradients_equal_aten() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (name, values) in gradient_rows() {
                for (seed_name, seed) in SEEDS {
                    let tag = format!("{name} seed {seed_name}");
                    let signed = seed_name == "negzero";
                    let input = leaf(&values, &[4]);
                    backward(&input.softmax(0).unwrap(), &seed);
                    let actual = gradient(&input);

                    if seed_name == "cancel" && finite_max(&values) {
                        cancelling_seed_matches_the_exact_sum((&values, &seed), &actual, false);
                    } else {
                        let actual = if signed {
                            without_zero_sign(actual)
                        } else {
                            actual
                        };
                        assert_scaled(&format!("softmax grad {tag}"), &actual, 8);
                    }

                    let input = leaf(&values, &[4]);
                    backward(&input.log_softmax(0).unwrap(), &seed);
                    let actual = gradient(&input);

                    if seed_name == "cancel" && finite_max(&values) {
                        cancelling_seed_matches_the_exact_sum((&values, &seed), &actual, true);
                        continue;
                    }

                    let actual = if signed {
                        without_zero_sign(actual)
                    } else {
                        actual
                    };
                    assert_scaled(&format!("log_softmax grad {tag}"), &actual, 8);
                }
            }
        });
    }
}

/// A row with a finite maximum and no NaN or `+Inf` lane.
fn finite_max(values: &[f32; 4]) -> bool {
    values.iter().any(|value| value.is_finite())
        && values
            .iter()
            .all(|value| !value.is_nan() && *value != f32::INFINITY)
}

/// The seed `[1e8, 1, -1e8, 0]` cancels completely in a left-to-right or vector-lane order (ATen's
/// dot product differs from the exact one), while the canonical tree adds lanes pairwise and keeps
/// the small terms. The gradient is checked against the exact value in double: `y * (g - sum(g y))`
/// for softmax, `g - y * sum(g)` for log-softmax.
fn cancelling_seed_matches_the_exact_sum(rows: (&[f32; 4], &[f32; 4]), actual: &[f32], log: bool) {
    let (values, seed) = rows;
    let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let weights: Vec<f64> = values
        .iter()
        .map(|&value| (value as f64 - maximum).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let y: Vec<f64> = weights.iter().map(|weight| weight / total).collect();
    let dot: f64 = (0..4).map(|lane| seed[lane] as f64 * y[lane]).sum();
    let sum: f64 = seed.iter().map(|&term| term as f64).sum();

    for lane in 0..4 {
        let cotangent = seed[lane] as f64;
        let exact = if log {
            cotangent - y[lane] * sum
        } else {
            y[lane] * (cotangent - dot)
        };

        let got = actual[lane] as f64;
        assert!(
            (got - exact).abs() <= 2e-6 * exact.abs().max(1.0),
            "lane {lane}: {got} vs {exact}"
        );
    }
}

#[test]
fn a_negative_zero_seed_gives_negative_zero_gradients_on_every_axis() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let seed = [-0.0f32; 6];
            for dim in [0isize, 1] {
                let input = leaf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
                backward(&input.softmax(dim).unwrap(), &seed);
                assert!(
                    gradient(&input)
                        .iter()
                        .all(|value| value.to_bits() == 0x8000_0000)
                );

                let input = leaf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
                backward(&input.log_softmax(dim).unwrap(), &seed);
                assert!(
                    gradient(&input)
                        .iter()
                        .all(|value| value.to_bits() == 0x8000_0000)
                );
            }
        });
    }
}

#[test]
fn matrix_gradients_follow_the_reduced_axis() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let seed = [1.5f32, -2.0, 0.5, 4.0, -1.0, 3.0];
            for dim in [0isize, 1] {
                let input = leaf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
                backward(&input.softmax(dim).unwrap(), &seed);
                assert_scaled(
                    &format!("softmax grad matrix dim{dim}"),
                    &gradient(&input),
                    8,
                );

                let input = leaf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
                backward(&input.log_softmax(dim).unwrap(), &seed);
                assert_scaled(
                    &format!("log_softmax grad matrix dim{dim}"),
                    &gradient(&input),
                    8,
                );
            }
        });
    }
}

fn row_tensor(values: &[f32], [rows, extent]: [usize; 2], strided: bool) -> Tensor {
    if !strided {
        return float_tensor(values, &[rows, extent]);
    }

    Tensor::from_iter(
        (0..extent).flat_map(|column| (0..rows).map(move |row| values[row * extent + column])),
        &[extent, rows],
    )
    .unwrap()
    .transpose(0, 1)
    .unwrap()
}

fn execute_rows(values: &[f32], shape: [usize; 2], strided: bool) -> (Vec<u32>, Vec<u32>) {
    let input = row_tensor(values, shape, strided)
        .requires_grad(true)
        .unwrap();
    let output = input.softmax(-1).unwrap();
    let actual = output.to_vec::<f32>().unwrap();
    let seed: Vec<f32> = (0..values.len())
        .map(|index| (index % 13) as f32 * 0.25 - 1.5)
        .collect();
    output
        .backward_with(
            train_station::BackwardOptions::new()
                .with_seed(row_tensor(&seed, shape, strided))
                .with_retain(false),
        )
        .unwrap();

    (
        actual.iter().map(|value| value.to_bits()).collect(),
        gradient(&input)
            .iter()
            .map(|value| value.to_bits())
            .collect(),
    )
}

#[test]
fn row_execution_preserves_bits_across_layouts_and_cpu_features() {
    let shapes = [[1, 7], [1, 8193], [2048, 17], [2, 0], [0, 17], [4, 1025]];
    let mut fixtures: Vec<_> = shapes
        .into_iter()
        .map(|shape| {
            let values: Vec<f32> = (0..shape[0] * shape[1])
                .map(|index| (index % 97) as f32 * 0.125 - 5.0)
                .collect();
            (shape, values)
        })
        .collect();

    for special in [
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_1234),
    ] {
        let mut values = vec![-0.0; 4 * 1025];
        values[1023] = special;
        values[1025..2050].fill(f32::NEG_INFINITY);
        values[2050] = f32::from_bits(1);
        values[3074] = -80.0;
        fixtures.push(([4, 1025], values));
    }

    let mut expected = Vec::new();
    for (features, workers) in [
        (CpuFeatures::NONE, 1),
        (CpuFeatures::NONE, 4),
        (CpuFeatures::detect(), 1),
        (CpuFeatures::detect(), 4),
    ] {
        let runtime = Runtime::builder()
            .fusion(false)
            .cpu_features(features)
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            for (index, (shape, values)) in fixtures.iter().enumerate() {
                let packed = execute_rows(values, *shape, false);
                if expected.len() == index {
                    expected.push(packed.clone());
                }
                assert_eq!(packed, expected[index], "{shape:?}/{features:?}/{workers}");
                assert_eq!(
                    execute_rows(values, *shape, true),
                    expected[index],
                    "strided {shape:?}/{features:?}/{workers}"
                );
            }
        });
    }
}
