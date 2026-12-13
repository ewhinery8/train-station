//! Independent dyadic definitions; no production arithmetic helpers are reused.

use train_station::{NormOptions, ReduceOptions, VarOptions};

use crate::contract::ConvWords;
use crate::correctness::parity_rows::scenario::{Scenario, Values};

mod complex_shapes;
mod convolution_shapes;

const SEED: [(f64, f64); 4] = [(0.5, -0.75), (-1.25, 0.25), (0.75, 0.5), (-0.5, -0.25)];

pub(super) use complex_shapes::fixture as shape_fixture;

pub(super) fn scenarios(family: &str) -> Vec<Scenario> {
    let mut rows = Vec::new();
    if matches!(family, "mean" | "product" | "sum_dims") {
        rows.push(real(family));
    } else if matches!(
        family,
        "logaddexp" | "logsumexp" | "var" | "std" | "norm" | "bmm" | "linear"
    ) {
        for dtype in ["c64", "c128"] {
            rows.push(complex(family, dtype));
        }
    } else if matches!(family, "conv1d" | "conv2d") {
        for dtype in ["i8", "u8", "i16", "i32", "i64"] {
            rows.push(convolution(family, dtype));
        }
    }

    let mut cases = Vec::new();
    for row in rows {
        let singleton = super::edges::singleton(&row);
        let boundary = super::edges::boundary(&row);

        for fixture in [row, singleton, boundary] {
            cases.push(fixture.clone());
            if !fixture.gradients.is_empty() {
                cases.push(Scenario {
                    gradient: true,
                    ..fixture
                });
            }
        }
    }

    if matches!(family, "conv1d" | "conv2d") {
        cases.extend(convolution_shapes::scenarios(family));
    }

    if matches!(family, "var" | "std" | "norm" | "logsumexp") {
        for dtype in ["c64", "c128"] {
            cases.extend(complex_shapes::scenarios(complex(family, dtype)));
        }
    }

    cases
}

fn real(family: &str) -> Scenario {
    let (output, gradient) = match family {
        "mean" => ([1.5, 6.0], [0.25, 0.25, -0.375, -0.375]),
        "product" => ([2.0, 32.0], [1.0, 0.5, -6.0, -3.0]),
        "sum_dims" => ([3.0, 12.0], [0.5, 0.5, -0.75, -0.75]),
        _ => unreachable!(),
    };

    Scenario {
        fixture_name: "baseline",
        family: match family {
            "mean" => "mean",
            "product" => "product",
            _ => "sum_dims",
        },
        dtype: "f64",
        output_dtype: "f64",
        inputs: vec![real_values(&[2, 2], &[1.0, 2.0, 4.0, 8.0])],
        attributes: ReduceOptions::new([1], false).encode(),
        output: real_values(&[2], &output),
        seed: real_values(&[2], &[0.5, -0.75]),
        gradients: vec![real_values(&[2, 2], &gradient)],
        gradient: false,
    }
}

fn complex(family: &str, dtype: &'static str) -> Scenario {
    match family {
        "bmm" | "linear" => projection(family, dtype),
        "logaddexp" => logaddexp(dtype),
        "logsumexp" => logsumexp(dtype),
        "norm" => norm(dtype),
        "var" | "std" => moment(family, dtype),
        _ => unreachable!(),
    }
}

fn logaddexp(dtype: &'static str) -> Scenario {
    Scenario {
        fixture_name: "baseline",
        family: "logaddexp",
        dtype,
        output_dtype: dtype,
        inputs: vec![
            Values::new(&[2, 1], &[(0.0, 0.0); 2]),
            Values::new(&[1, 2], &[(0.0, 0.0); 2]),
        ],
        attributes: Vec::new(),
        output: Values::new(&[2, 2], &[(std::f64::consts::LN_2, 0.0); 4]),
        seed: Values::new(&[2, 2], &SEED),
        gradients: vec![
            Values::new(
                &[2, 1],
                &[
                    scale(add(SEED[0], SEED[1]), 0.5),
                    scale(add(SEED[2], SEED[3]), 0.5),
                ],
            ),
            Values::new(
                &[1, 2],
                &[
                    scale(add(SEED[0], SEED[2]), 0.5),
                    scale(add(SEED[1], SEED[3]), 0.5),
                ],
            ),
        ],
        gradient: false,
    }
}

fn logsumexp(dtype: &'static str) -> Scenario {
    Scenario {
        fixture_name: "baseline",
        family: "logsumexp",
        dtype,
        output_dtype: dtype,
        inputs: vec![Values::new(&[2, 1], &[(1.0, 0.0), (-2.0, 0.0)])],
        attributes: ReduceOptions::new([1], false).encode(),
        output: Values::new(&[2], &[(1.0, 0.0), (-2.0, 0.0)]),
        seed: Values::new(&[2], &SEED[..2]),
        gradients: vec![Values::new(&[2, 1], &SEED[..2])],
        gradient: false,
    }
}

fn norm(dtype: &'static str) -> Scenario {
    Scenario {
        fixture_name: "baseline",
        family: "norm",
        dtype,
        output_dtype: if dtype == "c64" { "f32" } else { "f64" },
        inputs: vec![Values::new(&[2, 1], &[(3.0, 4.0), (-4.0, 3.0)])],
        attributes: NormOptions::new(2.0, Some(vec![1].into_boxed_slice()), false).encode(),
        output: real_values(&[2], &[5.0, 5.0]),
        seed: real_values(&[2], &[1.25, -2.5]),
        gradients: vec![Values::new(&[2, 1], &[(0.75, 1.0), (2.0, -1.5)])],
        gradient: false,
    }
}

fn moment(family: &str, dtype: &'static str) -> Scenario {
    Scenario {
        fixture_name: "baseline",
        family: if family == "var" { "var" } else { "std" },
        dtype,
        output_dtype: if dtype == "c64" { "f32" } else { "f64" },
        inputs: vec![Values::new(
            &[2, 2],
            &[(-3.0, -4.0), (3.0, 4.0), (-4.0, 3.0), (4.0, -3.0)],
        )],
        attributes: VarOptions::new([1], false, 0).encode(),
        output: real_values(
            &[2],
            if family == "var" {
                &[25.0, 25.0]
            } else {
                &[5.0, 5.0]
            },
        ),
        seed: real_values(&[2], &[1.25, -2.5]),
        gradients: vec![Values::new(
            &[2, 2],
            if family == "var" {
                &[(-3.75, -5.0), (3.75, 5.0), (10.0, -7.5), (-10.0, 7.5)]
            } else {
                &[(-0.375, -0.5), (0.375, 0.5), (1.0, -0.75), (-1.0, 0.75)]
            },
        )],
        gradient: false,
    }
}

fn projection(family: &str, dtype: &'static str) -> Scenario {
    let left = [(1.0, 1.0), (2.0, -1.0), (-1.0, 2.0), (1.0, -2.0)];
    let right = [(2.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (2.0, 2.0)];
    let bias = [(1.0, -1.0), (0.5, 2.0)];
    let linear = family == "linear";
    let shape: &[usize] = if linear { &[2, 2] } else { &[1, 2, 2] };
    let mut output = [(0.0, 0.0); 4];
    let mut left_gradient = [(0.0, 0.0); 4];
    let mut right_gradient = [(0.0, 0.0); 4];

    for row in 0..2 {
        for column in 0..2 {
            for inner in 0..2 {
                let right_index = if linear {
                    column * 2 + inner
                } else {
                    inner * 2 + column
                };
                output[row * 2 + column] = add(
                    output[row * 2 + column],
                    multiply(left[row * 2 + inner], right[right_index]),
                );
                left_gradient[row * 2 + inner] = add(
                    left_gradient[row * 2 + inner],
                    multiply(SEED[row * 2 + column], conjugate(right[right_index])),
                );
                right_gradient[right_index] = add(
                    right_gradient[right_index],
                    multiply(conjugate(left[row * 2 + inner]), SEED[row * 2 + column]),
                );
            }
        }
    }

    let mut inputs = vec![Values::new(shape, &left), Values::new(shape, &right)];
    let mut gradients = vec![
        Values::new(shape, &left_gradient),
        Values::new(shape, &right_gradient),
    ];

    if linear {
        for row in 0..2 {
            for column in 0..2 {
                output[row * 2 + column] = add(output[row * 2 + column], bias[column]);
            }
        }

        inputs.push(Values::new(&[2], &bias));
        gradients.push(Values::new(
            &[2],
            &[add(SEED[0], SEED[2]), add(SEED[1], SEED[3])],
        ));
    }

    Scenario {
        fixture_name: "baseline",
        family: if linear { "linear" } else { "bmm" },
        dtype,
        output_dtype: dtype,
        inputs,
        attributes: Vec::new(),
        output: Values::new(shape, &output),
        seed: Values::new(shape, &SEED),
        gradients,
        gradient: false,
    }
}

fn convolution(family: &str, dtype: &'static str) -> Scenario {
    let (input, weight, output) = if family == "conv1d" {
        (
            real_values(&[1, 1, 4], &[1.0, 2.0, 3.0, 4.0]),
            real_values(&[1, 1, 2], &[2.0, 1.0]),
            real_values(&[1, 1, 3], &[5.0, 8.0, 11.0]),
        )
    } else {
        (
            real_values(&[1, 1, 2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            real_values(&[1, 1, 1, 2], &[2.0, 1.0]),
            real_values(&[1, 1, 2, 2], &[5.0, 8.0, 14.0, 17.0]),
        )
    };

    Scenario {
        fixture_name: "baseline",
        family: if family == "conv1d" {
            "conv1d"
        } else {
            "conv2d"
        },
        dtype,
        output_dtype: dtype,
        inputs: vec![input, weight, real_values(&[1], &[1.0])],
        attributes: ConvWords::default().encode(),
        output,
        seed: Values::new(&[], &[]),
        gradients: Vec::new(),
        gradient: false,
    }
}

fn real_values(shape: &[usize], values: &[f64]) -> Values {
    Values::new(
        shape,
        &values.iter().map(|&value| (value, 0.0)).collect::<Vec<_>>(),
    )
}

fn add(left: (f64, f64), right: (f64, f64)) -> (f64, f64) {
    (left.0 + right.0, left.1 + right.1)
}
fn multiply(left: (f64, f64), right: (f64, f64)) -> (f64, f64) {
    (
        left.0 * right.0 - left.1 * right.1,
        left.0 * right.1 + left.1 * right.0,
    )
}
fn conjugate(value: (f64, f64)) -> (f64, f64) {
    (value.0, -value.1)
}
fn scale(value: (f64, f64), factor: f64) -> (f64, f64) {
    (value.0 * factor, value.1 * factor)
}
