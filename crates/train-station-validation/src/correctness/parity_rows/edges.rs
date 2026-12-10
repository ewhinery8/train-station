//! Singleton, cancellation, zero-product, empty-domain and overflow edge witnesses.

use train_station::{NormOptions, ReduceOptions, VarOptions};

use crate::correctness::parity_rows::scenario::{Scenario, Values};

pub(super) fn singleton(base: &Scenario) -> Scenario {
    let mut case = base.clone();
    case.fixture_name = "singleton";

    match base.family {
        "mean" | "product" | "sum_dims" => {
            case.inputs = vec![real(&[1, 1], &[-2.0])];
            case.output = real(&[1], &[-2.0]);
            case.seed = real(&[1], &[0.5]);
            case.gradients = vec![real(&[1, 1], &[0.5])];
        }
        "logaddexp" => {
            case.inputs = vec![real(&[], &[0.0]), real(&[1], &[0.0])];
            case.output = real(&[1], &[std::f64::consts::LN_2]);
            case.seed = Values::new(&[1], &[(0.5, -0.75)]);
            case.gradients = vec![
                Values::new(&[], &[(0.25, -0.375)]),
                Values::new(&[1], &[(0.25, -0.375)]),
            ];
        }
        "logsumexp" => {
            case.inputs = vec![real(&[1, 1], &[-2.0])];
            case.output = real(&[1], &[-2.0]);
            case.seed = Values::new(&[1], &[(0.5, -0.75)]);
            case.gradients = vec![Values::new(&[1, 1], &[(0.5, -0.75)])];
        }
        "norm" => {
            case.inputs = vec![Values::new(&[1, 1], &[(3.0, 4.0)])];
            case.output = real(&[1], &[5.0]);
            case.seed = real(&[1], &[1.25]);
            case.gradients = vec![Values::new(&[1, 1], &[(0.75, 1.0)])];
        }
        "var" | "std" => {
            // One output row retains the nonzero variance needed by the std derivative.
            case.inputs[0].shape = vec![1, 2];
            case.inputs[0].values.truncate(2);
            case.output.shape = vec![1];
            case.output.values.truncate(1);
            case.seed.shape = vec![1];
            case.seed.values.truncate(1);
            case.gradients[0].shape = vec![1, 2];
            case.gradients[0].values.truncate(2);
        }
        "bmm" | "linear" => projection(&mut case, 1),
        "conv1d" | "conv2d" => {
            let shape: &[usize] = if base.family == "conv1d" {
                &[1, 1, 1]
            } else {
                &[1, 1, 1, 1]
            };
            case.inputs = vec![real(shape, &[3.0]), real(shape, &[2.0]), real(&[1], &[1.0])];
            case.output = real(shape, &[7.0]);
        }
        _ => unreachable!("parity row family"),
    }

    case
}

pub(super) fn boundary(base: &Scenario) -> Scenario {
    let mut case = base.clone();
    case.fixture_name = "boundary";

    match base.family {
        "mean" | "sum_dims" => {
            let extreme = 2.0f64.powi(1000);
            case.inputs = vec![real(&[2, 2], &[-extreme, extreme, -extreme, extreme])];
            case.output = real(&[2, 1], &[0.0, 0.0]);
            case.seed.shape = vec![2, 1];
            case.attributes = ReduceOptions::new([1], true).encode();
        }
        "product" => {
            case.inputs = vec![real(&[2, 2], &[0.0, 2.0, 0.0, 0.0])];
            case.output = real(&[2], &[0.0, 0.0]);
            case.seed = real(&[2], &[0.5, 0.75]);
            case.gradients = vec![real(&[2, 2], &[1.0, 0.0, 0.0, 0.0])];
        }
        "logaddexp" => {
            case.inputs = vec![real(&[], &[0.0]), real(&[0, 2], &[])];
            case.output = real(&[0, 2], &[]);
            case.seed = real(&[0, 2], &[]);
            case.gradients = vec![real(&[], &[0.0]), real(&[0, 2], &[])];
        }
        "logsumexp" => {
            case.inputs = vec![real(&[2, 0], &[])];
            case.attributes = ReduceOptions::new([1], true).encode();
            case.output = real(&[2, 1], &[f64::NEG_INFINITY; 2]);
            case.seed = Values::new(&[2, 1], &[(0.5, -0.75), (-1.25, 0.25)]);
            case.gradients = vec![real(&[2, 0], &[])];
        }
        "norm" => {
            case.inputs = vec![real(&[2, 2], &[0.0; 4])];
            case.attributes =
                NormOptions::new(2.0, Some(vec![1].into_boxed_slice()), true).encode();
            case.output = real(&[2, 1], &[0.0; 2]);
            case.seed = real(&[2, 1], &[1.25, 2.5]);
            case.gradients = vec![real(&[2, 2], &[0.0; 4])];
        }
        "var" | "std" => {
            case.inputs = vec![Values::new(&[2, 2], &[(3.0, 4.0); 4])];
            case.attributes = VarOptions::new([1], true, 0).encode();
            case.output = real(&[2, 1], &[0.0; 2]);
            case.seed = real(&[2, 1], &[1.25, 2.5]);
            case.gradients = vec![real(&[2, 2], &[0.0; 4])];
        }
        "bmm" | "linear" => empty_projection(&mut case),
        "conv1d" | "conv2d" => {
            // Powers of two keep even the I64 overflow expectation exactly representable.
            let (input, output) = match base.dtype {
                "i8" => (64.0, -128.0),
                "u8" => (128.0, 0.0),
                "i16" => (16384.0, -32768.0),
                "i32" => (1073741824.0, -2147483648.0),
                "i64" => (4611686018427387904.0, -9223372036854775808.0),
                _ => unreachable!("parity row integer convolution dtype"),
            };

            let shape: &[usize] = if base.family == "conv1d" {
                &[1, 1, 1]
            } else {
                &[1, 1, 1, 1]
            };

            case.inputs = vec![
                real(shape, &[input]),
                real(shape, &[2.0]),
                real(&[1], &[0.0]),
            ];
            case.output = real(shape, &[output]);
        }
        _ => unreachable!("parity row family"),
    }

    case
}

fn empty_projection(case: &mut Scenario) {
    let linear = case.family == "linear";
    let (left, right, output): (&[usize], &[usize], &[usize]) = if linear {
        (&[2, 0], &[1, 0], &[2, 1])
    } else {
        (&[1, 2, 0], &[1, 0, 1], &[1, 2, 1])
    };

    case.inputs = vec![real(left, &[]), real(right, &[])];
    case.gradients = vec![real(left, &[]), real(right, &[])];
    case.output = real(output, &[0.0; 2]);
    case.seed = Values::new(output, &[(0.5, -0.75), (-1.25, 0.25)]);

    if linear {
        case.inputs.push(Values::new(&[1], &[(0.5, 2.0)]));
        case.output = Values::new(output, &[(0.5, 2.0); 2]);
        case.gradients.push(Values::new(&[1], &[(-0.75, -0.5)]));
    }
}

fn projection(case: &mut Scenario, rows: usize) {
    let linear = case.family == "linear";
    let left_shape = if linear {
        vec![rows, 1]
    } else {
        vec![1, rows, 1]
    };
    let weight_shape = if linear { vec![1, 1] } else { vec![1, 1, 1] };
    let left = [(1.0, 1.0), (-1.0, 2.0)];
    let weight = (2.0, -1.0);
    let seeds = [(0.5, -0.75), (-1.25, 0.25)];
    let mut output = Vec::new();
    let mut left_gradient = Vec::new();
    let mut weight_gradient = (0.0, 0.0);
    let mut bias_gradient = (0.0, 0.0);

    for index in 0..rows {
        let mut value = multiply(left[index], weight);
        if linear {
            value = add(value, (0.5, 2.0));
        }
        output.push(value);
        left_gradient.push(multiply(seeds[index], conjugate(weight)));
        weight_gradient = add(
            weight_gradient,
            multiply(conjugate(left[index]), seeds[index]),
        );
        bias_gradient = add(bias_gradient, seeds[index]);
    }

    case.inputs = vec![
        Values::new(&left_shape, &left[..rows]),
        Values::new(&weight_shape, &[weight]),
    ];
    case.gradients = vec![
        Values::new(&left_shape, &left_gradient),
        Values::new(&weight_shape, &[weight_gradient]),
    ];

    if linear {
        case.inputs.push(Values::new(&[1], &[(0.5, 2.0)]));
        case.gradients.push(Values::new(&[1], &[bias_gradient]));
    }

    case.output = Values::new(&left_shape, &output);
    case.seed = Values::new(&left_shape, &seeds[..rows]);
}

fn real(shape: &[usize], values: &[f64]) -> Values {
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
