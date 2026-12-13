//! `linear` gradients: every requested demand of input, weight and bias, signed and nonfinite
//! seeds, rank and empty forms, a shared operand and a refused seed.
use train_station::{BackwardOptions, ErrorKind, Tensor};

use super::{FORMS, Form, float_tensor, runtimes, special};

mod singleton_f64;
mod singleton_support;

use singleton_support::{PRODUCT_BITS, SingletonCase, singleton_runtimes};

/// Signed dyadic values (multiples of 1/4 in [-2, 2)), so every sum below is exact in any order.
fn dyadic(count: usize, seed: u32) -> Vec<f32> {
    (0..count)
        .map(|index| (((index as u32 * 7 + seed * 5) % 16) as f32 - 8.0) * 0.25)
        .collect()
}

fn backward(output: &Tensor, seed: &[f32], shape: &[usize]) {
    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(float_tensor(seed, shape))
                .with_retain(false),
        )
        .unwrap();
}

fn grad_values(tensor: &Tensor) -> Option<Vec<f32>> {
    tensor.grad().map(|grad| grad.to_vec::<f32>().unwrap())
}

/// Equal values (so `-0` and `+0` agree) and NaN against NaN.
fn assert_close_class(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            got == want || (got.is_nan() && want.is_nan()),
            "{label}: element {index}: got {got}, expected {want}"
        );
    }
}

/// The input, weight and cotangent values of one call.
#[derive(Clone, Copy)]
struct Data<'a> {
    x: &'a [f32],
    w: &'a [f32],
    seed: &'a [f32],
}

struct Layers {
    rows: usize,
    k: usize,
    n: usize,
    out_shape: Vec<usize>,
}

fn layers(form: &Form) -> Layers {
    let (input, weight, _) = form;
    let k = *input.last().unwrap();
    let vector = weight.len() == 1;
    let n = if vector { 1 } else { weight[0] };

    let mut out_shape = input[..input.len() - 1].to_vec();
    if !vector {
        out_shape.push(n);
    }

    Layers {
        rows: input[..input.len() - 1].iter().product(),
        k,
        n,
        out_shape,
    }
}

/// `dX = V W`, `dW = sum over rows of V^T X`, `db = sum over rows of V`, written from the
/// definition with plain ascending sums.
fn expected(layers: &Layers, data: &Data) -> [Vec<f32>; 3] {
    let Layers { rows, k, n, .. } = *layers;
    let Data { x, w, seed } = *data;

    let mut input = vec![0.0f32; rows * k];
    let mut weight = vec![0.0f32; n * k];
    let mut bias = vec![0.0f32; n];

    for row in 0..rows {
        for column in 0..n {
            let cotangent = seed[row * n + column];
            for term in 0..k {
                input[row * k + term] += cotangent * w[column * k + term];
                weight[column * k + term] += cotangent * x[row * k + term];
            }
            bias[column] += cotangent;
        }
    }

    [input, weight, bias]
}

/// Runs one call with the given tracking and checks every published gradient.
fn check(label: &str, (form, demand): (&Form, [bool; 3]), data: Data) {
    let Data { x, w, seed } = data;
    let (input_shape, weight_shape, bias_form) = *form;
    let shape = layers(form);

    let bias_values = dyadic(if bias_form == Some(false) { shape.n } else { 1 }, 3);
    let bias_shape: &[usize] = if bias_form == Some(false) {
        &[shape.n]
    } else {
        &[]
    };

    let tracked = |values: &[f32], dims: &[usize], on: bool| {
        float_tensor(values, dims).requires_grad(on).unwrap()
    };

    let input = tracked(x, input_shape, demand[0]);
    let weight = tracked(w, weight_shape, demand[1]);
    let bias = bias_form.map(|_| tracked(&bias_values, bias_shape, demand[2]));
    let output = input.linear(&weight, bias.as_ref()).unwrap();

    assert_eq!(output.shape(), shape.out_shape.as_slice(), "{label}: shape");
    if !(demand[0] || demand[1] || demand[2] && bias.is_some()) {
        return;
    }
    backward(&output, seed, &shape.out_shape);

    let [dx, dw, db] = expected(&shape, &data);
    assert_close_class(
        label,
        &grad_values(&input).unwrap_or_default(),
        &if demand[0] { dx } else { Vec::new() },
    );
    assert_close_class(
        label,
        &grad_values(&weight).unwrap_or_default(),
        &if demand[1] { dw } else { Vec::new() },
    );

    if demand[0] {
        assert_eq!(
            input.grad().unwrap().shape(),
            input_shape,
            "{label}: input shape"
        );
    }
    if demand[1] {
        assert_eq!(
            weight.grad().unwrap().shape(),
            weight_shape,
            "{label}: weight shape"
        );
    }

    if let Some(bias) = &bias {
        let want = if demand[2] {
            // A scalar bias receives the sum over every output element.
            Some(if bias_form == Some(true) {
                vec![db.iter().sum::<f32>()]
            } else {
                db
            })
        } else {
            None
        };

        assert_eq!(
            grad_values(bias).is_some(),
            demand[2],
            "{label}: bias state"
        );
        if let Some(want) = want {
            assert_close_class(label, &grad_values(bias).unwrap(), &want);
            assert_eq!(
                bias.grad().unwrap().shape(),
                bias_shape,
                "{label}: bias shape"
            );
        }
    }

    assert_eq!(input.grad().is_some(), demand[0], "{label}: input state");
    assert_eq!(weight.grad().is_some(), demand[1], "{label}: weight state");
}

#[test]
fn every_demand_of_every_form_receives_the_definition_gradient() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (index, form) in FORMS.iter().enumerate() {
                let shape = layers(form);
                let x = dyadic(shape.rows * shape.k, index as u32);
                let w = dyadic(shape.n * shape.k, index as u32 + 1);
                let seed: Vec<f32> = dyadic(shape.rows * shape.n, index as u32 + 2)
                    .iter()
                    .map(|value| value + 0.5)
                    .collect();

                for mask in 1..8u32 {
                    let demand = [mask & 1 != 0, mask & 2 != 0, mask & 4 != 0];

                    if demand[2] && form.2.is_none() {
                        continue;
                    }

                    check(
                        &format!("form {index} demand {mask}"),
                        (form, demand),
                        Data {
                            x: &x,
                            w: &w,
                            seed: &seed,
                        },
                    );
                }
            }
        });
    }
}

#[test]
fn nonfinite_seeds_and_operands_follow_the_ieee_definition() {
    let forms: [Form; 4] = [
        (&[6, 5], &[7, 5], Some(false)),
        (&[2, 3, 5], &[5], Some(true)),
        (&[1, 4], &[3, 4], None),
        (&[2, 2, 1, 3, 1, 2, 2, 1, 3], &[4, 3], Some(false)),
    ];
    for runtime in runtimes() {
        runtime.enter(|| {
            for (index, form) in forms.iter().enumerate() {
                let shape = layers(form);
                let mut x = dyadic(shape.rows * shape.k, index as u32);
                let mut w = dyadic(shape.n * shape.k, index as u32 + 1);
                let mut seed = dyadic(shape.rows * shape.n, index as u32 + 2);

                // Zeros in the operands make an infinite seed give NaN; specials in the seed
                // and the operands cover both infinities, NaN of both signs and both zeros.
                for (position, value) in x.iter_mut().enumerate() {
                    if position % 6 == 1 {
                        *value = if position % 12 == 1 {
                            0.0
                        } else {
                            special(position / 6 + 4)
                        };
                    }
                }

                for (position, value) in w.iter_mut().enumerate() {
                    if position % 7 == 2 {
                        *value = special(position / 7 + 5);
                    }
                }

                for (position, value) in seed.iter_mut().enumerate() {
                    if position % 5 == 2 {
                        *value = special(position / 5);
                    }
                }

                check(
                    &format!("nonfinite form {index}"),
                    (form, [true; 3]),
                    Data {
                        x: &x,
                        w: &w,
                        seed: &seed,
                    },
                );
            }
        });
    }
}

#[test]
fn a_shared_operand_accumulates_both_of_its_roles() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // y = x . x with the same tensor as input and as vector weight: dy/dx = 2 x.
            let values = [1.5f32, -2.0, 0.25];
            let shared = float_tensor(&values, &[3]).requires_grad(true).unwrap();
            let output = shared.linear(&shared, None).unwrap();
            assert_eq!(output.shape(), &[] as &[usize]);
            backward(&output, &[1.5], &[]);
            assert_eq!(grad_values(&shared), Some(vec![4.5, -6.0, 0.75]));
        });
    }
}

#[test]
fn a_refused_seed_publishes_no_gradient_and_the_graph_can_be_retried() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let input = float_tensor(&[1.0, 2.0, 3.0, 4.0], &[2, 2])
                .requires_grad(true)
                .unwrap();
            let weight = float_tensor(&[1.0, 0.5, -1.0, 2.0, 0.0, 1.0], &[3, 2])
                .requires_grad(true)
                .unwrap();
            let bias = float_tensor(&[0.0, 1.0, 2.0], &[3])
                .requires_grad(true)
                .unwrap();
            let output = input.linear(&weight, Some(&bias)).unwrap();

            let refused = output.backward_with(
                BackwardOptions::new()
                    .with_seed(float_tensor(&[1.0, 1.0, 1.0], &[3]))
                    .with_retain(false),
            );
            assert_eq!(refused.unwrap_err().kind(), ErrorKind::Shape);
            assert!(input.grad().is_none() && weight.grad().is_none() && bias.grad().is_none());

            backward(&output, &[1.0, 2.0, 3.0, -1.0, 0.0, 4.0], &[2, 3]);
            assert_eq!(grad_values(&bias), Some(vec![0.0, 2.0, 7.0]));
            assert_eq!(grad_values(&input), Some(vec![-1.0, 7.5, -1.0, 3.5]));
            assert_eq!(
                grad_values(&weight),
                Some(vec![-2.0, -2.0, 2.0, 4.0, 15.0, 22.0])
            );
        });
    }
}

#[test]
fn singleton_f32_weight_gradient_preserves_product_bits() {
    for (runtime, isa, _) in singleton_runtimes() {
        runtime.enter(|| {
            for prefix in 0..3 {
                for layout in 0..4 {
                    for vector_weight in [false, true] {
                        for all_inputs in [false, true] {
                            for &seed_bits in &PRODUCT_BITS {
                                SingletonCase {
                                    prefix,
                                    layout,
                                    vector_weight,
                                    all_inputs,
                                }
                                .check((&runtime, isa), seed_bits);
                            }
                        }
                    }
                }
            }
        });
    }
}

#[test]
fn singleton_f32_weight_gradient_keeps_unit_and_empty_feature_axes() {
    for (runtime, _, _) in singleton_runtimes() {
        runtime.enter(|| {
            for input_shape in [&[1][..], &[1, 1], &[1, 1, 1], &[0], &[1, 0], &[1, 1, 0]] {
                for rows in [None, Some(0), Some(1)] {
                    let width = *input_shape.last().unwrap();
                    let weight_shape = rows.map_or_else(|| vec![width], |rows| vec![rows, width]);
                    let input = float_tensor(&vec![-0.0; width], input_shape);
                    let count = weight_shape.iter().product();
                    let weight = float_tensor(&vec![1.0; count], &weight_shape)
                        .requires_grad(true)
                        .unwrap();
                    let output = input.linear(&weight, None).unwrap();
                    backward(&output, &vec![1.0; output.numel()], output.shape());

                    let gradient = weight.grad().unwrap();
                    assert_eq!(gradient.shape(), weight_shape);
                    assert_eq!(super::bits(&gradient), vec![(-0.0f32).to_bits(); count]);
                }
            }
        });
    }
}

#[test]
fn singleton_f32_weight_gradient_runs_on_the_admitted_worker_team() {
    for (runtime, isa, workers) in singleton_runtimes() {
        runtime.enter(|| {
            let count = 65_537;
            let input = float_tensor(&vec![-0.0; count], &[1, 1, count]);
            let weight = float_tensor(&vec![1.0; count], &[count])
                .requires_grad(true)
                .unwrap();
            let output = input.linear(&weight, None).unwrap();

            runtime.clear_selected_paths();
            backward(&output, &[1.0], output.shape());

            assert_eq!(
                super::bits(&weight.grad().unwrap()),
                vec![(-0.0f32).to_bits(); count]
            );

            let expected_workers = if cfg!(feature = "parallel") {
                workers
            } else {
                1
            };

            assert!(
                runtime.selected_paths().iter().any(|path| {
                    path.name == "adjoint_pointwise_cpu"
                        && path.isa() == isa
                        && path.workers() == expected_workers
                }),
                "{isa:?}: team{expected_workers} was not executed"
            );
        });
    }
}

/// An empty input whose leading extents do not fit one `usize` row count keeps the empty
/// gradient path: the weight gradient is one contraction only over a nonempty input.
#[test]
#[cfg(target_pointer_width = "64")]
fn huge_empty_input_publishes_empty_gradients() {
    let shape = [1usize << 32, 1usize << 32, 0];
    let input = float_tensor(&[], &shape).requires_grad(true).unwrap();
    let weight = float_tensor(&[], &[0, 0]).requires_grad(true).unwrap();
    let output = input.linear(&weight, None).unwrap();
    assert_eq!(output.shape(), &shape);

    backward(&output, &[], &shape);
    assert_eq!(input.grad().unwrap().shape(), &shape);
    assert_eq!(weight.grad().unwrap().shape(), &[0, 0]);
}
