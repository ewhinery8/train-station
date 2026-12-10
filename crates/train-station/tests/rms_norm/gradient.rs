//! `rms_norm` gradients: every requested demand of input and weight, signed and nonfinite seeds
//! and operands, empty forms, a shared operand, accumulation and a refused seed.
use train_station::{BackwardOptions, ErrorKind, Tensor};

use super::{
    Call, DEFAULT_EPSILON, Expected, FORMS, agrees, dyadic, float_tensor, runtimes, special,
    statistics,
};

/// The definition gradients of one call for a seed, in F64 from independent statistics.
struct Gradients {
    input: Vec<Expected>,
    weight: Vec<Expected>,
}

fn gradients(call: &Call, seed: &[f32]) -> Gradients {
    let extent = call.extent();
    let rows = call.input.1.len().checked_div(extent).unwrap_or(0);
    let epsilon = call.epsilon.unwrap_or(DEFAULT_EPSILON);
    let mut input = Vec::with_capacity(call.input.1.len());
    let mut weight = vec![(0.0f64, 0.0f64); extent];

    for row in 0..rows {
        let span = row * extent..(row + 1) * extent;
        let (values, cotangents) = (&call.input.1[span.clone()], &seed[span]);
        let rstd = statistics(values, epsilon);
        let gain = |index: usize| call.weight.as_ref().map_or(1.0, |w| f64::from(w[index]));
        let unit = |index: usize| f64::from(values[index]) * rstd;
        let weighted = |index: usize| f64::from(cotangents[index]) * gain(index);
        let product = (0..extent).map(|i| weighted(i) * unit(i)).sum::<f64>() / extent as f64;

        for index in 0..extent {
            let result = (weighted(index) - unit(index) * product) * rstd;
            let scale = (weighted(index).abs() + (unit(index) * product).abs()) * rstd.abs();
            input.push(Expected {
                value: result as f32,
                scale,
            });
            let term = f64::from(cotangents[index]) * f64::from(unit(index) as f32);
            weight[index].0 += term;
            weight[index].1 += term.abs();
        }
    }

    Gradients {
        input,
        weight: weight
            .into_iter()
            .map(|(value, scale)| Expected {
                value: value as f32,
                scale,
            })
            .collect(),
    }
}

fn backward(output: &Tensor, seed: &[f32], retain: bool) {
    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(float_tensor(seed, output.shape()))
                .with_retain(retain),
        )
        .unwrap();
}

fn assert_gradient(label: &str, gradient: Option<Tensor>, (shape, want): (&[usize], &[Expected])) {
    let gradient = gradient.unwrap_or_else(|| panic!("{label}: gradient missing"));
    assert_eq!(gradient.shape(), shape, "{label}: shape");
    let actual = gradient.to_vec::<f32>().unwrap();
    assert_eq!(actual.len(), want.len(), "{label}: length");
    for (index, (&got, &want)) in actual.iter().zip(want).enumerate() {
        assert!(
            agrees(got, want),
            "{label}: element {index}: got {got:e}, expected {:e}",
            want.value
        );
    }
}

/// Runs one call with the given tracking `[input, weight]` and checks every published gradient
/// and that an untracked operand has none.
fn check(label: &str, (call, demand): (&Call, [bool; 2]), seed: &[f32]) {
    let tracked = |values: &[f32], dims: &[usize], on: bool| {
        float_tensor(values, dims).requires_grad(on).unwrap()
    };
    let input = tracked(&call.input.1, &call.input.0, demand[0]);
    let weight = call
        .weight
        .as_ref()
        .map(|values| tracked(values, &call.shape, demand[1]));
    let epsilon = call.epsilon.unwrap_or(DEFAULT_EPSILON);
    let output = input
        .rms_norm_eps(&call.shape, weight.as_ref(), epsilon)
        .unwrap();
    let wanted = [demand[0], demand[1] && weight.is_some()];

    if !wanted.contains(&true) {
        return;
    }

    backward(&output, seed, false);
    let want = gradients(call, seed);
    assert_eq!(input.grad().is_some(), wanted[0], "{label}: input state");
    if wanted[0] {
        assert_gradient(label, input.grad(), (&call.input.0, &want.input));
    }
    if let Some(weight) = &weight {
        assert_eq!(weight.grad().is_some(), wanted[1], "{label}: weight state");
        if wanted[1] {
            assert_gradient(label, weight.grad(), (&call.shape, &want.weight));
        }
    }
}

#[test]
fn every_demand_of_every_form_receives_the_definition_gradient() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (index, form) in FORMS.iter().enumerate() {
                let call = Call::form(form, index as u32 + 3);
                let seed: Vec<f32> = dyadic(call.input.1.len(), index as u32 + 2)
                    .iter()
                    .map(|value| value + 0.5)
                    .collect();
                for mask in 1..4u32 {
                    let demand = [mask & 1 != 0, mask & 2 != 0];
                    check(
                        &format!("form {index} demand {mask}"),
                        (&call, demand),
                        &seed,
                    );
                }
            }
        });
    }
}

#[test]
fn every_epsilon_class_and_wide_extent_follows_the_definition_gradient() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (index, epsilon) in [
                DEFAULT_EPSILON,
                1e-5,
                0.0,
                -0.0,
                0.5,
                1e-30,
                -1e-3,
                f64::NAN,
                f64::INFINITY,
            ]
            .into_iter()
            .enumerate()
            {
                for form in [
                    (&[3usize, 17][..], &[17usize][..], true),
                    (&[2, 513], &[513], true),
                ] {
                    let mut call = Call::form(&form, 70 + index as u32);
                    call.epsilon = Some(epsilon);
                    // A constant row beside generic rows.
                    let extent = call.extent();
                    call.input.1[..extent].fill(1.0);
                    let seed: Vec<f32> = dyadic(call.input.1.len(), 4 + index as u32);
                    check(&format!("epsilon {epsilon:e}"), (&call, [true; 2]), &seed);
                }
            }
        });
    }
}

#[test]
fn nonfinite_seeds_and_operands_follow_the_ieee_definition() {
    let forms: [(&[usize], &[usize], bool); 4] = [
        (&[6, 5], &[5], true),
        (&[2, 3, 5], &[3, 5], true),
        (&[4, 9], &[9], false),
        (&[2, 2, 1, 3, 1, 2, 2, 1, 3], &[2, 1, 3], true),
    ];
    for runtime in runtimes() {
        runtime.enter(|| {
            for (index, form) in forms.iter().enumerate() {
                let mut call = Call::form(form, 20 + index as u32);

                if index == 2 {
                    call.epsilon = Some(0.0);
                }

                for (position, value) in call.input.1.iter_mut().enumerate() {
                    if position % 23 == 4 {
                        *value = special(position / 23 + 2);
                    }
                }

                for (position, value) in call.weight.iter_mut().flatten().enumerate() {
                    if position % 4 == 1 {
                        *value = special(position / 4 + 3);
                    }
                }

                let mut seed = dyadic(call.input.1.len(), index as u32 + 2);
                for (position, value) in seed.iter_mut().enumerate() {
                    if position % 11 == 2 {
                        *value = special(position / 11);
                    }
                }

                check(
                    &format!("nonfinite form {index}"),
                    (&call, [true; 2]),
                    &seed,
                );
            }
        });
    }
}

#[test]
fn a_shared_input_and_weight_operand_accumulates_both_of_its_roles() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // One tensor as input and weight: dx plus the weight gradient.
            let values = float_tensor(&[1.5, -2.0, 0.25, 3.0], &[4])
                .requires_grad(true)
                .unwrap();
            let output = values.rms_norm(&[4], Some(&values)).unwrap();
            let call = Call {
                input: (vec![4], vec![1.5, -2.0, 0.25, 3.0]),
                shape: vec![4],
                weight: Some(vec![1.5, -2.0, 0.25, 3.0]),
                epsilon: None,
            };
            let seed = [0.5, -1.0, 2.0, 0.25];
            backward(&output, &seed, false);
            let want = gradients(&call, &seed);
            let sum: Vec<Expected> = want
                .input
                .iter()
                .zip(&want.weight)
                .map(|(input, weight)| Expected {
                    value: input.value + weight.value,
                    scale: input.scale + weight.scale,
                })
                .collect();
            assert_gradient("shared input and weight", values.grad(), (&[4], &sum));
        });
    }
}

#[test]
fn a_refused_seed_publishes_nothing_and_retained_backward_accumulates() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let call = Call::form(&(&[3, 4], &[4], true), 11);
            let input = float_tensor(&call.input.1, &[3, 4])
                .requires_grad(true)
                .unwrap();
            let weight = float_tensor(call.weight.as_ref().unwrap(), &[4])
                .requires_grad(true)
                .unwrap();
            let output = input.rms_norm(&[4], Some(&weight)).unwrap();
            let refused = output.backward_with(
                BackwardOptions::new()
                    .with_seed(float_tensor(&[1.0; 4], &[4]))
                    .with_retain(true),
            );
            assert_eq!(refused.unwrap_err().kind(), ErrorKind::Shape);
            assert!(input.grad().is_none() && weight.grad().is_none());

            let seed = dyadic(12, 5);
            backward(&output, &seed, true);
            let want = gradients(&call, &seed);
            assert_gradient("first", input.grad(), (&[3, 4], &want.input));
            assert_gradient("first weight", weight.grad(), (&[4], &want.weight));
            let first =
                [&input, &weight].map(|tensor| tensor.grad().unwrap().to_vec::<f32>().unwrap());

            backward(&output, &seed, false);
            // A second backward accumulates: every gradient doubles.
            for (tensor, first) in [&input, &weight].into_iter().zip(first) {
                let doubled: Vec<f32> = first.iter().map(|value| value + value).collect();
                assert_eq!(tensor.grad().unwrap().to_vec::<f32>().unwrap(), doubled);
            }
        });
    }
}

#[test]
fn errors_arrive_at_the_call_or_the_materialization_and_leave_every_leaf_without_a_gradient() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let leaf = |values: &[f32], shape: &[usize]| {
                float_tensor(values, shape).requires_grad(true).unwrap()
            };
            let call = Call::form(&(&[3, 4], &[4], true), 7);
            let input = leaf(&call.input.1, &[3, 4]);
            let weight = leaf(call.weight.as_ref().unwrap(), &[4]);

            // A refused call fails at the call itself, whichever operand demands a gradient, and
            // records nothing on the leaves.
            let short = leaf(&dyadic(3, 1), &[3]);
            let doubles = Tensor::from_slice(&[1.0f64; 4])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let refused = [
                (input.rms_norm(&[4], Some(&short)), ErrorKind::Shape),
                (input.rms_norm(&[3], Some(&weight)), ErrorKind::Shape),
                (input.rms_norm(&[4], Some(&doubles)), ErrorKind::Dtype),
            ];
            for (index, (result, kind)) in refused.into_iter().enumerate() {
                assert_eq!(
                    result.map(|_| ()).unwrap_err().kind(),
                    kind,
                    "refusal {index}"
                );
            }
            assert!(input.grad().is_none() && weight.grad().is_none());

            // A failing producer upstream of a demanded leaf fails the call or its first read, and
            // never publishes a gradient to either leaf.
            let source = leaf(&[1.0, 2.0, 3.0, 4.0], &[4]);
            let bad_index = Tensor::from_slice(&[9i64, 9, 9, 9]).unwrap();
            let outcome = source
                .gather(0, &bad_index)
                .and_then(|bad| input.rms_norm(&[4], Some(&bad)))
                .and_then(|output| {
                    output
                        .backward_with(
                            BackwardOptions::new()
                                .with_seed(float_tensor(&[1.0; 12], &[3, 4]))
                                .with_retain(false),
                        )
                        .map(|_| ())
                });
            assert_eq!(outcome.unwrap_err().kind(), ErrorKind::Index);
            assert!(source.grad().is_none() && input.grad().is_none());

            // The same leaves then serve a valid graph with exactly the definition gradient.
            let seed = dyadic(12, 6);
            let output = input.rms_norm(&[4], Some(&weight)).unwrap();
            backward(&output, &seed, false);
            let want = gradients(&call, &seed);
            assert_gradient("clean input", input.grad(), (&[3, 4], &want.input));
            assert_gradient("clean weight", weight.grad(), (&[4], &want.weight));
        });
    }
}
