//! `conv2d` gradient edge cases: signed zero and infinite operands, a shared operand, a
//! refused seed, full-precision agreement across kernels and error timing.
use train_station::{BackwardOptions, ConvPadding, ErrorKind, Tensor};

use super::{
    assert_values, bits_of, check, dyadic, dyadic_problem, grad_values, output_shape, reference,
};
use crate::{
    DEFAULT, FORMS, Form, Problem, assert_bits, bits, finite, float_tensor, form_problem, options,
    runtimes,
};

#[test]
fn signed_zero_seeds_publish_the_chain_of_the_definition() {
    for runtime in runtimes("conv2d_adjoint") {
        runtime.enter(|| {
            let problem = dyadic_problem(&FORMS[5], 3);
            let count = crate::count(&output_shape(&problem));
            for fill in [-0.0f32, 0.0] {
                check("zero seed", (&problem, &vec![fill; count]), [true; 3]);
            }

            let mixed: Vec<f32> = (0..count)
                .map(|index| {
                    if index % 3 == 0 {
                        -0.0
                    } else {
                        0.25 * (index % 5) as f32
                    }
                })
                .collect();
            check("mixed zero seed", (&problem, &mixed), [true; 3]);
        });
    }
}

#[test]
fn an_infinite_weight_meets_only_the_edges_that_exist() {
    for runtime in runtimes("conv2d_adjoint") {
        runtime.enter(|| {
            // Stride 2, zero padding 1, kernel 3 x 3 over 5 x 5: the border inputs lack edges.
            let form: Form = (
                &[1, 1, 5, 5],
                &[2, 1, 3, 3],
                false,
                options([2, 2], ConvPadding::Zeros([1, 1]), [1, 1], 1),
            );
            let mut problem = dyadic_problem(&form, 1);
            problem.weight.1[8] = f32::INFINITY;
            problem.weight.1[9] = f32::NAN;

            let seed = vec![1.0; crate::count(&output_shape(&problem))];
            check("infinite weight", (&problem, &seed), [true, true, false]);

            // A different stride on each axis.
            problem.options = options([2, 1], ConvPadding::Zeros([1, 1]), [1, 1], 1);
            let seed = vec![1.0; crate::count(&output_shape(&problem))];
            check(
                "infinite weight anisotropic",
                (&problem, &seed),
                [true, true, false],
            );

            // The same weights in a padded unit-stride call.
            problem.options = options([1, 1], ConvPadding::Same, [1, 1], 1);
            let seed = vec![1.0; crate::count(&output_shape(&problem))];
            check(
                "infinite weight same",
                (&problem, &seed),
                [true, true, false],
            );
        });
    }
}

#[test]
fn a_shared_operand_accumulates_both_of_its_roles() {
    for runtime in runtimes("conv2d_adjoint") {
        runtime.enter(|| {
            // y = sum x_i x_i with one tensor as input and as weight: dy/dx = 2 g x.
            let shared = float_tensor(&[1.5, -2.0, 0.25, 0.5], &[1, 1, 2, 2])
                .requires_grad(true)
                .unwrap();
            let output = shared.conv2d(&shared, None, DEFAULT).unwrap();
            assert_eq!(output.shape(), &[1, 1, 1, 1]);

            output
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(float_tensor(&[1.5], &[1, 1, 1, 1]))
                        .with_retain(false),
                )
                .unwrap();

            assert_eq!(grad_values(&shared), Some(vec![4.5, -6.0, 0.75, 1.5]));
        });
    }
}

#[test]
fn a_refused_seed_publishes_no_gradient_and_the_graph_can_be_retried() {
    for runtime in runtimes("conv2d_adjoint") {
        runtime.enter(|| {
            let problem = dyadic_problem(&(&[1, 2, 3, 3], &[3, 2, 2, 2], true, DEFAULT), 5);
            let (input, weight, bias) = problem.tensors();
            let input = input.requires_grad(true).unwrap();
            let weight = weight.requires_grad(true).unwrap();
            let bias = bias.unwrap().requires_grad(true).unwrap();
            let output = input.conv2d(&weight, Some(&bias), problem.options).unwrap();

            let refused = output.backward_with(
                BackwardOptions::new()
                    .with_seed(float_tensor(&[1.0, 1.0, 1.0], &[3]))
                    .with_retain(false),
            );
            assert_eq!(refused.unwrap_err().kind(), ErrorKind::Shape);
            assert!(input.grad().is_none() && weight.grad().is_none() && bias.grad().is_none());

            let seed = dyadic(12, 4);
            output
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(float_tensor(&seed, &[1, 3, 2, 2]))
                        .with_retain(false),
                )
                .unwrap();

            let [dx, dw, db] = reference(&problem, &seed);
            assert_bits("retry input", &bits(&input.grad().unwrap()), &bits_of(&dx));
            assert_bits(
                "retry weight",
                &bits(&weight.grad().unwrap()),
                &bits_of(&dw),
            );
            assert_values("retry bias", &grad_values(&bias).unwrap(), &db);
        });
    }
}

#[test]
fn full_precision_values_agree_bit_for_bit_across_kernels() {
    // Finite values with full mantissas: the chain order, not exactness, decides every bit.
    for runtime in runtimes("conv2d_adjoint") {
        runtime.enter(|| {
            for index in [1usize, 5, 16, 20] {
                let problem = form_problem(&FORMS[index], 70 + index as u32);
                let count = crate::count(&output_shape(&problem));
                let seed = finite(count, 80 + index as u32);

                let (input, weight, _) = problem.tensors();
                let input = input.requires_grad(true).unwrap();
                let weight = weight.requires_grad(true).unwrap();
                let bias = problem
                    .bias
                    .as_ref()
                    .map(|values| float_tensor(values, &[values.len()]));
                let output = input
                    .conv2d(&weight, bias.as_ref(), problem.options)
                    .unwrap();

                output
                    .backward_with(
                        BackwardOptions::new()
                            .with_seed(float_tensor(&seed, output.shape()))
                            .with_retain(false),
                    )
                    .unwrap();

                let [dx, dw, _] = reference(&problem, &seed);
                assert_bits("input", &bits(&input.grad().unwrap()), &bits_of(&dx));
                assert_bits("weight", &bits(&weight.grad().unwrap()), &bits_of(&dw));
            }
        });
    }
}

#[test]
fn errors_arrive_at_the_call_or_the_materialization_and_leave_every_leaf_without_a_gradient() {
    for runtime in runtimes("conv2d_adjoint") {
        runtime.enter(|| {
            let leaf = |values: &[f32], shape: &[usize]| {
                float_tensor(values, shape).requires_grad(true).unwrap()
            };

            let input = leaf(&finite(50, 1), &[1, 2, 5, 5]);
            let weight = leaf(&finite(24, 2), &[3, 2, 2, 2]);
            let bias = leaf(&finite(3, 3), &[3]);

            // A refused call fails at the call itself, whichever operand demands a gradient, and
            // records nothing on the leaves.
            let wrong_bias = leaf(&finite(4, 4), &[4]);
            let wrong_channels = leaf(&finite(24, 5), &[2, 3, 2, 2]);
            let doubles = Tensor::from_slice(&[0.0f64; 24])
                .unwrap()
                .reshape(&[3, 2, 2, 2])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let refused = [
                (
                    input.conv2d(&weight, Some(&wrong_bias), DEFAULT),
                    ErrorKind::Shape,
                ),
                (
                    input.conv2d(&wrong_channels, None, DEFAULT),
                    ErrorKind::Shape,
                ),
                (
                    input.conv2d(
                        &weight,
                        Some(&bias),
                        options([1, 0], ConvPadding::Valid, [1, 1], 1),
                    ),
                    ErrorKind::Shape,
                ),
                (
                    input.conv2d(&doubles, Some(&bias), DEFAULT),
                    ErrorKind::Dtype,
                ),
            ];

            for (index, (result, kind)) in refused.into_iter().enumerate() {
                assert_eq!(
                    result.map(|_| ()).unwrap_err().kind(),
                    kind,
                    "refusal {index}"
                );
            }

            assert!(input.grad().is_none() && weight.grad().is_none() && bias.grad().is_none());

            // A failing producer upstream of a demanded leaf fails the call or its first read, and
            // never publishes a gradient to either leaf.
            let source = leaf(&[1.0, 2.0, 3.0, 4.0], &[4]);
            let bad_index = Tensor::from_slice(&[9i64, 9, 9, 9]).unwrap();
            let taps = leaf(&[1.0], &[1, 1, 1, 1]);
            let outcome = source
                .gather(0, &bad_index)
                .and_then(|bad| bad.reshape(&[1, 1, 2, 2]))
                .and_then(|bad| bad.conv2d(&taps, None, DEFAULT))
                .and_then(|output| {
                    output
                        .backward_with(
                            BackwardOptions::new()
                                .with_seed(float_tensor(&[1.0; 4], &[1, 1, 2, 2]))
                                .with_retain(false),
                        )
                        .map(|_| ())
                });
            assert_eq!(outcome.unwrap_err().kind(), ErrorKind::Index);
            assert!(source.grad().is_none() && taps.grad().is_none());

            // The same leaves then serve a valid graph with exactly the definition gradient.
            let problem = Problem {
                input: (vec![1, 2, 5, 5], input.to_vec::<f32>().unwrap()),
                weight: (vec![3, 2, 2, 2], weight.to_vec::<f32>().unwrap()),
                bias: Some(bias.to_vec::<f32>().unwrap()),
                options: DEFAULT,
            };

            let output = input.conv2d(&weight, Some(&bias), DEFAULT).unwrap();
            let seed = dyadic(48, 6);
            output
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(float_tensor(&seed, &[1, 3, 4, 4]))
                        .with_retain(false),
                )
                .unwrap();

            let [dx, dw, db] = reference(&problem, &seed);
            assert_values("clean input", &grad_values(&input).unwrap(), &dx);
            assert_values("clean weight", &grad_values(&weight).unwrap(), &dw);
            assert_values("clean bias", &grad_values(&bias).unwrap(), &db);
        });
    }
}
