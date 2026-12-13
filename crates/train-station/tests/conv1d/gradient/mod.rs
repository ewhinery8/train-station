//! `conv1d` gradients: every requested demand of input, weight and bias, signed and nonfinite
//! seeds and operands, empty and tail extents, a shared operand and a refused seed.
//!
//! The expected input and weight gradients are the documented edge sums, bit for bit: the input
//! gradient is an ascending `(output channel, tap)` fused chain over the edges the output
//! position actually has (an absent edge contributes no product, so a nonfinite weight does not
//! meet an absent cotangent), and the weight gradient is an ascending `(batch, position)` chain
//! over the zero-padded input. The bias gradient is the canonical sum, compared by value.
mod edges;
mod shape_classes;

use std::collections::BTreeSet;

use train_station::runtime::CpuFeatures;
use train_station::{BackwardOptions, ConvPadding, Tensor};

use super::{
    DEFAULT, FORMS, Form, Problem, assert_bits, assert_schedule, bits, float_tensor,
    forced_kernels, narrow_panel_runtimes, options, runtimes, special,
};

/// Signed dyadic values (multiples of 1/4 in [-2, 2)), so every sum below is exact in any order.
fn dyadic(count: usize, seed: u32) -> Vec<f32> {
    (0..count)
        .map(|index| (((index as u32 * 7 + seed * 5) % 16) as f32 - 8.0) * 0.25)
        .collect()
}

fn dyadic_problem(form: &Form, seed: u32) -> Problem {
    let mut problem = super::form_problem(form, seed);
    problem.input.1 = dyadic(problem.input.1.len(), seed);
    problem.weight.1 = dyadic(problem.weight.1.len(), seed + 1);
    if let Some(bias) = problem.bias.as_mut() {
        *bias = dyadic(bias.len(), seed + 2);
    }
    problem
}

fn grad_values(tensor: &Tensor) -> Option<Vec<f32>> {
    tensor.grad().map(|grad| grad.to_vec::<f32>().unwrap())
}

fn output_shape(problem: &Problem) -> Vec<usize> {
    problem.expected().0
}

/// The input, weight and bias gradients written from the definition.
fn reference(problem: &Problem, seed: &[f32]) -> [Vec<f32>; 3] {
    let extents = problem.extents();
    let channels_out = if extents.channels == 0 {
        0
    } else {
        extents.outputs
    };
    let outputs_per_group = extents.outputs / problem.options.groups();
    let stride = problem.options.stride()[0] as isize;
    let dilation = problem.options.dilation()[0] as isize;
    let cotangent = |batch: usize, output: usize, position: usize| {
        seed[(batch * channels_out + output) * extents.out_length + position]
    };

    let mut input = Vec::new();
    for batch in 0..extents.batch {
        for channel in 0..extents.channels {
            let (group, local) = (channel / extents.per_group, channel % extents.per_group);
            for x in 0..extents.length {
                let mut accumulator = 0.0f32;
                for step in 0..outputs_per_group {
                    let output = group * outputs_per_group + step;
                    for tap in 0..extents.kernel {
                        let numerator =
                            x as isize + extents.left as isize - tap as isize * dilation;
                        if numerator < 0 || numerator % stride != 0 {
                            continue;
                        }
                        let position = (numerator / stride) as usize;
                        if position >= extents.out_length {
                            continue;
                        }
                        let w = problem.weight.1
                            [(output * extents.per_group + local) * extents.kernel + tap];
                        accumulator = cotangent(batch, output, position).mul_add(w, accumulator);
                    }
                }
                input.push(accumulator);
            }
        }
    }

    let mut weight = Vec::new();
    for output in 0..extents.outputs {
        let group = output / outputs_per_group;
        for local in 0..extents.per_group {
            let channel = group * extents.per_group + local;
            for tap in 0..extents.kernel {
                let mut accumulator = 0.0f32;
                for batch in 0..extents.batch {
                    for position in 0..extents.out_length {
                        let at = position as isize * stride + tap as isize * dilation
                            - extents.left as isize;
                        let x = if (0..extents.length as isize).contains(&at) {
                            problem.input.1[(batch * extents.channels + channel) * extents.length
                                + at as usize]
                        } else {
                            0.0
                        };
                        accumulator = x.mul_add(cotangent(batch, output, position), accumulator);
                    }
                }
                weight.push(accumulator);
            }
        }
    }

    let mut bias = vec![0.0f32; extents.outputs];
    for batch in 0..extents.batch {
        for (output, total) in bias.iter_mut().enumerate().take(channels_out) {
            for position in 0..extents.out_length {
                *total += cotangent(batch, output, position);
            }
        }
    }

    [input, weight, bias]
}

/// Equal values (so `-0` and `+0` agree) and NaN against NaN.
fn assert_values(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            got == want || (got.is_nan() && want.is_nan()),
            "{label}: element {index}: got {got}, expected {want}"
        );
    }
}

fn bits_of(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// Runs one call with the given tracking and checks every published gradient and its state.
fn check(label: &str, (problem, seed): (&Problem, &[f32]), demand: [bool; 3]) {
    let tracked = |tensor: Tensor, on: bool| tensor.requires_grad(on).unwrap();
    let (input, weight, bias) = problem.tensors();
    let input = tracked(input, demand[0]);
    let weight = tracked(weight, demand[1]);
    let bias = bias.map(|bias| tracked(bias, demand[2]));
    let output = input
        .conv1d(&weight, bias.as_ref(), problem.options)
        .unwrap();
    let shape = output_shape(problem);
    assert_eq!(output.shape(), shape.as_slice(), "{label}: shape");

    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(float_tensor(seed, &shape))
                .with_retain(false),
        )
        .unwrap();

    let [dx, dw, db] = reference(problem, seed);
    assert_eq!(input.grad().is_some(), demand[0], "{label}: input state");
    assert_eq!(weight.grad().is_some(), demand[1], "{label}: weight state");

    if demand[0] {
        let grad = input.grad().unwrap();
        assert_eq!(
            grad.shape(),
            problem.input.0.as_slice(),
            "{label}: input shape"
        );
        assert_bits(label, &bits(&grad), &bits_of(&dx));
    }
    if demand[1] {
        let grad = weight.grad().unwrap();
        assert_eq!(
            grad.shape(),
            problem.weight.0.as_slice(),
            "{label}: weight shape"
        );
        assert_bits(label, &bits(&grad), &bits_of(&dw));
    }
    if let Some(bias) = &bias {
        assert_eq!(bias.grad().is_some(), demand[2], "{label}: bias state");
        if demand[2] {
            assert_values(label, &grad_values(bias).unwrap(), &db);
            assert_eq!(
                bias.grad().unwrap().shape(),
                &[problem.weight.0[0]],
                "{label}: bias shape"
            );
        }
    }
}

/// Every form that is small enough to run under every adjoint kernel and worker budget.
const GRADIENT_FORMS: [usize; 26] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 20, 21, 22, 23, 25, 26, 27, 28, 29,
];

#[test]
fn every_demand_of_every_form_receives_the_definition_gradient() {
    let mut reached = BTreeSet::new();
    for runtime in runtimes("conv1d_adjoint") {
        runtime.clear_selected_paths();
        runtime.enter(|| {
            for &index in &GRADIENT_FORMS {
                let problem = dyadic_problem(&FORMS[index], index as u32);
                let seed: Vec<f32> =
                    dyadic(super::count(&output_shape(&problem)), index as u32 + 3)
                        .iter()
                        .map(|value| value + 0.5)
                        .collect();
                for mask in 1..8u32 {
                    let demand = [mask & 1 != 0, mask & 2 != 0, mask & 4 != 0];
                    if demand[2] && problem.bias.is_none() {
                        continue;
                    }
                    check(
                        &format!("form {index} demand {mask}"),
                        (&problem, &seed),
                        demand,
                    );
                }
            }
        });
        assert_schedule(&runtime, "conv1d_adjoint");
        reached.extend(runtime.selected_paths().iter().map(|path| path.name));
    }

    for name in forced_kernels("conv1d_adjoint", CpuFeatures::detect()) {
        assert!(reached.contains(name.as_str()), "{name} was not selected");
    }
}

#[test]
fn a_wide_call_crosses_the_panel_tails_under_every_demand() {
    let wide: Form = (
        &[2, 33, 40],
        &[35, 33, 3],
        true,
        options(1, ConvPadding::Zeros([1]), 1, 1),
    );

    for runtime in runtimes("conv1d_adjoint") {
        runtime.enter(|| {
            let problem = dyadic_problem(&wide, 7);
            let seed = dyadic(super::count(&output_shape(&problem)), 8);

            for demand in [
                [true, true, true],
                [true, false, false],
                [false, true, false],
            ] {
                check("wide", (&problem, &seed), demand);
            }
        });
    }
}

#[test]
fn the_narrow_k_panel_schedule_receives_the_definition_gradient() {
    let wide: Form = (&[2, 33, 40], &[35, 33, 3], true, DEFAULT);
    for runtime in narrow_panel_runtimes("conv1d_adjoint") {
        runtime.enter(|| {
            let problem = dyadic_problem(&wide, 9);
            let seed = dyadic(super::count(&output_shape(&problem)), 10);
            check("k64", (&problem, &seed), [true; 3]);
        });
        assert_schedule(&runtime, "conv1d_adjoint");
    }
}

#[test]
fn nonfinite_seeds_and_operands_follow_the_ieee_definition() {
    for runtime in runtimes("conv1d_adjoint") {
        runtime.enter(|| {
            for (index, &form) in [1usize, 5, 6, 10, 11, 20, 24].iter().enumerate() {
                let mut problem = dyadic_problem(&FORMS[form], index as u32);
                let mut seed = dyadic(super::count(&output_shape(&problem)), index as u32 + 2);

                // Zeros in the operands make an infinite seed give NaN; specials in the seed and
                // the operands cover both infinities, NaN of both signs and both zeros.
                for (position, value) in problem.input.1.iter_mut().enumerate() {
                    if position % 6 == 1 {
                        *value = if position % 12 == 1 {
                            0.0
                        } else {
                            special(position / 6 + 4)
                        };
                    }
                }
                for (position, value) in problem.weight.1.iter_mut().enumerate() {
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
                    &format!("nonfinite form {form}"),
                    (&problem, &seed),
                    [true; 3],
                );
            }
        });
    }
}
