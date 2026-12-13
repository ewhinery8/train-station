//! Gradients: every demand mask over the query, key, value and float mask for each form and mask
//! kind, signed and nonfinite seeds, operands and scales, a shared operand, a refused seed,
//! accumulation, and the empty boundary. A Boolean mask has no gradient.
use train_station::{AttentionOptions, BackwardOptions, ErrorKind, Tensor};

use super::{
    Call, EMPTY_FORMS, FORMS, KernelRuntime, SPECIAL, assert_values, bits, float_tensor, runtimes,
    runtimes_by_kernel, special,
};

/// Dyadic seed values (multiples of 1/8 in [-1, 1)), so the seed sums are exact.
fn seed_values(count: usize, salt: u32) -> Vec<f32> {
    (0..count)
        .map(|index| (((index as u32 * 5 + salt * 3) % 16) as f32 - 8.0) * 0.125)
        .collect()
}

fn tracked(call: &Call, demand: [bool; 4]) -> (Vec<Tensor>, Tensor) {
    let tensors: Vec<Tensor> = call
        .tensors()
        .into_iter()
        .enumerate()
        .map(|(ordinal, tensor)| {
            if demand[ordinal] {
                tensor.requires_grad(true).unwrap()
            } else {
                tensor
            }
        })
        .collect();
    let output = call.apply(&tensors).unwrap();
    (tensors, output)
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

/// The demand with every differentiable operand tracked, or only those in `mask` bits.
fn demand(call: &Call, mask: u32) -> [bool; 4] {
    let float = call.float_mask();
    [
        mask & 1 != 0,
        mask & 2 != 0,
        mask & 4 != 0,
        mask & 8 != 0 && float,
    ]
}

/// Runs `call` with `demand` tracked in every runtime and checks each published gradient against
/// the definition and that an untracked operand received none.
fn check(
    runtimes: &[KernelRuntime],
    (label, call): (&str, &Call),
    (demand, seed): ([bool; 4], &[f32]),
) {
    let expected = call.gradients(seed);
    for (name, runtime) in runtimes {
        runtime.enter(|| {
            let (tensors, output) = tracked(call, demand);
            backward(&output, seed, false);
            for (ordinal, tensor) in tensors.iter().enumerate() {
                if !demand[ordinal] {
                    assert!(
                        tensor.grad().is_none(),
                        "{label} {name:?}: operand {ordinal}"
                    );
                    continue;
                }
                let gradient = tensor
                    .grad()
                    .unwrap_or_else(|| panic!("{label} {name:?}: gradient {ordinal} missing"));
                assert_eq!(gradient.shape(), tensor.shape(), "{label}: shape {ordinal}");
                assert_values(
                    &format!("{label} {name:?} gradient {ordinal}"),
                    &gradient.to_vec::<f32>().unwrap(),
                    expected[ordinal].as_ref().unwrap(),
                );
            }
        });
    }
}

/// The call for mask kind `kind`: none, Boolean, float, causal.
fn variant(plain: &Call, kind: usize, seed: u32) -> Call {
    let scores = {
        let geometry = plain.geometry();
        [geometry.prefix, vec![geometry.queries, geometry.keys]].concat()
    };

    match kind {
        0 => plain.clone(),
        1 => plain
            .clone()
            .with_bool_mask(&scores[scores.len() - 2..], seed),
        2 => plain.clone().with_float_mask(&scores, seed),
        _ => plain
            .clone()
            .with_options(AttentionOptions::new().with_causal(true)),
    }
}

fn output_count(call: &Call) -> usize {
    call.output_shape().iter().product()
}

#[test]
fn every_demand_mask_and_form_receives_the_definition_gradient() {
    let runtimes = runtimes_by_kernel();
    for (index, &(query, key, value)) in FORMS.iter().enumerate() {
        if query[query.len() - 1] == 0 {
            continue;
        }
        for kind in 0..4 {
            let call = variant(&Call::form((query, key, value), index as u32), kind, 3);
            let seed = seed_values(output_count(&call), index as u32);

            // Every demand mask on the small forms, the full demand on the rest.
            let masks: Vec<u32> = if index < 4 {
                (1..16).collect()
            } else {
                vec![15]
            };
            for mask in masks {
                let tracked = demand(&call, mask);
                if tracked.iter().all(|&flag| !flag) {
                    continue;
                }

                check(
                    &runtimes,
                    (&format!("form {index} kind {kind} mask {mask}"), &call),
                    (tracked, &seed),
                );
            }
        }
    }
}

#[test]
fn signed_and_nonfinite_seeds_follow_the_definition() {
    let runtimes = runtimes_by_kernel();
    for (index, &(query, key, value)) in FORMS[1..3].iter().enumerate() {
        for kind in 0..4 {
            let call = variant(&Call::form((query, key, value), index as u32 + 20), kind, 2);
            let count = output_count(&call);
            let all = demand(&call, 15);
            for class in 0..SPECIAL.len() {
                // The largest finite seed overflows the F32 products; use a large one.
                let big = if class == 9 { 1e30 } else { special(class) };
                let mut seed = seed_values(count, 1);
                seed[0] = big;
                check(
                    &runtimes,
                    (&format!("form {index} kind {kind} seed {class}"), &call),
                    (all, &seed),
                );
                let mut last = seed_values(count, 2);
                last[count - 1] = big;
                check(
                    &runtimes,
                    (
                        &format!("form {index} kind {kind} last seed {class}"),
                        &call,
                    ),
                    (all, &last),
                );
            }

            for class in [0, 2, 3, 5, 6] {
                let seed = vec![special(class); count];
                check(
                    &runtimes,
                    (&format!("form {index} kind {kind} all seed {class}"), &call),
                    (all, &seed),
                );
            }
        }
    }
}

#[test]
fn nonfinite_operands_masks_and_scales_follow_the_definition() {
    let runtimes = runtimes_by_kernel();
    let plain = Call::form((&[3, 5], &[7, 5], &[7, 4]), 30);
    let seed = seed_values(12, 3);
    for class in 0..SPECIAL.len() {
        for operand in 0..4 {
            let mut call = plain.clone().with_float_mask(&[3, 7], 5);
            let slot = 1 + operand * 2;

            match operand {
                0 => call.query.values[slot] = special(class),
                1 => call.key.values[slot] = special(class),
                2 => call.value.values[slot] = special(class),
                _ => {
                    if let Some((_, super::MaskValues::Float(values))) = &mut call.mask {
                        values[slot] = special(class);
                    }
                }
            }

            // The largest finite value overflows the F32 scores; use a large one.
            if class == 9 && operand != 2 {
                continue;
            }

            check(
                &runtimes,
                (&format!("operand {operand} class {class}"), &call),
                (demand(&call, 15), &seed),
            );
        }
    }

    for scale in [
        0.5,
        -0.5,
        0.0,
        1e-40,
        1e30,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        for kind in [0, 2, 3] {
            let call = variant(&plain, kind, 4).with_options(
                AttentionOptions::new()
                    .with_scale(Some(scale))
                    .with_causal(kind == 3),
            );
            check(
                &runtimes,
                (&format!("scale {scale} kind {kind}"), &call),
                (demand(&call, 15), &seed),
            );
        }
    }
}

#[test]
fn a_shared_operand_accumulates_the_gradient_of_every_role() {
    let seed = seed_values(8, 1);
    let roles = Call::form((&[4, 2], &[4, 2], &[4, 2]), 1);
    let shared = {
        let mut call = roles.clone();
        call.key = call.query.clone();
        call.value = call.query.clone();
        call
    };

    // The self-attention gradient is the sum of the query, key and value role gradients.
    let separate = shared.gradients(&seed);
    for runtime in runtimes() {
        runtime.enter(|| {
            let input = shared.query.tensor().requires_grad(true).unwrap();
            let output = input.scaled_dot_product_attention(&input, &input).unwrap();
            backward(&output, &seed, false);
            let got = input.grad().unwrap().to_vec::<f32>().unwrap();
            let want: Vec<_> = (0..8)
                .map(|index| {
                    let parts = [0, 1, 2].map(|role| separate[role].as_ref().unwrap()[index]);
                    super::Expected {
                        value: parts.iter().map(|part| part.value).sum(),
                        scale: parts.iter().map(|part| part.scale).sum(),
                    }
                })
                .collect();

            assert_values("shared", &got, &want);
        });
    }
}

#[test]
fn a_refused_seed_publishes_nothing_and_retained_backward_accumulates() {
    let call = Call::form((&[3, 5], &[7, 5], &[7, 4]), 11).with_float_mask(&[3, 7], 2);
    let seed = seed_values(12, 1);
    for runtime in runtimes() {
        runtime.enter(|| {
            let (tensors, output) = tracked(&call, [true; 4]);

            // A seed of the wrong shape, rank or dtype is refused and nothing is published.
            for bad in [
                float_tensor(&seed[..11], &[11]),
                float_tensor(&seed, &[4, 3]),
            ] {
                let outcome =
                    output.backward_with(BackwardOptions::new().with_seed(bad).with_retain(false));
                assert!(outcome.is_err());
                assert!(tensors.iter().all(|tensor| tensor.grad().is_none()));
            }

            // A retained pass followed by a final pass doubles every gradient.
            backward(&output, &seed, true);
            let first: Vec<Vec<u32>> = tensors
                .iter()
                .map(|tensor| bits(&tensor.grad().unwrap()))
                .collect();

            backward(&output, &seed, false);
            for (ordinal, tensor) in tensors.iter().enumerate() {
                let doubled: Vec<f32> = first[ordinal]
                    .iter()
                    .map(|&value| f32::from_bits(value) * 2.0)
                    .collect();
                assert_eq!(
                    bits(&tensor.grad().unwrap()),
                    doubled
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    "operand {ordinal}"
                );
            }
        });
    }
}

#[test]
fn the_empty_boundary_gradient_is_the_signed_seed_sum_times_zero_and_the_mask_has_none() {
    let runtimes = runtimes();
    for (index, &(query, key, value)) in EMPTY_FORMS.iter().enumerate() {
        let call = Call::form((query, key, value), index as u32);
        let count = output_count(&call);
        let sums = [
            vec![-1.0f32; count],
            seed_values(count, 1),
            vec![-0.0; count],
            vec![f32::NAN; count],
            vec![f32::INFINITY; count],
        ];
        for (position, seed) in sums.iter().enumerate() {
            // A float sum of nothing is negative zero; the kernel's seed sum starts at positive zero.
            let total = seed.iter().fold(0.0f32, |sum, &value| sum + value);
            let want = total * 0.0;

            for runtime in &runtimes {
                runtime.enter(|| {
                    let masked = call.clone().with_float_mask(&[1], 1);
                    let (tensors, output) = tracked(&masked, [true; 4]);
                    backward(&output, seed, false);

                    for tensor in &tensors[..3] {
                        let gradient = tensor.grad().unwrap().to_vec::<f32>().unwrap();
                        for value in gradient {
                            if want.is_nan() {
                                assert!(value.is_nan(), "empty {index} seed {position}");
                            } else {
                                assert_eq!(
                                    value.to_bits(),
                                    want.to_bits(),
                                    "empty {index} seed {position}"
                                );
                            }
                        }
                    }

                    assert!(
                        tensors[3].grad().is_none(),
                        "empty {index}: the mask has no gradient"
                    );
                });
            }
        }
    }
}

#[test]
fn errors_arrive_at_the_call_or_the_materialization_and_leave_every_leaf_without_a_gradient() {
    let call = Call::form((&[3, 5], &[7, 5], &[7, 4]), 11).with_float_mask(&[3, 7], 2);
    let seed = seed_values(12, 1);
    let causal = AttentionOptions::new().with_causal(true);
    let plain = AttentionOptions::new();
    for runtime in runtimes() {
        runtime.enter(|| {
            let leaves: Vec<Tensor> = call
                .tensors()
                .into_iter()
                .map(|tensor| tensor.requires_grad(true).unwrap())
                .collect();
            let (query, key, value, mask) = (&leaves[0], &leaves[1], &leaves[2], &leaves[3]);

            // A refused call fails at the call itself, with every operand a requires-grad leaf,
            // and records nothing on the leaves.
            let narrow_key = float_tensor(&[0.5; 28], &[7, 4])
                .requires_grad(true)
                .unwrap();
            let narrow_mask = float_tensor(&[0.5; 12], &[3, 4])
                .requires_grad(true)
                .unwrap();
            let doubles = Tensor::from_slice(&[1.0f64; 28])
                .unwrap()
                .reshape(&[7, 4])
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let refused = [
                (
                    query.scaled_dot_product_attention_with(&narrow_key, value, None, plain),
                    ErrorKind::Shape,
                ),
                (
                    query.scaled_dot_product_attention_with(key, value, Some(&narrow_mask), plain),
                    ErrorKind::Shape,
                ),
                (
                    query.scaled_dot_product_attention_with(key, &doubles, Some(mask), causal),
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
            assert!(leaves.iter().all(|leaf| leaf.grad().is_none()));

            // A failing producer upstream of a demanded operand fails the call or its first read
            // with Index, and never publishes a gradient to any leaf.
            let source = Tensor::from_iter(vec![0.25f32; 35], &[35])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let positions: Vec<i64> = (0..35).map(|at| if at == 1 { 99 } else { at }).collect();
            let bad_index = Tensor::from_iter(positions, &[35]).unwrap();
            let outcome = source
                .gather(0, &bad_index)
                .and_then(|flat| flat.reshape(&[7, 5]))
                .and_then(|bad| {
                    query.scaled_dot_product_attention_with(&bad, value, Some(mask), plain)
                })
                .and_then(|output| {
                    output
                        .backward_with(
                            BackwardOptions::new()
                                .with_seed(float_tensor(&seed, output.shape()))
                                .with_retain(false),
                        )
                        .map(|_| ())
                });

            assert_eq!(outcome.unwrap_err().kind(), ErrorKind::Index);
            assert!(source.grad().is_none() && leaves.iter().all(|leaf| leaf.grad().is_none()));

            // The same leaves then serve a valid graph with exactly the definition gradient.
            let output = call.apply(&leaves).unwrap();
            backward(&output, &seed, false);
            let want = call.gradients(&seed);
            for (ordinal, leaf) in leaves.iter().enumerate() {
                assert_values(
                    &format!("clean gradient {ordinal}"),
                    &leaf.grad().unwrap().to_vec::<f32>().unwrap(),
                    want[ordinal].as_ref().unwrap(),
                );
            }
        });
    }
}
