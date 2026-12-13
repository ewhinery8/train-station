//! `conv1d` forward values: IEEE value classes, every option form and extent, and the chain at
//! every kernel schedule, against the definition in `Problem::expected`.
use std::collections::BTreeSet;

use train_station::runtime::CpuFeatures;
use train_station::{ConvPadding, Tensor};

use super::{
    DEFAULT, FORMS, Problem, SPECIAL, assert_problem, assert_schedule, bits, finite, float_tensor,
    forced_kernels, form_problem, narrow_panel_runtimes, options, runtimes, spatial, special,
};

#[test]
fn every_value_class_triple_matches_the_one_term_definition() {
    let classes: Vec<f32> = (0..SPECIAL.len()).map(special).collect();
    for runtime in runtimes("conv1d") {
        runtime.enter(|| {
            // A pointwise conv: every input class (ten positions) times every weight class (ten
            // output channels), then with each bias class, rotated across the channels.
            let base = Problem {
                input: (vec![1, 1, 10], classes.clone()),
                weight: (vec![10, 1, 1], classes.clone()),
                bias: None,
                options: DEFAULT,
            };
            assert_problem("no bias", &base);

            for shift in 0..SPECIAL.len() {
                let rotated: Vec<f32> = (0..10).map(|channel| special(channel + shift)).collect();
                let biased = Problem {
                    bias: Some(rotated),
                    ..base.clone()
                };
                assert_problem("bias", &biased);
            }

            // One padded tap on each side: the padded zero meets every weight class, so an
            // infinite or NaN weight turns the edge outputs into NaN.
            let padded = Problem {
                weight: (vec![10, 1, 3], (0..30).map(special).collect()),
                options: options(1, ConvPadding::Zeros([1]), 1, 1),
                ..base.clone()
            };
            assert_problem("padded", &padded);
            let strided = Problem {
                options: options(2, ConvPadding::Zeros([2]), 2, 1),
                ..padded
            };
            assert_problem("strided padded", &strided);
        });
    }
}

#[test]
fn nan_and_infinity_publish_the_ieee_result_of_the_chain() {
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    for runtime in runtimes("conv1d") {
        runtime.enter(|| {
            // (input row, weight taps, bias, expected class); one input channel, two taps.
            type Case<'a> = (&'a [f32], &'a [f32], f32, fn(f32) -> bool);
            let cases: [Case<'_>; 6] = [
                (&[nan, 1.0, 2.0], &[1.0, 1.0], 0.0, f32::is_nan),
                (&[inf, 1.0, 2.0], &[0.0, 1.0], 0.0, f32::is_nan),
                (
                    &[inf, 1.0, 2.0],
                    &[1.0, 1.0],
                    f32::NEG_INFINITY,
                    f32::is_nan,
                ),
                (&[inf, 0.0, 0.0], &[1.0, 1.0], 1.0, |value| {
                    value == f32::INFINITY
                }),
                (&[1.0, 2.0, 3.0], &[1.0, 1.0], nan, f32::is_nan),
                (&[1.0, -2.0, 3.0], &[1.0, 1.0], f32::NEG_INFINITY, |value| {
                    value == f32::NEG_INFINITY
                }),
            ];

            for (input, weight, bias, check) in cases {
                let output = float_tensor(input, &[1, 1, 3])
                    .conv1d(
                        &float_tensor(weight, &[1, 1, 2]),
                        Some(&float_tensor(&[bias], &[1])),
                        DEFAULT,
                    )
                    .unwrap();
                assert!(check(output.to_vec::<f32>().unwrap()[0]), "{input:?}");
            }
        });
    }
}

#[test]
fn every_option_extent_and_empty_form_matches_the_definition_at_every_kernel() {
    let mut reached = BTreeSet::new();
    for runtime in runtimes("conv1d") {
        runtime.clear_selected_paths();
        runtime.enter(|| {
            for (index, form) in FORMS.iter().enumerate() {
                assert_problem(&format!("form {index}"), &form_problem(form, index as u32));
            }
        });

        assert_schedule(&runtime, "conv1d");
        reached.extend(runtime.selected_paths().iter().map(|path| path.name));
    }

    // Every host-available kernel actually ran, not only the automatic choice.
    for name in forced_kernels("conv1d", CpuFeatures::detect()) {
        assert!(reached.contains(name.as_str()), "{name} was not selected");
    }
}

#[test]
fn the_narrow_k_panel_schedule_matches_the_definition() {
    for runtime in narrow_panel_runtimes("conv1d") {
        runtime.enter(|| {
            for index in [16, 17] {
                assert_problem(
                    &format!("k64 form {index}"),
                    &form_problem(&FORMS[index], index as u32),
                );
            }
        });
        assert_schedule(&runtime, "conv1d");
    }
}

#[test]
fn output_extents_follow_the_floor_rule_and_the_same_padding_split() {
    // (length, kernel, options, output length, left padding) written from the formulas.
    let cases = [
        (9, 3, DEFAULT, 7, 0),
        (9, 3, options(2, ConvPadding::Valid, 1, 1), 4, 0),
        (9, 3, options(4, ConvPadding::Valid, 1, 1), 2, 0),
        (9, 4, options(1, ConvPadding::Same, 1, 1), 9, 1),
        (9, 3, options(1, ConvPadding::Same, 3, 1), 9, 3),
        (5, 3, options(1, ConvPadding::Zeros([4]), 1, 1), 11, 4),
        (4, 2, options(3, ConvPadding::Zeros([1]), 2, 1), 2, 1),
    ];
    for (length, kernel, options, out_length, left) in cases {
        let output = Tensor::zeros(&[1, 1, length])
            .unwrap()
            .conv1d(&Tensor::zeros(&[1, 1, kernel]).unwrap(), None, options)
            .unwrap();
        assert_eq!(output.shape(), &[1, 1, out_length], "{options:?}");
        assert_eq!(spatial(length, kernel, &options), (left, out_length));
    }
}

#[test]
fn nonfinite_operands_in_longer_chains_match_the_definition() {
    for runtime in runtimes("conv1d") {
        runtime.enter(|| {
            for (index, form) in [FORMS[1], FORMS[5], FORMS[16], FORMS[20], FORMS[24]]
                .iter()
                .enumerate()
            {
                let mut problem = form_problem(form, 90 + index as u32);
                // Sparse special values keep most outputs finite and make some nonfinite.
                for (position, value) in problem.input.1.iter_mut().enumerate() {
                    if position % 29 == 3 {
                        *value = special(position / 29);
                    }
                }

                for (position, value) in problem.weight.1.iter_mut().enumerate() {
                    if position % 31 == 7 {
                        *value = special(position / 31 + 2);
                    }
                }

                if let Some(bias) = problem.bias.as_mut() {
                    bias[0] = special(index + 2);
                }

                assert_problem("sparse specials", &problem);
            }
        });
    }
}

#[test]
fn the_output_is_fresh_contiguous_storage_and_the_inputs_are_untouched() {
    let input = float_tensor(&finite(2 * 3 * 9, 60), &[2, 3, 9]);
    let weight = float_tensor(&finite(4 * 3 * 3, 61), &[4, 3, 3]);
    let before = (bits(&input), bits(&weight));
    let output = input
        .conv1d(&weight, None, options(1, ConvPadding::Zeros([1]), 1, 1))
        .unwrap();

    assert!(output.layout().is_contiguous());
    assert_eq!((bits(&input), bits(&weight)), before);

    // Equal inputs give equal outputs bit for bit, run after run.
    let again = input
        .conv1d(&weight, None, options(1, ConvPadding::Zeros([1]), 1, 1))
        .unwrap();
    assert_eq!(bits(&output), bits(&again));
}
