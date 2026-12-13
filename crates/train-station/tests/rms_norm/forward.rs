//! Forward values: value classes, forms, epsilon classes, wide statistics and bitwise invariance.
use train_station::runtime::CpuFeatures;

use super::{
    Call, DEFAULT_EPSILON, FORMS, SPECIAL, assert_call, bits, finite, float_tensor, forced_kernels,
    runtimes, special,
};

/// Every ordered pair of ten value classes through input and weight, and every extent form.
#[test]
fn every_value_class_through_input_and_weight_matches_the_definition() {
    let classes: Vec<f32> = (0..SPECIAL.len()).map(special).collect();
    for runtime in runtimes() {
        runtime.enter(|| {
            // Row r holds finite values with class r at column r: a nonfinite class makes the
            // whole row nonfinite, finite classes (zero, subnormal, one, -pi, max) normalize.
            let mut input = finite(100, 1);
            for row in 0..10 {
                input[row * 10 + row] = classes[row];
            }

            for epsilon in [None, Some(1e-5), Some(0.0)] {
                for shift in 0..10 {
                    let rotated: Vec<f32> = (0..10).map(|column| special(column + shift)).collect();
                    for weight in [None, Some(classes.clone()), Some(rotated)] {
                        assert_call(
                            "classes",
                            &Call {
                                input: (vec![10, 10], input.clone()),
                                shape: vec![10],
                                weight,
                                epsilon,
                            },
                        );
                    }
                }
            }
        });
    }
}

#[test]
fn every_extent_rank_weight_and_empty_form_matches_the_definition_at_every_kernel() {
    let mut reached = std::collections::BTreeSet::new();
    for runtime in runtimes() {
        runtime.clear_selected_paths();
        runtime.enter(|| {
            for (index, form) in FORMS.iter().enumerate() {
                assert_call(&format!("form {index}"), &Call::form(form, index as u32));
            }
        });

        reached.extend(runtime.selected_paths().iter().map(|path| path.name));
    }

    for name in forced_kernels(CpuFeatures::detect()) {
        assert!(reached.contains(name), "{name} was not selected");
    }
}

#[test]
fn the_default_call_is_the_explicit_f32_epsilon_call_and_every_configuration_agrees_bitwise() {
    let calls: Vec<Call> = FORMS
        .iter()
        .enumerate()
        .map(|(index, form)| Call::form(form, 50 + index as u32))
        .collect();
    let mut baseline: Option<Vec<Vec<u32>>> = None;
    for runtime in runtimes() {
        runtime.enter(|| {
            let outputs: Vec<Vec<u32>> = calls
                .iter()
                .map(|call| {
                    let explicit = Call {
                        epsilon: Some(DEFAULT_EPSILON),
                        ..call.clone()
                    };
                    let default = bits(&call.run());
                    assert_eq!(default, bits(&explicit.run()), "default is f32::EPSILON");
                    default
                })
                .collect();

            match &baseline {
                None => baseline = Some(outputs),
                Some(first) => assert_eq!(&outputs, first, "kernel or worker budget changed bits"),
            }
        });
    }
}

#[test]
fn epsilon_of_every_class_follows_the_definition_and_each_bit_pattern_is_its_own_call() {
    // Row 0 is generic, row 1 constant, row 2 zeros (mean square zero), row 3 tiny, row 4 huge.
    let mut values = finite(17, 9);
    values.extend([1.0; 17]);
    values.extend([0.0; 17]);
    values.extend((0..17).map(|index| f32::from_bits(1 + index as u32 % 3)));
    values.extend((0..17).map(|index| if index % 2 == 0 { 3e38 } else { -3e38 }));

    let weight = finite(17, 10);
    let epsilons = [
        DEFAULT_EPSILON,
        1e-5,
        0.0,
        -0.0,
        0.5,
        1e-30,
        1e30,
        1e300,
        5e-324,
        -1e-3,
        -100.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];

    for runtime in runtimes() {
        runtime.enter(|| {
            let mut distinct = std::collections::BTreeSet::new();
            for epsilon in epsilons {
                for weighted in [false, true] {
                    let call = Call {
                        input: (vec![5, 17], values.clone()),
                        shape: vec![17],
                        weight: weighted.then(|| weight.clone()),
                        epsilon: Some(epsilon),
                    };
                    assert_call(&format!("epsilon {epsilon:e}"), &call);
                    if !weighted {
                        distinct.insert(bits(&call.run()));
                    }
                }
            }

            // Different epsilons produced different results for the same shape and weight
            // presence: the epsilon bits key the call, not only the shape.
            assert!(distinct.len() >= 6, "{} distinct results", distinct.len());

            // An infinite epsilon zeroes rstd: finite rows give +0 or -0; a NaN epsilon gives NaN.
            let infinite = Call {
                input: (vec![1, 4], vec![1.0, 2.0, 3.0, 4.0]),
                shape: vec![4],
                weight: None,
                epsilon: Some(f64::INFINITY),
            };
            assert!(
                infinite
                    .run()
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .all(|value| *value == 0.0)
            );
            let nan = Call {
                epsilon: Some(f64::NAN),
                ..infinite
            };
            assert!(
                nan.run()
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .all(|value| value.is_nan())
            );

            // A zero row at epsilon zero divides zero by zero: NaN; at a positive epsilon it is 0.
            let zeros = float_tensor(&[0.0; 3], &[1, 3]);
            assert!(
                zeros
                    .rms_norm_eps(&[3], None, 0.0)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .all(|value| value.is_nan())
            );
            assert_eq!(
                zeros.rms_norm(&[3], None).unwrap().to_vec::<f32>().unwrap(),
                [0.0; 3]
            );
        });
    }
}

#[test]
fn huge_tiny_constant_and_offset_rows_keep_their_wide_statistics() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (label, row) in [
                ("huge", vec![3e38f32, -3e38, 3e38, -3e38]),
                (
                    "tiny",
                    vec![
                        f32::from_bits(1),
                        -f32::from_bits(1),
                        f32::from_bits(3),
                        0.0,
                    ],
                ),
                ("offset", vec![1e8, 1e8 + 8.0, 1e8 + 16.0, 1e8 + 8.0]),
                ("constant", vec![1e38; 4]),
            ] {
                for epsilon in [0.0, 1e-5, DEFAULT_EPSILON] {
                    assert_call(
                        label,
                        &Call {
                            input: (vec![1, 4], row.clone()),
                            shape: vec![4],
                            weight: None,
                            epsilon: Some(epsilon),
                        },
                    );
                }
            }

            // The squares are summed in F64: a row of +-3e38 has RMS 3e38 and unit values +-1
            // where F32 squares would overflow, and a constant row of ones is exactly one.
            let huge = float_tensor(&[3e38, -3e38], &[2]);
            assert_eq!(
                huge.rms_norm_eps(&[2], None, 0.0)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap(),
                [1.0, -1.0]
            );

            let ones = float_tensor(&[1.0; 5], &[5]);
            assert_eq!(
                ones.rms_norm_eps(&[5], None, 0.0)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap(),
                [1.0; 5]
            );
        });
    }
}

#[test]
fn sparse_nonfinite_input_and_weight_poison_only_what_the_definition_says() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (index, form) in [
                (&[6usize, 17][..], &[17usize][..], true),
                (&[2, 3, 33], &[33], true),
                (&[5, 300], &[300], true),
                (&[4, 9], &[9], false),
            ]
            .into_iter()
            .enumerate()
            {
                let mut call = Call::form(&(form.0, form.1, form.2), 90 + index as u32);

                // Sparse specials keep some rows finite and make others nonfinite.
                for (position, value) in call.input.1.iter_mut().enumerate() {
                    if position % 41 == 3 {
                        *value = special(position / 41);
                    }
                }

                for (position, value) in call.weight.iter_mut().flatten().enumerate() {
                    if position % 5 == 2 {
                        *value = special(position / 5 + 2);
                    }
                }

                assert_call("sparse specials", &call);
            }
        });
    }
}
