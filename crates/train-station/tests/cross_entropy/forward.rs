//! Forward values: value classes, forms, option classes, wide rows and bitwise invariance.
use train_station::{CrossEntropyOptions, LossReduction};

use super::{
    Call, EMPTY_FORMS, FORMS, KERNEL, REDUCTIONS, SPECIAL, assert_call, bits, finite, float_tensor,
    index_tensor, options, runtimes, special,
};

/// Every value class through the logits of a row, targeted at and away from it, with ignored rows.
#[test]
fn every_value_class_through_the_logits_matches_the_definition() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // Row r holds finite values with class r at column r.
            let mut logits = finite(100, 1);
            for row in 0..SPECIAL.len() {
                logits[row * 10 + row] = special(row);
            }

            for (shift, ignore) in [(0usize, 0usize), (1, 3), (4, 0), (7, 2)] {
                let target: Vec<i64> = (0..10)
                    .map(|row| {
                        if ignore != 0 && row % ignore == 0 {
                            -100
                        } else {
                            ((row + shift) % 10) as i64
                        }
                    })
                    .collect();
                for reduction in REDUCTIONS {
                    for smoothing in [0.0, 0.2, 0.5, 1.0] {
                        let call = Call {
                            logits: (vec![10, 10], logits.clone()),
                            target: (vec![10], target.clone()),
                            options: options(reduction, -100, smoothing),
                            default: false,
                        };
                        assert_call("classes", &call);
                    }
                }
            }
        });
    }
}

#[test]
fn every_extent_rank_ignore_and_empty_form_matches_the_definition_at_every_option() {
    let mut reached = std::collections::BTreeSet::new();
    for runtime in runtimes() {
        runtime.clear_selected_paths();
        runtime.enter(|| {
            for (index, &(shape, ignored)) in FORMS.iter().enumerate() {
                for reduction in REDUCTIONS {
                    for smoothing in [0.0, 0.2] {
                        let call = Call::form(
                            (shape, ignored),
                            options(reduction, -100, smoothing),
                            index as u32,
                        );
                        assert_call(&format!("form {index}"), &call);
                    }
                }

                let mut default = Call::form((shape, ignored), CrossEntropyOptions::new(), 9);
                default.default = true;
                assert_call(&format!("default form {index}"), &default);
            }

            // No rows or no classes: only ignored targets can address them.
            for (index, &shape) in EMPTY_FORMS.iter().enumerate() {
                for reduction in REDUCTIONS {
                    for smoothing in [0.0, 0.2, 1.0] {
                        let call = Call::form(
                            (shape, 1),
                            options(reduction, -100, smoothing),
                            index as u32,
                        );
                        assert_call(&format!("empty form {index}"), &call);
                    }
                }
            }
        });
        reached.extend(runtime.selected_paths().iter().map(|path| path.name));
    }

    assert!(reached.contains(KERNEL), "{KERNEL} was not selected");
}

#[test]
fn the_default_call_is_the_default_options_call_and_every_configuration_agrees_bitwise() {
    let calls: Vec<Call> = FORMS
        .iter()
        .enumerate()
        .map(|(index, &(shape, ignored))| {
            Call::form(
                (shape, ignored),
                CrossEntropyOptions::new(),
                50 + index as u32,
            )
        })
        .collect();
    let mut baseline: Option<Vec<Vec<u32>>> = None;
    for runtime in runtimes() {
        runtime.enter(|| {
            let outputs: Vec<Vec<u32>> = calls
                .iter()
                .map(|call| {
                    let default = Call {
                        default: true,
                        ..call.clone()
                    };
                    let explicit = bits(&call.run());
                    assert_eq!(bits(&default.run()), explicit, "default is the options");
                    explicit
                })
                .collect();
            match &baseline {
                None => baseline = Some(outputs),
                Some(first) => {
                    assert_eq!(&outputs, first, "dispatch or worker budget changed bits")
                }
            }
        });
    }

    let defaults = CrossEntropyOptions::new();
    assert_eq!(defaults, CrossEntropyOptions::default());
    assert_eq!(defaults.reduction(), LossReduction::Mean);
    assert_eq!(defaults.ignore_index(), -100);
    assert_eq!(defaults.label_smoothing().to_bits(), 0.0f64.to_bits());
}

#[test]
fn every_reduction_ignore_index_and_smoothing_class_follows_the_definition() {
    let smoothings = [
        0.0,
        -0.0,
        1e-300,
        1e-9,
        0.1,
        0.5,
        0.999,
        1.0,
        -0.1,
        f64::NAN,
        f64::NEG_INFINITY,
    ];

    for runtime in runtimes() {
        runtime.enter(|| {
            let unsmoothed = |reduction| {
                let call = Call::form((&[5, 7], 0), options(reduction, -100, 0.0), 3);
                bits(&call.run())
            };
            let mut distinct = std::collections::BTreeSet::new();
            for reduction in REDUCTIONS {
                for smoothing in smoothings {
                    let call = Call::form((&[5, 7], 0), options(reduction, -100, smoothing), 3);
                    assert_call(&format!("smoothing {smoothing:e}"), &call);
                    if smoothing.is_nan() || smoothing <= 0.0 {
                        // Zero, negative and NaN smoothing take the unsmoothed branch exactly.
                        assert_eq!(bits(&call.run()), unsmoothed(reduction), "{smoothing:e}");
                    } else if reduction == LossReduction::Mean {
                        distinct.insert(bits(&call.run()));
                    }
                }
            }

            // Each positive smoothing is its own call, not the shape's cached result.
            assert!(distinct.len() >= 5, "{} distinct results", distinct.len());

            // An ignored index inside, at the edge of and outside the class range, or extreme.
            for ignore in [-100i64, -1, 0, 2, 6, 7, 1000, i64::MAX, i64::MIN] {
                for reduction in REDUCTIONS {
                    for smoothing in [0.0, 0.3] {
                        let call = Call {
                            logits: (vec![5, 7], finite(35, 8)),
                            target: (vec![5], vec![ignore, 3, ignore, 0, 6]),
                            options: options(reduction, ignore, smoothing),
                            default: false,
                        };
                        assert_call(&format!("ignore {ignore}"), &call);
                    }
                }
            }

            // A target that is the default ignored index is not ignored under another index
            // and is then an invalid class.
            let call = Call::form((&[2, 3], 0), options(LossReduction::Sum, 7, 0.0), 1);
            let error = float_tensor(&call.logits.1, &[2, 3])
                .cross_entropy_with(&index_tensor(&[-100, 1], &[2]), call.options)
                .and_then(|loss| loss.to_vec::<f32>().map(|_| ()))
                .unwrap_err();
            assert_eq!(error.kind(), train_station::ErrorKind::Index);
        });
    }
}

#[test]
fn huge_tiny_constant_and_offset_rows_keep_their_normalizers() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (label, row) in [
                ("huge", vec![1e30f32, -1e30, 1e30, -1e30, 0.0]),
                ("extreme", vec![3e38, -3e38, 3e38, -1e38, 5.0]),
                (
                    "tiny",
                    vec![
                        f32::from_bits(1),
                        -f32::from_bits(1),
                        f32::from_bits(3),
                        0.0,
                        f32::MIN_POSITIVE,
                    ],
                ),
                ("offset", vec![1e8, 1e8 + 8.0, 1e8 + 16.0, 1e8 + 8.0, 1e8]),
                ("constant", vec![1e38; 5]),
                ("zeros", vec![0.0; 5]),
                ("spread", vec![-80.0, 0.0, 30.0, 85.0, -2.5]),
            ] {
                for reduction in REDUCTIONS {
                    for smoothing in [0.0, 0.2] {
                        for target in [0i64, 2, 4] {
                            let call = Call {
                                logits: (vec![1, 5], row.clone()),
                                target: (vec![1], vec![target]),
                                options: options(reduction, -100, smoothing),
                                default: false,
                            };
                            assert_call(label, &call);
                        }
                    }
                }
            }

            // A constant row has the uniform loss ln(C) at every target; one class has zero loss.
            let uniform = float_tensor(&[0.5; 8], &[1, 8]);
            let loss = uniform
                .cross_entropy(&index_tensor(&[3], &[1]))
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert!((f64::from(loss[0]) - 8f64.ln()).abs() < 1e-6);

            let single = float_tensor(&[123.0], &[1, 1]);
            let loss = single.cross_entropy(&index_tensor(&[0], &[1])).unwrap();
            assert_eq!(loss.to_vec::<f32>().unwrap(), [0.0]);
        });
    }
}

#[test]
fn sparse_nonfinite_logits_poison_only_the_rows_the_definition_says() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (index, &(shape, ignored)) in [
                (&[6usize, 17][..], 0usize),
                (&[2, 33, 3], 3),
                (&[5, 300], 2),
                (&[4, 9], 0),
            ]
            .iter()
            .enumerate()
            {
                for reduction in REDUCTIONS {
                    for smoothing in [0.0, 0.4] {
                        let mut call = Call::form(
                            (shape, ignored),
                            options(reduction, -100, smoothing),
                            90 + index as u32,
                        );
                        // Sparse specials keep some rows finite and make others nonfinite.
                        for (position, value) in call.logits.1.iter_mut().enumerate() {
                            if position % 41 == 3 {
                                *value = special(position / 41);
                            }
                        }
                        assert_call("sparse specials", &call);
                    }
                }
            }
        });
    }
}
