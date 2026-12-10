//! `cross_entropy` gradients: every reduction, smoothing and form for the logits, signed and
//! nonfinite seeds and operands, empty forms, a shared operand, accumulation, a refused seed, an
//! invalid target and the retained target snapshot. The class indices have no gradient.
use train_station::{BackwardOptions, ErrorKind, LossReduction, Tensor};

use super::{
    Call, EMPTY_FORMS, FORMS, REDUCTIONS, SPECIAL, agrees, dyadic, float_tensor, index_tensor,
    options, runtimes, special,
};

/// The definition gradient of every logit for `seed`: the log-softmax VJP `c - p * sum(c)` of
/// the loss contributions `c`, in F64.
fn gradient(call: &Call, seed: &[f32]) -> Vec<super::Expected> {
    let (classes, spatial, rows) = super::geometry(&call.logits.0);
    let (alpha, beta, smoothed) = call.weights();
    let valid = call.valid() as f64;

    let mut out = vec![
        super::Expected {
            value: 0.0,
            scale: 0.0
        };
        call.logits.1.len()
    ];

    for row in 0..rows {
        let (batch, position) = (row / spatial, row % spatial);
        let slot = |class: usize| (batch * classes + class) * spatial + position;
        let Some((max, shift)) = call.normalizer(row) else {
            for class in 0..classes {
                out[slot(class)].value = f32::NAN;
            }
            continue;
        };
        if call.ignored(row) {
            continue;
        }
        let seed = f64::from(
            seed[if call.options.reduction() == LossReduction::None {
                row
            } else {
                0
            }],
        );
        let scaled = if call.options.reduction() == LossReduction::Mean {
            seed / valid
        } else {
            seed
        };
        let values = call.row_values(row);
        let target = call.target.1[row] as usize;
        let contribution: Vec<f64> = (0..classes)
            .map(|class| {
                let nll = if class == target {
                    -(scaled * alpha)
                } else {
                    0.0
                };
                if smoothed { nll - scaled * beta } else { nll }
            })
            .collect();
        let total: f64 = contribution.iter().sum();
        let magnitude: f64 = contribution.iter().map(|value| value.abs()).sum();

        for class in 0..classes {
            let probability = (values[class] - max - shift).exp();
            out[slot(class)] = super::Expected {
                value: (contribution[class] - probability * total) as f32,
                scale: contribution[class].abs() + probability * magnitude,
            };
        }
    }

    out
}

fn backward(loss: &Tensor, seed: &[f32], retain: bool) {
    loss.backward_with(
        BackwardOptions::new()
            .with_seed(float_tensor(seed, loss.shape()))
            .with_retain(retain),
    )
    .unwrap();
}

fn assert_gradient(label: &str, tensor: &Tensor, (shape, want): (&[usize], &[super::Expected])) {
    let gradient = tensor
        .grad()
        .unwrap_or_else(|| panic!("{label}: gradient missing"));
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

/// Runs one call from a tracked logits leaf and checks the published gradient.
fn check(label: &str, call: &Call, seed: &[f32]) {
    let logits = float_tensor(&call.logits.1, &call.logits.0)
        .requires_grad(true)
        .unwrap();
    let target = index_tensor(&call.target.1, &call.target.0);
    let loss = logits.cross_entropy_with(&target, call.options).unwrap();

    backward(&loss, seed, false);
    assert_gradient(label, &logits, (&call.logits.0, &gradient(call, seed)));
}

fn seed_for(call: &Call, salt: u32) -> Vec<f32> {
    let count = if call.options.reduction() == LossReduction::None {
        call.target.1.len()
    } else {
        1
    };
    dyadic(count, salt)
        .iter()
        .map(|value| value + 0.5)
        .collect()
}

#[test]
fn every_reduction_smoothing_and_form_receives_the_definition_gradient() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (index, &(shape, ignored)) in FORMS.iter().enumerate() {
                for reduction in REDUCTIONS {
                    for smoothing in [0.0, 0.3, 1.0] {
                        let call = Call::form(
                            (shape, ignored),
                            options(reduction, -100, smoothing),
                            index as u32 + 3,
                        );
                        let seed = seed_for(&call, index as u32 + 2);
                        check(&format!("form {index}"), &call, &seed);
                    }
                }
            }

            for (index, &shape) in EMPTY_FORMS.iter().enumerate() {
                for reduction in REDUCTIONS {
                    let call = Call::form((shape, 1), options(reduction, -100, 0.2), index as u32);
                    let seed = seed_for(&call, 1);
                    check(&format!("empty form {index}"), &call, &seed);
                }
            }
        });
    }
}

#[test]
fn every_ignore_index_and_smoothing_class_follows_the_definition_gradient() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for ignore in [-100i64, -1, 0, 2, 6, 7, i64::MAX, i64::MIN] {
                for smoothing in [0.0, -0.0, 1e-9, 0.5, 1.0, -0.1, f64::NAN] {
                    for reduction in REDUCTIONS {
                        let call = Call {
                            logits: (vec![5, 7], super::finite(35, 8)),
                            target: (vec![5], vec![ignore, 3, ignore, 0, 6]),
                            options: options(reduction, ignore, smoothing),
                            default: false,
                        };
                        check(
                            &format!("ignore {ignore} smoothing {smoothing:e}"),
                            &call,
                            &seed_for(&call, 4),
                        );
                    }
                }
            }
        });
    }
}

#[test]
fn nonfinite_seeds_and_logits_follow_the_log_softmax_vjp() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (index, &(shape, ignored)) in [
                (&[6usize, 5][..], 0usize),
                (&[2, 5, 3], 3),
                (&[4, 9], 2),
                (&[3, 1], 0),
            ]
            .iter()
            .enumerate()
            {
                for reduction in REDUCTIONS {
                    for smoothing in [0.0, 0.4] {
                        let mut call = Call::form(
                            (shape, ignored),
                            options(reduction, -100, smoothing),
                            20 + index as u32,
                        );
                        let mut seed = seed_for(&call, index as u32 + 2);
                        for (position, value) in seed.iter_mut().enumerate() {
                            *value = special(position + index);
                        }
                        // Nonfinite and signed-zero seeds over finite logits.
                        check(&format!("seed form {index}"), &call, &seed);
                        // Sparse nonfinite logits poison rows, with a finite and a special seed.
                        for (position, value) in call.logits.1.iter_mut().enumerate() {
                            if position % 23 == 4 {
                                *value = special(position / 23 + 2);
                            }
                        }
                        check(&format!("logits form {index}"), &call, &seed_for(&call, 6));
                        check(&format!("both form {index}"), &call, &seed);
                    }
                }
            }

            // Every special seed on a small finite row, for every reduction.
            for reduction in REDUCTIONS {
                for &bits in &SPECIAL {
                    let call = Call::form((&[4, 3], 0), options(reduction, -100, 0.0), 2);
                    let count = if reduction == LossReduction::None {
                        4
                    } else {
                        1
                    };
                    check("special seed", &call, &vec![f32::from_bits(bits); count]);
                }
            }
        });
    }
}

#[test]
fn a_strided_logits_view_and_a_shared_logits_operand_accumulate_into_the_leaf() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // A leaf stored [7, 6] used as its transpose [6, 7]: the gradient is the transpose.
            let stored = super::finite(42, 5);
            let leaf = float_tensor(&stored, &[7, 6]).requires_grad(true).unwrap();
            let target = index_tensor(&[0, 6, -100, 3, 1, 6], &[6]);
            let option = options(LossReduction::Mean, -100, 0.2);
            let loss = leaf
                .transpose(0, 1)
                .unwrap()
                .cross_entropy_with(&target, option)
                .unwrap();

            backward(&loss, &[1.5], false);
            let logical: Vec<f32> = (0..42)
                .map(|flat| stored[(flat % 7) * 6 + flat / 7])
                .collect();
            let call = Call {
                logits: (vec![6, 7], logical),
                target: (vec![6], vec![0, 6, -100, 3, 1, 6]),
                options: option,
                default: false,
            };

            let want = gradient(&call, &[1.5]);
            let transposed: Vec<super::Expected> = (0..42)
                .map(|flat| want[(flat % 6) * 7 + flat / 6])
                .collect();
            assert_gradient("transposed leaf", &leaf, (&[7, 6], &transposed));

            // One logits tensor in two losses: the gradients add.
            let call = Call::form((&[4, 5], 3), options(LossReduction::Sum, -100, 0.1), 9);
            let logits = float_tensor(&call.logits.1, &[4, 5])
                .requires_grad(true)
                .unwrap();
            let target = index_tensor(&call.target.1, &[4]);
            let first = logits.cross_entropy_with(&target, call.options).unwrap();
            let second = logits.cross_entropy(&target).unwrap();
            backward(&first.add(&second).unwrap(), &[0.75], false);

            let mean = Call {
                options: train_station::CrossEntropyOptions::new(),
                ..call.clone()
            };
            let (one, two) = (gradient(&call, &[0.75]), gradient(&mean, &[0.75]));
            let sum: Vec<super::Expected> = one
                .iter()
                .zip(&two)
                .map(|(first, second)| super::Expected {
                    value: first.value + second.value,
                    scale: first.scale + second.scale,
                })
                .collect();
            assert_gradient("shared logits", &logits, (&[4, 5], &sum));
        });
    }
}

#[test]
fn a_refused_seed_publishes_nothing_and_retained_backward_accumulates() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let call = Call::form((&[3, 4], 0), options(LossReduction::None, -100, 0.2), 11);
            let logits = float_tensor(&call.logits.1, &[3, 4])
                .requires_grad(true)
                .unwrap();
            let target = index_tensor(&call.target.1, &[3]);
            let loss = logits.cross_entropy_with(&target, call.options).unwrap();

            for wrong in [float_tensor(&[1.0], &[]), float_tensor(&[1.0; 4], &[4])] {
                let refused =
                    loss.backward_with(BackwardOptions::new().with_seed(wrong).with_retain(true));
                assert_eq!(refused.unwrap_err().kind(), ErrorKind::Shape);
                assert!(logits.grad().is_none());
            }

            let seed = dyadic(3, 5);
            backward(&loss, &seed, true);
            assert_gradient("first", &logits, (&[3, 4], &gradient(&call, &seed)));
            let first = logits.grad().unwrap().to_vec::<f32>().unwrap();
            backward(&loss, &seed, false);

            // A second backward accumulates: the gradient doubles.
            let doubled: Vec<f32> = first.iter().map(|value| value + value).collect();
            assert_eq!(logits.grad().unwrap().to_vec::<f32>().unwrap(), doubled);

            // A reduced loss takes a scalar seed only.
            let reduced = float_tensor(&call.logits.1, &[3, 4])
                .requires_grad(true)
                .unwrap();
            let loss = reduced.cross_entropy(&target).unwrap();
            let refused = loss.backward_with(
                BackwardOptions::new()
                    .with_seed(float_tensor(&[1.0; 3], &[3]))
                    .with_retain(false),
            );
            assert_eq!(refused.unwrap_err().kind(), ErrorKind::Shape);
            assert!(reduced.grad().is_none());
        });
    }
}

#[test]
fn an_invalid_target_fails_backward_without_publishing_and_a_valid_one_succeeds() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let logits = float_tensor(&super::finite(12, 3), &[4, 3])
                .requires_grad(true)
                .unwrap();
            let loss = logits
                .cross_entropy(&index_tensor(&[0, 1, 3, 2], &[4]))
                .unwrap();
            let error = loss
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(Tensor::scalar(1.0f32).unwrap())
                        .with_retain(false),
                )
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Index);
            assert!(logits.grad().is_none());

            let loss = logits
                .cross_entropy(&index_tensor(&[0, 1, 2, 2], &[4]))
                .unwrap();
            backward(&loss, &[1.0], false);
            assert!(logits.grad().is_some());
        });
    }
}

#[test]
fn a_retained_loss_keeps_the_target_snapshot_when_the_target_changes() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let call = Call::form((&[2, 3, 2], 0), options(LossReduction::Mean, -100, 0.25), 7);
            let logits = float_tensor(&call.logits.1, &[2, 3, 2])
                .requires_grad(true)
                .unwrap();
            let mut target = index_tensor(&call.target.1, &[2, 2]);
            let loss = logits.cross_entropy_with(&target, call.options).unwrap();
            let before = loss.to_vec::<f32>().unwrap();

            backward(&loss, &[1.25], true);
            let previous = logits.grad().unwrap().to_vec::<f32>().unwrap();
            assert_gradient("snapshot", &logits, (&[2, 3, 2], &gradient(&call, &[1.25])));

            logits.zero_grad().unwrap();
            target.add_(&index_tensor(&[1, 1, 1, 1], &[2, 2])).unwrap();
            assert_ne!(target.to_vec::<i64>().unwrap(), call.target.1);
            backward(&loss, &[1.25], false);
            assert_eq!(logits.grad().unwrap().to_vec::<f32>().unwrap(), previous);
            assert_eq!(loss.to_vec::<f32>().unwrap(), before);
        });
    }
}

#[test]
fn errors_arrive_at_the_call_or_the_materialization_and_leave_the_leaf_without_a_gradient() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let call = Call::form((&[4, 3], 0), options(LossReduction::Mean, -100, 0.0), 5);
            let logits = float_tensor(&call.logits.1, &[4, 3])
                .requires_grad(true)
                .unwrap();
            let target = index_tensor(&call.target.1, &call.target.0);

            // A refused call fails at the call itself with a gradient-requiring logits leaf and
            // records nothing on it.
            let wrong_rank = index_tensor(&[0, 1, 2, 0], &[2, 2]);
            let floats = float_tensor(&[0.0; 4], &[4]);
            let smoothed = options(LossReduction::Mean, -100, 1.5);
            let refused = [
                (logits.cross_entropy(&wrong_rank), ErrorKind::Shape),
                (logits.cross_entropy(&floats), ErrorKind::Dtype),
                (
                    logits.cross_entropy_with(&target, smoothed),
                    ErrorKind::Shape,
                ),
            ];

            for (index, (result, kind)) in refused.into_iter().enumerate() {
                assert_eq!(
                    result.map(|_| ()).unwrap_err().kind(),
                    kind,
                    "refusal {index}"
                );
            }
            assert!(logits.grad().is_none());

            // A failing producer upstream of the logits leaf fails the call or its first read, and
            // never publishes a gradient to the leaf.
            let source = float_tensor(&call.logits.1, &[12])
                .requires_grad(true)
                .unwrap();
            let bad_index = index_tensor(&[99; 12], &[12]);
            let outcome = source
                .gather(0, &bad_index)
                .and_then(|bad| bad.reshape(&[4, 3]))
                .and_then(|bad| bad.cross_entropy(&target))
                .and_then(|loss| {
                    loss.backward_with(
                        BackwardOptions::new()
                            .with_seed(Tensor::scalar(1.0f32).unwrap())
                            .with_retain(false),
                    )
                    .map(|_| ())
                });
            assert_eq!(outcome.unwrap_err().kind(), ErrorKind::Index);
            assert!(source.grad().is_none());

            // The same leaf then serves a valid graph with exactly the definition gradient.
            let seed = seed_for(&call, 6);
            let loss = logits.cross_entropy_with(&target, call.options).unwrap();
            backward(&loss, &seed, false);
            assert_gradient(
                "clean leaf",
                &logits,
                (&call.logits.0, &gradient(&call, &seed)),
            );
        });
    }
}
