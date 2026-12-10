use train_station::ErrorKind;
use train_station_examples::optimizers::{AdamW, AdamWSettings};

use crate::support::{assert_close, bits, close, values};

pub(super) fn settings(amsgrad: bool) -> AdamWSettings {
    AdamWSettings {
        learning_rate: 0.125,
        beta1: 0.5,
        beta2: 0.5,
        epsilon: 0.01,
        weight_decay: 0.25,
        amsgrad,
    }
}

fn state(optimizer: &AdamW) -> Vec<Vec<u32>> {
    optimizer
        .first_moment()
        .iter()
        .chain(optimizer.second_moment())
        .chain(optimizer.second_moment_max())
        .map(bits)
        .collect()
}

#[test]
fn adam_and_adamw_amsgrad_match_independent_state_with_absent_zero_and_resume() {
    for amsgrad in [false, true] {
        for weight_decay in [0.0, 0.25] {
            let settings = AdamWSettings {
                weight_decay,
                ..settings(amsgrad)
            };
            let mut parameters = [crate::leaf(&[1.0]), crate::leaf(&[1.0])];
            let mut optimizer = AdamW::new(settings, &parameters).unwrap();
            let (mut parameter, mut first, mut second, mut maximum) = (1.0, 0.0, 0.0, 0.0f64);
            let mut count = 0;

            for (iteration, gradient) in [Some(2.0f32), None, Some(0.0), Some(0.125)]
                .into_iter()
                .enumerate()
            {
                let saved = state(&optimizer);
                let saved_parameter = bits(&parameters[0]);
                let input = gradient.map(|value| crate::leaf(&[value]));

                optimizer
                    .step(&mut parameters, &[input.clone(), None])
                    .unwrap();

                if let Some(gradient) = gradient {
                    count += 1;
                    let gradient = f64::from(gradient);
                    first = 0.5 * first + 0.5 * gradient;
                    second = 0.5 * second + 0.5 * gradient * gradient;
                    maximum = maximum.max(second);
                    let used = if amsgrad { maximum } else { second };
                    let correction = 1.0 - 0.5f64.powi(count);
                    parameter *= 1.0 - f64::from(settings.learning_rate) * f64::from(weight_decay);
                    parameter -= f64::from(settings.learning_rate) * (first / correction)
                        / ((used / correction).sqrt() + f64::from(settings.epsilon));
                    assert_eq!(values(input.as_ref().unwrap()), [gradient as f32]);
                    assert!(input.as_ref().unwrap().grad().is_none());
                } else {
                    assert_eq!(state(&optimizer), saved);
                    assert_eq!(bits(&parameters[0]), saved_parameter);
                }

                assert_close(&values(&parameters[0]), &[parameter], "parameter");
                for (actual, expected) in [
                    (values(&optimizer.first_moment()[0])[0], first),
                    (values(&optimizer.second_moment()[0])[0], second),
                    (values(&parameters[0])[0], parameter),
                ] {
                    assert!(close(actual, expected));
                    assert!(
                        !close(actual + 0.25, expected),
                        "state checker rejects fault"
                    );
                }

                if amsgrad {
                    assert_close(
                        &values(&optimizer.second_moment_max()[0]),
                        &[maximum],
                        "maximum",
                    );
                    assert!(!close(maximum as f32 + 0.25, maximum));
                }

                assert_eq!(optimizer.steps(), [count as u64, 0]);
                assert_eq!(values(&parameters[1]), [1.0]);

                for tensor in optimizer
                    .first_moment()
                    .iter()
                    .chain(optimizer.second_moment())
                    .chain(optimizer.second_moment_max())
                {
                    assert_eq!(
                        tensor.sum().unwrap().backward().unwrap_err().kind(),
                        ErrorKind::Gradient
                    );
                }

                if iteration == 1 {
                    let saved = state(&optimizer);
                    optimizer = AdamW::from_parts(
                        settings,
                        optimizer.steps().to_vec(),
                        [
                            optimizer.first_moment().to_vec(),
                            optimizer.second_moment().to_vec(),
                            optimizer.second_moment_max().to_vec(),
                        ],
                    )
                    .unwrap();
                    assert_eq!(state(&optimizer), saved, "restore preserves every bit");
                }
            }
        }
    }
}

#[test]
fn restored_adam_clocks_above_i32_and_at_u64_boundary_follow_the_recurrence() {
    for amsgrad in [false, true] {
        for count in [i32::MAX as u64, u64::MAX - 1] {
            let settings = settings(amsgrad);
            let mut parameters = [crate::leaf(&[1.0])];
            let mut optimizer = AdamW::from_parts(
                settings,
                vec![count],
                [
                    vec![crate::leaf(&[0.5])],
                    vec![crate::leaf(&[0.25])],
                    if amsgrad {
                        vec![crate::leaf(&[1.0])]
                    } else {
                        vec![]
                    },
                ],
            )
            .unwrap();

            optimizer
                .step(&mut parameters, &[Some(crate::leaf(&[0.25]))])
                .unwrap();
            // At both clocks beta^t rounds to zero. Corrected moments equal raw moments.
            let first = 0.375;
            let second = 0.15625f64;
            let used = if amsgrad { 1.0 } else { second };
            let expected =
                1.0 - 0.125 * 0.25 - 0.125 * first / (used.sqrt() + f64::from(settings.epsilon));

            assert_close(&values(&parameters[0]), &[expected], "large clock update");
            assert_close(&values(&optimizer.first_moment()[0]), &[first], "first");
            assert_close(&values(&optimizer.second_moment()[0]), &[second], "second");
            assert_eq!(optimizer.steps(), [count + 1]);
            assert_eq!(
                optimizer.first_moment()[0]
                    .sum()
                    .unwrap()
                    .backward()
                    .unwrap_err()
                    .kind(),
                ErrorKind::Gradient
            );
        }
    }
}

#[test]
fn adam_without_decay_does_not_evaluate_infinity_times_zero() {
    let settings = AdamWSettings {
        learning_rate: f32::INFINITY,
        weight_decay: 0.0,
        ..settings(false)
    };
    let mut parameters = [crate::leaf(&[1.0])];
    let mut optimizer = AdamW::new(settings, &parameters).unwrap();

    optimizer
        .step(&mut parameters, &[Some(crate::leaf(&[1.0]))])
        .unwrap();

    assert_eq!(values(&parameters[0]), [f32::NEG_INFINITY]);
}

#[test]
fn restoring_tracked_moments_drops_gradient_identity_before_any_update() {
    let optimizer = AdamW::from_parts(
        settings(true),
        vec![1],
        [
            vec![crate::leaf(&[0.5])],
            vec![crate::leaf(&[0.25])],
            vec![crate::leaf(&[1.0])],
        ],
    )
    .unwrap();

    for moment in optimizer
        .first_moment()
        .iter()
        .chain(optimizer.second_moment())
        .chain(optimizer.second_moment_max())
    {
        assert_eq!(
            moment.sum().unwrap().backward().unwrap_err().kind(),
            ErrorKind::Gradient
        );
    }
}
