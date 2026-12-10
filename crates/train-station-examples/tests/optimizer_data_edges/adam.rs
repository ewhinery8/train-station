use train_station::{ErrorKind, Tensor};
use train_station_examples::optimizers::{AdamW, AdamWSettings, Sgd, SgdSettings};

use crate::support::{bits, values};
use crate::{adam_settings, grad, kind, leaf};

#[test]
fn sgd_and_adam_refuse_invalid_settings_at_every_constructor() {
    let sgd = SgdSettings {
        learning_rate: 0.1,
        momentum: 0.5,
        nesterov: false,
    };
    for bad in [-1.0, f32::NEG_INFINITY, f32::NAN] {
        for settings in [
            SgdSettings {
                learning_rate: bad,
                ..sgd
            },
            SgdSettings {
                momentum: bad,
                ..sgd
            },
        ] {
            assert_eq!(kind(Sgd::new(settings, &[])), ErrorKind::Shape);
        }
    }

    assert_eq!(
        kind(Sgd::new(
            SgdSettings {
                momentum: 0.0,
                nesterov: true,
                ..sgd
            },
            &[]
        )),
        ErrorKind::Shape
    );

    for value in [0.0, -0.0, 1.0, 2.0, f32::INFINITY] {
        let settings = SgdSettings {
            learning_rate: value,
            momentum: value,
            ..sgd
        };
        assert_eq!(Sgd::new(settings, &[]).unwrap().settings(), settings);
    }

    for amsgrad in [false, true] {
        let valid = adam_settings(amsgrad);
        for index in 0..5 {
            let invalids: &[f32] = if index == 1 || index == 2 {
                &[-1.0, f32::NEG_INFINITY, f32::NAN, 1.0, f32::INFINITY]
            } else {
                &[-1.0, f32::NEG_INFINITY, f32::NAN]
            };
            for &bad in invalids {
                let mut settings = valid;
                match index {
                    0 => settings.learning_rate = bad,
                    1 => settings.beta1 = bad,
                    2 => settings.beta2 = bad,
                    3 => settings.epsilon = bad,
                    _ => settings.weight_decay = bad,
                }
                assert_eq!(kind(AdamW::new(settings, &[])), ErrorKind::Shape);
                assert_eq!(
                    kind(AdamW::from_parts(
                        settings,
                        vec![],
                        [vec![], vec![], vec![]]
                    )),
                    ErrorKind::Shape
                );
            }
        }

        for value in [0.0, -0.0, f32::INFINITY] {
            let settings = AdamWSettings {
                learning_rate: value,
                epsilon: value,
                weight_decay: value,
                beta1: 0.0,
                beta2: 0.0,
                ..valid
            };
            assert_eq!(AdamW::new(settings, &[]).unwrap().settings(), settings);
            assert_eq!(
                AdamW::from_parts(settings, vec![], [vec![], vec![], vec![]])
                    .unwrap()
                    .settings(),
                settings
            );
        }
    }
}

#[test]
fn adam_restore_refuses_moment_dtypes_and_broadcastable_shapes() {
    for amsgrad in [false, true] {
        let slots = if amsgrad { 3 } else { 2 };
        for bad_slot in 0..slots {
            let mut moments = [
                vec![leaf(&[0.0, 0.0])],
                vec![leaf(&[0.0, 0.0])],
                if amsgrad {
                    vec![leaf(&[0.0, 0.0])]
                } else {
                    vec![]
                },
            ];
            moments[bad_slot][0] = Tensor::from_slice(&[0.0f64, 0.0]).unwrap();
            assert_eq!(
                kind(AdamW::from_parts(adam_settings(amsgrad), vec![0], moments)),
                ErrorKind::Dtype
            );
        }

        for bad_slot in 1..slots {
            for bad in [leaf(&[0.0]), leaf(&[0.0, 0.0]).reshape(&[2, 1]).unwrap()] {
                let mut moments = [
                    vec![leaf(&[0.0, 0.0])],
                    vec![leaf(&[0.0, 0.0])],
                    if amsgrad {
                        vec![leaf(&[0.0, 0.0])]
                    } else {
                        vec![]
                    },
                ];
                moments[bad_slot][0] = bad;
                assert_eq!(
                    kind(AdamW::from_parts(adam_settings(amsgrad), vec![0], moments)),
                    ErrorKind::Shape
                );
            }
        }
    }
}

fn fingerprint(parameters: &[Tensor], optimizer: &AdamW) -> (Vec<u64>, Vec<Vec<u32>>) {
    (
        optimizer.steps().to_vec(),
        parameters
            .iter()
            .chain(optimizer.first_moment())
            .chain(optimizer.second_moment())
            .chain(optimizer.second_moment_max())
            .map(bits)
            .collect(),
    )
}

#[test]
fn exhausted_adam_clock_refuses_the_whole_step_but_an_absent_slot_is_skipped() {
    for amsgrad in [false, true] {
        let mut parameters = [leaf(&[1.0]), leaf(&[2.0])];
        let state = || vec![leaf(&[0.25]), leaf(&[0.5])];
        let mut optimizer = AdamW::from_parts(
            adam_settings(amsgrad),
            vec![1, u64::MAX],
            [state(), state(), if amsgrad { state() } else { vec![] }],
        )
        .unwrap();
        let before = fingerprint(&parameters, &optimizer);

        for gradient in [grad(&[1.0]), grad(&[0.0])] {
            assert_eq!(
                kind(optimizer.step(&mut parameters, &[grad(&[1.0]), gradient])),
                ErrorKind::Shape
            );
            assert_eq!(fingerprint(&parameters, &optimizer), before);
        }

        optimizer
            .step(&mut parameters, &[grad(&[1.0]), None])
            .unwrap();
        assert_eq!(optimizer.steps(), [2, u64::MAX]);

        let after = fingerprint(&parameters, &optimizer);
        for index in (1..after.1.len()).step_by(2) {
            assert_eq!(after.1[index], before.1[index]);
        }

        assert_ne!(values(&parameters[0]), [1.0]);
    }
}

#[test]
fn changed_parameter_shapes_are_refused_before_sgd_or_adam_state_changes() {
    let mut parameters = [leaf(&[1.0]), leaf(&[2.0])];
    let settings = SgdSettings {
        learning_rate: 0.1,
        momentum: 0.5,
        nesterov: false,
    };
    let mut sgd = Sgd::new(settings, &parameters).unwrap();
    let mut adam = AdamW::new(adam_settings(true), &parameters).unwrap();

    parameters[1] = leaf(&[2.0, 3.0]);
    let gradients = [grad(&[1.0]), grad(&[1.0, 1.0])];
    let before = fingerprint(&parameters, &adam);
    let velocity = sgd.velocity().iter().map(bits).collect::<Vec<_>>();

    assert_eq!(
        kind(sgd.step(&mut parameters, &gradients)),
        ErrorKind::Shape
    );
    assert_eq!(
        sgd.velocity().iter().map(bits).collect::<Vec<_>>(),
        velocity
    );
    assert_eq!(fingerprint(&parameters, &adam), before);
    assert_eq!(
        kind(adam.step(&mut parameters, &gradients)),
        ErrorKind::Shape
    );
    assert_eq!(fingerprint(&parameters, &adam), before);
}
