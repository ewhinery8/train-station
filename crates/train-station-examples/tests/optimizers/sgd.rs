use train_station::{ErrorKind, Tensor};
use train_station_examples::optimizers::{Sgd, SgdSettings};

use crate::support::{assert_close, bits, values};

#[test]
fn sgd_plain_momentum_and_nesterov_preserve_independent_absent_and_zero_state() {
    for (momentum, nesterov) in [(0.0, false), (0.5, false), (0.5, true)] {
        let settings = SgdSettings {
            learning_rate: 0.125,
            momentum,
            nesterov,
        };
        let mut parameters = [crate::leaf(&[1.0]), crate::leaf(&[1.0])];
        let mut optimizer = Sgd::new(settings, &parameters).unwrap();
        let (mut parameter, mut velocity) = (1.0, 0.0);

        for gradient in [Some(2.0f32), None, Some(0.0), Some(-0.25)] {
            let before = bits(&optimizer.velocity()[0]);
            optimizer
                .step(
                    &mut parameters,
                    &[
                        gradient.map(|value| Tensor::from_slice(&[value]).unwrap()),
                        None,
                    ],
                )
                .unwrap();

            if let Some(gradient) = gradient {
                let gradient = f64::from(gradient);
                velocity = f64::from(momentum) * velocity + gradient;
                let direction = if nesterov {
                    gradient + f64::from(momentum) * velocity
                } else {
                    velocity
                };
                parameter -= 0.125 * direction;
            } else {
                assert_eq!(bits(&optimizer.velocity()[0]), before);
            }

            assert_close(&values(&parameters[0]), &[parameter], "SGD parameter");
            assert_close(
                &values(&optimizer.velocity()[0]),
                &[if momentum == 0.0 { 0.0 } else { velocity }],
                "velocity",
            );
            assert_eq!(values(&parameters[1]), [1.0]);
            assert_eq!(values(&optimizer.velocity()[1]), [0.0]);
        }
    }
}

#[test]
fn sgd_does_not_evaluate_disabled_or_uninitialized_momentum() {
    let mut parameters = [crate::leaf(&[1.0])];
    let mut optimizer = Sgd::new(
        SgdSettings {
            learning_rate: 0.125,
            momentum: 0.0,
            nesterov: false,
        },
        &parameters,
    )
    .unwrap();

    for gradient in [f32::INFINITY, 1.0] {
        optimizer
            .step(
                &mut parameters,
                &[Some(Tensor::from_slice(&[gradient]).unwrap())],
            )
            .unwrap();
        assert_eq!(values(&parameters[0]), [f32::NEG_INFINITY]);
        assert_eq!(values(&optimizer.velocity()[0]), [0.0]);
    }

    let mut parameters = [crate::leaf(&[1.0])];
    let mut optimizer = Sgd::new(
        SgdSettings {
            learning_rate: 0.125,
            momentum: f32::INFINITY,
            nesterov: false,
        },
        &parameters,
    )
    .unwrap();

    optimizer
        .step(&mut parameters, &[Some(crate::leaf(&[2.0]))])
        .unwrap();

    assert_eq!(values(&parameters[0]), [0.75]);
    assert_eq!(values(&optimizer.velocity()[0]), [2.0]);
    assert_eq!(
        optimizer.velocity()[0]
            .sum()
            .unwrap()
            .backward()
            .unwrap_err()
            .kind(),
        ErrorKind::Gradient
    );
}
