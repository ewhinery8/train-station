use train_station::{ErrorKind, Tensor};
use train_station_examples::optimizers::{Adagrad, AdagradSettings};

use crate::{all_bits, grad, kind, parameters};

#[test]
fn adagrad_rejects_negative_and_nan_settings_and_accepts_reference_boundaries() {
    let settings = AdagradSettings {
        learning_rate: 0.1,
        lr_decay: 0.5,
        initial_accumulator_value: 0.25,
        weight_decay: 0.25,
        epsilon: 0.01,
    };

    for index in 0..5 {
        for invalid in [-1.0, f32::NEG_INFINITY, f32::NAN] {
            let mut bad = settings;
            match index {
                0 => bad.learning_rate = invalid,
                1 => bad.lr_decay = invalid,
                2 => bad.initial_accumulator_value = invalid,
                3 => bad.weight_decay = invalid,
                _ => bad.epsilon = invalid,
            }
            assert_eq!(kind(Adagrad::new(bad, &parameters())), ErrorKind::Shape);
        }
    }

    for value in [0.0, -0.0, 1.0, 2.0, f32::INFINITY] {
        let boundary = AdagradSettings {
            learning_rate: value,
            lr_decay: value,
            initial_accumulator_value: value,
            weight_decay: value,
            epsilon: value,
        };
        let optimizer = Adagrad::new(boundary, &parameters()).unwrap();
        assert_eq!(optimizer.settings(), boundary);
        assert!(
            optimizer
                .square_sum()
                .iter()
                .flat_map(crate::values)
                .all(|sum| sum.to_bits() == value.to_bits())
        );
    }
}

#[test]
fn adagrad_refused_steps_preserve_warm_accumulators_and_clocks() {
    let settings = AdagradSettings {
        learning_rate: 0.1,
        lr_decay: 0.5,
        initial_accumulator_value: 0.25,
        weight_decay: 0.25,
        epsilon: 0.01,
    };
    let good = || [grad(&[0.5, -1.0]), grad(&[2.0, 0.5, 1.0])];
    let mut parameters = parameters();
    let mut optimizer = Adagrad::new(settings, &parameters).unwrap();
    optimizer.step(&mut parameters, &good()).unwrap();
    optimizer
        .step(&mut parameters, &[None, grad(&[2.0, 0.5, 1.0])])
        .unwrap();

    let parameter_bits = all_bits(&parameters);
    let accumulator_bits = all_bits(optimizer.square_sum());
    assert_eq!(optimizer.steps(), [1, 2]);

    for (gradients, expected) in [
        (vec![grad(&[0.5, -1.0])], ErrorKind::Shape),
        (vec![grad(&[0.5, -1.0]), grad(&[1.0])], ErrorKind::Shape),
        (
            vec![
                grad(&[0.5, -1.0]),
                Some(Tensor::from_slice(&[2.0f64, 0.5, 1.0]).unwrap()),
            ],
            ErrorKind::Dtype,
        ),
    ] {
        assert_eq!(kind(optimizer.step(&mut parameters, &gradients)), expected);
        assert_eq!(all_bits(&parameters), parameter_bits);
        assert_eq!(all_bits(optimizer.square_sum()), accumulator_bits);
        assert_eq!(optimizer.steps(), [1, 2]);
    }

    let mut fresh = crate::parameters();
    let mut reference = Adagrad::new(settings, &fresh).unwrap();
    reference.step(&mut fresh, &good()).unwrap();
    reference
        .step(&mut fresh, &[None, grad(&[2.0, 0.5, 1.0])])
        .unwrap();
    reference.step(&mut fresh, &good()).unwrap();
    optimizer.step(&mut parameters, &good()).unwrap();

    assert_eq!(all_bits(&parameters), all_bits(&fresh));
    assert_eq!(
        all_bits(optimizer.square_sum()),
        all_bits(reference.square_sum())
    );
    assert_eq!(optimizer.steps(), [2, 3]);
}
