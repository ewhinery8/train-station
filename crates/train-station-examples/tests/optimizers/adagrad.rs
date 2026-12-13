use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor};
use train_station_examples::optimizers::{Adagrad, AdagradSettings};

use crate::support::{assert_close, bits, close, values};

const GRADIENTS: [[f32; 3]; 4] = [
    [0.5, -1.0, 2.0],
    [0.0, 0.0, 0.0],
    [-0.25, 1.0, 0.1],
    [1.0, 0.2, -0.5],
];

fn settings() -> AdagradSettings {
    AdagradSettings {
        learning_rate: 0.125,
        lr_decay: 0.5,
        initial_accumulator_value: 0.25,
        weight_decay: 0.25,
        epsilon: 0.01,
    }
}

struct Reference {
    settings: AdagradSettings,
    parameters: [f64; 3],
    square_sum: [f64; 3],
    steps: u64,
}

impl Reference {
    fn new(settings: AdagradSettings) -> Self {
        Self {
            settings,
            parameters: [1.0, -2.0, 0.5],
            square_sum: [f64::from(settings.initial_accumulator_value); 3],
            steps: 0,
        }
    }

    fn step(&mut self, gradient: [f32; 3]) {
        self.steps += 1;
        let settings = self.settings;
        let rate = f64::from(settings.learning_rate)
            / (1.0 + (self.steps - 1) as f64 * f64::from(settings.lr_decay));

        for (index, gradient) in gradient.into_iter().enumerate() {
            let effective =
                f64::from(gradient) + f64::from(settings.weight_decay) * self.parameters[index];
            self.square_sum[index] += effective.powi(2);
            self.parameters[index] -=
                rate * effective / (self.square_sum[index].sqrt() + f64::from(settings.epsilon));
        }
    }
}

#[test]
fn four_updates_match_independent_parameters_accumulators_and_clocks_for_all_options() {
    for lr_decay in [0.0, 0.5] {
        for initial_accumulator_value in [0.0, 0.25] {
            for weight_decay in [0.0, 0.25] {
                let settings = AdagradSettings {
                    lr_decay,
                    initial_accumulator_value,
                    weight_decay,
                    ..settings()
                };
                let mut parameters = [crate::leaf(&[1.0, -2.0, 0.5])];
                let mut optimizer = Adagrad::new(settings, &parameters).unwrap();
                let mut reference = Reference::new(settings);

                assert_eq!(optimizer.settings(), settings);
                assert_eq!(optimizer.steps(), [0]);
                assert_eq!(
                    values(&optimizer.square_sum()[0]),
                    [initial_accumulator_value; 3]
                );

                for gradient in GRADIENTS {
                    reference.step(gradient);
                    let gradient = crate::leaf(&gradient);
                    let input_bits = bits(&gradient);
                    optimizer
                        .step(&mut parameters, &[Some(gradient.clone())])
                        .unwrap();

                    assert_close(&values(&parameters[0]), &reference.parameters, "parameters");
                    assert_close(
                        &values(&optimizer.square_sum()[0]),
                        &reference.square_sum,
                        "accumulator",
                    );
                    assert_eq!(optimizer.steps(), [reference.steps]);
                    assert_eq!(bits(&gradient), input_bits, "input gradient is preserved");
                    assert_eq!(
                        optimizer.square_sum()[0]
                            .sum()
                            .unwrap()
                            .backward()
                            .unwrap_err()
                            .kind(),
                        ErrorKind::Gradient,
                        "state is untracked even for a tracked gradient input"
                    );
                    assert!(gradient.grad().is_none());
                }
            }
        }
    }
}

#[test]
fn independent_checker_rejects_each_dropped_or_changed_option_and_clock_offset() {
    let correct = settings();
    let mut expected = Reference::new(correct);

    for gradient in GRADIENTS {
        expected.step(gradient);
    }

    for fault in [
        AdagradSettings {
            lr_decay: 0.0,
            ..correct
        },
        AdagradSettings {
            initial_accumulator_value: 0.0,
            ..correct
        },
        AdagradSettings {
            weight_decay: 0.0,
            ..correct
        },
        AdagradSettings {
            learning_rate: 0.25,
            ..correct
        },
        AdagradSettings {
            epsilon: 0.1,
            ..correct
        },
    ] {
        let mut parameters = [crate::leaf(&[1.0, -2.0, 0.5])];
        let mut optimizer = Adagrad::new(fault, &parameters).unwrap();

        for gradient in GRADIENTS {
            optimizer
                .step(
                    &mut parameters,
                    &[Some(Tensor::from_slice(&gradient).unwrap())],
                )
                .unwrap();
        }

        assert!(
            values(&parameters[0])
                .into_iter()
                .zip(expected.parameters)
                .any(|(got, want)| !close(got, want)),
            "undetected option fault: {fault:?}"
        );
    }

    let mut shifted = Reference::new(correct);
    shifted.steps = 1;

    for gradient in GRADIENTS {
        shifted.step(gradient);
    }

    assert!(
        shifted
            .parameters
            .into_iter()
            .zip(expected.parameters)
            .any(|(got, want)| !close(got as f32, want)),
        "undetected first-step clock offset"
    );
}

#[test]
fn absent_and_zero_gradients_use_independent_per_parameter_clocks() {
    for weight_decay in [0.0, 0.25] {
        let settings = AdagradSettings {
            weight_decay,
            ..settings()
        };
        let mut parameters = [
            crate::leaf(&[1.0, -2.0, 0.5]),
            crate::leaf(&[1.0, -2.0, 0.5]),
        ];
        let mut optimizer = Adagrad::new(settings, &parameters).unwrap();
        let mut reference = [Reference::new(settings), Reference::new(settings)];

        parameters[1]
            .square()
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        let published = bits(&parameters[1].grad().unwrap());

        for gradients in [
            [Some(GRADIENTS[0]), None],
            [Some(GRADIENTS[1]), Some(GRADIENTS[0])],
            [None, Some(GRADIENTS[1])],
            [Some(GRADIENTS[3]), Some(GRADIENTS[3])],
        ] {
            let before = parameters
                .iter()
                .chain(optimizer.square_sum())
                .map(bits)
                .collect::<Vec<_>>();
            let tensors = gradients
                .map(|gradient| gradient.map(|values| Tensor::from_slice(&values).unwrap()));
            optimizer.step(&mut parameters, &tensors).unwrap();

            for (index, gradient) in gradients.into_iter().enumerate() {
                if let Some(gradient) = gradient {
                    reference[index].step(gradient);
                    if gradient == [0.0; 3] && weight_decay == 0.0 {
                        assert_eq!(bits(&parameters[index]), before[index]);
                        assert_eq!(bits(&optimizer.square_sum()[index]), before[index + 2]);
                    }
                } else {
                    assert_eq!(bits(&parameters[index]), before[index]);
                    assert_eq!(bits(&optimizer.square_sum()[index]), before[index + 2]);
                }

                assert_close(
                    &values(&parameters[index]),
                    &reference[index].parameters,
                    "parameters",
                );
                assert_close(
                    &values(&optimizer.square_sum()[index]),
                    &reference[index].square_sum,
                    "accumulator",
                );
                assert_eq!(optimizer.steps()[index], reference[index].steps);
            }
        }

        assert_eq!(bits(&parameters[1].grad().unwrap()), published);
        parameters[1].zero_grad().unwrap();
        parameters[1]
            .square()
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();

        let expected = values(&parameters[1])
            .into_iter()
            .map(|value| 2.0 * f64::from(value))
            .collect::<Vec<_>>();

        assert_close(
            &values(&parameters[1].grad().unwrap()),
            &expected,
            "updated parameter remains a leaf",
        );
    }
}

#[test]
fn parameter_and_accumulator_bits_match_worker_limits_and_caller_only_with_strided_gradients() {
    let run = |options| {
        let runtime = Runtime::builder()
            .cpu_execution(options)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let initial: Vec<_> = (0..4097)
                .map(|index| (index % 7) as f32 * 0.125 - 0.5)
                .collect();
            let mut parameters = [crate::leaf(&initial)];
            let mut optimizer = Adagrad::new(settings(), &parameters).unwrap();
            let mut history = Vec::new();

            for update in 0..4 {
                let data: Vec<_> = (0..8194)
                    .map(|index| (index % 11) as f32 * 0.25 - update as f32)
                    .collect();
                let gradient = Tensor::from_slice(&data)
                    .unwrap()
                    .reshape(&[4097, 2])
                    .unwrap()
                    .select(1, 0)
                    .unwrap();
                optimizer.step(&mut parameters, &[Some(gradient)]).unwrap();
                history.push((
                    bits(&parameters[0]),
                    bits(&optimizer.square_sum()[0]),
                    optimizer.steps().to_vec(),
                ));
            }

            history
        })
    };

    let serial = run(CpuExecutionOptions::new().with_max_workers(1));
    assert_eq!(serial, run(CpuExecutionOptions::new().with_max_workers(4)));
    assert_eq!(
        serial,
        run(CpuExecutionOptions::new()
            .with_max_workers(4)
            .with_threading(CpuThreading::CallerOnly))
    );
}
