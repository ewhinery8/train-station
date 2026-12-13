use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor};
use train_station_examples::optimizers::{RmsProp, RmsPropSettings};

use crate::support::{assert_close, bits, close, values};

const GRADIENTS: [[f32; 3]; 4] = [
    [0.5, -1.0, 2.0],
    [0.0, 0.0, 0.0],
    [-0.25, 1.0, 0.1],
    [1.0, 0.2, -0.5],
];

fn settings() -> RmsPropSettings {
    RmsPropSettings {
        learning_rate: 0.125,
        alpha: 0.75,
        epsilon: 0.01,
        weight_decay: 0.25,
        momentum: 0.5,
        centered: true,
    }
}

struct Reference {
    settings: RmsPropSettings,
    parameters: [f64; 3],
    square: [f64; 3],
    mean: [f64; 3],
    momentum: [f64; 3],
}

impl Reference {
    fn new(settings: RmsPropSettings) -> Self {
        Self {
            settings,
            parameters: [1.0, -2.0, 0.5],
            square: [0.0; 3],
            mean: [0.0; 3],
            momentum: [0.0; 3],
        }
    }

    fn step(&mut self, gradient: [f32; 3]) {
        let settings = self.settings;
        let alpha = f64::from(settings.alpha);

        for (index, gradient) in gradient.into_iter().enumerate() {
            let effective =
                f64::from(gradient) + f64::from(settings.weight_decay) * self.parameters[index];
            self.square[index] = alpha * self.square[index] + (1.0 - alpha) * effective.powi(2);
            let mut variance = self.square[index];

            if settings.centered {
                self.mean[index] = alpha * self.mean[index] + (1.0 - alpha) * effective;
                variance -= self.mean[index].powi(2);
            }

            let normalized = effective / (variance.sqrt() + f64::from(settings.epsilon));
            let direction = if settings.momentum > 0.0 {
                self.momentum[index] =
                    f64::from(settings.momentum) * self.momentum[index] + normalized;
                self.momentum[index]
            } else {
                normalized
            };
            self.parameters[index] -= f64::from(settings.learning_rate) * direction;
        }
    }
}

#[test]
fn four_updates_match_independent_parameters_and_every_state_for_all_options() {
    for centered in [false, true] {
        for momentum in [0.0, 0.5] {
            for weight_decay in [0.0, 0.25] {
                let settings = RmsPropSettings {
                    centered,
                    momentum,
                    weight_decay,
                    ..settings()
                };
                let mut parameters = [crate::leaf(&[1.0, -2.0, 0.5])];
                let mut optimizer = RmsProp::new(settings, &parameters).unwrap();
                let mut reference = Reference::new(settings);

                for (update, gradient) in GRADIENTS.into_iter().enumerate() {
                    reference.step(gradient);
                    let gradient = crate::leaf(&gradient);
                    let input_bits = bits(&gradient);
                    optimizer
                        .step(&mut parameters, &[Some(gradient.clone())])
                        .unwrap();

                    assert_close(&values(&parameters[0]), &reference.parameters, "parameters");
                    assert_close(
                        &values(&optimizer.square_average()[0]),
                        &reference.square,
                        "square",
                    );
                    assert_eq!(optimizer.steps(), [(update + 1) as u64]);
                    assert_eq!(
                        bits(&gradient),
                        input_bits,
                        "coupled decay preserves input gradient"
                    );
                    assert_eq!(optimizer.gradient_average().len(), usize::from(centered));
                    assert_eq!(
                        optimizer.momentum_buffer().len(),
                        usize::from(momentum > 0.0)
                    );

                    if centered {
                        assert_close(
                            &values(&optimizer.gradient_average()[0]),
                            &reference.mean,
                            "mean",
                        );
                    }
                    if momentum > 0.0 {
                        assert_close(
                            &values(&optimizer.momentum_buffer()[0]),
                            &reference.momentum,
                            "momentum",
                        );
                    }
                    for state in optimizer
                        .square_average()
                        .iter()
                        .chain(optimizer.gradient_average())
                        .chain(optimizer.momentum_buffer())
                    {
                        assert_eq!(
                            state.sum().unwrap().backward().unwrap_err().kind(),
                            ErrorKind::Gradient
                        );
                    }
                    assert!(
                        gradient.grad().is_none(),
                        "state never differentiates its input"
                    );
                }
            }
        }
    }
}

#[test]
fn independent_checker_rejects_each_dropped_or_changed_option() {
    let correct = settings();
    let mut expected = Reference::new(correct);

    for gradient in GRADIENTS {
        expected.step(gradient);
    }

    for fault in [
        RmsPropSettings {
            centered: false,
            ..correct
        },
        RmsPropSettings {
            alpha: 0.5,
            ..correct
        },
        RmsPropSettings {
            momentum: 0.0,
            ..correct
        },
        RmsPropSettings {
            weight_decay: 0.0,
            ..correct
        },
        RmsPropSettings {
            epsilon: 0.1,
            ..correct
        },
    ] {
        let mut parameters = [crate::leaf(&[1.0, -2.0, 0.5])];
        let mut optimizer = RmsProp::new(fault, &parameters).unwrap();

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
}

#[test]
fn absent_gradient_preserves_state_and_clock_but_zero_gradient_updates() {
    let mut parameters = [crate::leaf(&[1.0, -2.0, 0.5])];
    let mut optimizer = RmsProp::new(settings(), &parameters).unwrap();

    parameters[0]
        .square()
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    let published = bits(&parameters[0].grad().unwrap());

    optimizer
        .step(
            &mut parameters,
            &[Some(Tensor::from_slice(&GRADIENTS[0]).unwrap())],
        )
        .unwrap();
    let before: Vec<_> = std::iter::once(&parameters[0])
        .chain(optimizer.square_average())
        .chain(optimizer.gradient_average())
        .chain(optimizer.momentum_buffer())
        .map(bits)
        .collect();

    optimizer.step(&mut parameters, &[None]).unwrap();
    let after: Vec<_> = std::iter::once(&parameters[0])
        .chain(optimizer.square_average())
        .chain(optimizer.gradient_average())
        .chain(optimizer.momentum_buffer())
        .map(bits)
        .collect();
    assert_eq!(before, after);
    assert_eq!(optimizer.steps(), [1]);

    optimizer
        .step(&mut parameters, &[Some(Tensor::zeros(&[3]).unwrap())])
        .unwrap();
    assert_eq!(optimizer.steps(), [2]);
    assert_ne!(bits(&parameters[0]), before[0]);
    assert_ne!(bits(&optimizer.square_average()[0]), before[1]);
    assert_eq!(bits(&parameters[0].grad().unwrap()), published);

    parameters[0].zero_grad().unwrap();
    parameters[0]
        .square()
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let expected: Vec<_> = values(&parameters[0])
        .into_iter()
        .map(|value| 2.0 * f64::from(value))
        .collect();

    assert_close(
        &values(&parameters[0].grad().unwrap()),
        &expected,
        "updated parameter remains a leaf",
    );
}

#[test]
fn parameter_and_state_bits_match_worker_limits_and_caller_only_with_strided_gradients() {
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
            let mut optimizer = RmsProp::new(settings(), &parameters).unwrap();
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
                history.push(
                    std::iter::once(&parameters[0])
                        .chain(optimizer.square_average())
                        .chain(optimizer.gradient_average())
                        .chain(optimizer.momentum_buffer())
                        .map(bits)
                        .collect::<Vec<_>>(),
                );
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
