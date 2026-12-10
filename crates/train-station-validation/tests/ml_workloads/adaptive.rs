//! Independent scalar MLP and adaptive-optimizer equations, separate from both Tensor implementations.
use std::collections::HashMap;

use train_station_examples::layers::Activation;
use train_station_examples::optimizers::{AdagradSettings, AdamWSettings, RmsPropSettings};
use train_station_validation::ml_workload::{Group, MlpOptimizer, MlpSpec, Workload, WorkloadSpec};

use super::Prepared;
use super::budget::{A_PRIORI_C, Packs, judge};
use super::data::{Data, Values};
use super::mlp::batch;
use super::rows::{Row, mlp, network_row};

pub fn rows() -> Vec<Row> {
    let names = [
        "mlp_rmsprop_plain",
        "mlp_rmsprop_decay",
        "mlp_rmsprop_momentum",
        "mlp_rmsprop_momentum_decay",
        "mlp_rmsprop_centered",
        "mlp_rmsprop_centered_decay",
        "mlp_rmsprop_centered_momentum",
        "mlp_rmsprop_centered_momentum_decay",
    ];
    names
        .into_iter()
        .enumerate()
        .map(|(options, name)| {
            let mut body = mlp(Activation::Relu, vec![5]);
            body.settings = MlpOptimizer::RmsProp(RmsPropSettings {
                learning_rate: 0.02,
                alpha: 0.8,
                epsilon: 0.1,
                weight_decay: if options & 1 != 0 { 0.2 } else { 0.0 },
                momentum: if options & 2 != 0 { 0.6 } else { 0.0 },
                centered: options & 4 != 0,
            });
            body.unused_parameter = true;
            body.zero_gate = true;

            network_row(name, Workload::Mlp(body))
        })
        .collect()
}

pub fn adagrad_rows() -> Vec<Row> {
    let names = [
        "mlp_adagrad_plain",
        "mlp_adagrad_decay",
        "mlp_adagrad_lr_decay",
        "mlp_adagrad_lr_decay_weight_decay",
        "mlp_adagrad_initial",
        "mlp_adagrad_initial_decay",
        "mlp_adagrad_initial_lr_decay",
        "mlp_adagrad_all_options",
    ];
    names
        .into_iter()
        .enumerate()
        .map(|(options, name)| {
            let mut body = mlp(Activation::Relu, vec![2, 3]);
            body.settings = MlpOptimizer::Adagrad(AdagradSettings {
                learning_rate: 0.02,
                lr_decay: if options & 2 != 0 { 0.3 } else { 0.0 },
                initial_accumulator_value: if options & 4 != 0 { 0.4 } else { 0.0 },
                weight_decay: if options & 1 != 0 { 0.2 } else { 0.0 },
                epsilon: 0.1,
            });
            body.unused_parameter = true;
            body.zero_gate = true;

            network_row(name, Workload::Mlp(body))
        })
        .collect()
}

fn values(data: &Data, index: usize) -> Vec<f64> {
    let Values::F32(values) = &data.values[index] else {
        unreachable!("MLP floats")
    };
    values.iter().map(|value| f64::from(*value)).collect()
}

struct State {
    parameters: Vec<Vec<f64>>,
    square: Vec<Vec<f64>>,
    mean: Vec<Vec<f64>>,
    momentum: Vec<Vec<f64>>,
    counts: Vec<f64>,
}

impl State {
    fn new(spec: &MlpSpec, data: &Data) -> Self {
        let parameters: Vec<_> = (0..spec.parameter_shapes().len())
            .map(|index| values(data, index))
            .collect();
        let zeros: Vec<_> = parameters
            .iter()
            .map(|parameter| vec![0.0; parameter.len()])
            .collect();

        Self {
            counts: vec![0.0; parameters.len()],
            square: parameters
                .iter()
                .map(|parameter| {
                    let initial = match spec.settings {
                        MlpOptimizer::Adagrad(settings) => {
                            f64::from(settings.initial_accumulator_value)
                        }
                        _ => 0.0,
                    };
                    vec![initial; parameter.len()]
                })
                .collect(),
            parameters,
            mean: zeros.clone(),
            momentum: zeros,
        }
    }

    fn update_rmsprop(
        &mut self,
        gradients: &[Vec<f64>],
        (spec, settings): (&MlpSpec, RmsPropSettings),
    ) {
        let (alpha, epsilon, rate, decay, momentum) = (
            f64::from(settings.alpha),
            f64::from(settings.epsilon),
            f64::from(settings.learning_rate),
            f64::from(settings.weight_decay),
            f64::from(settings.momentum),
        );

        for (index, gradient) in gradients.iter().enumerate() {
            if spec.unused_parameter && index == 4 {
                continue;
            }

            self.counts[index] += 1.0;
            for (element, &value) in gradient.iter().enumerate() {
                let gradient = value + decay * self.parameters[index][element];
                let square = &mut self.square[index][element];
                *square = alpha * *square + (1.0 - alpha) * gradient * gradient;

                let mean = &mut self.mean[index][element];
                let variance = if settings.centered {
                    *mean = alpha * *mean + (1.0 - alpha) * gradient;
                    *square - *mean * *mean
                } else {
                    *square
                };

                let normalized = gradient / (variance.sqrt() + epsilon);
                let direction = if momentum > 0.0 {
                    let buffer = &mut self.momentum[index][element];
                    *buffer = momentum * *buffer + normalized;
                    *buffer
                } else {
                    normalized
                };

                self.parameters[index][element] -= rate * direction;
            }
        }
    }

    fn update_adamw(
        &mut self,
        gradients: &[Vec<f64>],
        (spec, settings): (&MlpSpec, AdamWSettings),
    ) {
        let (beta1, beta2, rate, decay, epsilon) = (
            f64::from(settings.beta1),
            f64::from(settings.beta2),
            f64::from(settings.learning_rate),
            f64::from(settings.weight_decay),
            f64::from(settings.epsilon),
        );

        for (index, gradient) in gradients.iter().enumerate() {
            if spec.unused_parameter && index == 4 {
                continue;
            }

            self.counts[index] += 1.0;
            let first_correction = 1.0 - beta1.powf(self.counts[index]);
            let second_correction = 1.0 - beta2.powf(self.counts[index]);

            for (element, &value) in gradient.iter().enumerate() {
                let first = &mut self.mean[index][element];
                *first = beta1 * *first + (1.0 - beta1) * value;
                let second = &mut self.square[index][element];
                *second = beta2 * *second + (1.0 - beta2) * value * value;

                let variance = if settings.amsgrad {
                    let maximum = &mut self.momentum[index][element];
                    *maximum = (*maximum).max(*second);
                    *maximum
                } else {
                    *second
                };

                let normalized =
                    (*first / first_correction) / ((variance / second_correction).sqrt() + epsilon);
                self.parameters[index][element] =
                    self.parameters[index][element] * (1.0 - rate * decay) - rate * normalized;
            }
        }
    }

    fn update(&mut self, gradients: &[Vec<f64>], spec: &MlpSpec) {
        match spec.settings {
            MlpOptimizer::RmsProp(settings) => self.update_rmsprop(gradients, (spec, settings)),
            MlpOptimizer::Adagrad(settings) => {
                for (index, gradient) in gradients.iter().enumerate() {
                    if spec.unused_parameter && index == 4 {
                        continue;
                    }
                    let rate = f64::from(settings.learning_rate)
                        / (1.0 + self.counts[index] * f64::from(settings.lr_decay));
                    self.counts[index] += 1.0;

                    for (element, &value) in gradient.iter().enumerate() {
                        let value = value
                            + f64::from(settings.weight_decay) * self.parameters[index][element];
                        self.square[index][element] += value * value;
                        self.parameters[index][element] -= rate * value
                            / (self.square[index][element].sqrt() + f64::from(settings.epsilon));
                    }
                }
            }
            MlpOptimizer::AdamW(settings) => self.update_adamw(gradients, (spec, settings)),
        }
    }

    fn pack(&self, result: &mut Vec<f64>, settings: MlpOptimizer) {
        result.extend(self.parameters.iter().flatten());
        if matches!(settings, MlpOptimizer::AdamW(_)) {
            result.extend(self.mean.iter().flatten());
        }
        result.extend(self.square.iter().flatten());
        if let MlpOptimizer::AdamW(settings) = settings
            && settings.amsgrad
        {
            result.extend(self.momentum.iter().flatten());
        }
        if let MlpOptimizer::RmsProp(settings) = settings {
            if settings.centered {
                result.extend(self.mean.iter().flatten());
            }
            if settings.momentum > 0.0 {
                result.extend(self.momentum.iter().flatten());
            }
        }
        result.extend(&self.counts);
    }
}

pub(super) fn independent(spec: &WorkloadSpec, data: &Data) -> Vec<f64> {
    let Workload::Mlp(mlp) = &spec.workload else {
        unreachable!("MLP")
    };
    assert!(!mlp.adagrad_clock_offset);
    assert!(!mlp.skip_zero_grad);

    let mut state = State::new(mlp, data);
    let count = state.parameters.len();
    let mut result = Vec::with_capacity(spec.pack_len());

    for step in 0..spec.steps {
        let mut loss = 0.0;
        let mut gradients: Vec<_> = state
            .parameters
            .iter()
            .map(|parameter| vec![0.0; parameter.len()])
            .collect();
        let (mut outputs, mut input_gradients) = (Vec::new(), Vec::new());

        let batches = mlp.batches_at(step);
        let total_rows = batches.iter().sum();
        let offset = if mlp.update_batches.is_empty() {
            step * mlp.batches.len()
        } else {
            step
        };

        for index in 0..batches.len() {
            let cursor = count + 2 * (offset + index);
            let (batch_loss, batch_gradients, output, input_gradient) = batch(
                mlp,
                &state.parameters,
                (&values(data, cursor), &values(data, cursor + 1), total_rows),
            );
            loss += batch_loss;

            for (total, gradient) in gradients
                .iter_mut()
                .flatten()
                .zip(batch_gradients.iter().flatten())
            {
                *total += gradient;
            }

            outputs.extend(output);
            input_gradients.extend(input_gradient);
        }

        if mlp.zero_gate {
            let seed = f64::from(step < 2);
            loss += state.parameters[count - 1].iter().sum::<f64>() * seed;
            gradients[count - 1].fill(seed);
        }

        result.push(loss);
        result.extend((0..count).map(|index| f64::from(!(mlp.unused_parameter && index == 4))));
        result.extend(gradients.iter().flatten());
        result.extend(outputs);
        result.extend(input_gradients);

        state.update(&gradients, mlp);
        state.pack(&mut result, mlp.settings);
    }

    assert_eq!(result.len(), spec.pack_len());
    result
}

pub(super) fn check(prepared: &[Prepared], packs: &HashMap<&'static str, Vec<f32>>) -> Vec<String> {
    let mut failures = Vec::new();

    for item in prepared {
        if item.row.invariance_only || !matches!(&item.row.spec.workload, Workload::Mlp(_)) {
            continue;
        }

        let expected = independent(&item.row.spec, &item.data);
        let verdict = judge(
            &item.layout,
            Packs {
                candidate: &packs[item.row.name],
                reference: &item.reference,
                shadow: &expected,
            },
            A_PRIORI_C,
        );

        println!(
            "independent {} cells={} candidate_fail={} native_fail={} worst={:.3}/{:.3}",
            item.row.name,
            verdict.cells.len(),
            verdict.candidate_failures(),
            verdict.reference_failures(),
            verdict.worst(|cell| cell.candidate),
            verdict.worst(|cell| cell.reference)
        );

        if verdict.candidate_failures() != 0 || verdict.reference_failures() != 0 {
            failures.push(format!(
                "{} independent adaptive trajectory failed",
                item.row.name
            ));
        }
    }

    failures
}

#[test]
fn independent_adaptive_checker_rejects_state_and_clock_faults() {
    for row in rows().into_iter().chain(adagrad_rows()) {
        let data = super::data::generate(&row.spec, super::rows::SEEDS[0], row.plan);
        let expected = independent(&row.spec, &data);
        let exact: Vec<_> = expected.iter().map(|value| *value as f32).collect();

        let baseline = judge(
            &row.spec.layout(),
            Packs {
                candidate: &exact,
                reference: &exact,
                shadow: &expected,
            },
            A_PRIORI_C,
        );

        assert_eq!(baseline.candidate_failures(), 0);

        let mut offset = 0;
        for segment in row.spec.layout() {
            if matches!(
                segment.group,
                Group::SecondMoment | Group::FirstMoment | Group::Velocity | Group::Count
            ) {
                let mut bad = exact.clone();
                bad[offset] += 1.0;

                let verdict = judge(
                    &row.spec.layout(),
                    Packs {
                        candidate: &bad,
                        reference: &exact,
                        shadow: &expected,
                    },
                    A_PRIORI_C,
                );

                assert!(
                    verdict.candidate_failures() > 0,
                    "{} {:?}",
                    row.name,
                    segment.group
                );
            }

            offset += segment.len;
        }
    }
}
