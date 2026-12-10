//! Independent dense trajectories with every affine boundary and reverse contribution observed.
use train_station::{ErrorKind, Tensor};
use train_station_examples::layers::Activation;
use train_station_examples::layers::feedforward::Feedforward;
use train_station_examples::layers::linear::{Linear, LinearShape};
use train_station_examples::optimizers::{Sgd, SgdSettings};
use train_station_examples::store::{Builder, Initializer, Parameters};

use crate::support::{
    assert_close, assert_detected, assert_gradient, bits, close, gradient_values, numeric_gradient,
    tensor, values, wide,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Layer {
    input: usize,
    output: usize,
    weight: usize,
    bias: Option<usize>,
}

struct Reference {
    boundaries: Vec<Vec<f64>>,
    preactivations: Vec<Vec<f64>>,
    gradients: Vec<Vec<f64>>,
    edge_gradients: Vec<Vec<f64>>,
    input_gradient: Vec<f64>,
    loss: f64,
}

fn reference(
    parameters: &[Vec<f64>],
    layers: &[Layer],
    (input, target): (&[f64], &[f64]),
) -> Reference {
    let rows = input.len() / layers[0].input;

    let mut result = Reference {
        boundaries: vec![input.to_vec()],
        preactivations: Vec::new(),
        gradients: parameters
            .iter()
            .map(|values| vec![0.0; values.len()])
            .collect(),
        edge_gradients: Vec::new(),
        input_gradient: Vec::new(),
        loss: 0.0,
    };

    for (index, layer) in layers.iter().enumerate() {
        let previous = &result.boundaries[index];
        let mut preactivation = vec![0.0; rows * layer.output];

        for row in 0..rows {
            for unit in 0..layer.output {
                let bias = layer.bias.map_or(0.0, |slot| parameters[slot][unit]);
                preactivation[row * layer.output + unit] =
                    (0..layer.input).fold(bias, |sum, feature| {
                        sum + previous[row * layer.input + feature]
                            * parameters[layer.weight][unit * layer.input + feature]
                    });
            }
        }

        let hidden = preactivation
            .iter()
            .map(|value| {
                if index + 1 == layers.len() {
                    *value
                } else {
                    value.tanh()
                }
            })
            .collect();

        result.preactivations.push(preactivation);
        result.boundaries.push(hidden);
        result
            .edge_gradients
            .push(vec![0.0; layer.input * layer.output]);
    }

    let prediction = result.boundaries.last().unwrap();
    let mut seed: Vec<_> = prediction
        .iter()
        .zip(target)
        .map(|(value, target)| {
            let difference = value - target;
            result.loss += difference * difference / prediction.len() as f64;
            2.0 * difference / prediction.len() as f64
        })
        .collect();

    for (index, layer) in layers.iter().enumerate().rev() {
        let mut previous_seed = vec![0.0; rows * layer.input];

        for row in 0..rows {
            for unit in 0..layer.output {
                let position = row * layer.output + unit;
                let slope = if index + 1 == layers.len() {
                    seed[position]
                } else {
                    seed[position] * (1.0 - result.boundaries[index + 1][position].powi(2))
                };

                if let Some(bias) = layer.bias {
                    result.gradients[bias][unit] += slope;
                }

                for feature in 0..layer.input {
                    let element = unit * layer.input + feature;
                    let contribution =
                        slope * result.boundaries[index][row * layer.input + feature];
                    result.gradients[layer.weight][element] += contribution;
                    result.edge_gradients[index][element] += contribution;
                    previous_seed[row * layer.input + feature] +=
                        slope * parameters[layer.weight][element];
                }
            }
        }

        seed = previous_seed;
    }

    result.input_gradient = seed;
    result
}

fn detects_perturbation(actual: &[f32], expected: &[f64], context: &str) {
    let agrees = |values: &[f32]| {
        values.len() == expected.len()
            && values
                .iter()
                .zip(expected)
                .all(|(&got, &want)| close(got, want))
    };

    let mut planted = actual.to_vec();
    planted[0] += 0.25;
    assert_detected(context, (agrees(actual), agrees(&planted)));
}

fn check_boundaries(
    layers: &[Linear],
    (store, input): (&Parameters, &Tensor),
    expected: &Reference,
) -> Tensor {
    let mut hidden = input.clone();

    for (index, layer) in layers.iter().enumerate() {
        let preactivation = layer.forward(store, &hidden).unwrap();
        assert_close(
            &values(&preactivation),
            &expected.preactivations[index],
            "affine boundary",
        );
        detects_perturbation(
            &values(&preactivation),
            &expected.preactivations[index],
            "affine boundary plant",
        );

        hidden = if index + 1 == layers.len() {
            preactivation
        } else {
            preactivation.tanh().unwrap()
        };
        assert_close(
            &values(&hidden),
            &expected.boundaries[index + 1],
            "activation boundary",
        );
    }

    hidden
}

fn update(
    (store, optimizer): (&mut Parameters, &mut Sgd),
    (parameters, velocity): (&mut [Vec<f64>], &mut [Vec<f64>]),
    expected: &Reference,
) {
    let gradients = store.gradients();
    let settings = optimizer.settings();

    for (index, gradient) in gradients.iter().enumerate() {
        let Some(gradient) = gradient else { continue };
        assert_close(
            &values(gradient),
            &expected.gradients[index],
            "parameter VJP",
        );
        detects_perturbation(
            &values(gradient),
            &expected.gradients[index],
            "parameter VJP plant",
        );

        for element in 0..parameters[index].len() {
            let direction = if settings.momentum > 0.0 {
                velocity[index][element] = f64::from(settings.momentum) * velocity[index][element]
                    + expected.gradients[index][element];
                velocity[index][element]
            } else {
                expected.gradients[index][element]
            };
            parameters[index][element] -= f64::from(settings.learning_rate) * direction;
        }
    }

    optimizer.step(store.parameters_mut(), &gradients).unwrap();

    for (index, parameter) in store.parameters().iter().enumerate() {
        assert_close(&values(parameter), &parameters[index], "updated parameter");
        assert_close(
            &values(&optimizer.velocity()[index]),
            &velocity[index],
            "momentum state",
        );
        detects_perturbation(
            &values(parameter),
            &parameters[index],
            "updated parameter plant",
        );
        detects_perturbation(
            &values(&optimizer.velocity()[index]),
            &velocity[index],
            "momentum state plant",
        );
        assert_eq!(
            optimizer.velocity()[index]
                .sum()
                .unwrap()
                .backward()
                .unwrap_err()
                .kind(),
            ErrorKind::Gradient
        );
    }

    store.zero_gradients().unwrap();
    assert!(store.gradients().iter().all(Option::is_none));
}

#[test]
fn feedforward_four_sgd_updates_match_an_f64_reference() {
    feedforward_sequence(0.0);
    feedforward_sequence(0.6);
}

fn feedforward_sequence(momentum: f32) {
    let mut builder = Builder::new(Initializer::random(7));
    let network = Feedforward::new(&mut builder, "mlp", (&[2, 3, 1], Activation::Tanh)).unwrap();
    let mut store = builder.finish();
    let mut parameters: Vec<_> = store.parameters().iter().map(wide).collect();
    let mut velocity: Vec<_> = parameters
        .iter()
        .map(|parameter| vec![0.0; parameter.len()])
        .collect();

    let layers = [
        Layer {
            input: 2,
            output: 3,
            weight: 0,
            bias: Some(1),
        },
        Layer {
            input: 3,
            output: 1,
            weight: 2,
            bias: Some(3),
        },
    ];

    let settings = SgdSettings {
        learning_rate: 0.2,
        momentum,
        nesterov: false,
    };
    let mut optimizer = Sgd::new(settings, store.parameters()).unwrap();

    for step in 0..4 {
        let changing_batch = u64::from(momentum > 0.0) * step;
        let input = tensor(&[5, 2], 61 + changing_batch)
            .requires_grad(true)
            .unwrap();
        let target = tensor(&[5, 1], 62 + changing_batch);
        let expected = reference(&parameters, &layers, (&wide(&input), &wide(&target)));

        let prediction = network.forward(&store, &input).unwrap();
        let boundaries = check_boundaries(&network.layers, (&store, &input), &expected);

        assert_eq!(
            bits(&prediction),
            bits(&boundaries),
            "observed Feedforward path"
        );
        assert_close(
            &values(&prediction),
            expected.boundaries.last().unwrap(),
            "prediction",
        );

        let loss = train_station_examples::losses::mse_loss(&prediction, &target).unwrap();
        assert_close(&values(&loss), &[expected.loss], "loss");
        loss.backward().unwrap();
        assert!(store.gradients().iter().all(Option::is_some));
        assert_close(
            &gradient_values(&input),
            &expected.input_gradient,
            "input VJP",
        );
        detects_perturbation(
            &gradient_values(&input),
            &expected.input_gradient,
            "input VJP plant",
        );

        update(
            (&mut store, &mut optimizer),
            (&mut parameters, &mut velocity),
            &expected,
        );
    }
}

fn shared_layers(builder: &mut Builder) -> [Linear; 3] {
    let shared = Linear::new(
        builder,
        "shared",
        LinearShape {
            input: 3,
            output: 3,
            bias: false,
        },
    )
    .unwrap();
    let head = Linear::new(
        builder,
        "head",
        LinearShape {
            input: 3,
            output: 1,
            bias: true,
        },
    )
    .unwrap();
    [shared, shared, head]
}

fn check_shared_finite_difference(
    parameters: &[Vec<f64>],
    layers: &[Layer],
    (input, target, gradient): (&Tensor, &Tensor, &Tensor),
) {
    let (input, target) = (wide(input), wide(target));
    let loss = |point: &[f64]| {
        let mut perturbed = parameters.to_vec();
        perturbed[0] = point.to_vec();
        reference(&perturbed, layers, (&input, &target)).loss
    };

    assert_gradient(
        &values(gradient),
        &numeric_gradient(&loss, &parameters[0]),
        "shared weight finite difference",
    );
}

#[test]
fn shared_and_frozen_parameters_collect_gradients_as_defined() {
    let mut builder = Builder::new(Initializer::random(5));
    let actual_layers = shared_layers(&mut builder);
    let mut store = builder.finish();
    let mut parameters: Vec<_> = store.parameters().iter().map(wide).collect();
    let mut velocity: Vec<_> = parameters
        .iter()
        .map(|parameter| vec![0.0; parameter.len()])
        .collect();

    let layers = [
        Layer {
            input: 3,
            output: 3,
            weight: 0,
            bias: None,
        },
        Layer {
            input: 3,
            output: 3,
            weight: 0,
            bias: None,
        },
        Layer {
            input: 3,
            output: 1,
            weight: 1,
            bias: Some(2),
        },
    ];

    let settings = SgdSettings {
        learning_rate: 0.1,
        momentum: 0.6,
        nesterov: false,
    };
    let mut optimizer = Sgd::new(settings, store.parameters()).unwrap();

    for step in 0..4 {
        let frozen = step >= 2;
        store.set_frozen(actual_layers[0].weight, frozen);
        let input = tensor(&[2, 2, 3], 41 + step).requires_grad(true).unwrap();
        let target = tensor(&[2, 2, 1], 91 + step);

        let expected = reference(&parameters, &layers, (&wide(&input), &wide(&target)));
        let prediction = check_boundaries(&actual_layers, (&store, &input), &expected);
        assert_eq!(prediction.shape(), &[2, 2, 1]);

        let loss = train_station_examples::losses::mse_loss(&prediction, &target).unwrap();
        assert_close(&values(&loss), &[expected.loss], "shared loss");
        loss.backward().unwrap();

        let gradients = store.gradients();
        assert_eq!(gradients[0].is_none(), frozen);
        assert!(gradients[1..].iter().all(Option::is_some));

        if step == 0 {
            check_shared_finite_difference(
                &parameters,
                &layers,
                (&input, &target, gradients[0].as_ref().unwrap()),
            );
        }

        assert_close(
            &gradient_values(&input),
            &expected.input_gradient,
            "shared input VJP",
        );

        if !frozen {
            let gradient = values(gradients[0].as_ref().unwrap());
            let missing_edge: Vec<_> = expected.gradients[0]
                .iter()
                .zip(&expected.edge_gradients[0])
                .map(|(total, first)| (total - first) as f32)
                .collect();
            let agrees = |values: &[f32]| {
                values
                    .iter()
                    .zip(&expected.gradients[0])
                    .all(|(&got, &want)| close(got, want))
            };
            assert_detected(
                "missing first shared weight contribution",
                (agrees(&gradient), agrees(&missing_edge)),
            );
        }

        let before = (bits(&store.parameters()[0]), bits(&optimizer.velocity()[0]));
        update(
            (&mut store, &mut optimizer),
            (&mut parameters, &mut velocity),
            &expected,
        );

        if frozen {
            assert_eq!(bits(&store.parameters()[0]), before.0);
            assert_eq!(bits(&optimizer.velocity()[0]), before.1);
        }
    }

    let mut names = store.names().to_vec();
    names.sort();
    names.dedup();
    assert_eq!(names.len(), store.names().len());
    assert_eq!(store.parameter_elements(), 9 + 3 + 1);
}
