//! Independent CNN intermediates, all reverse derivatives and four SGD updates.
use std::collections::HashMap;

use train_station_validation::ml_workload::{CnnSpec, Workload, WorkloadSpec};

use super::Prepared;
use super::budget::{A_PRIORI_C, Packs, judge};
use super::cnn_math::{Map, convolution_vjp, convolve, gelu, pool};
use super::data::{Data, Values};

fn floats(data: &Data, index: usize) -> Vec<f64> {
    let Values::F32(values) = &data.values[index] else {
        unreachable!("CNN floats")
    };
    values.iter().map(|&value| f64::from(value)).collect()
}

struct Batch {
    loss: f64,
    gradients: Vec<Vec<f64>>,
    output: Vec<f64>,
    input_gradient: Vec<f64>,
    boundaries: Vec<Map>,
}

fn batch(spec: &CnnSpec, parameters: &[Vec<f64>], (input, target): (Map, &[f64])) -> Batch {
    let first = convolve(&input, spec.conv1, (&parameters[0], &parameters[1]));
    let hidden = Map::new(
        first.shape,
        first.values.iter().map(|value| value.tanh()).collect(),
    );
    let maximum = pool(&hidden, spec, true);
    let second = convolve(
        &maximum.output,
        spec.conv2,
        (&parameters[2], &parameters[3]),
    );
    let activated = Map::new(
        second.shape,
        second.values.iter().map(|&value| gelu(value).0).collect(),
    );

    let mut residual = activated.clone();
    if spec.residual {
        for (value, &skip) in residual.values.iter_mut().zip(&maximum.output.values) {
            *value += skip;
        }
    }

    let average = pool(&residual, spec, false);
    let area = average.output.shape[2] * average.output.shape[3];
    let channels = spec.conv2.out_channels;
    let features: Vec<_> = average
        .output
        .values
        .chunks(area)
        .map(|plane| plane.iter().sum::<f64>() / area as f64)
        .collect();

    let mut gradients: Vec<_> = parameters
        .iter()
        .map(|parameter| vec![0.0; parameter.len()])
        .collect();
    let mut output = vec![0.0; target.len()];
    let mut feature_gradient = vec![0.0; features.len()];
    let mut loss = 0.0;

    for sample in 0..spec.batch {
        for unit in 0..spec.outputs {
            let index = sample * spec.outputs + unit;
            let prediction = (0..channels).fold(parameters[5][unit], |sum, channel| {
                sum + features[sample * channels + channel]
                    * parameters[4][unit * channels + channel]
            });
            output[index] = prediction;
            let difference = prediction - target[index];
            loss += difference * difference / target.len() as f64;
            let seed = 2.0 * difference / target.len() as f64;
            gradients[5][unit] += seed;

            for channel in 0..channels {
                gradients[4][unit * channels + channel] +=
                    seed * features[sample * channels + channel];
                feature_gradient[sample * channels + channel] +=
                    seed * parameters[4][unit * channels + channel];
            }
        }
    }

    let average_seed = Map::new(
        average.output.shape,
        feature_gradient
            .iter()
            .flat_map(|&seed| std::iter::repeat_n(seed / area as f64, area))
            .collect(),
    );
    let residual_seed = average.vjp(&average_seed);
    let second_seed = Map::new(
        second.shape,
        residual_seed
            .values
            .iter()
            .zip(&second.values)
            .map(|(&seed, &value)| seed * gelu(value).1)
            .collect(),
    );

    let (mut pooled_seed, weight_gradient, bias_gradient) =
        convolution_vjp((&maximum.output, spec.conv2), &parameters[2], &second_seed);
    gradients[2] = weight_gradient;
    gradients[3] = bias_gradient;

    if spec.residual {
        for (seed, &skip) in pooled_seed.values.iter_mut().zip(&residual_seed.values) {
            *seed += skip;
        }
    }

    let hidden_seed = maximum.vjp(&pooled_seed);
    let first_seed = Map::new(
        first.shape,
        hidden_seed
            .values
            .iter()
            .zip(&hidden.values)
            .map(|(&seed, &value)| seed * (1.0 - value * value))
            .collect(),
    );

    let (input_gradient, weight_gradient, bias_gradient) =
        convolution_vjp((&input, spec.conv1), &parameters[0], &first_seed);
    gradients[0] = weight_gradient;
    gradients[1] = bias_gradient;

    Batch {
        loss,
        gradients,
        output,
        input_gradient: input_gradient.values,
        boundaries: vec![
            first,
            hidden,
            maximum.output,
            second,
            activated,
            residual,
            average.output,
            Map::new([spec.batch, channels, 1, 1], features),
        ],
    }
}

fn update(
    parameters: &mut [Vec<f64>],
    velocity: &mut [Vec<f64>],
    (gradient, spec): (&[Vec<f64>], &CnnSpec),
) {
    let momentum = f64::from(spec.settings.momentum);
    for ((parameter, buffer), gradient) in parameters.iter_mut().zip(velocity).zip(gradient) {
        for ((value, buffer), &gradient) in parameter.iter_mut().zip(buffer).zip(gradient) {
            *buffer = momentum * *buffer + gradient;
            let direction = if spec.settings.nesterov {
                gradient + momentum * *buffer
            } else {
                *buffer
            };
            *value -= f64::from(spec.settings.learning_rate) * direction;
        }
    }
}

fn independent(spec: &WorkloadSpec, data: &Data) -> Vec<f64> {
    let Workload::Cnn(body) = &spec.workload else {
        unreachable!("CNN")
    };

    let mut parameters: Vec<_> = (0..6).map(|index| floats(data, index)).collect();
    let mut velocity: Vec<_> = parameters
        .iter()
        .map(|parameter| vec![0.0; parameter.len()])
        .collect();
    let mut result = Vec::with_capacity(spec.pack_len());

    for step in 0..spec.steps {
        let input = Map::new(
            [body.batch, body.input_channels, body.height, body.width],
            floats(data, 6 + 2 * step),
        );
        let batch = batch(body, &parameters, (input, &floats(data, 7 + 2 * step)));
        result.push(batch.loss);
        result.extend([1.0; 6]);
        result.extend(batch.gradients.iter().flatten());
        result.extend(batch.output);

        for index in [2, 6, 7] {
            result.extend(&batch.boundaries[index].values);
        }

        result.extend(batch.input_gradient);
        update(&mut parameters, &mut velocity, (&batch.gradients, body));
        result.extend(parameters.iter().flatten());
        result.extend(velocity.iter().flatten());
    }

    assert_eq!(result.len(), spec.pack_len());
    result
}

pub(super) fn check(prepared: &[Prepared], packs: &HashMap<&'static str, Vec<f32>>) -> Vec<String> {
    let mut failures = Vec::new();
    for item in prepared {
        if item.row.invariance_only || !matches!(&item.row.spec.workload, Workload::Cnn(_)) {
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
                "{} independent CNN trajectory failed",
                item.row.name
            ));
        }
    }

    failures
}

mod checks;
