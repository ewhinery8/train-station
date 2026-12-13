//! Scalar Elman recurrence, exact history cut and momentum-SGD trajectory.
use std::collections::HashMap;

use train_station_validation::ml_workload::{Group, RnnFault, RnnSpec, Workload, WorkloadSpec};

use super::budget::{A_PRIORI_C, Packs, judge, named_ratios};
use super::data::{Data, Values};
use super::rows::{Row, network_row};
use super::{Harness, Prepared, execute, values32};

pub fn rows() -> Vec<Row> {
    [("rnn_full", false), ("rnn_truncated", true)]
        .into_iter()
        .map(|(name, truncated)| {
            network_row(
                name,
                Workload::Rnn(RnnSpec {
                    truncated,
                    fault: RnnFault::None,
                }),
            )
        })
        .collect()
}

pub fn data(spec: &WorkloadSpec) -> Data {
    let mut values = vec![
        Values::F32(vec![0.5, 0.125, -0.25, 0.375]),
        Values::F32(vec![0.375, -0.125, 0.25, 0.5]),
        Values::F32(vec![0.125, -0.0625]),
    ];

    for step in 0..spec.steps {
        for time in 0..5 {
            values.push(Values::F32(
                (0..4)
                    .map(|index| ((index * 3 + time * 2 + step) % 11) as f32 / 16.0 - 0.25)
                    .collect(),
            ));
        }
        values.push(Values::F32(vec![0.25, -0.5, 0.75, 0.375]));
    }

    Data {
        shapes: spec
            .input_specs()
            .into_iter()
            .map(|input| input.shape)
            .collect(),
        values,
    }
}

fn floats(data: &Data, index: usize) -> Vec<f64> {
    let Values::F32(values) = &data.values[index] else {
        unreachable!()
    };
    values.iter().map(|value| f64::from(*value)).collect()
}

fn forward(parameters: &[f64], inputs: &[Vec<f64>]) -> [[f64; 4]; 5] {
    let mut states = [[0.0; 4]; 5];
    states[0].copy_from_slice(&inputs[0]);

    for time in 0..4 {
        for sample in 0..2 {
            for output in 0..2 {
                let mut value = parameters[8 + output];

                for feature in 0..2 {
                    value +=
                        inputs[time + 1][2 * sample + feature] * parameters[2 * output + feature];
                    value +=
                        states[time][2 * sample + feature] * parameters[4 + 2 * output + feature];
                }

                states[time + 1][2 * sample + output] = value.tanh();
            }
        }
    }

    states
}

fn backward(
    parameters: &[f64],
    inputs: &[Vec<f64>],
    truncated: bool,
) -> ([f64; 10], [[f64; 4]; 5]) {
    let states = forward(parameters, inputs);
    let mut gradients = [0.0; 10];
    let mut input_gradients = [[0.0; 4]; 5];
    let mut hidden_gradient = inputs[5].clone();

    for time in (if truncated { 2 } else { 0 }..4).rev() {
        let mut previous_gradient = vec![0.0; 4];

        for sample in 0..2 {
            for output in 0..2 {
                let position = 2 * sample + output;
                let slope = hidden_gradient[position] * (1.0 - states[time + 1][position].powi(2));

                gradients[8 + output] += slope;

                for feature in 0..2 {
                    let weight = 2 * output + feature;
                    let input = 2 * sample + feature;
                    gradients[weight] += slope * inputs[time + 1][input];
                    gradients[4 + weight] += slope * states[time][input];
                    input_gradients[time + 1][input] += slope * parameters[weight];
                    previous_gradient[input] += slope * parameters[4 + weight];
                }
            }
        }

        hidden_gradient = previous_gradient;
    }

    if !truncated {
        input_gradients[0].copy_from_slice(&hidden_gradient);
    }

    (gradients, input_gradients)
}

fn independent(spec: &WorkloadSpec, data: &Data) -> Vec<f64> {
    let Workload::Rnn(body) = spec.workload else {
        unreachable!()
    };

    let mut parameters: Vec<_> = (0..3).flat_map(|index| floats(data, index)).collect();
    let mut velocity = [0.0; 10];
    let mut trace = Vec::with_capacity(spec.pack_len());

    for step in 0..spec.steps {
        let inputs: Vec<_> = (0..6)
            .map(|time| floats(data, 3 + 6 * step + time))
            .collect();

        let states = forward(&parameters, &inputs);
        let (gradients, input_gradients) = backward(&parameters, &inputs, body.truncated);

        trace.push(
            states[4]
                .iter()
                .zip(&inputs[5])
                .map(|(hidden, seed)| hidden * seed)
                .sum(),
        );

        trace.extend([1.0; 3]);
        trace.extend(gradients);
        trace.extend(states[1..].iter().flatten());
        trace.extend(if body.truncated {
            [0.0, 0.0, 0.0, 1.0, 1.0]
        } else {
            [1.0; 5]
        });
        trace.extend(input_gradients.iter().flatten());

        for index in 0..10 {
            velocity[index] = velocity[index] * 0.5 + gradients[index];
            parameters[index] -= velocity[index] / 32.0;
        }

        trace.extend(&parameters);
        trace.extend(velocity);
    }

    assert_eq!(trace.len(), spec.pack_len());
    trace
}

pub(super) fn check(
    harness: &mut Harness,
    prepared: &[Prepared],
    packs: &HashMap<&'static str, Vec<f32>>,
) -> Vec<String> {
    let mut failures = Vec::new();

    for item in prepared {
        let Workload::Rnn(body) = item.row.spec.workload else {
            continue;
        };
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
            "independent {} cells={} candidate_fail={} native_fail={}",
            item.row.name,
            verdict.cells.len(),
            verdict.candidate_failures(),
            verdict.reference_failures()
        );

        if verdict.candidate_failures() != 0 || verdict.reference_failures() != 0 {
            failures.push(format!(
                "{} independent RNN trajectory failed: {:?}",
                item.row.name, verdict.cells
            ));
        }

        let mut changed = item.row.spec.clone();
        let Workload::Rnn(spec) = &mut changed.workload else {
            unreachable!()
        };
        spec.fault = if body.truncated {
            RnnFault::OmitDetach
        } else {
            RnnFault::ExtraDetach
        };

        let planted = values32(
            execute(
                &mut harness.reference,
                "rnn_history_fault",
                (&changed, &item.data),
            ),
            changed.pack_len(),
        );

        let ratios = named_ratios(
            (&item.layout, &packs[item.row.name]),
            (&changed.layout(), &planted),
            (&expected, A_PRIORI_C),
        );

        let worst = ratios
            .iter()
            .filter(|((_, group), _)| matches!(group, Group::Gradient | Group::InputGradient))
            .map(|(_, value)| *value)
            .fold(0.0, f64::max);
        println!("RNN history plant {} worst={worst:.1} B", item.row.name);

        if worst <= 1.0 {
            failures.push(format!("{} history fault escaped", item.row.name));
        }
    }

    failures
}

#[test]
fn independent_rnn_checker_rejects_each_segment_and_history_fault() {
    let rows = rows();
    let data = data(&rows[0].spec);
    let full = independent(&rows[0].spec, &data);
    let truncated = independent(&rows[1].spec, &data);

    // The initial sequence is value-identical, but tied parameter contributions differ.
    assert_eq!(full[14..30], truncated[14..30]);
    assert_ne!(full[4..14], truncated[4..14]);

    for row in rows {
        let expected = independent(&row.spec, &data);
        let exact: Vec<_> = expected.iter().map(|value| *value as f32).collect();
        let wrong_history: Vec<_> = if row.name == "rnn_full" {
            &truncated
        } else {
            &full
        }
        .iter()
        .map(|value| *value as f32)
        .collect();
        let layout = row.spec.layout();
        assert!(
            judge(
                &layout,
                Packs {
                    candidate: &wrong_history,
                    reference: &exact,
                    shadow: &expected
                },
                A_PRIORI_C
            )
            .candidate_failures()
                > 0
        );

        let mut offset = 0;
        for segment in &layout {
            let mut bad = exact.clone();
            bad[offset] += 8.0;
            assert!(
                judge(
                    &layout,
                    Packs {
                        candidate: &bad,
                        reference: &exact,
                        shadow: &expected
                    },
                    A_PRIORI_C
                )
                .candidate_failures()
                    > 0
            );
            offset += segment.len;
        }
    }
}
