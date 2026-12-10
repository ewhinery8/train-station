//! Independent scalar LSTM recurrence/VJP, both history cuts and momentum-SGD trajectory.
use std::collections::HashMap;

use train_station_validation::ml_workload::{Group, LstmFault, LstmSpec, Workload, WorkloadSpec};

use super::budget::{A_PRIORI_C, Packs, judge, named_ratios};
use super::data::{Data, Values};
use super::rows::{Row, network_row};
use super::{Harness, Prepared, execute, values32};

pub fn rows() -> Vec<Row> {
    [("lstm_full", false), ("lstm_truncated", true)]
        .into_iter()
        .map(|(name, truncated)| {
            network_row(
                name,
                Workload::Lstm(LstmSpec {
                    truncated,
                    fault: LstmFault::None,
                    native_cell: false,
                }),
            )
        })
        .collect()
}

pub fn data(spec: &WorkloadSpec) -> Data {
    let mut values = vec![
        Values::F32(vec![
            0.5, 0.125, -0.25, 0.375, 0.25, -0.5, 0.125, 0.25, -0.375, 0.5, 0.25, 0.375, -0.125,
            0.5, 0.375, -0.25,
        ]),
        Values::F32(vec![
            0.375, -0.125, 0.25, 0.5, -0.5, 0.25, 0.375, -0.125, 0.5, -0.25, 0.125, 0.375, -0.25,
            -0.125, 0.5, 0.25,
        ]),
        Values::F32(vec![
            0.125, -0.0625, 0.25, -0.125, 0.0625, -0.25, -0.125, 0.375,
        ]),
    ];

    for step in 0..spec.steps {
        for time in 0..6 {
            values.push(Values::F32(
                (0..4)
                    .map(|index| ((index * 3 + time * 2 + step) % 11) as f32 / 16.0 - 0.25)
                    .collect(),
            ));
        }
        values.push(Values::F32(vec![0.25, -0.5, 0.75, 0.375]));
        values.push(Values::F32(vec![-0.375, 0.625, 0.5, -0.25]));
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

struct Sequence {
    hidden: [[f64; 4]; 5],
    cell: [[f64; 4]; 5],
    gates: [[[f64; 4]; 4]; 4],
}

fn forward(parameters: &[f64], inputs: &[Vec<f64>], boundary: Option<[[f64; 4]; 2]>) -> Sequence {
    let mut sequence = Sequence {
        hidden: [[0.0; 4]; 5],
        cell: [[0.0; 4]; 5],
        gates: [[[0.0; 4]; 4]; 4],
    };
    sequence.hidden[0].copy_from_slice(&inputs[0]);
    sequence.cell[0].copy_from_slice(&inputs[1]);

    for time in 0..4 {
        if let Some([hidden, cell]) = boundary.filter(|_| time == 2) {
            sequence.hidden[2] = hidden;
            sequence.cell[2] = cell;
        }

        for sample in 0..2 {
            for output in 0..2 {
                let position = 2 * sample + output;

                for gate in 0..4 {
                    let row = 2 * gate + output;
                    let mut projection = parameters[32 + row];
                    for feature in 0..2 {
                        projection +=
                            inputs[time + 2][2 * sample + feature] * parameters[2 * row + feature];
                        projection += sequence.hidden[time][2 * sample + feature]
                            * parameters[16 + 2 * row + feature];
                    }
                    sequence.gates[time][gate][position] = if gate == 2 {
                        projection.tanh()
                    } else {
                        1.0 / (1.0 + (-projection).exp())
                    };
                }

                let [input_gate, forget_gate, candidate, output_gate] =
                    sequence.gates[time].map(|gate| gate[position]);
                let cell = forget_gate * sequence.cell[time][position] + input_gate * candidate;
                sequence.cell[time + 1][position] = cell;
                sequence.hidden[time + 1][position] = output_gate * cell.tanh();
            }
        }
    }

    sequence
}

fn backward(
    parameters: &[f64],
    inputs: &[Vec<f64>],
    truncated: bool,
) -> ([f64; 40], [[f64; 4]; 6]) {
    let sequence = forward(parameters, inputs, None);
    let mut gradients = [0.0; 40];
    let mut input_gradients = [[0.0; 4]; 6];
    let mut hidden_gradient = inputs[6].clone();
    let mut cell_gradient = inputs[7].clone();

    for time in (if truncated { 2 } else { 0 }..4).rev() {
        let mut previous_hidden = vec![0.0; 4];
        let mut previous_cell = vec![0.0; 4];

        for sample in 0..2 {
            for output in 0..2 {
                let position = 2 * sample + output;
                let [input_gate, forget_gate, candidate, output_gate] =
                    sequence.gates[time].map(|gate| gate[position]);
                let cell_tanh = sequence.cell[time + 1][position].tanh();
                let cell_slope = cell_gradient[position]
                    + hidden_gradient[position] * output_gate * (1.0 - cell_tanh * cell_tanh);
                previous_cell[position] = cell_slope * forget_gate;

                let slopes = [
                    cell_slope * candidate * input_gate * (1.0 - input_gate),
                    cell_slope * sequence.cell[time][position] * forget_gate * (1.0 - forget_gate),
                    cell_slope * input_gate * (1.0 - candidate * candidate),
                    hidden_gradient[position] * cell_tanh * output_gate * (1.0 - output_gate),
                ];

                for (gate, slope) in slopes.into_iter().enumerate() {
                    let row = 2 * gate + output;
                    gradients[32 + row] += slope;
                    for feature in 0..2 {
                        let weight = 2 * row + feature;
                        let input = 2 * sample + feature;

                        gradients[weight] += slope * inputs[time + 2][input];
                        gradients[16 + weight] += slope * sequence.hidden[time][input];
                        input_gradients[time + 2][input] += slope * parameters[weight];
                        previous_hidden[input] += slope * parameters[16 + weight];
                    }
                }
            }
        }

        hidden_gradient = previous_hidden;
        cell_gradient = previous_cell;
    }

    if !truncated {
        input_gradients[0].copy_from_slice(&hidden_gradient);
        input_gradients[1].copy_from_slice(&cell_gradient);
    }

    (gradients, input_gradients)
}

fn seeded_loss(sequence: &Sequence, inputs: &[Vec<f64>]) -> f64 {
    sequence.hidden[4]
        .iter()
        .zip(&inputs[6])
        .chain(sequence.cell[4].iter().zip(&inputs[7]))
        .map(|(state, seed)| state * seed)
        .sum()
}

fn independent(spec: &WorkloadSpec, data: &Data) -> Vec<f64> {
    let Workload::Lstm(body) = spec.workload else {
        unreachable!()
    };

    let mut parameters: Vec<_> = (0..3).flat_map(|index| floats(data, index)).collect();
    let mut velocity = [0.0; 40];
    let mut trace = Vec::with_capacity(spec.pack_len());

    for step in 0..spec.steps {
        let inputs: Vec<_> = (0..8)
            .map(|time| floats(data, 3 + 8 * step + time))
            .collect();
        let sequence = forward(&parameters, &inputs, None);
        let (gradients, input_gradients) = backward(&parameters, &inputs, body.truncated);

        trace.push(seeded_loss(&sequence, &inputs));
        trace.extend([1.0; 3]);
        trace.extend(gradients);

        for time in 1..5 {
            trace.extend(sequence.hidden[time]);
            trace.extend(sequence.cell[time]);
        }

        trace.extend(if body.truncated {
            [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        } else {
            [1.0; 6]
        });

        trace.extend(input_gradients.iter().flatten());

        for index in 0..40 {
            velocity[index] = velocity[index] * 0.5 + gradients[index];
            parameters[index] -= velocity[index] / 32.0;
        }

        trace.extend(&parameters);
        trace.extend(velocity);
    }

    assert_eq!(trace.len(), spec.pack_len());
    trace
}

fn cell_control(harness: &mut Harness, item: &Prepared, expected: &[f64]) -> Vec<String> {
    let mut failures = Vec::new();

    let mut control = item.row.spec.clone();
    let Workload::Lstm(spec) = &mut control.workload else {
        unreachable!()
    };
    spec.native_cell = true;

    let (native, native_shadow) =
        super::reference_runs(harness, "lstm_cell_control", (&control, &item.data));

    let control_verdict = judge(
        &item.layout,
        Packs {
            candidate: &native,
            reference: &item.reference,
            shadow: expected,
        },
        A_PRIORI_C,
    );

    let shadow_error = native_shadow
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0, f64::max);

    println!(
        "LSTMCell control {} failures={} shadow_absolute_error={shadow_error:.3e}",
        item.row.name,
        control_verdict.parity_failures() + control_verdict.candidate_failures()
    );

    if control_verdict.parity_failures() != 0
        || control_verdict.candidate_failures() != 0
        || native_shadow.iter().any(|value| !value.is_finite())
        || shadow_error > 1e-12
    {
        failures.push(format!("{} native LSTMCell control failed", item.row.name));
    }

    failures
}

pub(super) fn check(
    harness: &mut Harness,
    prepared: &[Prepared],
    packs: &HashMap<&'static str, Vec<f32>>,
) -> Vec<String> {
    let mut failures = Vec::new();
    for item in prepared {
        let Workload::Lstm(body) = item.row.spec.workload else {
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
                "{} independent LSTM trajectory failed: {:?}",
                item.row.name, verdict.cells
            ));
        }

        failures.extend(cell_control(harness, item, &expected));

        let faults = if body.truncated {
            vec![
                LstmFault::SwapInputForget,
                LstmFault::OmitDetach,
                LstmFault::HiddenOnlyDetach,
                LstmFault::CellOnlyDetach,
            ]
        } else {
            vec![LstmFault::SwapInputForget, LstmFault::ExtraDetach]
        };

        for fault in faults {
            let mut changed = item.row.spec.clone();
            let Workload::Lstm(spec) = &mut changed.workload else {
                unreachable!()
            };
            spec.fault = fault;

            let planted = values32(
                execute(&mut harness.reference, "lstm_fault", (&changed, &item.data)),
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
            println!("LSTM plant {} {fault:?} worst={worst:.1} B", item.row.name);
            if worst <= 1.0 {
                failures.push(format!("{} {fault:?} escaped", item.row.name));
            }
        }
    }
    failures
}

#[test]
fn independent_lstm_vjp_matches_all_smooth_differences() {
    let spec = &rows()[0].spec;
    let data = data(spec);
    let parameters: Vec<_> = (0..3).flat_map(|index| floats(&data, index)).collect();
    let inputs: Vec<_> = (0..8).map(|index| floats(&data, 3 + index)).collect();

    for truncated in [false, true] {
        let sequence = forward(&parameters, &inputs, None);
        let boundary = truncated.then_some([sequence.hidden[2], sequence.cell[2]]);

        let loss = |parameters: &[f64], inputs: &[Vec<f64>]| {
            seeded_loss(&forward(parameters, inputs, boundary), inputs)
        };

        let (gradients, input_gradients) = backward(&parameters, &inputs, truncated);
        let epsilon = 1e-5;

        for index in 0..40 {
            let mut plus = parameters.clone();
            let mut minus = parameters.clone();
            plus[index] += epsilon;
            minus[index] -= epsilon;

            let derivative = (loss(&plus, &inputs) - loss(&minus, &inputs)) / (2.0 * epsilon);
            assert!(
                (derivative - gradients[index]).abs() < 1e-9,
                "parameter {index}"
            );
        }

        for time in 0..6 {
            for index in 0..4 {
                let mut plus = inputs.clone();
                let mut minus = inputs.clone();
                plus[time][index] += epsilon;
                minus[time][index] -= epsilon;
                let derivative =
                    (loss(&parameters, &plus) - loss(&parameters, &minus)) / (2.0 * epsilon);
                assert!(
                    (derivative - input_gradients[time][index]).abs() < 1e-9,
                    "input {time}/{index}"
                );
            }
        }
    }
}

#[test]
fn independent_lstm_checker_rejects_each_segment_and_history_fault() {
    let rows = rows();
    let data = data(&rows[0].spec);
    let full = independent(&rows[0].spec, &data);
    let truncated = independent(&rows[1].spec, &data);
    assert_eq!(full[44..76], truncated[44..76]);
    assert_ne!(full[4..44], truncated[4..44]);

    for row in rows {
        let expected = independent(&row.spec, &data);
        let exact: Vec<_> = expected.iter().map(|value| *value as f32).collect();

        let wrong_history: Vec<_> = if row.name == "lstm_full" {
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
