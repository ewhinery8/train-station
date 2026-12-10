//! Independent scalar GRU recurrence/VJP, history cuts and momentum-SGD trajectory.
use std::collections::HashMap;

use train_station_validation::ml_workload::{Group, GruFault, GruSpec, Workload, WorkloadSpec};

use super::budget::{A_PRIORI_C, Packs, judge, named_ratios};
use super::data::{Data, Values};
use super::rows::{Row, network_row};
use super::{Harness, Prepared, execute, values32};

pub fn rows() -> Vec<Row> {
    [("gru_full", false), ("gru_truncated", true)]
        .into_iter()
        .map(|(name, truncated)| {
            network_row(
                name,
                Workload::Gru(GruSpec {
                    truncated,
                    fault: GruFault::None,
                    native_cell: false,
                }),
            )
        })
        .collect()
}

pub fn data(spec: &WorkloadSpec) -> Data {
    let mut values = vec![
        Values::F32(vec![
            0.5, 0.125, -0.25, 0.375, 0.25, -0.5, 0.125, 0.25, -0.375, 0.5, 0.25, 0.375,
        ]),
        Values::F32(vec![
            0.375, -0.125, 0.25, 0.5, -0.5, 0.25, 0.375, -0.125, 0.5, -0.25, 0.125, 0.375,
        ]),
        Values::F32(vec![0.125, -0.0625, 0.25, -0.125, 0.0625, -0.25]),
        Values::F32(vec![-0.125, 0.25, -0.0625, 0.125, 0.375, -0.25]),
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

struct Sequence {
    hidden: [[f64; 4]; 5],
    reset: [[f64; 4]; 4],
    update: [[f64; 4]; 4],
    candidate: [[f64; 4]; 4],
    recurrent: [[f64; 4]; 4],
}

fn forward(parameters: &[f64], inputs: &[Vec<f64>], boundary: Option<[f64; 4]>) -> Sequence {
    let mut sequence = Sequence {
        hidden: [[0.0; 4]; 5],
        reset: [[0.0; 4]; 4],
        update: [[0.0; 4]; 4],
        candidate: [[0.0; 4]; 4],
        recurrent: [[0.0; 4]; 4],
    };
    sequence.hidden[0].copy_from_slice(&inputs[0]);

    for time in 0..4 {
        if let Some(hidden) = boundary.filter(|_| time == 2) {
            sequence.hidden[2] = hidden;
        }

        for sample in 0..2 {
            for output in 0..2 {
                let mut from_input = [0.0; 3];
                let mut from_hidden = [0.0; 3];

                for gate in 0..3 {
                    let row = 2 * gate + output;
                    from_input[gate] = parameters[24 + row];
                    from_hidden[gate] = parameters[30 + row];
                    for feature in 0..2 {
                        from_input[gate] +=
                            inputs[time + 1][2 * sample + feature] * parameters[2 * row + feature];
                        from_hidden[gate] += sequence.hidden[time][2 * sample + feature]
                            * parameters[12 + 2 * row + feature];
                    }
                }

                let position = 2 * sample + output;
                let reset = 1.0 / (1.0 + (-(from_input[0] + from_hidden[0])).exp());
                let update = 1.0 / (1.0 + (-(from_input[1] + from_hidden[1])).exp());
                let candidate = (from_input[2] + reset * from_hidden[2]).tanh();

                sequence.reset[time][position] = reset;
                sequence.update[time][position] = update;
                sequence.candidate[time][position] = candidate;
                sequence.recurrent[time][position] = from_hidden[2];
                sequence.hidden[time + 1][position] =
                    (1.0 - update) * candidate + update * sequence.hidden[time][position];
            }
        }
    }

    sequence
}

fn backward(
    parameters: &[f64],
    inputs: &[Vec<f64>],
    truncated: bool,
) -> ([f64; 36], [[f64; 4]; 5]) {
    let sequence = forward(parameters, inputs, None);
    let mut gradients = [0.0; 36];
    let mut input_gradients = [[0.0; 4]; 5];
    let mut hidden_gradient = inputs[5].clone();

    for time in (if truncated { 2 } else { 0 }..4).rev() {
        let mut previous_gradient = vec![0.0; 4];

        for sample in 0..2 {
            for output in 0..2 {
                let position = 2 * sample + output;
                let reset = sequence.reset[time][position];
                let update = sequence.update[time][position];
                let candidate = sequence.candidate[time][position];
                let seed = hidden_gradient[position];

                let new_slope = seed * (1.0 - update) * (1.0 - candidate * candidate);
                let reset_slope =
                    new_slope * sequence.recurrent[time][position] * reset * (1.0 - reset);
                let update_slope =
                    seed * (sequence.hidden[time][position] - candidate) * update * (1.0 - update);

                previous_gradient[position] += seed * update;
                let input_slopes = [reset_slope, update_slope, new_slope];
                let hidden_slopes = [reset_slope, update_slope, new_slope * reset];

                for gate in 0..3 {
                    let row = 2 * gate + output;
                    gradients[24 + row] += input_slopes[gate];
                    gradients[30 + row] += hidden_slopes[gate];
                    for feature in 0..2 {
                        let weight = 2 * row + feature;
                        let input = 2 * sample + feature;

                        gradients[weight] += input_slopes[gate] * inputs[time + 1][input];
                        gradients[12 + weight] +=
                            hidden_slopes[gate] * sequence.hidden[time][input];
                        input_gradients[time + 1][input] += input_slopes[gate] * parameters[weight];
                        previous_gradient[input] += hidden_slopes[gate] * parameters[12 + weight];
                    }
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
    let Workload::Gru(body) = spec.workload else {
        unreachable!()
    };

    let mut parameters: Vec<_> = (0..4).flat_map(|index| floats(data, index)).collect();
    let mut velocity = [0.0; 36];
    let mut trace = Vec::with_capacity(spec.pack_len());

    for step in 0..spec.steps {
        let inputs: Vec<_> = (0..6)
            .map(|time| floats(data, 4 + 6 * step + time))
            .collect();
        let sequence = forward(&parameters, &inputs, None);
        let (gradients, input_gradients) = backward(&parameters, &inputs, body.truncated);

        trace.push(
            sequence.hidden[4]
                .iter()
                .zip(&inputs[5])
                .map(|(hidden, seed)| hidden * seed)
                .sum(),
        );
        trace.extend([1.0; 4]);
        trace.extend(gradients);
        trace.extend(sequence.hidden[1..].iter().flatten());
        trace.extend(if body.truncated {
            [0.0, 0.0, 0.0, 1.0, 1.0]
        } else {
            [1.0; 5]
        });
        trace.extend(input_gradients.iter().flatten());

        for index in 0..36 {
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
    let Workload::Gru(spec) = &mut control.workload else {
        unreachable!()
    };
    spec.native_cell = true;

    let (native, native_shadow) =
        super::reference_runs(harness, "gru_cell_control", (&control, &item.data));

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
        "GRUCell control {} failures={} shadow_absolute_error={shadow_error:.3e}",
        item.row.name,
        control_verdict.parity_failures() + control_verdict.candidate_failures()
    );

    if control_verdict.parity_failures() != 0
        || control_verdict.candidate_failures() != 0
        || native_shadow.iter().any(|value| !value.is_finite())
        || shadow_error > 1e-12
    {
        failures.push(format!("{} native GRUCell control failed", item.row.name));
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
        let Workload::Gru(body) = item.row.spec.workload else {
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
                "{} independent GRU trajectory failed: {:?}",
                item.row.name, verdict.cells
            ));
        }

        failures.extend(cell_control(harness, item, &expected));
        for fault in [
            GruFault::ResetBeforeProjection,
            if body.truncated {
                GruFault::OmitDetach
            } else {
                GruFault::ExtraDetach
            },
        ] {
            let mut changed = item.row.spec.clone();
            let Workload::Gru(spec) = &mut changed.workload else {
                unreachable!()
            };
            spec.fault = fault;

            let planted = values32(
                execute(&mut harness.reference, "gru_fault", (&changed, &item.data)),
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

            println!("GRU plant {} {fault:?} worst={worst:.1} B", item.row.name);

            if worst <= 1.0 {
                failures.push(format!("{} {fault:?} escaped", item.row.name));
            }
        }
    }
    failures
}

#[test]
fn independent_gru_vjp_matches_all_smooth_differences() {
    let spec = &rows()[0].spec;
    let data = data(spec);
    let parameters: Vec<_> = (0..4).flat_map(|index| floats(&data, index)).collect();
    let inputs: Vec<_> = (0..6).map(|index| floats(&data, 4 + index)).collect();

    for truncated in [false, true] {
        let boundary = truncated.then(|| forward(&parameters, &inputs, None).hidden[2]);

        let loss = |parameters: &[f64], inputs: &[Vec<f64>]| {
            forward(parameters, inputs, boundary).hidden[4]
                .iter()
                .zip(&inputs[5])
                .map(|(value, seed)| value * seed)
                .sum::<f64>()
        };

        let (gradients, input_gradients) = backward(&parameters, &inputs, truncated);
        let epsilon = 1e-5;

        for index in 0..36 {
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

        for time in 0..5 {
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
fn independent_gru_checker_rejects_each_segment_and_history_fault() {
    let rows = rows();
    let data = data(&rows[0].spec);
    let full = independent(&rows[0].spec, &data);
    let truncated = independent(&rows[1].spec, &data);
    assert_eq!(full[41..57], truncated[41..57]);
    assert_ne!(full[5..41], truncated[5..41]);

    for row in rows {
        let expected = independent(&row.spec, &data);
        let exact: Vec<_> = expected.iter().map(|value| *value as f32).collect();

        let wrong_history: Vec<_> = if row.name == "gru_full" {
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
