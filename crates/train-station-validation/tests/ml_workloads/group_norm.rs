//! Analytic grouped normalization, seeded VJPs and four-update affine state.
use std::collections::HashMap;

use train_station_validation::ml_workload::{
    Group, GroupNormFault, GroupNormSpec, Workload, WorkloadSpec,
};

use super::budget::{A_PRIORI_C, Packs, judge, named_ratios};
use super::data::{Data, Values};
use super::rows::{Row, network_row};
use super::{Harness, Prepared, execute, values32};

pub fn rows() -> Vec<Row> {
    [
        ("group_norm_one", 1, 2),
        ("group_norm_two", 2, 2),
        ("group_norm_channels", 4, 2),
        ("group_norm_singleton", 4, 1),
        ("group_norm_small_variance", 1, 1),
    ]
    .into_iter()
    .map(|(name, groups, spatial)| {
        network_row(
            name,
            Workload::GroupNorm(GroupNormSpec {
                groups,
                spatial,
                fault: GroupNormFault::None,
            }),
        )
    })
    .collect()
}

pub fn data(spec: &WorkloadSpec) -> Data {
    let Workload::GroupNorm(body) = spec.workload else {
        unreachable!()
    };

    let mut values = vec![
        Values::F32(vec![0.75, 1.25, -0.5, 1.0]),
        Values::F32(vec![0.25, -0.25, 0.5, -0.5]),
    ];

    let scale = if body.groups == 1 && body.spatial == 1 {
        1.0 / 4096.0
    } else {
        1.0
    };

    for step in 0..spec.steps {
        values.push(Values::F32(
            (0..8 * body.spatial)
                .map(|index| (((index * 3 + step) % 11) as f32 * 0.125 - 0.5) * scale)
                .collect(),
        ));
        values.push(Values::F32(
            (0..8 * body.spatial)
                .map(|index| ((index + 2 * step) % 7) as f32 * 0.125 - 0.25)
                .collect(),
        ));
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

fn independent(spec: &WorkloadSpec, data: &Data) -> Vec<f64> {
    let Workload::GroupNorm(body) = spec.workload else {
        unreachable!()
    };

    let mut gain = floats(data, 0);
    let mut shift = floats(data, 1);
    let mut velocity = [0.0; 8];

    let count = 4 * body.spatial / body.groups;
    let mut trace = Vec::with_capacity(spec.pack_len());

    for step in 0..spec.steps {
        let input = floats(data, 2 + 2 * step);
        let seed = floats(data, 3 + 2 * step);

        let mut output = vec![0.0; input.len()];
        let mut input_gradient = vec![0.0; input.len()];
        let mut unprojected = vec![0.0; input.len()];
        let mut affine_input = vec![0.0; input.len()];
        let mut affine_offset = vec![0.0; input.len()];
        let mut gradient = [0.0; 8];

        for start in (0..input.len()).step_by(count) {
            let mean = input[start..start + count].iter().sum::<f64>() / count as f64;
            let variance = input[start..start + count]
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f64>()
                / count as f64;
            let inverse = (variance + f64::from(1e-5f32)).sqrt().recip();
            let mut sum_slope = 0.0;
            let mut sum_centered_slope = 0.0;

            for index in start..start + count {
                let channel = index / body.spatial % 4;
                let centered = (input[index] - mean) * inverse;
                output[index] = centered * gain[channel] + shift[channel];

                if count == 1 {
                    assert_eq!(output[index], shift[channel]);
                }

                affine_input[index] = input[index] * inverse * gain[channel];
                affine_offset[index] = shift[channel] - mean * inverse * gain[channel];
                gradient[channel] += seed[index] * centered;
                gradient[4 + channel] += seed[index];
                let slope = seed[index] * gain[channel];
                unprojected[index] = slope * inverse;
                sum_slope += slope;
                sum_centered_slope += slope * centered;
            }

            for index in start..start + count {
                let channel = index / body.spatial % 4;
                let centered = (input[index] - mean) * inverse;
                input_gradient[index] = inverse
                    * (seed[index] * gain[channel]
                        - (sum_slope + centered * sum_centered_slope) / count as f64);
            }
        }

        trace.push(
            output
                .iter()
                .zip(&seed)
                .map(|(value, seed)| value * seed)
                .sum(),
        );
        trace.extend([1.0, 1.0]);
        trace.extend(gradient);
        trace.extend(output);
        trace.extend(input_gradient);
        trace.extend(unprojected);
        trace.extend(&affine_input);
        trace.extend(&affine_offset);
        trace.extend(
            affine_input
                .iter()
                .zip(&seed)
                .map(|(value, seed)| value * seed),
        );
        trace.extend(
            affine_offset
                .iter()
                .zip(&seed)
                .map(|(value, seed)| value * seed),
        );

        for index in 0..8 {
            velocity[index] = velocity[index] * 0.5 + gradient[index];
            if index < 4 {
                gain[index] -= velocity[index] / 32.0;
            } else {
                shift[index - 4] -= velocity[index] / 32.0;
            }
        }

        trace.extend(&gain);
        trace.extend(&shift);
        trace.extend(velocity);
    }

    assert_eq!(trace.len(), spec.pack_len());
    trace
}

fn singleton_check(item: &Prepared, expected: &[f64]) {
    let mut offset = 0;
    let mut native_gradient = 0.0f32;
    let mut native_output_error = 0.0f64;

    for segment in &item.layout {
        let range = offset..offset + segment.len;

        if segment.name == "input" {
            assert!(expected[range.clone()].iter().all(|value| *value == 0.0));
            native_gradient = item.reference[range.clone()]
                .iter()
                .fold(native_gradient, |peak, value| peak.max(value.abs()));
        }

        if segment.name == "normalized" {
            for (actual, expected) in item.reference[range.clone()].iter().zip(&expected[range]) {
                native_output_error =
                    native_output_error.max((f64::from(*actual) - expected).abs());
            }
        }

        offset += segment.len;
    }

    println!(
        "singleton independent output=shift and dx=0; native max |dx|={native_gradient:e}, output residual={native_output_error:e}"
    );
}

pub(super) fn check(
    harness: &mut Harness,
    prepared: &[Prepared],
    packs: &HashMap<&'static str, Vec<f32>>,
) -> Vec<String> {
    let mut failures = Vec::new();
    for item in prepared {
        let Workload::GroupNorm(body) = item.row.spec.workload else {
            continue;
        };

        let expected = independent(&item.row.spec, &item.data);
        if body.groups == 4 && body.spatial == 1 {
            singleton_check(item, &expected);
        }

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
            for cell in &verdict.cells {
                if cell.candidate > 1.0 || cell.reference > 1.0 {
                    println!("independent failing cell: {} {cell:?}", item.row.name);
                }
            }

            failures.push(format!(
                "{} independent grouped trajectory failed",
                item.row.name
            ));
        }
        for fault in [GroupNormFault::WrongGroups, GroupNormFault::WrongEpsilon] {
            // A singleton's centered value and epsilon derivative are exactly zero.
            if fault == GroupNormFault::WrongEpsilon && body.groups == 4 && body.spatial == 1 {
                continue;
            }

            let mut changed = item.row.spec.clone();
            let Workload::GroupNorm(spec) = &mut changed.workload else {
                unreachable!()
            };
            spec.fault = fault;

            let planted = values32(
                execute(
                    &mut harness.reference,
                    "group_norm_fault",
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
                .filter(|((_, group), _)| {
                    matches!(
                        group,
                        Group::Output | Group::InputGradient | Group::Gradient
                    )
                })
                .map(|(_, value)| *value)
                .fold(0.0, f64::max);

            println!(
                "GroupNorm plant {} {fault:?} worst={worst:.1} B",
                item.row.name
            );

            if worst <= 1.0 {
                failures.push(format!("{} {fault:?} escaped", item.row.name));
            }
        }
    }
    failures
}

#[test]
fn independent_group_norm_checker_rejects_each_segment_fault() {
    for row in rows() {
        let data = data(&row.spec);
        let expected = independent(&row.spec, &data);
        let exact: Vec<_> = expected.iter().map(|value| *value as f32).collect();
        let layout = row.spec.layout();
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
