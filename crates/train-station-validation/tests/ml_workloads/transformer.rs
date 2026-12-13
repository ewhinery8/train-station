//! Independent tied-table transformer and four-update Adam(W) trajectories.
use std::collections::HashMap;

use train_station_validation::ml_workload::{
    Group, MaskKind, TiedTableFault, TransformerSpec, Workload, WorkloadSpec,
};

use super::budget::{A_PRIORI_C, Packs, budget, judge, scales};
use super::data::{Data, Values};
use super::rows::{Row, network_row, transformer};
use super::transformer_math::{Dual, forward, gradients};
use super::{Harness, Prepared, execute, values32};

pub fn rows() -> Vec<Row> {
    [
        ("transformer_tied_causal_adam", MaskKind::Causal),
        (
            "transformer_tied_fused_amsgrad_adamw",
            MaskKind::FusedCausal,
        ),
        ("transformer_tied_cross_adamw", MaskKind::Explicit),
    ]
    .into_iter()
    .map(|(name, mask)| {
        let mut body = transformer(mask);
        body.vocabulary = 5;
        body.width = 4;
        body.heads = 2;
        body.hidden = 6;
        body.batch = 1;
        body.queries = 3;
        body.keys = if mask == MaskKind::Explicit { 4 } else { 3 };
        body.tied_output = true;
        body.adam = mask == MaskKind::Causal;
        body.settings.learning_rate = 1.0 / 64.0;
        body.settings.beta1 = 0.5;
        body.settings.beta2 = 0.75;
        body.settings.epsilon = 0.125;
        body.settings.weight_decay = if body.adam { 0.0 } else { 1.0 / 32.0 };
        body.settings.amsgrad = mask == MaskKind::FusedCausal;

        network_row(name, Workload::Transformer(body))
    })
    .collect()
}

fn body(spec: &WorkloadSpec) -> &TransformerSpec {
    let Workload::Transformer(body) = &spec.workload else {
        unreachable!()
    };
    body
}

pub fn data(spec: &WorkloadSpec) -> Data {
    let body = body(spec);
    let mut values: Vec<_> = body
        .parameter_shapes()
        .iter()
        .enumerate()
        .map(|(parameter, (name, shape))| {
            let values = (0..shape.iter().product())
                .map(|index| {
                    let base = ((index * 7 + parameter * 3) % 17) as f32 / 32.0 - 0.25;
                    if name.ends_with("gain") {
                        1.0 + base / 4.0
                    } else {
                        base
                    }
                })
                .collect();
            Values::F32(values)
        })
        .collect();

    for step in 0..spec.steps {
        // Tokens 2 and 4 never occur; they still receive output-projection gradients.
        values.push(Values::I64(if step % 2 == 0 {
            vec![1, 1, 3]
        } else {
            vec![3, 1, 1]
        }));

        if body.mask == MaskKind::Explicit {
            values.push(Values::I64(vec![3, 1, 0, 1]));
            values.push(Values::Bool(vec![1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0]));
        }

        values.push(Values::F32(
            (0..15)
                .map(|index| ((index * 3 + step * 2) % 13) as f32 / 8.0 - 0.75)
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

fn parameters(data: &Data) -> Vec<Vec<Dual>> {
    data.values[..17]
        .iter()
        .map(|value| {
            let Values::F32(values) = value else {
                unreachable!()
            };
            values
                .iter()
                .map(|&value| Dual::constant(f64::from(value)))
                .collect()
        })
        .collect()
}

fn independent(spec: &WorkloadSpec, data: &Data) -> Vec<f64> {
    let body = body(spec);
    let mut parameters = parameters(data);
    let length: usize = parameters.iter().map(Vec::len).sum();
    let mut first = vec![0.0f64; length];
    let mut second = first.clone();
    let mut maximum = first.clone();

    let settings = body.settings;
    let (beta1, beta2) = (f64::from(settings.beta1), f64::from(settings.beta2));
    let rate = f64::from(settings.learning_rate);
    let mut pack = Vec::with_capacity(spec.pack_len());

    for step in 0..spec.steps {
        let start = 17 + step * body.inputs_per_update();
        let update = &data.values[start..start + body.inputs_per_update()];

        let trace = forward(&parameters, body, update);
        let slopes = gradients(&mut parameters, body, update);

        pack.push(trace.loss.value);
        pack.extend([1.0; 17]);
        pack.extend(&slopes);
        for values in [trace.output, trace.attended, trace.block, trace.embedded] {
            pack.extend(values.into_iter().map(|value| value.value));
        }

        for (index, parameter) in parameters.iter_mut().flatten().enumerate() {
            let gradient = slopes[index];
            first[index] = beta1 * first[index] + (1.0 - beta1) * gradient;
            second[index] = beta2 * second[index] + (1.0 - beta2) * gradient * gradient;
            maximum[index] = maximum[index].max(second[index]);

            let variance = if settings.amsgrad {
                maximum[index]
            } else {
                second[index]
            };

            let corrected_first = first[index] / (1.0 - beta1.powi(step as i32 + 1));
            let corrected_second = variance / (1.0 - beta2.powi(step as i32 + 1));

            parameter.value *= 1.0 - rate * f64::from(settings.weight_decay);
            parameter.value -=
                rate * corrected_first / (corrected_second.sqrt() + f64::from(settings.epsilon));
        }

        pack.extend(parameters.iter().flatten().map(|value| value.value));
        pack.extend(&first);
        pack.extend(&second);
        if settings.amsgrad {
            pack.extend(&maximum);
        }

        pack.extend([step as f64 + 1.0; 17]);
    }

    assert_eq!(pack.len(), spec.pack_len());
    pack
}

pub fn check(
    harness: &mut Harness,
    prepared: &[Prepared],
    packs: &HashMap<&'static str, Vec<f32>>,
) -> Vec<String> {
    let mut failures = Vec::new();
    for item in prepared.iter().filter(
        |item| matches!(&item.row.spec.workload, Workload::Transformer(body) if body.tied_output),
    ) {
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

        let shadow_error = item
            .shadow
            .iter()
            .zip(&expected)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0, f64::max);

        println!(
            "independent {} cells={} candidate_fail={} native_fail={} native_f64_error={shadow_error:.3e}",
            item.row.name,
            verdict.cells.len(),
            verdict.candidate_failures(),
            verdict.reference_failures()
        );

        if verdict.candidate_failures() != 0
            || verdict.reference_failures() != 0
            || item.shadow.iter().any(|value| !value.is_finite())
            || shadow_error > 1e-9
        {
            failures.push(format!(
                "{} independent transformer trajectory failed: {:?}",
                item.row.name, verdict.cells
            ));
        }

        for fault in [TiedTableFault::OmitProjection, TiedTableFault::OmitLookup] {
            let mut changed = item.row.spec.clone();
            let Workload::Transformer(spec) = &mut changed.workload else {
                unreachable!()
            };
            spec.table_fault = fault;

            let planted = values32(
                execute(
                    &mut harness.reference,
                    "tied_table_fault",
                    (&changed, &item.data),
                ),
                changed.pack_len(),
            );

            let mut offset = 0;
            let mut worst = 0.0f64;
            let scale = scales(&item.layout, &expected)[&(0, Group::Gradient)];

            for segment in item.layout.iter().take_while(|segment| segment.step == 0) {
                let range = offset..offset + segment.len;

                if matches!(
                    segment.group,
                    Group::Loss | Group::Output | Group::Activation
                ) {
                    assert_eq!(
                        &planted[range.clone()],
                        &item.reference[range.clone()],
                        "fault preserves first forward"
                    );
                }

                if segment.group == Group::Gradient && segment.name == "emb" {
                    let limit = budget(segment, scale, A_PRIORI_C).unwrap();
                    worst = planted[range.clone()]
                        .iter()
                        .zip(&item.reference[range])
                        .map(|(left, right)| {
                            (f64::from(*left) - f64::from(*right)).abs() / (2.0 * limit)
                        })
                        .fold(0.0, f64::max);
                }

                offset += segment.len;
            }

            println!(
                "tied table plant {} {fault:?} worst={worst:.1} 2B",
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
fn independent_tied_transformer_slopes_match_differences_and_both_table_branches() {
    for row in rows() {
        let body = body(&row.spec);
        let data = data(&row.spec);
        let update = &data.values[17..17 + body.inputs_per_update()];
        let mut point = parameters(&data);
        let slopes = gradients(&mut point, body, update);

        let mut offset = 0;
        for parameter in 0..point.len() {
            for index in 0..point[parameter].len() {
                let value = point[parameter][index].value;

                for epsilon in [1e-5, 5e-6] {
                    point[parameter][index].value = value + epsilon;
                    let plus = forward(&point, body, update).loss.value;
                    point[parameter][index].value = value - epsilon;
                    let minus = forward(&point, body, update).loss.value;
                    point[parameter][index].value = value;

                    assert!(
                        ((plus - minus) / (2.0 * epsilon) - slopes[offset]).abs() < 1e-8,
                        "{} parameter {parameter}/{index}",
                        row.name
                    );
                }

                offset += 1;
            }
        }

        let mut lookup = body.clone();
        lookup.table_fault = TiedTableFault::OmitProjection;
        let lookup = gradients(&mut point, &lookup, update);
        let mut projection = body.clone();
        projection.table_fault = TiedTableFault::OmitLookup;
        let projection = gradients(&mut point, &projection, update);

        assert!(lookup[..20].iter().any(|value| value.abs() > 1e-4));
        assert!(projection[..20].iter().any(|value| value.abs() > 1e-4));

        for index in 0..20 {
            assert!((slopes[index] - lookup[index] - projection[index]).abs() < 1e-12);
        }

        assert_eq!(&lookup[16..20], &[0.0; 4]);
        assert!(projection[16..20].iter().any(|value| value.abs() > 1e-4));
    }
}

#[test]
fn independent_tied_transformer_checker_rejects_each_segment_fault() {
    for row in rows() {
        let expected = independent(&row.spec, &data(&row.spec));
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
