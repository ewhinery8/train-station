//! Independent BCE values, logits/target derivatives and four-update SGD recurrence.
use std::collections::HashMap;

use train_station_validation::ml_workload::{
    BceSpec, Group, LossReduction, Workload, WorkloadSpec,
};

use super::budget::{A_PRIORI_C, Packs, judge, named_ratios};
use super::data::{Data, Values};
use super::rows::{Row, network_row};
use super::{Harness, Prepared, execute, values32};

pub fn rows() -> Vec<Row> {
    [
        ("bce_none", LossReduction::None),
        ("bce_sum", LossReduction::Sum),
        ("bce_mean", LossReduction::Mean),
    ]
    .into_iter()
    .map(|(name, reduction)| {
        network_row(
            name,
            Workload::Bce(BceSpec {
                reduction,
                learning_rate: 0.015625,
                unstable: false,
            }),
        )
    })
    .collect()
}

pub fn data(spec: &WorkloadSpec) -> Data {
    let mut values = vec![
        Values::F32(vec![0.0, 0.0, 1000.0, -1000.0, 10000.0, -10000.0, 0.0, 0.0]),
        Values::F32(vec![2.0, -3.0]),
    ];

    for step in 0..spec.steps {
        let shift = step as f32 * 0.03125;
        values.extend([
            Values::F32(vec![
                shift,
                -shift,
                shift,
                -shift,
                0.0,
                0.0,
                if step < 2 { 0.0 } else { 4.0 },
                if step < 2 { 0.0 } else { -4.0 },
            ]),
            Values::F32(if step < 2 {
                vec![0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.25, 0.75]
            } else {
                vec![0.25, 0.75, 1.0, 0.0, 0.75, 0.25, 0.5, 0.5]
            }),
            Values::F32(vec![0.5, -0.25, 1.0, 0.25, -0.5, 0.75, 0.125, -1.0]),
        ]);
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

/// Evaluate with a nonpositive exponent; the reverse equations are derived from softplus.
fn term(logit: f64, target: f64) -> (f64, f64, f64) {
    let tail = (-logit.abs()).exp();
    let value = logit.max(0.0) - target * logit + tail.ln_1p();
    let probability = if logit >= 0.0 {
        1.0 / (1.0 + tail)
    } else {
        tail / (1.0 + tail)
    };
    (value, probability - target, -logit)
}

fn independent(spec: &WorkloadSpec, data: &Data) -> Vec<f64> {
    let Workload::Bce(body) = &spec.workload else {
        unreachable!()
    };
    let mut parameter = floats(data, 0);
    let unused = floats(data, 1);
    let mut velocity = vec![0.0; 8];
    let mut pack = Vec::with_capacity(spec.pack_len());

    for step in 0..spec.steps {
        let input = floats(data, 2 + 3 * step);
        let targets = floats(data, 3 + 3 * step);

        let weights = match body.reduction {
            LossReduction::None => floats(data, 4 + 3 * step),
            LossReduction::Sum => vec![1.0; 8],
            LossReduction::Mean => vec![0.125; 8],
        };

        let logits: Vec<_> = parameter
            .iter()
            .zip(input)
            .map(|(left, right)| left + right)
            .collect();

        let mut terms = Vec::new();
        let mut gradients = Vec::new();
        let mut target_gradients = Vec::new();

        for index in 0..8 {
            let (value, slope, target_slope) = term(logits[index], targets[index]);
            terms.push(value);
            gradients.push(slope * weights[index]);
            target_gradients.push(target_slope * weights[index]);
        }

        let loss = terms
            .iter()
            .zip(&weights)
            .map(|(value, weight)| value * weight)
            .sum::<f64>();

        pack.extend([loss, 1.0, 0.0]);
        pack.extend(&gradients);
        pack.extend([0.0; 2]);
        pack.extend(logits);
        pack.extend(&terms);

        if body.reduction == LossReduction::None {
            pack.extend(terms);
        } else {
            pack.push(loss);
        }
        pack.extend(&gradients);
        pack.extend(target_gradients);

        for index in 0..8 {
            velocity[index] = 0.5 * velocity[index] + gradients[index];
            parameter[index] -= f64::from(body.learning_rate) * velocity[index];
        }

        pack.extend(&parameter);
        pack.extend(&unused);
        pack.extend(&velocity);
        pack.extend([0.0; 2]);
    }

    assert_eq!(pack.len(), spec.pack_len());
    pack
}

pub(super) fn check(
    harness: &mut Harness,
    prepared: &[Prepared],
    packs: &HashMap<&'static str, Vec<f32>>,
) -> Vec<String> {
    let mut failures = Vec::new();
    for item in prepared {
        if !matches!(item.row.spec.workload, Workload::Bce(_)) {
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
            failures.push(format!("{} independent trajectory failed", item.row.name));
        }

        for unstable in [true, false] {
            let mut spec = item.row.spec.clone();
            let Workload::Bce(body) = &mut spec.workload else {
                unreachable!()
            };

            if unstable {
                body.unstable = true;
            } else {
                body.reduction = if body.reduction == LossReduction::Mean {
                    LossReduction::Sum
                } else {
                    LossReduction::Mean
                };
            }

            let changed = values32(
                execute(&mut harness.reference, "bce_fault", (&spec, &item.data)),
                spec.pack_len(),
            );

            let ratios = named_ratios(
                (&item.layout, &packs[item.row.name]),
                (&spec.layout(), &changed),
                (&expected, A_PRIORI_C),
            );

            let worst = ratios
                .iter()
                .filter(|((_, group), _)| *group == Group::Gradient)
                .map(|(_, ratio)| *ratio)
                .fold(0.0, f64::max);

            println!(
                "BCE plant {} unstable={unstable} worst={worst:.1} B",
                item.row.name
            );

            if worst <= 1.0 {
                failures.push(format!("{} BCE plant escaped", item.row.name));
            }
        }
    }

    failures
}

#[test]
fn independent_bce_checker_rejects_loss_gradients_and_state_faults() {
    for target in [0.0, 0.25, 0.5, 0.75, 1.0] {
        let (value, slope, target_slope) = term(0.0, target);
        assert_eq!(value, std::f64::consts::LN_2);
        assert_eq!(slope, 0.5 - target);
        assert_eq!(target_slope, 0.0);
    }

    for row in rows() {
        let expected = independent(&row.spec, &data(&row.spec));
        let exact: Vec<_> = expected.iter().map(|value| *value as f32).collect();
        let layout = row.spec.layout();
        assert_eq!(
            judge(
                &layout,
                Packs {
                    candidate: &exact,
                    reference: &exact,
                    shadow: &expected,
                },
                A_PRIORI_C
            )
            .candidate_failures(),
            0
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
                        shadow: &expected,
                    },
                    A_PRIORI_C
                )
                .candidate_failures()
                    > 0,
                "{} {:?}",
                row.name,
                segment.group
            );
            offset += segment.len;
        }
    }
}
