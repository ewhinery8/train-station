//! Independent scalar loss definitions, reverse equations and four-update SGD state.
use std::collections::HashMap;

use train_station_validation::ml_workload::{
    Group, LossReduction, RegressionLoss, RegressionSpec, Workload, WorkloadSpec,
};

use super::budget::{A_PRIORI_C, Packs, judge, named_ratios};
use super::data::{Data, Values};
use super::rows::{Row, network_row};
use super::{Harness, Prepared, execute, values32};

pub fn rows() -> Vec<Row> {
    let mut rows = Vec::new();
    for (names, loss, threshold) in [
        (
            ["reg_mse_none", "reg_mse_sum", "reg_mse_mean"],
            RegressionLoss::Mse,
            0.75,
        ),
        (
            ["reg_mae_none", "reg_mae_sum", "reg_mae_mean"],
            RegressionLoss::Mae,
            0.75,
        ),
        (
            ["reg_huber_none", "reg_huber_sum", "reg_huber_mean"],
            RegressionLoss::Huber,
            0.75,
        ),
        (
            ["reg_smooth_none", "reg_smooth_sum", "reg_smooth_mean"],
            RegressionLoss::SmoothL1,
            0.75,
        ),
        (
            ["reg_beta0_none", "reg_beta0_sum", "reg_beta0_mean"],
            RegressionLoss::SmoothL1,
            0.0,
        ),
        (
            ["reg_cosine_none", "reg_cosine_sum", "reg_cosine_mean"],
            RegressionLoss::Cosine,
            0.5,
        ),
    ] {
        for (name, reduction) in
            names
                .into_iter()
                .zip([LossReduction::None, LossReduction::Sum, LossReduction::Mean])
        {
            rows.push(network_row(
                name,
                Workload::Regression(RegressionSpec {
                    loss,
                    reduction,
                    threshold,
                    l1: 0.125,
                    l2: 0.25,
                    learning_rate: 0.015625,
                    raw_zero_beta: false,
                }),
            ));
        }
    }
    rows
}

pub fn data(spec: &WorkloadSpec) -> Data {
    let Workload::Regression(body) = &spec.workload else {
        unreachable!()
    };

    let mut values = vec![
        Values::F32(vec![0.0, 0.0, 0.0, 0.125, -0.0625, 0.0625]),
        Values::F32(vec![-0.75, 0.0, 0.5]),
        Values::F32(vec![2.0, -3.0]),
    ];

    for step in 0..spec.steps {
        let (input, target) = if body.loss == RegressionLoss::Cosine {
            // First row zero, second nonzero below epsilon; later rows also cross the floor.
            (
                if step < 2 {
                    vec![0.0; 6]
                } else {
                    vec![0.75, 0.0, 0.0, 0.75, 0.0, 0.0]
                },
                vec![0.25, -0.5, 0.75, -0.125, 0.0625, 0.125],
            )
        } else {
            let shift = step as f32 * 0.03125;
            (
                vec![shift; 6],
                vec![1.5, 0.75, 0.0, -0.25, -0.8125, -1.4375],
            )
        };

        values.extend([
            Values::F32(input),
            Values::F32(target),
            Values::F32(
                (0..body.terms())
                    .map(|index| if index % 2 == 0 { 0.5 } else { -0.25 })
                    .collect(),
            ),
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

fn sign(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value.signum() }
}

/// Values and the seeded derivative wrt predictions. The sub-epsilon cosine VJP is the
/// independently derived straight-through norm derivative, not a finite difference there.
fn loss_terms(body: &RegressionSpec, prediction: &[f64], target: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let threshold = f64::from(body.threshold);

    if body.loss == RegressionLoss::Cosine {
        let mut terms = Vec::new();
        let mut gradients = Vec::new();

        for (left, right) in prediction
            .as_chunks::<3>()
            .0
            .iter()
            .zip(target.as_chunks::<3>().0)
        {
            let norm = left.iter().map(|value| value * value).sum::<f64>().sqrt();
            let other = right
                .iter()
                .map(|value| value * value)
                .sum::<f64>()
                .sqrt()
                .max(threshold);
            let divisor = norm.max(threshold);
            let dot = left
                .iter()
                .zip(right)
                .map(|(left, right)| left * right)
                .sum::<f64>();
            terms.push(1.0 - dot / (divisor * other));

            for (left, right) in left.iter().zip(right) {
                let norm_slope = if norm == 0.0 { 0.0 } else { left / norm };
                gradients.push(
                    -right / (divisor * other) + dot * norm_slope / (divisor * divisor * other),
                );
            }
        }

        return (terms, gradients);
    }

    prediction
        .iter()
        .zip(target)
        .map(|(prediction, target)| {
            let residual = prediction - target;
            let magnitude = residual.abs();
            match body.loss {
                RegressionLoss::Mse => (residual * residual, 2.0 * residual),
                RegressionLoss::Mae => (magnitude, sign(residual)),
                RegressionLoss::Huber => {
                    if magnitude <= threshold {
                        (0.5 * residual * residual, residual)
                    } else {
                        (
                            threshold * (magnitude - 0.5 * threshold),
                            threshold * sign(residual),
                        )
                    }
                }
                RegressionLoss::SmoothL1 => {
                    if threshold == 0.0 {
                        (magnitude, sign(residual))
                    } else if magnitude <= threshold {
                        (0.5 * residual * residual / threshold, residual / threshold)
                    } else {
                        (magnitude - 0.5 * threshold, sign(residual))
                    }
                }
                RegressionLoss::Cosine => unreachable!(),
            }
        })
        .unzip()
}

fn independent(spec: &WorkloadSpec, data: &Data) -> Vec<f64> {
    let Workload::Regression(body) = &spec.workload else {
        unreachable!()
    };
    let mut parameters = [floats(data, 0), floats(data, 1), floats(data, 2)];
    let mut velocity = [vec![0.0; 6], vec![0.0; 3], vec![0.0; 2]];
    let mut pack = Vec::new();

    for step in 0..spec.steps {
        let input = floats(data, 3 + 3 * step);
        let target = floats(data, 4 + 3 * step);
        let seed = floats(data, 5 + 3 * step);

        let prediction: Vec<_> = parameters[0]
            .iter()
            .zip(input)
            .map(|(parameter, input)| parameter + input)
            .collect();

        let (terms, mut gradient) = loss_terms(body, &prediction, &target);
        let weights = match body.reduction {
            LossReduction::None => seed,
            LossReduction::Sum => vec![1.0; terms.len()],
            LossReduction::Mean => vec![1.0 / terms.len() as f64; terms.len()],
        };

        for (index, value) in gradient.iter_mut().enumerate() {
            *value *= weights[if body.loss == RegressionLoss::Cosine {
                index / 3
            } else {
                index
            }];
        }

        let reduced = if body.reduction == LossReduction::None {
            terms.clone()
        } else {
            vec![terms.iter().sum::<f64>() * weights[0]]
        };

        let mut loss = terms
            .iter()
            .zip(&weights)
            .map(|(term, weight)| term * weight)
            .sum::<f64>();
        let mut selected = Vec::new();
        for value in &parameters[1] {
            loss += f64::from(body.l1) * value.abs() + f64::from(body.l2) * value * value;
            selected.push(f64::from(body.l1) * sign(*value) + 2.0 * f64::from(body.l2) * value);
        }

        let gradients = [gradient.clone(), selected, vec![0.0; 2]];
        pack.push(loss);
        pack.extend([1.0, 1.0, 0.0]);
        pack.extend(gradients.iter().flatten());
        pack.extend(prediction);
        pack.extend(terms);
        pack.extend(reduced);
        pack.extend(gradient);

        for parameter in 0..2 {
            for index in 0..parameters[parameter].len() {
                velocity[parameter][index] =
                    0.5 * velocity[parameter][index] + gradients[parameter][index];
                parameters[parameter][index] -=
                    f64::from(body.learning_rate) * velocity[parameter][index];
            }
        }

        pack.extend(parameters.iter().flatten());
        pack.extend(velocity.iter().flatten());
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
        if !matches!(item.row.spec.workload, Workload::Regression(_)) {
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

        // Alter only the reference invocation and retain imported inputs. Match named segments;
        // reductions change the reduced output length, while gradient segments stay unchanged.
        for fault in 0..6 {
            let mut spec = item.row.spec.clone();
            let Workload::Regression(body) = &mut spec.workload else {
                unreachable!()
            };

            if fault == 0
                && !matches!(
                    body.loss,
                    RegressionLoss::Huber | RegressionLoss::SmoothL1 | RegressionLoss::Cosine
                )
            {
                continue;
            }

            if fault == 4
                && (!matches!(body.loss, RegressionLoss::Huber | RegressionLoss::SmoothL1)
                    || body.threshold == 0.0)
            {
                continue;
            }

            if fault == 5 && (body.loss != RegressionLoss::SmoothL1 || body.threshold != 0.0) {
                continue;
            }

            match fault {
                0 => body.threshold += 0.375,
                1 => body.l1 = 0.0,
                2 => body.l2 = 0.0,
                5 => body.raw_zero_beta = true,
                4 => {
                    body.loss = if body.loss == RegressionLoss::Huber {
                        RegressionLoss::SmoothL1
                    } else {
                        RegressionLoss::Huber
                    }
                }
                _ => {
                    body.reduction = if body.reduction == LossReduction::Mean {
                        LossReduction::Sum
                    } else {
                        LossReduction::Mean
                    }
                }
            }

            let changed = values32(
                execute(
                    &mut harness.reference,
                    "regression_fault",
                    (&spec, &item.data),
                ),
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
                "regression plant {} fault={fault} worst={worst:.1} B",
                item.row.name
            );

            if worst <= 1.0 {
                failures.push(format!("{} fault {fault} escaped", item.row.name));
            }
        }
    }
    failures
}

#[test]
fn independent_loss_checker_rejects_gradients_penalties_and_state_faults() {
    for row in rows() {
        let data = data(&row.spec);
        let expected = independent(&row.spec, &data);
        let exact: Vec<_> = expected.iter().map(|value| *value as f32).collect();
        let layout = row.spec.layout();
        assert_eq!(
            judge(
                &layout,
                Packs {
                    candidate: &exact,
                    reference: &exact,
                    shadow: &expected
                },
                A_PRIORI_C
            )
            .candidate_failures(),
            0
        );

        let mut offset = 0;
        for segment in &layout {
            let mut bad = exact.clone();
            bad[offset] += 0.25;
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
                    > 0,
                "{} {:?}",
                row.name,
                segment.group
            );

            offset += segment.len;
        }
    }
}
