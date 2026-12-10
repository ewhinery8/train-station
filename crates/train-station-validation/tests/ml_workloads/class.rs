//! Independent weighted/smoothed class-loss trajectory and momentum recurrence.
use std::collections::HashMap;

use train_station_validation::ml_workload::{Workload, WorkloadSpec};

use super::Prepared;
use super::budget::{A_PRIORI_C, Packs, judge};
use super::data::{Data, Values};

fn floats(data: &Data, index: usize) -> Vec<f64> {
    let Values::F32(values) = &data.values[index] else {
        unreachable!()
    };
    values.iter().map(|value| f64::from(*value)).collect()
}

fn independent(spec: &WorkloadSpec, data: &Data) -> Vec<f64> {
    let Workload::ClassLoss(body) = &spec.workload else {
        unreachable!()
    };
    let mut logits = floats(data, 0);
    let table = if body.weights {
        floats(data, 1)
    } else {
        vec![1.0; body.classes]
    };
    let mut velocity = vec![0.0; logits.len()];
    let mut pack = Vec::new();

    for step in 0..spec.steps {
        let Values::I64(labels) = &data.values[1 + usize::from(body.weights) + step] else {
            unreachable!()
        };
        let ignore = body.ignore_index.unwrap_or(-100);

        let total_weight: f64 = labels
            .iter()
            .filter(|label| **label != ignore)
            .map(|label| table[*label as usize])
            .sum();

        let mut losses = vec![0.0; body.batch];
        let mut gradients = vec![0.0; logits.len()];

        for (row, &label) in labels.iter().enumerate() {
            if label == ignore {
                continue;
            }
            let start = row * body.classes;
            let values = &logits[start..start + body.classes];
            let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = values.iter().map(|value| (value - maximum).exp()).sum();
            let log_sum = maximum + total.ln();

            let masses: Vec<_> = (0..body.classes)
                .map(|class| {
                    table[class]
                        * ((1.0 - f64::from(body.smoothing))
                            * f64::from(u8::from(class == label as usize))
                            + f64::from(body.smoothing) / body.classes as f64)
                })
                .collect();
            let mass: f64 = masses.iter().sum();

            for class in 0..body.classes {
                losses[row] -= masses[class] * (values[class] - log_sum);
                gradients[start + class] =
                    (mass * (values[class] - maximum).exp() / total - masses[class]) / total_weight;
            }
        }

        pack.push(losses.iter().sum::<f64>() / total_weight);
        pack.push(1.0);
        pack.extend(&gradients);
        pack.extend(losses);

        for index in 0..logits.len() {
            velocity[index] =
                f64::from(body.settings.momentum) * velocity[index] + gradients[index];
            let direction = if body.settings.nesterov {
                gradients[index] + f64::from(body.settings.momentum) * velocity[index]
            } else {
                velocity[index]
            };
            logits[index] -= f64::from(body.settings.learning_rate) * direction;
        }

        pack.extend(&logits);
        pack.extend(&velocity);
    }

    assert_eq!(pack.len(), spec.pack_len());
    pack
}

pub(super) fn check(prepared: &[Prepared], packs: &HashMap<&'static str, Vec<f32>>) -> Vec<String> {
    let mut failures = Vec::new();
    for item in prepared
        .iter()
        .filter(|item| matches!(item.row.spec.workload, Workload::ClassLoss(_)))
    {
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

        if verdict.candidate_failures() + verdict.reference_failures() != 0 {
            failures.push(format!("{} independent class trajectory", item.row.name));
        }
    }

    failures
}

#[test]
fn independent_class_checker_rejects_loss_gradients_and_state_faults() {
    for row in super::rows::rows()
        .into_iter()
        .filter(|row| matches!(row.spec.workload, Workload::ClassLoss(_)))
    {
        let data = super::data::generate(&row.spec, super::rows::SEEDS[0], row.plan);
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
