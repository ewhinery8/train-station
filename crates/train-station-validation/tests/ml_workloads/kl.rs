//! Independent KL values, log_input/target derivatives and four-update SGD recurrence.
use std::collections::HashMap;

use train_station_validation::ml_workload::{
    Group, KlFault, KlReduction, KlSpec, Workload, WorkloadSpec,
};

use super::budget::{A_PRIORI_C, Packs, judge, named_ratios};
use super::data::{Data, Values};
use super::rows::{Row, network_row};
use super::{Harness, Prepared, execute, values32};

pub fn rows() -> Vec<Row> {
    [
        ("kl_none", KlReduction::None),
        ("kl_sum", KlReduction::Sum),
        ("kl_mean", KlReduction::Mean),
        ("kl_batchmean", KlReduction::BatchMean),
    ]
    .into_iter()
    .map(|(name, reduction)| {
        network_row(
            name,
            Workload::Kl(KlSpec {
                reduction,
                learning_rate: 0.015625,
                fault: KlFault::None,
            }),
        )
    })
    .collect()
}

pub fn data(spec: &WorkloadSpec) -> Data {
    let mut values = vec![
        Values::F32(vec![-0.5, -1.5, -2.0, -0.25, -4.0, -0.75, -3.0, -1.0]),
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
                vec![0.0, 0.25, 0.75, 0.0, 0.125, 0.5, 0.0, 1.0]
            } else {
                vec![0.5, 0.0, 0.25, 0.75, 1.0, 0.0, 0.125, 0.0]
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

/// Differentiate p*(ln(p)-x); the documented zero-target branch is constant zero.
fn term(log_value: f64, target: f64) -> (f64, f64, f64) {
    if target == 0.0 {
        (0.0, 0.0, 0.0)
    } else {
        (
            target * (target.ln() - log_value),
            -target,
            target.ln() - log_value + 1.0,
        )
    }
}

fn independent(spec: &WorkloadSpec, data: &Data) -> Vec<f64> {
    let Workload::Kl(body) = &spec.workload else {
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
            KlReduction::None => floats(data, 4 + 3 * step),
            KlReduction::Sum => vec![1.0; 8],
            KlReduction::Mean => vec![0.125; 8],
            KlReduction::BatchMean => vec![0.5; 8],
        };

        let log_input: Vec<_> = parameter
            .iter()
            .zip(input)
            .map(|(left, right)| left + right)
            .collect();

        let mut terms = Vec::new();
        let mut gradients = Vec::new();
        let mut target_gradients = Vec::new();

        for index in 0..8 {
            let (value, slope, target_slope) = term(log_input[index], targets[index]);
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
        pack.extend(log_input);
        pack.extend(&terms);

        if body.reduction == KlReduction::None {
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
        if !matches!(item.row.spec.workload, Workload::Kl(_)) {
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

        for unsanitized in [true, false] {
            let mut spec = item.row.spec.clone();
            let Workload::Kl(body) = &mut spec.workload else {
                unreachable!()
            };

            if unsanitized {
                body.fault = KlFault::LogBeforeMask;
            } else {
                body.reduction = if body.reduction == KlReduction::Mean {
                    KlReduction::Sum
                } else {
                    KlReduction::Mean
                };
            }

            let changed = values32(
                execute(&mut harness.reference, "kl_fault", (&spec, &item.data)),
                spec.pack_len(),
            );

            let ratios = named_ratios(
                (&item.layout, &packs[item.row.name]),
                (&spec.layout(), &changed),
                (&expected, A_PRIORI_C),
            );

            let worst = ratios
                .iter()
                .filter(|((_, group), _)| {
                    *group
                        == if unsanitized {
                            Group::InputGradient
                        } else {
                            Group::Gradient
                        }
                })
                .map(|(_, ratio)| *ratio)
                .fold(0.0, f64::max);

            println!(
                "KL plant {} unsanitized={unsanitized} worst={worst:.1} B",
                item.row.name
            );

            if worst <= 1.0 {
                failures.push(format!("{} KL plant escaped", item.row.name));
            }
        }
    }

    if let Some(item) = prepared
        .iter()
        .find(|item| matches!(item.row.spec.workload, Workload::Kl(_)))
    {
        special_values(harness, item);
    }

    failures
}

#[test]
fn independent_kl_checker_rejects_loss_gradients_and_state_faults() {
    for log_value in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN, -1.0] {
        assert_eq!(term(log_value, 0.0), (0.0, 0.0, 0.0));
    }
    assert_eq!(term(-1.0, 1.0), (1.0, -1.0, 2.0));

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

// Special values use exact class/sign checks, outside finite reduction error bounds.
fn special_values(harness: &mut Harness, item: &Prepared) {
    let mut data = item.data.clone();
    let Values::F32(input) = &mut data.values[2] else {
        unreachable!()
    };
    input[0] = f32::NEG_INFINITY;
    input[3] = f32::INFINITY;
    input[6] = f32::NAN;

    let length = item.row.spec.pack_len();
    let candidate = values32(
        execute(
            &mut harness.candidate,
            "kl_zero_nonfinite",
            (&item.row.spec, &data),
        ),
        length,
    );

    let reference = values32(
        execute(
            &mut harness.reference,
            "kl_zero_nonfinite",
            (&item.row.spec, &data),
        ),
        length,
    );

    let mut raw_spec = item.row.spec.clone();
    let Workload::Kl(body) = &mut raw_spec.workload else {
        unreachable!()
    };
    body.fault = KlFault::RawNative;

    let raw = values32(
        execute(&mut harness.reference, "kl_raw_native", (&raw_spec, &data)),
        length,
    );

    let Workload::Kl(body) = &mut raw_spec.workload else {
        unreachable!()
    };
    body.fault = KlFault::InputBeforeMask;

    let bad = values32(
        execute(
            &mut harness.reference,
            "kl_input_before_mask",
            (&raw_spec, &data),
        ),
        length,
    );

    let layout = item.row.spec.layout();
    let mut offset = 0;

    for segment in layout {
        if segment.step == 0 && (segment.name == "terms" || segment.group == Group::InputGradient) {
            for index in [0, 3, 6] {
                assert_eq!(candidate[offset + index], 0.0, "sanitized {}", segment.name);
                assert_eq!(
                    reference[offset + index],
                    0.0,
                    "native sanitized {}",
                    segment.name
                );

                if segment.name == "terms" || segment.name == "target" {
                    assert!(raw[offset + index].is_nan(), "raw native {}", segment.name);
                }

                if segment.name == "target" {
                    assert!(bad[offset + index].is_nan(), "input sanitation plant");
                }
            }
        }

        offset += segment.len;
    }

    println!(
        "KL zero-target nonfinite: sanitized values/both VJPs zero; raw-native terms/target VJP NaN; input-sanitation plant rejected"
    );
}
