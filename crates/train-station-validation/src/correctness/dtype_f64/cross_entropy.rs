//! Class-index loss boundaries and seeded probability-target and class-weight derivatives.

use super::{Operand, Scenario};
use crate::contract::CrossEntropyWords;
use crate::correctness::oracle::WideOperand;

pub(in crate::correctness) type FixtureRow = (String, Vec<WideOperand>, Vec<u8>, Vec<f64>);

mod shapes;
pub(in crate::correctness) use shapes::fixtures as shape_fixtures;

pub(in crate::correctness) fn fixtures() -> Vec<FixtureRow> {
    [
        ("empty", 0, 7, 1),
        ("singleton", 1, 1, 1),
        ("tail", 3, 17, 0),
        ("strided", 3, 17, 0),
        ("sum", 3, 7, 2),
        ("smooth", 3, 17, 1),
        ("ignored", 3, 7, 0),
        ("all_ignored", 3, 7, 1),
        ("spatial", 4, 7, 0),
        ("extreme", 3, 7, 0),
        ("subnormal", 3, 7, 0),
        ("nonfinite", 3, 7, 0),
    ]
    .into_iter()
    .map(|(name, rows, classes, reduction)| {
        let shape = if name == "spatial" {
            vec![2, classes, 2]
        } else {
            vec![rows, classes]
        };
        let targets = if name == "spatial" {
            vec![2, 2]
        } else {
            vec![rows]
        };

        let logits = (0..rows * classes)
            .map(|index| match name {
                "extreme" => {
                    if index % classes == 0 {
                        1000.0
                    } else {
                        -1000.0
                    }
                }
                "subnormal" => f64::from_bits(1 + index as u64),
                "nonfinite" if index == 0 => f64::NAN,
                "nonfinite" if index == classes => f64::INFINITY,
                _ => (index % 13) as f64 * 0.125 - 0.75,
            })
            .collect();

        let indices = (0..rows)
            .map(|row| {
                if name == "all_ignored" || (name == "ignored" && row == 1) {
                    -100.0
                } else {
                    (row % classes) as f64
                }
            })
            .collect();

        let attributes = CrossEntropyWords([
            reduction,
            (-100i64) as u64,
            (if name == "smooth" { 0.125f64 } else { 0.0 }).to_bits(),
        ])
        .encode();

        let seed = (0..if reduction == 0 { rows } else { 1 })
            .map(|index| [-0.75, 0.25, 1.5, -0.5][index % 4])
            .collect();

        (
            name.to_string(),
            vec![
                WideOperand {
                    shape,
                    values: logits,
                    wide: true,
                },
                WideOperand {
                    shape: targets,
                    values: indices,
                    wide: false,
                },
            ],
            attributes,
            seed,
        )
    })
    .chain(shape_fixtures(false))
    .collect()
}

pub(super) fn scenarios() -> Vec<Scenario> {
    fixtures()
        .into_iter()
        .flat_map(|(name, inputs, attributes, seed)| {
            let mut logits = Operand::wide("logits", &inputs[0].shape, inputs[0].values.clone());
            if name == "strided" {
                logits = logits.transposed();
            }

            let targets = Operand::integer(
                "targets",
                &inputs[1].shape,
                inputs[1].values.iter().map(|&value| value as i64).collect(),
            );

            let forward = Scenario::forward(&name, vec![logits.clone(), targets.clone()])
                .with_attributes(attributes.clone());

            let mut backward = Scenario::forward(&name, vec![logits.tracked(), targets])
                .with_attributes(attributes)
                .seeded(seed);

            backward.order = 1;
            backward.checks = crate::correctness::shipping::VJP_CHECKS;

            [forward, backward]
        })
        .chain(extended_scenarios())
        .chain(
            shape_fixtures(true)
                .into_iter()
                .flat_map(|(name, inputs, attributes, seed)| {
                    scenario(
                        &name,
                        inputs
                            .into_iter()
                            .enumerate()
                            .map(|(slot, input)| {
                                Operand::wide(
                                    ["logits", "targets", "weight"][slot],
                                    &input.shape,
                                    input.values,
                                )
                            })
                            .collect(),
                        attributes,
                        seed,
                    )
                }),
        )
        .collect()
}

fn extended_scenarios() -> Vec<Scenario> {
    let logits = (0..12)
        .map(|index| ((index * 7 % 31) as f64 - 15.0) * 0.0625)
        .collect::<Vec<_>>();
    let weight = vec![0.5, 2.0, 1.0, 0.25];
    let probability: Vec<f64> = (0..12).map(|index| (index % 4) as f64 * 0.25).collect();

    // Position 0 is class 0 in the f32 fixture (`position % classes`), then the ignored row.
    let indices = vec![0i64, -100, 2];
    let bytes = vec![0u8, 255, 2];

    let pairs = [
        scenario(
            "form_weight_mean",
            vec![
                Operand::wide("logits", &[3, 4], logits.clone()),
                Operand::integer("targets", &[3], indices.clone()),
                Operand::wide("weight", &[4], weight.clone()),
            ],
            words(1, -100, 0.2),
            vec![-0.75],
        ),
        scenario(
            "form_weight_none",
            vec![
                Operand::wide("logits", &[3, 4], logits.clone()),
                Operand::integer("targets", &[3], indices),
                Operand::wide("weight", &[4], weight.clone()),
            ],
            words(0, -100, 0.0),
            vec![0.5, -0.75, 1.25],
        ),
        scenario(
            "form_byte_smooth",
            vec![
                Operand::wide("logits", &[3, 4], logits.clone()),
                Operand::byte("targets", &[3], bytes),
            ],
            words(1, 255, 0.2),
            vec![-0.75],
        ),
        scenario(
            "form_probability",
            vec![
                Operand::wide("logits", &[3, 4], logits.clone()),
                Operand::wide("targets", &[3, 4], probability.clone()),
            ],
            words(1, -100, 0.2),
            vec![-0.75],
        ),
        scenario(
            "form_probability_weight",
            vec![
                Operand::wide("logits", &[3, 4], logits),
                Operand::wide("targets", &[3, 4], probability),
                Operand::wide("weight", &[4], weight),
            ],
            words(2, -100, 0.0),
            vec![-0.75],
        ),
    ];

    pairs
        .into_iter()
        .chain(probability_scenarios())
        .flatten()
        .collect()
}

fn probability_scenarios() -> Vec<[Scenario; 2]> {
    [
        ("none", vec![3, 4], 0, 0.3),
        ("mean", vec![3, 4], 1, 0.3),
        ("strided", vec![3, 4], 0, 0.3),
        ("unbatched", vec![4], 1, 0.0),
        ("spatial", vec![2, 4, 2], 0, 0.3),
        ("empty", vec![0, 4], 1, 0.0),
        ("nonfinite", vec![3, 4], 0, 0.3),
    ]
    .into_iter()
    .map(|(name, shape, reduction, smoothing)| {
        let elements: usize = shape.iter().product();

        let mut logits = Operand::wide(
            "logits",
            &shape,
            (0..elements)
                .map(|index| {
                    if name == "nonfinite" && index == 0 {
                        f64::NAN
                    } else if name == "nonfinite" && index == 4 {
                        f64::INFINITY
                    } else {
                        (index % 7) as f64 * 0.25
                    }
                })
                .collect(),
        );

        let mut target = Operand::wide(
            "targets",
            &shape,
            (0..elements)
                .map(|index| (index % 4) as f64 * 0.125)
                .collect(),
        );
        let mut weight = Operand::wide("weight", &[4], vec![0.5, 2.0, 1.0, 0.25]);

        if name == "strided" {
            logits = logits.transposed();
            target = target.transposed();
            weight = weight.offset(1);
        }

        let seeds = if reduction == 0 { elements / 4 } else { 1 };
        scenario(
            &format!("form_probability_weight_{name}"),
            vec![logits, target, weight],
            words(reduction, -100, smoothing),
            (0..seeds)
                .map(|index| [0.5, -0.75, 1.25][index % 3])
                .collect(),
        )
    })
    .collect()
}

#[allow(clippy::too_many_arguments)] // A scenario is its name, operands, attributes and seed.
fn scenario(
    name: &str,
    operands: Vec<Operand>,
    attributes: Vec<u8>,
    seed: Vec<f64>,
) -> [Scenario; 2] {
    let mut tracked = operands.clone();
    tracked[0] = tracked[0].clone().tracked();

    if operands[0].view_shape() == operands[1].view_shape() {
        for operand in &mut tracked[1..] {
            *operand = operand.clone().tracked();
        }
    }

    let forward = Scenario::forward(name, operands).with_attributes(attributes.clone());
    let mut backward = Scenario::forward(name, tracked)
        .with_attributes(attributes)
        .seeded(seed);

    backward.order = 1;
    backward.checks = crate::correctness::shipping::VJP_CHECKS;

    [forward, backward]
}

fn words(reduction: u64, ignore: i64, smoothing: f64) -> Vec<u8> {
    CrossEntropyWords([reduction, ignore as u64, smoothing.to_bits()]).encode()
}

#[cfg(test)]
mod tests;
