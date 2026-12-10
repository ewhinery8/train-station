//! F64 batch products and linear projections, including requested-gradient subsets.

use train_station::ErrorKind;

use super::{Operand, Scenario};
use crate::correctness::dtype_f64::values::ordinary;

#[cfg(test)]
mod tests;

fn operand(name: &str, shape: &[usize], seed: u64) -> Operand {
    Operand::wide(name, shape, ordinary(shape.iter().product(), seed))
}

pub(super) fn scenarios(family: &str) -> Vec<Scenario> {
    if family == "bmm_f64" { bmm() } else { linear() }
}

fn bmm() -> Vec<Scenario> {
    let mut cases = Vec::new();
    for (name, batch, rows, depth, columns) in [
        ("matrix", 2, 5, 7, 6),
        ("tile_tail", 3, 7, 65, 17),
        ("empty_batch", 0, 3, 5, 4),
        ("empty_k", 2, 3, 0, 4),
        ("empty_m", 2, 0, 5, 4),
        ("empty_n", 2, 3, 5, 0),
        ("large_team", 4, 64, 64, 64),
    ] {
        let operands = vec![
            operand("left", &[batch, rows, depth], 17),
            operand("right", &[batch, depth, columns], 23),
        ];
        cases.push(Scenario::forward(name, operands.clone()));
        cases.push(Scenario::vjp(
            "bmm_f64",
            name,
            operands.into_iter().map(Operand::tracked).collect(),
        ));
    }
    for (name, left, right) in [("left_only", true, false), ("right_only", false, true)] {
        let track = |value: Operand, needed| if needed { value.tracked() } else { value };
        cases.push(Scenario::vjp(
            "bmm_f64",
            name,
            vec![
                track(operand("left", &[2, 3, 5], 31), left),
                track(operand("right", &[2, 5, 7], 37), right),
            ],
        ));
    }
    cases.push(Scenario::forward(
        "expanded_batch",
        vec![
            operand("left", &[1, 3, 5], 41).expanded(&[2, 3, 5]),
            operand("right", &[2, 5, 7], 43),
        ],
    ));
    for (name, values) in [
        ("cancellation", vec![1.0e8, 1.0, -1.0e8]),
        (
            "subnormal_zero",
            vec![-0.0, f64::from_bits(1), f64::MIN_POSITIVE],
        ),
        ("extreme", vec![f64::MAX / 8.0, -f64::MAX / 8.0, 1.0]),
        ("nan_inf", vec![f64::NAN, f64::INFINITY, 1.0]),
    ] {
        cases.push(Scenario::forward(
            name,
            vec![
                Operand::wide("left", &[1, 1, 3], values),
                Operand::wide("right", &[1, 3, 1], vec![1.0; 3]),
            ],
        ));
    }
    cases.push(Scenario::error(
        "batch_mismatch",
        vec![
            operand("left", &[1, 3, 5], 47),
            operand("right", &[2, 5, 7], 53),
        ],
        ErrorKind::Shape,
    ));
    cases
}

fn linear() -> Vec<Scenario> {
    let mut cases = Vec::new();
    for (name, shape, outputs, bias) in [
        ("matrix", vec![5, 7], 6, true),
        ("vector", vec![7], 6, true),
        ("batch", vec![2, 3, 7], 6, true),
        ("tile_tail", vec![7, 65], 17, false),
        ("empty_k", vec![3, 0], 4, true),
        ("empty_batch", vec![0, 3, 5], 4, true),
        ("empty_n", vec![3, 5], 0, false),
        ("large_team", vec![128, 64], 128, true),
    ] {
        let depth = *shape.last().unwrap();
        let mut operands = vec![
            operand("input", &shape, 59),
            operand("weight", &[outputs, depth], 61),
        ];
        if bias {
            operands.push(operand("bias", &[outputs], 67));
        }
        cases.push(Scenario::forward(name, operands.clone()));
        cases.push(Scenario::vjp(
            "linear_f64",
            name,
            operands.into_iter().map(Operand::tracked).collect(),
        ));
    }
    for (name, operands) in [
        (
            "transposed",
            vec![
                operand("input", &[5, 7], 71).transposed(),
                operand("weight", &[6, 7], 73).transposed(),
                operand("bias", &[6], 79).offset(3),
            ],
        ),
        (
            "offset",
            vec![
                operand("input", &[7], 83).offset(2),
                operand("weight", &[6, 7], 89),
                operand("bias", &[], 97),
            ],
        ),
        (
            "weight_vector",
            vec![
                operand("input", &[2, 3, 7], 101),
                operand("weight", &[7], 103),
                operand("bias", &[], 107),
            ],
        ),
        (
            "empty_k_signed_bias",
            vec![
                operand("input", &[3, 0], 109),
                operand("weight", &[2, 0], 113),
                Operand::wide("bias", &[2], vec![-0.0, 0.0]),
            ],
        ),
        (
            "cancellation",
            vec![
                Operand::wide("input", &[1, 3], vec![1.0e8, 1.0, -1.0e8]),
                Operand::wide("weight", &[1, 3], vec![1.0; 3]),
                Operand::wide("bias", &[1], vec![0.5]),
            ],
        ),
        (
            "subnormal",
            vec![
                Operand::wide("input", &[1, 2], vec![f64::MIN_POSITIVE, -0.0]),
                Operand::wide("weight", &[1, 2], vec![0.5, 1.0]),
            ],
        ),
        (
            "extreme",
            vec![
                Operand::wide("input", &[1, 3], vec![f64::MAX / 8.0, -f64::MAX / 8.0, 1.0]),
                Operand::wide("weight", &[1, 3], vec![1.0; 3]),
            ],
        ),
        (
            "nan_inf",
            vec![
                Operand::wide("input", &[1, 2], vec![f64::INFINITY, f64::NAN]),
                Operand::wide("weight", &[1, 2], vec![1.0; 2]),
            ],
        ),
    ] {
        cases.push(Scenario::forward(name, operands.clone()));
        if !matches!(name, "nan_inf" | "extreme") {
            cases.push(Scenario::vjp(
                "linear_f64",
                name,
                operands.into_iter().map(Operand::tracked).collect(),
            ));
        }
    }
    for (name, slot) in [("input_only", 0), ("weight_only", 1), ("bias_only", 2)] {
        let operands = vec![
            operand("input", &[2, 3, 7], 127),
            operand("weight", &[6, 7], 131),
            operand("bias", &[6], 137),
        ];
        cases.push(Scenario::vjp(
            "linear_f64",
            name,
            operands
                .into_iter()
                .enumerate()
                .map(|(index, value)| {
                    if index == slot {
                        value.tracked()
                    } else {
                        value
                    }
                })
                .collect(),
        ));
    }
    cases
}
