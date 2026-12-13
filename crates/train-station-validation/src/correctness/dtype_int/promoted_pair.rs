//! Binary integer/Bool promotion: exact conversion precedes the independent F32 math oracle.

use crate::contract::libtorch_gaps::libtorch_answers;
use crate::correctness::dtype_int::promoted::{base, converted};
use crate::correctness::dtype_int::values::boundary;
use crate::correctness::dtype_int::{Expect, Operand, Scenario};
use crate::correctness::oracle::{OracleStatus, evaluate_forward, score_forward};
use crate::correctness::{CheckStatus, ObligationKind, SeedCase};
use crate::worker::EncodedTensor;

const DTYPES: [&str; 11] = [
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
];

pub(super) fn is_family(family: &str) -> bool {
    matches!(family, "atan2_int" | "logaddexp_int")
}

fn scenario(operation: &str, name: &str, operands: [Operand; 2]) -> Scenario {
    let dtype = operands[0].dtype();
    let inputs = operands.each_ref().map(converted);
    let shapes = operands.each_ref().map(Operand::view_shape);
    let oracle = evaluate_forward(operation, &inputs, &shapes, &[])
        .expect("binary promotion has an independent oracle");
    let shape = super::force::broadcast(&shapes[0], &shapes[1]);
    let reference = operation == "atan2" && libtorch_answers(operation, dtype);

    let mut row = Scenario::new(
        (format!("{dtype}_{name}"), dtype),
        (operands.to_vec(), Vec::new()),
        (
            Expect::Value {
                shape,
                bytes: oracle
                    .values
                    .into_iter()
                    .flat_map(|value| (value as f32).to_le_bytes())
                    .collect(),
            },
            reference,
        ),
    )
    .float_result(4);

    if !reference {
        // LibTorch refuses integral logaddexp; I128/U128 lack a native scalar type.
        row.kind = ObligationKind::ReferenceGap;
    }
    if matches!(name, "boundary" | "offset" | "broadcast" | "large") {
        row = row.invariant();
    }

    row
}

fn rows(operation: &str, dtype: &'static str) -> Vec<Scenario> {
    let edges = boundary(dtype);
    let operand = |name: &str, count: usize, shape: &[usize], shift: usize| {
        let elements: Vec<_> = (0..count)
            .map(|index| edges[(index + shift) % edges.len()].clone())
            .collect();
        Operand::new(name, dtype, shape, &elements)
    };
    let pair = |count: usize, shape: &[usize]| {
        [
            operand("left", count, shape, 0),
            operand("right", count, shape, 1),
        ]
    };

    let mut out = vec![scenario(
        operation,
        "boundary",
        pair(edges.len(), &[edges.len()]),
    )];

    for length in [0, 1, 3, 7, 8, 9, 15, 16, 17, 33] {
        out.push(scenario(
            operation,
            &format!("tail_{length}"),
            pair(length, &[length]),
        ));
    }

    out.extend([
        scenario(operation, "scalar", pair(1, &[])),
        scenario(operation, "empty", pair(0, &[0, 3])),
        scenario(
            operation,
            "transposed",
            pair(35, &[5, 7]).map(Operand::transposed),
        ),
        scenario(
            operation,
            "offset",
            pair(17, &[17]).map(|input| input.offset(3)),
        ),
        scenario(
            operation,
            "broadcast",
            [operand("left", 17, &[17], 0), operand("right", 1, &[1], 1)],
        ),
        scenario(operation, "large", pair(4099, &[4099])),
    ]);

    out
}

pub(super) fn family(family: &str) -> Vec<Scenario> {
    let operation = base(family).expect("binary promoted family");
    DTYPES
        .iter()
        .flat_map(|dtype| rows(operation, dtype))
        .collect()
}

pub(super) fn accuracy(case: &SeedCase, output: &EncodedTensor) -> (CheckStatus, Option<String>) {
    type Inputs = std::collections::HashMap<String, (Vec<Vec<f32>>, Vec<Vec<usize>>, Vec<u64>)>;
    static INPUTS: std::sync::OnceLock<Inputs> = std::sync::OnceLock::new();

    let inputs = INPUTS.get_or_init(|| {
        super::scenarios("atan2_int")
            .into_iter()
            .map(|row| {
                let Expect::Value { shape, .. } = row.expect else {
                    unreachable!("binary promotion fixtures produce values")
                };
                (
                    row.name,
                    (
                        row.operands.iter().map(converted).collect(),
                        row.operands.iter().map(Operand::view_shape).collect(),
                        shape.into_iter().map(|extent| extent as u64).collect(),
                    ),
                )
            })
            .collect()
    });

    let (inputs, shapes, shape) = inputs
        .get(&case.scenario)
        .expect("the two families share the same operand grid");

    if output.shape() != shape.as_slice()
        || output.bytes().len() != shape.iter().product::<u64>() as usize * 4
    {
        return (
            CheckStatus::Fail,
            Some("promoted binary output shape or byte length mismatch".to_string()),
        );
    }

    let values: Vec<f32> = output
        .bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect();
    let report = score_forward(
        base(&case.family).expect("binary promotion family"),
        inputs,
        shapes,
        &[],
        &values,
        None,
    );
    let status = match report.status() {
        OracleStatus::Pass => CheckStatus::Pass,
        OracleStatus::Fail => CheckStatus::Fail,
        OracleStatus::Inconclusive => CheckStatus::Inconclusive,
    };

    (status, report.reason().map(str::to_string))
}

#[cfg(test)]
mod tests;
