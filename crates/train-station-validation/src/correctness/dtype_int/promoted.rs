//! Integer promotion uses the exact integer-to-F32 oracle before the existing F32 math oracle.
//! The F64 libm enclosure and ULP limits are the same as the base family; sqrt is exact.

use crate::contract::libtorch_gaps::libtorch_answers;
use crate::correctness::dtype_int::fallible::lengths;
use crate::correctness::dtype_int::values::{boundary, integer_element};
use crate::correctness::dtype_int::{Expect, Operand, Scenario};
use crate::correctness::oracle::int_cast::{Class, Mode, Numeric, numeric, verdict};
use crate::correctness::oracle::int_exact::Wide;
use crate::correctness::oracle::{
    OracleStatus, SignedZeroRule, evaluate_forward, score_forward, ulp_distance,
};
use crate::correctness::{CheckStatus, ObligationKind, SeedCase};
use crate::worker::EncodedTensor;

const DTYPES: [&str; 11] = [
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
];

/// Real math families whose integer and Bool inputs convert to F32 in the load.
pub(in crate::correctness) fn base(family: &str) -> Option<&'static str> {
    Some(match family {
        "sqrt_int" => "sqrt",
        "rsqrt_int" => "rsqrt",
        "exp_int" => "exp",
        "exp2_int" => "exp2",
        "expm1_int" => "expm1",
        "log_int" => "log",
        "log2_int" => "log2",
        "log10_int" => "log10",
        "log1p_int" => "log1p",
        "sin_int" => "sin",
        "cos_int" => "cos",
        "tan_int" => "tan",
        "asin_int" => "asin",
        "acos_int" => "acos",
        "atan_int" => "atan",
        "sinh_int" => "sinh",
        "cosh_int" => "cosh",
        "tanh_int" => "tanh",
        "asinh_int" => "asinh",
        "acosh_int" => "acosh",
        "atanh_int" => "atanh",
        "erf_int" => "erf",
        "erfc_int" => "erfc",
        "sigmoid_int" => "sigmoid",
        "atan2_int" => "atan2",
        "logaddexp_int" => "logaddexp",
        _ => return None,
    })
}

fn convert(entry: &Numeric, bytes: &[u8]) -> f32 {
    let converted = verdict(entry, numeric("f32"), Mode::Truncate, bytes)
        .expect("integer and Bool conversion to F32 is total");
    f32::from_le_bytes(converted.try_into().expect("four bytes"))
}

pub(super) fn converted(input: &Operand) -> Vec<f32> {
    input
        .logical()
        .iter()
        .map(|bytes| convert(numeric(input.dtype()), bytes))
        .collect()
}

fn scenario(operation: &str, name: &str, input: Operand) -> Scenario {
    let entry = numeric(input.dtype());
    let values = converted(&input);
    let shape = input.view_shape();
    let oracle = evaluate_forward(operation, &[values], std::slice::from_ref(&shape), &[])
        .expect("base unary family has an independent oracle");
    let bytes = oracle
        .values
        .iter()
        .flat_map(|value| (*value as f32).to_le_bytes())
        .collect();

    let mut row = Scenario::new(
        (format!("{}_{name}", entry.name), entry.name),
        (vec![input], Vec::new()),
        (
            Expect::Value { shape, bytes },
            libtorch_answers(operation, entry.name),
        ),
    )
    .float_result(4);

    if matches!(name, "boundary" | "offset" | "large")
        || name == format!("tail_{}", 128 / entry.width() + 1)
    {
        row = row.invariant();
    }
    if matches!(entry.name, "i128" | "u128") {
        row.kind = ObligationKind::ReferenceGap;
    }

    row
}

fn elements(dtype: &str) -> Vec<Vec<u8>> {
    let entry = numeric(dtype);
    let mut out = boundary(dtype);
    if let Class::Int(spec) = entry.class {
        for value in [
            -150, -149, -104, -103, -90, -88, -2, -1, 0, 1, 2, 3, 7, 80, 87, 88, 89, 90, 127, 128,
        ] {
            let value = Wide::from_i128(value);
            if value.fits(spec) {
                out.push(integer_element(entry, value));
            }
        }
    }

    out
}

fn rows(operation: &str, dtype: &'static str) -> Vec<Scenario> {
    let entry = numeric(dtype);
    let edges = elements(dtype);
    let shaped = |count: usize, shape: &[usize]| {
        let values: Vec<Vec<u8>> = (0..count)
            .map(|index| edges[index % edges.len()].clone())
            .collect();
        Operand::new("input", dtype, shape, &values)
    };

    let mut out = vec![scenario(
        operation,
        "boundary",
        Operand::new("input", dtype, &[edges.len()], &edges),
    )];

    if matches!(entry.class, Class::Int(_)) {
        let ties = super::unary::rounding_edges(entry);
        if !ties.is_empty() {
            out.push(scenario(
                operation,
                "rounding",
                Operand::new("input", dtype, &[ties.len()], &ties),
            ));
        }
    }

    for length in lengths(entry.width()) {
        out.push(scenario(
            operation,
            &format!("tail_{length}"),
            shaped(length, &[length]),
        ));
    }

    out.extend([
        scenario(operation, "transposed", shaped(35, &[5, 7]).transposed()),
        scenario(operation, "offset", shaped(17, &[17]).offset(3)),
        scenario(operation, "expanded", shaped(5, &[1, 5]).expanded(&[6, 5])),
        scenario(operation, "scalar", shaped(1, &[])),
        scenario(
            operation,
            "empty",
            Operand::new("input", dtype, &[0, 3], &[]),
        ),
        scenario(operation, "large", shaped(100_003, &[100_003])),
    ]);

    out
}

pub(super) fn family(family: &str) -> Vec<Scenario> {
    let operation = base(family).expect("a promoted math family");
    DTYPES
        .iter()
        .flat_map(|dtype| rows(operation, dtype))
        .collect()
}

/// Score a promoted value with the base operation's independent F32 accuracy contract.
/// Integer rounding is established before the mathematical oracle sees the input.
pub(in crate::correctness) fn accuracy(
    case: &SeedCase,
    output: &EncodedTensor,
) -> (CheckStatus, Option<String>) {
    if super::promoted_pair::is_family(&case.family) {
        return super::promoted_pair::accuracy(case, output);
    }

    type Inputs = std::collections::HashMap<String, (Vec<f32>, Vec<u64>)>;
    static INPUTS: std::sync::OnceLock<Inputs> = std::sync::OnceLock::new();
    // Every family deliberately shares the same input grid and scenario names.
    let inputs = INPUTS.get_or_init(|| {
        super::scenarios("sqrt_int")
            .into_iter()
            .map(|row| {
                let input = &row.operands[0];
                (
                    row.name,
                    (
                        converted(input),
                        input
                            .view_shape()
                            .iter()
                            .map(|&extent| extent as u64)
                            .collect(),
                    ),
                )
            })
            .collect()
    });

    let (inputs, shape) = inputs
        .get(&case.scenario)
        .expect("a case comes from the shared input grid");

    if output.shape() != shape.as_slice()
        || output.bytes().len() != shape.iter().product::<u64>() as usize * 4
    {
        return (
            CheckStatus::Fail,
            Some("promoted output shape or byte length mismatch".to_string()),
        );
    }

    let values: Vec<f32> = output
        .bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect();

    score(
        base(&case.family).expect("a promoted family"),
        inputs,
        &values,
    )
}

fn score(operation: &str, inputs: &[f32], values: &[f32]) -> (CheckStatus, Option<String>) {
    let inputs = inputs.to_vec();
    let shape = [vec![inputs.len()]];

    let report = score_forward(
        operation,
        std::slice::from_ref(&inputs),
        &shape,
        &[],
        values,
        None,
    );

    // The base scorer allows one ULP generically. Sqrt's exhaustive contract is correctly rounded.
    if operation == "sqrt" && report.max_ulp().is_some_and(|ulp| ulp != 0) {
        return (
            CheckStatus::Fail,
            Some("sqrt must be correctly rounded".to_string()),
        );
    }

    let oracle = evaluate_forward(operation, std::slice::from_ref(&inputs), &shape, &[])
        .expect("base unary oracle");

    // The generic estimate scorer ignores zero signs. The promoted cells preserve the IEEE sign.
    if values
        .iter()
        .zip(&oracle.values)
        .any(|(&value, &expected)| {
            value == 0.0
                && expected as f32 == 0.0
                && ulp_distance(value, expected as f32, SignedZeroRule::Exact).is_none()
        })
    {
        return (CheckStatus::Fail, Some("signed zero mismatch".to_string()));
    }
    let status = match report.status() {
        OracleStatus::Pass => CheckStatus::Pass,
        OracleStatus::Fail => CheckStatus::Fail,
        OracleStatus::Inconclusive => CheckStatus::Inconclusive,
    };

    (status, report.reason().map(str::to_string))
}

#[cfg(test)]
mod tests;
