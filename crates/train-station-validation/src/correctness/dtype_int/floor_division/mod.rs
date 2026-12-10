//! Integer/mixed floor-division expectations, including approved signed MIN/-1 wrapping.
//! All arithmetic uses the independent exact integer engine or the floating oracle; native
//! unsupported widths and the i16 promotion divergence remain separate observations.

#[cfg(test)]
use std::sync::OnceLock;

#[cfg(test)]
use train_station::ErrorKind;

use super::Scenario;
#[cfg(test)]
use super::{Expect, grid, operand};
#[cfg(test)]
use crate::Fixture;
use crate::correctness::dtype_int::binary::{self, Op};
#[cfg(test)]
pub(crate) use crate::correctness::dtype_int::tests::floor_remainder::Outcome;
#[cfg(test)]
use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::oracle::int_cast::numeric;
use crate::correctness::oracle::int_exact::Wide;
#[cfg(test)]
use crate::correctness::oracle::int_logic;

/// One fixture and its independently stated workspace and direct-native expectations.
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct Row {
    pub(crate) name: String,
    pub(crate) fixture: Fixture,
    pub(crate) expected: Outcome,
    pub(crate) native: Outcome,
    pub(crate) inputs: [(&'static str, Vec<usize>); 2],
    /// Native has no 128-bit Tensor encoding. These rows are independent-only.
    pub(crate) no_native_dtype: bool,
}

#[cfg(test)]
fn outcome(scenario: &Scenario) -> Outcome {
    match &scenario.expect {
        Expect::Value { shape, bytes } => Outcome::Value {
            dtype: binary::result_dtype(Op::DivFloor, &scenario.operands[0], &scenario.operands[1])
                .unwrap(),
            shape: shape.clone(),
            bytes: bytes.clone(),
            float_width: scenario.float_width,
        },
        Expect::Error { kind, index } => Outcome::Error {
            kind: *kind,
            index: *index,
        },
    }
}

/// Native's mathematical floor quotient narrowed to its promoted dtype. This also expresses
/// LibTorch's Bool/i8 promotion separately from the workspace's i16 promotion.
#[cfg(test)]
fn native_outcome(scenario: &Scenario, expected: &Outcome) -> Outcome {
    let [left, right] = [&scenario.operands[0], &scenario.operands[1]];
    let Some(mut dtype) = binary::result_dtype(Op::DivFloor, left, right) else {
        return expected.clone();
    };

    // A refused broadcast has no result dtype or shape to recompute.
    if scenario.float_width != 0
        || matches!(
            expected,
            Outcome::Error {
                kind: ErrorKind::Shape,
                ..
            }
        )
    {
        return expected.clone();
    }
    let i16_promotion = [left.dtype(), right.dtype()].contains(&"bool")
        && [left.dtype(), right.dtype()].contains(&"i8");
    // Representable mathematical integer quotients are the same contract in both owners.
    // Recompute only the explicitly different Bool/i8 promotion dtype.
    if matches!(expected, Outcome::Value { .. }) && !i16_promotion {
        return expected.clone();
    }

    if [left.dtype(), right.dtype()].contains(&"bool")
        && [left.dtype(), right.dtype()].contains(&"i8")
    {
        dtype = "i8";
    }

    let spec = numeric(dtype).int_spec().unwrap();
    let shapes = [left.view_shape(), right.view_shape()];
    let shape = grid::broadcast_shape(&shapes[0], &shapes[1]);
    let values = [left.logical(), right.logical()];

    let mut bytes = Vec::new();
    for position in 0..shape_numel(&shape) {
        let pair = [left, right].map(|operand| numeric(operand.dtype()).int_spec().unwrap());
        let read = |slot: usize| {
            Wide::from_bytes(
                &values[slot][grid::broadcast_source(position, &shapes[slot], &shape)],
                pair[slot].signed,
            )
            .wrapped(spec)
        };

        let Some(quotient) = int_logic::floor_quotient(read(0), read(1)) else {
            return Outcome::Error {
                kind: ErrorKind::Execution,
                index: Some(position),
            };
        };

        bytes.extend(quotient.to_bytes(spec));
    }

    Outcome::Value {
        dtype,
        shape,
        bytes,
        float_width: 0,
    }
}

pub(super) fn scenarios() -> Vec<Scenario> {
    let mut scenarios = binary::family(Op::DivFloor);
    for dtype in [
        "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
    ] {
        let spec = numeric(dtype).int_spec().unwrap();
        let one = vec![Wide::from_u128(1).to_bytes(spec)];
        scenarios.push(binary::scenario(
            Op::DivFloor,
            "zero_with_one",
            super::Operand::new("left", dtype, &[0, 3], &[]),
            super::Operand::new("right", dtype, &[1, 3], &vec![one[0].clone(); 3]),
        ));

        let elements = (1..=6)
            .map(|value| Wide::from_u128(value).to_bytes(spec))
            .collect::<Vec<_>>();
        scenarios.push(binary::scenario(
            Op::DivFloor,
            "high_rank",
            super::Operand::new("left", dtype, &[1, 1, 1, 1, 1, 2, 3], &elements),
            super::Operand::new("right", dtype, &[], &one),
        ));
    }

    scenarios
}

/// Judge the actual literal view bytes with the same independent arithmetic/promotion owner
/// as d05a. Decode addresses directly; importing through the candidate would couple the oracle.
#[cfg(test)]
pub(crate) fn literal_expected(fixture: &Fixture) -> Outcome {
    let operands: Vec<_> = fixture
        .tensors()
        .iter()
        .zip(fixture.bases())
        .map(|(tensor, base)| {
            let width = numeric(base.dtype()).width();
            let mut raw = Vec::new();

            for mut index in 0..tensor.shape().iter().product() {
                let mut address = tensor.byte_offset() as isize;
                for axis in (0..tensor.shape().len()).rev() {
                    address +=
                        (index % tensor.shape()[axis]) as isize * tensor.byte_strides()[axis];
                    index /= tensor.shape()[axis];
                }

                let address = usize::try_from(address).unwrap();
                raw.extend_from_slice(&base.bytes()[address..address + width]);
            }

            operand::Operand::raw(tensor.name(), base.dtype(), tensor.shape(), raw)
        })
        .collect();

    outcome(&binary::scenario(
        Op::DivFloor,
        "literal",
        operands[0].clone(),
        operands[1].clone(),
    ))
}

/// Every width, mixed integer and mixed floating row of the existing integer matrix.
#[cfg(test)]
pub(crate) fn rows() -> &'static [Row] {
    static TABLE: OnceLock<Vec<Row>> = OnceLock::new();
    TABLE.get_or_init(|| {
        scenarios()
            .into_iter()
            .map(|scenario| {
                let expected = outcome(&scenario);
                let native = native_outcome(&scenario, &expected);

                let inputs = [0, 1].map(|slot| {
                    (
                        scenario.operands[slot].dtype(),
                        scenario.operands[slot].view_shape(),
                    )
                });

                Row {
                    name: format!("floor_division_int_{}", scenario.name),
                    fixture: operand::fixture(&scenario.operands).unwrap(),
                    expected,
                    native,
                    no_native_dtype: inputs
                        .iter()
                        .any(|(dtype, _)| matches!(*dtype, "i128" | "u128")),
                    inputs,
                }
            })
            .collect()
    })
}

/// Exact structure and bytes, allowing only NaN payload/sign differences in floating results.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn matches(expected: &Outcome, dtype: &str, shape: &[u64], actual: &[u8]) -> bool {
    let Outcome::Value {
        dtype: want_dtype,
        shape: want_shape,
        bytes,
        float_width,
    } = expected
    else {
        return false;
    };

    if *want_dtype != dtype
        || !shape
            .iter()
            .copied()
            .eq(want_shape.iter().map(|&dim| dim as u64))
        || bytes.len() != actual.len()
    {
        return false;
    }

    let nan = |element: &[u8]| match float_width {
        4 => f32::from_le_bytes(element.try_into().unwrap()).is_nan(),
        8 => f64::from_le_bytes(element.try_into().unwrap()).is_nan(),
        _ => false,
    };

    actual
        .chunks((*float_width).max(1))
        .zip(bytes.chunks((*float_width).max(1)))
        .all(|(got, want)| got == want || (nan(got) && nan(want)))
}

#[cfg(test)]
mod tests;
