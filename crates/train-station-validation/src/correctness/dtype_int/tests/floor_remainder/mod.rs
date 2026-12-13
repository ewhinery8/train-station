//! The integer floor `remainder` table: PyTorch v2.14.0 `torch.remainder` on Bool and the ten
//! integer dtypes, mixed integer pairs and an integer beside `f32` or `f64`, with the exact
//! expectation of every row. The rows are the `fmod_int` rows with the floor rule: the result
//! keeps the divisor's sign (`-7 % 3 == 2`, `7 % -3 == -2`), an unsigned pair never differs from
//! the truncating rule, the signed minimum over -1 is 0, and a zero divisor rejects the lowest
//! logical index. No operation of the library takes part, and no seed case or ledger row is
//! registered: the table is observed against native `at::remainder` and judged by the oracle.

use std::sync::OnceLock;

use train_station::ErrorKind;

use super::super::binary::{self, Op};
use super::super::operand;
use super::super::{Expect, Scenario};
use crate::Fixture;

/// What one row expects of the call.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum Outcome {
    /// The result's dtype, shape and exact little-endian bytes. `float_width` is the byte width of
    /// the float elements of the result, or 0: a NaN agrees with any NaN of the reference.
    Value {
        dtype: &'static str,
        shape: Vec<usize>,
        bytes: Vec<u8>,
        float_width: usize,
    },
    /// The call fails with this kind; for a rejected pair, at this lowest logical index.
    Error {
        kind: ErrorKind,
        index: Option<usize>,
    },
}

/// One row: operands as fixture bytes and their expectation.
#[derive(Clone, Debug)]
pub(crate) struct Row {
    pub(crate) name: String,
    pub(crate) fixture: Fixture,
    pub(crate) outcome: Outcome,
    /// Whether LibTorch is expected to answer the same row (the same value, or the same typed
    /// refusal of a zero divisor); `false` rows are judged by the independent oracle only.
    pub(crate) native: bool,
    /// Whether the call is re-run under forced worker counts and must match bit for bit.
    pub(crate) invariant: bool,
}

fn row_of(scenario: Scenario) -> Row {
    let outcome = match scenario.expect {
        Expect::Value { shape, bytes } => Outcome::Value {
            dtype: binary::result_dtype(Op::FloorRem, &scenario.operands[0], &scenario.operands[1])
                .expect("a value row has a result dtype"),
            shape,
            bytes,
            float_width: scenario.float_width,
        },
        Expect::Error { kind, index } => Outcome::Error { kind, index },
    };

    Row {
        name: format!("floor_remainder_int_{}", scenario.name),
        fixture: operand::fixture(&scenario.operands).expect("a fixture of in-memory operands"),
        outcome,
        native: scenario.reference,
        invariant: scenario.invariance,
    }
}

/// Every row of the integer floor `remainder`, one dtype after another, then the mixed pairs.
pub(crate) fn rows() -> &'static [Row] {
    static TABLE: OnceLock<Vec<Row>> = OnceLock::new();
    TABLE.get_or_init(|| {
        binary::family(Op::FloorRem)
            .into_iter()
            .map(row_of)
            .collect()
    })
}

#[cfg(test)]
mod tests;
