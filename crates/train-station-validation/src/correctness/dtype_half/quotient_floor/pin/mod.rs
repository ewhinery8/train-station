//! The current candidate's state for every half `div_floor` row, pinned beside the independent
//! and native expectations.
//!
//! `Tensor::div_floor` produces the pinned result dtype for every row: a pair of one half,
//! a mixed pair that promotes to F32 or F64 and a half with an integer, Bool or
//! rank-zero wider float that stays the half, whose single-element divisor reads its original
//! value. Each row records that state beside what the row must become. A row whose
//! native result is unobserved or differs from the single-rounding expectation carries its own
//! named exception.

use super::{Scenario, scenarios};
use crate::Fixture;
use crate::correctness::dtype_half::equality::{encoding, number};
use crate::correctness::dtype_half::quotient_floor::mixed::{self, Scenario as Mixed};
use crate::worker::EncodedTensor;

pub use train_station::ErrorKind;

/// What the candidate does with a row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Candidate {
    /// `div_floor` fails with this error kind and publishes nothing.
    Refused(ErrorKind),
    /// `div_floor` returns a tensor of this dtype.
    Produced(String),
}

/// How the native (LibTorch 2.14) result relates to the row's independent expectation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Native {
    /// The native result equals the independent expectation.
    Equal,
    /// Native differs: an integer operand reaches a half through F32 (double rounding).
    DoubleRounding,
    /// An I128/U128 operand, which the native ABI cannot carry.
    WideInteger,
    /// A zero-stride divisor view that the native harness materializes into a vector.
    Materialized,
}

/// The expectation record of one row: the independent result, the native relation and the
/// candidate's pinned state.
#[derive(Clone, Debug)]
pub struct Pin {
    pub name: String,
    /// The result dtype of the pinned `result_type`.
    pub result: &'static str,
    pub fixture: Fixture,
    pub expected: EncodedTensor,
    pub native: Native,
    pub candidate: Candidate,
}

/// The candidate's state for a half or mixed `div_floor` row: every row produces its pinned
/// result dtype, so a refusal is a fault.
pub fn pinned(result: &str) -> Candidate {
    Candidate::Produced(result.to_string())
}

fn native_of(row: &Scenario) -> Native {
    match &row.native {
        Some(native) if super::matches(&row.expected, row.half, row.half, native) => Native::Equal,
        Some(_) => Native::DoubleRounding,
        None if row
            .fixture
            .bases()
            .iter()
            .any(|base| matches!(base.dtype(), "i128" | "u128")) =>
        {
            Native::WideInteger
        }
        None => Native::Materialized,
    }
}

fn half_pin(row: Scenario) -> Pin {
    Pin {
        native: native_of(&row),
        candidate: pinned(row.half),
        name: row.name,
        result: row.half,
        fixture: row.fixture,
        expected: row.expected,
    }
}

fn mixed_pin(row: Mixed) -> Pin {
    Pin {
        candidate: pinned(row.result),
        name: row.name,
        result: row.result,
        fixture: row.fixture,
        expected: row.expected,
        native: Native::Equal,
    }
}

/// Every half row of the oracle followed by every mixed-dtype row.
pub fn pins() -> Vec<Pin> {
    let mut rows: Vec<Pin> = scenarios().into_iter().map(half_pin).collect();
    rows.extend(mixed::scenarios().into_iter().map(mixed_pin));

    rows
}

/// The candidate's state for `fixture` with the operands in `tracked` requiring gradients (bit
/// `slot`), through the public `div_floor`. A produced result is described by its dtype.
pub fn candidate_state(fixture: &Fixture, tracked: u8) -> Candidate {
    let inputs: Vec<_> = fixture
        .import()
        .unwrap()
        .into_iter()
        .enumerate()
        .map(|(slot, input)| input.requires_grad(tracked & (1 << slot) != 0).unwrap())
        .collect();

    match inputs[0].div_floor(&inputs[1]) {
        Ok(output) => Candidate::Produced(output.dtype().name().to_string()),
        Err(error) => Candidate::Refused(error.kind()),
    }
}

/// The gradient a requested operand holds after a present-zero adjoint is added to a populated
/// gradient `existing` of the operand's dtype: each element plus a positive zero, so every value
/// keeps its bits except a negative zero, which becomes a positive zero.
pub fn accumulated(existing: &EncodedTensor, dtype: &str) -> EncodedTensor {
    let width = encoding(dtype, 0.0).len();
    let bytes = existing
        .bytes()
        .chunks_exact(width)
        .flat_map(|element| encoding(dtype, number(dtype, element) + 0.0))
        .collect();

    EncodedTensor::new(existing.shape().to_vec(), bytes)
}

#[cfg(test)]
mod tests;
