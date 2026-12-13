//! The current candidate's state for every half `remainder` row, pinned beside the independent
//! and native expectations.
//!
//! `Tensor::remainder` produces the pinned result dtype for every row: two equal
//! halves run the half body, a half with an integer, Bool or rank-zero wider float promotes to the
//! half first, and a pair whose result is F32 or F64 (two different halves, a half with a
//! dimensioned wider float, two rank-zero operands, a rank-zero half beside a dimensioned wider
//! float) promotes and produces that dtype, as before. Each row records its independent
//! expectation and native relation beside that state.
//!
//! The produced rows carry their own independent expectation: the floor remainder of the
//! operands exactly converted to the result float (`wider_element`). PyTorch's `Vectorized<float>`
//! `fmod` lane answers NaN where the finite F32 quotient overflows, which the candidate does not
//! copy, so a produced F32 row whose pairs overflow is a named native exception.

use super::{Scenario, overflowing_quotient, scenarios, wider_element};
use crate::Fixture;
use crate::correctness::dtype_half::equality::{Operand, common, encoding, number, pair_fixture};
use crate::correctness::oracle::{broadcast_shape, for_each_broadcast};
use crate::worker::EncodedTensor;

pub use train_station::ErrorKind;

/// What the candidate does with a row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Candidate {
    /// `remainder` fails with this error kind and publishes nothing.
    Refused(ErrorKind),
    /// `remainder` returns a tensor of this dtype.
    Produced(String),
}

/// How the native (LibTorch 2.14) result relates to the row's independent expectation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Native {
    /// The native result equals the independent expectation.
    Equal,
    /// Native answers NaN at the vector-lane positions of pairs whose F32 quotient overflows.
    QuotientOverflow,
    /// An I128/U128 operand, which the native ABI cannot carry.
    WideInteger,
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

impl Pin {
    /// Whether the row's result is a half.
    pub fn is_half_result(&self) -> bool {
        matches!(self.result, "f16" | "bf16")
    }
}

/// Dividends of both signs and magnitudes, zeros, infinities, NaN and the largest BF16 scale,
/// which overflows an F32 quotient against a small divisor.
const DIVIDENDS: [f64; 18] = [
    -6.0,
    6.0,
    -7.0,
    7.0,
    0.001,
    -0.001,
    1.5,
    -1.5,
    100.0,
    -100.0,
    65504.0,
    -65504.0,
    0.0,
    -0.0,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    3.0e38,
];

/// Divisors of both signs, a fraction that no half holds, zeros, infinities, NaN and magnitudes
/// that overflow an F32 quotient: 19 is coprime to 18, so a vector of 342 meets every pair.
const DIVISORS: [f64; 19] = [
    3.0,
    -3.0,
    0.7,
    -0.7,
    5.5,
    -5.5,
    65504.0,
    -65504.0,
    0.001,
    -0.001,
    0.0,
    -0.0,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    0.1,
    -0.1,
    1.0e-30,
    3.0e38,
];

/// Rank-zero operand values, one per variant.
const SCALAR_DIVIDENDS: [f64; 2] = [-7.0, 6.5];
const SCALAR_DIVISORS: [f64; 2] = [3.3, -0.7];

/// Elements of a vector operand: ten full 32-element chunks and a tail of 22.
const COUNT: usize = DIVIDENDS.len() * DIVISORS.len();

/// How one operand is laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    Vector,
    Scalar(usize),
}

fn operand(dtype: &'static str, layout: Layout, values: &[f64], scalars: &[f64]) -> Operand {
    match layout {
        Layout::Vector => Operand::new(dtype, &[COUNT], values),
        Layout::Scalar(variant) => Operand::new(dtype, &[], &[scalars[variant]]),
    }
}

/// The promoted result of `operands`, each element the floor remainder in the result float of the
/// exactly converted operands; `None` when the result is a half.
fn promoted(name: String, operands: [Operand; 2]) -> Option<Pin> {
    let result = common(&operands[0], &operands[1], false);
    if matches!(result, "f16" | "bf16") {
        return None;
    }

    let shapes = [operands[0].shape.clone(), operands[1].shape.clone()];
    let [dividends, divisors] =
        [&operands[0], &operands[1]].map(|operand| operand.values(result, false));
    let mut bytes = Vec::new();
    let mut overflows = false;
    for_each_broadcast(&shapes, |_, first, second| {
        let pair = (dividends[first], divisors[second]);
        bytes.extend(encoding(result, wider_element(result, pair.0, pair.1)));
        overflows |= overflowing_quotient(pair.0, pair.1);
    });
    let shape = broadcast_shape(&shapes);
    let native = if result == "f32" && overflows {
        Native::QuotientOverflow
    } else {
        Native::Equal
    };

    Some(Pin {
        name,
        result,
        fixture: pair_fixture(&operands[0], &operands[1]),
        expected: EncodedTensor::new(shape.iter().map(|&dim| dim as u64).collect(), bytes),
        native,
        candidate: pinned(result),
    })
}

/// The layouts of one row: both vectors, either operand rank zero and both rank zero, each
/// scalar in its two variants.
const LAYOUTS: [(Layout, Layout); 7] = [
    (Layout::Vector, Layout::Vector),
    (Layout::Scalar(0), Layout::Vector),
    (Layout::Scalar(1), Layout::Vector),
    (Layout::Vector, Layout::Scalar(0)),
    (Layout::Vector, Layout::Scalar(1)),
    (Layout::Scalar(0), Layout::Scalar(0)),
    (Layout::Scalar(1), Layout::Scalar(1)),
];

/// Every half paired with every other float dtype in both orders over each layout, and a
/// broadcast pair that meets every dividend and divisor once. Rows whose result is a half belong
/// to the shared fixtures.
pub fn promoted_pins() -> Vec<Pin> {
    let mut rows = Vec::new();
    for half in ["f16", "bf16"] {
        for other in ["f16", "bf16", "f32", "f64"] {
            // The two halves meet once: `reverse` already covers the other order.
            if other == half || (half == "bf16" && other == "f16") {
                continue;
            }
            for reverse in [false, true] {
                let (dividend_dtype, divisor_dtype) = if reverse {
                    (other, half)
                } else {
                    (half, other)
                };
                for (first, second) in LAYOUTS {
                    let name = format!(
                        "half_remainder_promoted_{dividend_dtype}_{divisor_dtype}_{first:?}_{second:?}"
                    )
                    .to_lowercase();
                    let operands = [
                        operand(dividend_dtype, first, &DIVIDENDS, &SCALAR_DIVIDENDS),
                        operand(divisor_dtype, second, &DIVISORS, &SCALAR_DIVISORS),
                    ];
                    rows.extend(promoted(name, operands));
                }

                let name =
                    format!("half_remainder_promoted_{dividend_dtype}_{divisor_dtype}_broadcast");
                let operands = [
                    Operand::new(dividend_dtype, &[DIVIDENDS.len(), 1], &DIVIDENDS),
                    Operand::new(divisor_dtype, &[DIVISORS.len()], &DIVISORS),
                ];
                rows.extend(promoted(name, operands));
            }
        }
    }
    rows
}

/// The candidate's state for a row of the pinned result dtype: it produces that dtype. Production
/// serves the same-half pairs through the half body and every other pair through the existing
/// pairwise promotion, which hands that body the converted operands, so no row is refused.
pub fn pinned(result: &str) -> Candidate {
    Candidate::Produced(result.to_string())
}

fn half_pin(row: Scenario) -> Pin {
    let native = if row.native.is_none() {
        Native::WideInteger
    } else if row.wide_quotient {
        Native::QuotientOverflow
    } else {
        Native::Equal
    };

    Pin {
        native,
        candidate: pinned(row.half),
        name: row.name,
        result: row.half,
        fixture: row.fixture,
        expected: row.expected,
    }
}

/// Every half-result row of the oracle followed by every promoted-result row.
pub fn pins() -> Vec<Pin> {
    let mut rows: Vec<Pin> = scenarios().into_iter().map(half_pin).collect();
    rows.extend(promoted_pins());
    rows
}

/// The candidate's state for `fixture` with the operands in `tracked` requiring gradients (bit
/// `slot`), through the public `remainder`. A produced result is described by its dtype.
pub fn candidate_state(fixture: &Fixture, tracked: u8) -> Candidate {
    let inputs: Vec<_> = fixture
        .import()
        .unwrap()
        .into_iter()
        .enumerate()
        .map(|(slot, input)| input.requires_grad(tracked & (1 << slot) != 0).unwrap())
        .collect();

    match inputs[0].remainder(&inputs[1]) {
        Ok(output) => Candidate::Produced(output.dtype().name().to_string()),
        Err(error) => Candidate::Refused(error.kind()),
    }
}

/// The candidate's state for the snapshot in-place `remainder_` of the first operand by the
/// second, described by the dtype the first operand holds afterwards.
pub fn in_place_state(fixture: &Fixture) -> Candidate {
    let mut inputs = fixture.import().unwrap();
    let divisor = inputs.pop().unwrap();
    let dividend = inputs.first_mut().unwrap();

    match dividend.remainder_(&divisor) {
        Ok(()) => Candidate::Produced(dividend.dtype().name().to_string()),
        Err(error) => Candidate::Refused(error.kind()),
    }
}

/// Whether `actual` is the row's expected tensor: the result dtype, the shape, and every element
/// bit for bit or NaN against NaN.
pub fn matches(row: &Pin, dtype: &str, actual: &EncodedTensor) -> bool {
    let width = encoding(row.result, 0.0).len();

    if dtype != row.result
        || actual.shape() != row.expected.shape()
        || actual.bytes().len() != row.expected.bytes().len()
    {
        return false;
    }

    row.expected
        .bytes()
        .chunks_exact(width)
        .zip(actual.bytes().chunks_exact(width))
        .all(|(expected, actual)| {
            expected == actual
                || (number(row.result, expected).is_nan() && number(row.result, actual).is_nan())
        })
}

#[cfg(test)]
mod tests;
