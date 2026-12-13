//! Scenario tables of `abs_int`, `neg_int`, `sign_int`, `square_int` and `relu_int`: the unary
//! integer operations that keep their dtype, and of `reciprocal_int`, the floating-point unary
//! function that converts its input to F32. The dtype-preserving families run on the five
//! integers LibTorch 2.14 serves (`i8`, `u8`, `i16`, `i32`, `i64`); `sign` and `square` also take Bool.
//! `relu` is `max(x, 0)` (an unsigned
//! value is its own `relu`).
//!
//! The expectation is exact two's complement arithmetic on `Wide` (`abs(MIN)` and `neg(MIN)`
//! wrap to `MIN`, `neg` of an unsigned value is its modular complement, `square` wraps), never
//! the candidate's own operators (a Bool is one value bit in a byte, so `sign` keeps it).
//! Bool `square` returns eight-byte `i64` elements. `u16`, `u32`, `u64` and the 128-bit dtypes
//! are refused by the dtype-preserving families (the refusals are ledger gaps).
//!
//! `reciprocal_int` runs on Bool and all ten integers (the 128-bit ones are not a LibTorch
//! dtype, so those rows have no reference). The expectation converts the element to F32 by the
//! oracle's exact round-to-nearest-even conversion (`int_cast::verdict`, which rounds beyond the
//! F32 range to infinity) and takes the host IEEE `1 / x`; the result is F32, so `1 / 0` is
//! `+inf`, and an integer minimum is the reciprocal of its F32 rounding.

use super::{Expect, Operand, Scenario};
use crate::contract::libtorch_gaps::libtorch_answers;
use crate::correctness::dtype_int::binary::value_of;
use crate::correctness::dtype_int::fallible::lengths;
use crate::correctness::dtype_int::values::{boundary, pattern};
use crate::correctness::oracle::int_cast::{Mode, Numeric, numeric, verdict};
use crate::correctness::oracle::int_exact::Wide;

const SIGNED_AND_BYTE: [&str; 5] = ["i8", "u8", "i16", "i32", "i64"];
const WITH_BOOL: [&str; 6] = ["bool", "i8", "u8", "i16", "i32", "i64"];
const EVERY_INTEGER: [&str; 11] = [
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
];

/// One operation of the families.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Unary {
    Abs,
    Neg,
    Sign,
    Square,
    Relu,
    Reciprocal,
}

impl Unary {
    fn of_family(family: &str) -> Option<Self> {
        Some(match family {
            "abs_int" => Self::Abs,
            "neg_int" => Self::Neg,
            "sign_int" => Self::Sign,
            "square_int" => Self::Square,
            "relu_int" => Self::Relu,
            "reciprocal_int" => Self::Reciprocal,
            _ => return None,
        })
    }

    /// Catalog and LibTorch operation name.
    const fn base(self) -> &'static str {
        match self {
            Self::Abs => "abs",
            Self::Neg => "neg",
            Self::Sign => "sign",
            Self::Square => "square",
            Self::Relu => "relu",
            Self::Reciprocal => "reciprocal",
        }
    }

    const fn dtypes(self) -> &'static [&'static str] {
        match self {
            Self::Sign | Self::Square => &WITH_BOOL,
            Self::Reciprocal => &EVERY_INTEGER,
            _ => &SIGNED_AND_BYTE,
        }
    }

    /// The element bytes of the operation on the element `bytes` of `entry`'s dtype.
    fn element_bytes(self, entry: &Numeric, bytes: &[u8]) -> Vec<u8> {
        match self {
            Self::Square if entry.name == "bool" => {
                self.element(numeric("i64"), value_of(entry, bytes))
            }
            Self::Reciprocal => {
                let converted = verdict(entry, numeric("f32"), Mode::Truncate, bytes)
                    .expect("an integer converts to F32");
                let value = f32::from_le_bytes(converted.try_into().expect("four bytes"));
                (1.0 / value).to_le_bytes().to_vec()
            }
            _ => self.element(entry, value_of(entry, bytes)),
        }
    }

    /// The element bytes of an operation that keeps the integer dtype, on `value`.
    fn element(self, entry: &Numeric, value: Wide) -> Vec<u8> {
        let spec = entry.int_spec().expect("an integer dtype");
        let result = match self {
            Self::Abs => value.magnitude(),
            Self::Neg => value.negated(),
            Self::Sign if value.is_zero() => Wide::ZERO,
            Self::Sign if value.is_negative() => Wide::from_i128(-1),
            Self::Sign => Wide::from_u128(1),
            Self::Square => value.mul(value),
            Self::Relu if value.is_negative() => Wide::ZERO,
            Self::Relu => value,
            Self::Reciprocal => unreachable!("reciprocal converts to F32 in `element_bytes`"),
        };
        result.to_bytes(spec)[..entry.width()].to_vec()
    }
}

fn scenario(operation: Unary, name: &str, input: Operand) -> Scenario {
    let entry = numeric(input.dtype());
    let bytes: Vec<u8> = input
        .logical()
        .iter()
        .flat_map(|element| operation.element_bytes(entry, element))
        .collect();
    let shape = input.view_shape();

    let mut scenario = Scenario::new(
        (format!("{}_{name}", entry.name), entry.name),
        (vec![input], Vec::new()),
        (
            Expect::Value { shape, bytes },
            libtorch_answers(operation.base(), entry.name),
        ),
    );

    if operation == Unary::Reciprocal && matches!(entry.name, "i128" | "u128") {
        scenario.kind = super::ObligationKind::ReferenceGap;
    }

    scenario
}

/// Elements of `entry` whose conversion to F32 rounds: ties of both parities at the first
/// binades past 24 bits, a 64-bit tie, and the largest F32 with its overflow tie, both signs.
pub(super) fn rounding_edges(entry: &Numeric) -> Vec<Vec<u8>> {
    let spec = entry.int_spec().expect("an integer dtype");
    let magnitudes: [u128; 12] = [
        (1 << 24) + 1,
        (1 << 24) + 2,
        (1 << 24) + 3,
        (1 << 25) + 2,
        (1 << 25) + 3,
        (1 << 53) + 1,
        (1 << 63) + (1 << 39),
        (1 << 63) + (1 << 39) + 1,
        (1 << 127) - 1,
        u128::MAX - (1 << 104) + 1 + (1 << 103) - 1,
        u128::MAX - (1 << 103) + 1,
        u128::MAX - (1 << 104) + 1,
    ];

    let mut values = Vec::new();
    for magnitude in magnitudes {
        let positive = Wide::from_u128(magnitude);
        values.extend([positive, positive.negated()]);
    }

    values.retain(|value| value.fits(spec));
    values
        .into_iter()
        .map(|value| value.to_bytes(spec)[..entry.width()].to_vec())
        .collect()
}

fn rows(operation: Unary, dtype: &'static str) -> Vec<Scenario> {
    let entry = numeric(dtype);
    let edges = boundary(dtype);
    let shaped = |count: usize, shape: &[usize]| {
        Operand::new("input", dtype, shape, &pattern(dtype, count, 21))
    };

    let mut out = vec![scenario(
        operation,
        "boundary",
        Operand::new("input", dtype, &[edges.len()], &edges),
    )];

    if operation == Unary::Reciprocal && entry.int_spec().is_some() {
        let ties = rounding_edges(entry);
        out.push(scenario(
            operation,
            "rounding",
            Operand::new("input", dtype, &[ties.len()], &ties),
        ));
    }

    let mut tails = lengths(entry.width());
    if operation == Unary::Square && dtype == "bool" {
        // Cover both the one-byte cast input and the eight-byte square lanes.
        tails.extend(lengths(8));
        tails.sort_unstable();
        tails.dedup();
    }

    for length in tails {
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
        scenario(operation, "large", shaped(100_003, &[100_003])).invariant(),
    ]);

    out
}

/// Whether `family` is a unary integer family.
pub(super) fn is_family(family: &str) -> bool {
    Unary::of_family(family).is_some() || super::clamp::is_family(family)
}

/// Every row of the unary integer family `family`, one dtype after another.
pub(super) fn family(family: &str) -> Vec<Scenario> {
    if super::clamp::is_family(family) {
        return super::clamp::family();
    }

    let operation = Unary::of_family(family).expect("a unary integer family");
    operation
        .dtypes()
        .iter()
        .flat_map(|dtype| rows(operation, dtype))
        .collect()
}

#[cfg(test)]
mod tests;
