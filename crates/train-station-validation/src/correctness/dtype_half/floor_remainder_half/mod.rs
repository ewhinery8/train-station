//! Independent F16/BF16 floor `remainder` fixtures. `torch.remainder` of a half result runs one
//! of two bodies of PyTorch v2.14.0 `cpu/BinaryOpsKernel.cpp::remainder_kernel` (BF16 widens to
//! float and narrows once; `Half` runs the same sequence on `Half` scalars and
//! `Vectorized<Half>`): `mod = fmod(a, b)`, then `mod + b` when `mod` is nonzero and its sign
//! differs from the divisor's. There is no single-element-divisor lane, so the iterator converts
//! both operands to the common dtype first; a rank-zero wider float beside a dimensioned half is
//! narrowed to the half, unlike `div_floor`'s original-value divisor.
//!
//! The native observation (k01, 10,958 half elements) found both bodies equal to this model on
//! every element except 364 BF16 vector-lane elements, so one model covers them. The model runs
//! in `f64` over exact half values with each barrier named and rounded through the independent
//! binary codec: `fmod` of two halves is exact and representable (its result is a multiple of
//! the smaller operand's ulp below the divisor), and the corrected sum rounds once, because the
//! operands' exponent gap either keeps the sum exact in 24 bits or leaves it equal to the divisor.
//! The F32 vector `fmod` lane answers NaN where the F32 quotient of a finite pair overflows
//! (`overflowing_quotient`, possible for BF16 only); that is a named native-only exception, so a
//! row that holds such a pair is flagged and judged by the independent expectation.
//!
//! Pairs whose result is F32 or F64 are the same sequence in the result float
//! ([`wider_element`]).

use super::{decode, encode};
use crate::Fixture;
use crate::correctness::dtype_half::equality::Operand;
use crate::correctness::dtype_half::quotient::{Spec, specs as shared_specs};
use crate::correctness::oracle::{broadcast_shape, for_each_broadcast};
use crate::worker::EncodedTensor;

pub use super::quotient::matches;

/// The rounding barriers of the body, in evaluation order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Step {
    /// `mod = fmod(a, b)`, exact for two halves.
    Modulus,
    /// `mod + b`, applied when the modulus is nonzero and its sign differs from the divisor's.
    Sum,
}

/// One exact fixture with independent and native expectations.
#[derive(Clone, Debug)]
pub struct Scenario {
    pub name: String,
    /// The half dtype of the result.
    pub half: &'static str,
    pub fixture: Fixture,
    /// The half result with every operand converted by a single mathematical rounding.
    pub expected: EncodedTensor,
    /// The same result with integers converted through F32 as PyTorch does; absent for I128/U128,
    /// which the native ABI does not carry.
    pub native: Option<EncodedTensor>,
    /// Whether a finite pair has an overflowing F32 quotient: the native vector lane answers NaN
    /// for it (BF16 only), so the independent expectation is the judge for those elements.
    pub wide_quotient: bool,
}

/// Whether the F32 quotient of a finite pair overflows, the case where ATen's vector `fmod` lane
/// answers NaN although `std::fmod` is defined.
pub fn overflowing_quotient(dividend: f64, divisor: f64) -> bool {
    let (dividend, divisor) = (dividend as f32, divisor as f32);

    dividend.is_finite()
        && divisor.is_finite()
        && divisor != 0.0
        && (dividend / divisor).is_infinite()
}

/// `value` rounded to half and widened again: the result of one half operation.
pub(super) fn narrowed(half: &str, value: f64) -> f64 {
    let brain = half == "bf16";

    decode(encode(value, brain), brain)
}

/// The body with `round` applied at every barrier, so a fault can skip or change one.
pub(super) fn with(
    half: &str,
    (dividend, divisor): (f64, f64),
    round: impl Fn(Step, f64) -> f64,
) -> u16 {
    let modulus = round(Step::Modulus, dividend % divisor);
    let corrected = if modulus != 0.0 && ((divisor < 0.0) != (modulus < 0.0)) {
        round(Step::Sum, modulus + divisor)
    } else {
        modulus
    };

    encode(corrected, half == "bf16")
}

/// The half bits of `dividend` floor-remainder `divisor` for half-valued operands.
pub fn element(half: &str, dividend: f64, divisor: f64) -> u16 {
    with(half, (dividend, divisor), |_, value| narrowed(half, value))
}

/// The value of floor remainder in an F32 or F64 result, for operands exact in that float: the
/// sum rounds once to the result float.
pub fn wider_element(result: &str, dividend: f64, divisor: f64) -> f64 {
    let modulus = dividend % divisor;
    let corrected = if modulus != 0.0 && ((divisor < 0.0) != (modulus < 0.0)) {
        modulus + divisor
    } else {
        modulus
    };

    if result == "f32" {
        f64::from(corrected as f32)
    } else {
        corrected
    }
}

/// The expected tensor of the broadcast `operands` of `spec` with `rule` as the per-element
/// result: the operand values are one conversion of the fixture's operands.
pub(super) fn result_with(
    spec: &Spec,
    operands: &[Vec<f64>; 2],
    rule: impl Fn(f64, f64) -> u16,
) -> EncodedTensor {
    let shapes = spec.shapes();
    let mut bytes = Vec::new();
    for_each_broadcast(&shapes, |_, first, second| {
        bytes.extend(rule(operands[0][first], operands[1][second]).to_le_bytes());
    });
    let shape = broadcast_shape(&shapes);

    EncodedTensor::new(shape.iter().map(|&dim| dim as u64).collect(), bytes)
}

/// Both operands converted to the result half; `native` reproduces the F32 detour of integers.
pub(super) fn operands(spec: &Spec, native: bool) -> [Vec<f64>; 2] {
    let half = spec.half();

    [
        spec.left.values(half, native),
        spec.right.values(half, native),
    ]
}

/// Dividends of both signs and magnitudes from tiny to the half's largest, where the sign
/// correction `mod + b` leaves the cancellation-exact range and rounds.
const DIVIDENDS: [f64; 12] = [
    -6.0, 6.0, -7.0, 7.0, 0.001, -0.001, 1.5, -1.5, 100.0, -100.0, 65504.0, -65504.0,
];

/// Divisors of both signs, nonrepresentable fractions and the largest finite magnitude, so every
/// dividend meets a nonzero modulus of either sign against either divisor sign.
const DIVISORS: [f64; 12] = [
    3.0, -3.0, 0.7, -0.7, 5.5, -5.5, 65504.0, -65504.0, 0.001, -0.001, 0.1, -0.1,
];

/// Rank-zero F32 divisors, each different after narrowing to the half, beside a dimensioned half.
const SCALAR_DIVISORS: [f64; 3] = [0.1, -0.7, 3.3];

/// The floor-specific rows: every dividend against every divisor as a vector pair, and against
/// rank-zero F32 divisors that the iterator narrows to the half first. The shared rows come from
/// the truncating quotient and rarely reach the sign correction at large magnitude.
fn correction_specs() -> Vec<Spec> {
    let mut rows = Vec::new();
    for half in ["f16", "bf16"] {
        let pairs = DIVIDENDS.len() * DIVISORS.len();
        let dividends: Vec<f64> = (0..pairs)
            .map(|index| DIVIDENDS[index / DIVISORS.len()])
            .collect();
        let divisors: Vec<f64> = (0..pairs)
            .map(|index| DIVISORS[index % DIVISORS.len()])
            .collect();

        let name = format!("half_quotient_{half}_correction");
        rows.push(Spec::of(
            format!("{name}_general"),
            Operand::new(half, &[pairs], &dividends),
            Operand::new(half, &[pairs], &divisors),
        ));

        let left = Operand::new(half, &[DIVIDENDS.len()], &DIVIDENDS);
        for (index, divisor) in SCALAR_DIVISORS.into_iter().enumerate() {
            rows.push(Spec::of(
                format!("{name}_scalar_f32_{index}"),
                left.clone(),
                Operand::new("f32", &[], &[divisor]),
            ));
        }
    }
    rows
}

/// Divisors of both signs against 64-bit integers just around a half rounding midpoint: the
/// native F32 detour converts each to a different half than a single rounding, and the
/// remainder by a divisor other than one exposes it.
const MIDPOINT_DIVISORS: [f64; 3] = [3.0, -7.0, 0.7];

fn midpoint_specs() -> Vec<Spec> {
    let mut rows = Vec::new();
    for half in ["f16", "bf16"] {
        let precision = if half == "f16" { 11 } else { 8 };
        for integer in ["i64", "u64"] {
            let midpoint = (1u64 << 55) + (1u64 << (55 - precision));
            let mut integral = Operand::new(integer, &[3], &[0.0]);
            integral.bytes = [midpoint - 1, midpoint, midpoint + 1]
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();

            for (index, divisor) in MIDPOINT_DIVISORS.into_iter().enumerate() {
                rows.push(Spec::of(
                    format!("half_quotient_{integer}_{half}_midpoint_divisor_{index}"),
                    integral.clone(),
                    Operand::new(half, &[3], &[divisor, divisor, divisor]),
                ));
            }
        }
    }
    rows
}

/// Every operand specification of the half `remainder` oracle: the shared half rows, the
/// wide-quotient rows of the half `fmod` oracle, the sign-correction rows, the integer midpoint
/// rows and the extent rows of half `div_trunc`: rank nine, the four empty shapes,
/// quotient overflow and underflow and the IEEE classes against both divisor layouts.
pub(super) fn specs() -> Vec<Spec> {
    let mut rows = shared_specs();
    for half in ["f16", "bf16"] {
        rows.extend(super::fmod::wide_quotient_specs(half));
    }
    rows.extend(correction_specs());
    rows.extend(midpoint_specs());
    rows.extend(super::quotient::extent_specs());
    rows
}

/// The `remainder` scenario of one operand specification.
pub(super) fn scenario(spec: &Spec) -> Scenario {
    let half = spec.half();
    let rule = |dividend: f64, divisor: f64| element(half, dividend, divisor);
    let exact = operands(spec, false);
    let wide_quotient = {
        let converted = operands(spec, true);
        let mut overflow = false;
        for_each_broadcast(&spec.shapes(), |_, first, second| {
            overflow |= overflowing_quotient(converted[0][first], converted[1][second]);
        });
        overflow
    };

    Scenario {
        name: spec.name.replacen("half_quotient_", "half_remainder_", 1),
        half,
        fixture: spec.fixture.clone(),
        expected: result_with(spec, &exact, rule),
        native: (!spec.has_wide_integer()).then(|| result_with(spec, &operands(spec, true), rule)),
        wide_quotient,
    }
}

/// Every `remainder` fixture of the shared half operand rows, with its expectations.
pub fn scenarios() -> Vec<Scenario> {
    specs().iter().map(scenario).collect()
}

pub mod gradient;

pub mod pin;

#[cfg(test)]
mod tests;
