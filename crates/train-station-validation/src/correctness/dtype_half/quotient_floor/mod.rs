//! Independent F16/BF16 `div_floor` fixtures. `torch.div(a, b, rounding_mode="floor")` of a half
//! result runs one of two bodies of PyTorch v2.14.0 `cpu/BinaryOpsKernel.cpp::div_floor_kernel`,
//! selected by the divisor's layout (`half_quotient::rounding_of`, the class shared with
//! `div_trunc`):
//!
//! * A single-element divisor reads `original_scalar_value<float>`: `c10::div_floor_floating` runs
//!   once in F32 on `f32(a)` and `f32(original b)`, and the result narrows to half once.
//! * Every other divisor runs `div_floor_floating_vec<Vectorized<half>>`, whose every vector
//!   operation returns a half, so each step of the floor quotient rounds to half. The native
//!   observation (f01) found the half-typed remainder tail of the same kernel to round exactly
//!   like the vector body, so one body models both lanes.
//!
//! The general body is modelled step by step in `f64` over exact half values, each named barrier
//! rounding through the independent binary codec. `f64` stands in for the F32 the hardware uses
//! because a half quotient, difference and remainder of two halves round identically through a
//! 24-bit and a 53-bit intermediate (24 >= 2 * 11 + 2), so it needs no copy of any F32 body. The
//! single-element class reuses the F32 `floor_quotient` that the F32 `div_floor` fixtures check
//! against native. Native-only conversions (an integer detouring through F32) keep a separate
//! `native` expectation, absent where the native ABI or harness cannot observe the row.

use super::{decode, encode};
use crate::Fixture;
use crate::correctness::dtype_half::equality::Operand;
use crate::correctness::dtype_half::floor_remainder::floor_quotient;
use crate::correctness::dtype_half::quotient::{
    Rounding, Spec, rounding_of, specs as shared_specs,
};
use crate::correctness::oracle::{broadcast_shape, for_each_broadcast};
use crate::worker::EncodedTensor;

pub use super::quotient::matches;

/// The rounding barriers of the general (per-step half) body, in evaluation order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Step {
    /// `basic_div = a / b`, which also supplies the zero and zero-divisor results.
    Quotient,
    /// `mod = fmod(a, b)`.
    Remainder,
    /// `a - mod`, the dividend with its remainder removed.
    Difference,
    /// `(a - mod) / b`.
    Rebuilt,
    /// `div - 1`, applied when the remainder and divisor signs differ.
    Decrement,
    /// `div - floor(div)`, compared against one half.
    Fraction,
    /// `floor + 1`, applied when the fraction exceeds one half.
    Increment,
}

/// One exact fixture with independent and native expectations.
#[derive(Clone, Debug)]
pub struct Scenario {
    pub name: String,
    /// The half dtype of the result.
    pub half: &'static str,
    /// The divisor class: `General` is the per-step half body, `SingleElement` the F32 body.
    pub rounding: Rounding,
    pub fixture: Fixture,
    /// The half result with every operand converted by a single mathematical rounding.
    pub expected: EncodedTensor,
    /// The same result with integers converted through F32 as PyTorch does; absent for I128/U128,
    /// which the native ABI does not carry, and for a zero-stride divisor view, which the native
    /// harness materializes into a vector.
    pub native: Option<EncodedTensor>,
}

/// The half bits of `floor(dividend / divisor)` for half-valued `dividend` and, for the general
/// class, a half-valued `divisor` (for the single-element class the divisor's original value as
/// F32).
pub fn element(rounding: Rounding, half: &str, dividend: f64, divisor: f64) -> u16 {
    match rounding {
        Rounding::General => {
            general_with(half, (dividend, divisor), |_, value| narrowed(half, value))
        }
        Rounding::SingleElement => single_element(half, dividend, divisor),
    }
}

/// `value` rounded to half and widened again: the result of one half vector operation.
pub(super) fn narrowed(half: &str, value: f64) -> f64 {
    let brain = half == "bf16";

    decode(encode(value, brain), brain)
}

/// The general body with `round` applied at every barrier, so a fault can skip or change one.
pub(super) fn general_with(
    half: &str,
    (dividend, divisor): (f64, f64),
    round: impl Fn(Step, f64) -> f64,
) -> u16 {
    let basic = round(Step::Quotient, dividend / divisor);
    let remainder = round(Step::Remainder, dividend % divisor);

    // An infinite quotient of a finite dividend would make `a - mod` lose the dividend, so the
    // kernel takes `a` itself there.
    let source = if basic.abs() == f64::INFINITY && dividend.abs() != f64::INFINITY {
        dividend
    } else {
        round(Step::Difference, dividend - remainder)
    };

    let mut quotient = round(Step::Rebuilt, source / divisor);
    if remainder != 0.0 && ((divisor < 0.0) != (remainder < 0.0)) {
        quotient = round(Step::Decrement, quotient - 1.0);
    }

    let mut floor = quotient.floor();
    if round(Step::Fraction, quotient - floor) > 0.5 {
        floor = round(Step::Increment, floor + 1.0);
    }
    if quotient == 0.0 {
        floor = 0.0f64.copysign(basic);
    }
    if divisor == 0.0 {
        floor = basic;
    }

    encode(floor, half == "bf16")
}

/// The F32 `div_floor_floating` of `f32(a)` and `f32(original b)`, narrowed to half once.
fn single_element(half: &str, dividend: f64, divisor: f64) -> u16 {
    let quotient = floor_quotient(dividend as f32, divisor as f32);

    encode(f64::from(quotient), half == "bf16")
}

/// The expected tensor of `spec` with `element` as the per-element rule, over the operand values
/// of one conversion: the divisor class selects the half-converted divisor or its F32 original.
pub(super) fn result_with(
    spec: &Spec,
    native: bool,
    element: impl Fn(Rounding, f64, f64) -> u16,
) -> EncodedTensor {
    let half = spec.half();
    let rounding = rounding_of(&spec.fixture);
    let shapes = spec.shapes();
    let dividends = spec.left.values(half, native);
    // The scalar body divides by the divisor's original value in F32, not its half conversion.
    let divisors = match rounding {
        Rounding::General => spec.right.values(half, native),
        Rounding::SingleElement => spec.right.values("f32", false),
    };

    let mut bytes = Vec::new();
    for_each_broadcast(&shapes, |_, first, second| {
        let bits = element(rounding, dividends[first], divisors[second]);
        bytes.extend(bits.to_le_bytes());
    });
    let shape = broadcast_shape(&shapes);

    EncodedTensor::new(shape.iter().map(|&dim| dim as u64).collect(), bytes)
}

/// Dividends of large magnitude and both signs, where the floor correction `div - 1` and the
/// per-step rounding of a half quotient leave the half's integer-exact range.
const LARGE_DIVIDENDS: [f64; 12] = [
    -1744.0, 1744.0, -3001.0, 3001.0, -8872.0, 18832.0, -65504.0, 65504.0, -513.0, 513.0, -257.0,
    259.0,
];

/// Divisors of both signs and magnitudes, so every dividend meets a nonzero remainder of either
/// sign.
const LARGE_DIVISORS: [f64; 8] = [3.0, -3.0, 7.0, -7.0, 0.7, 5.5, 0.1, 11.0];

/// The floor-specific rows: every large dividend against every divisor as a general vector pair,
/// and against rank-zero divisors of each sign (single-element). The shared rows come from the
/// truncating quotient and rarely reach the sign-corrected rebuild at large magnitude.
fn large_specs() -> Vec<Spec> {
    let mut rows = Vec::new();

    for half in ["f16", "bf16"] {
        let pairs = LARGE_DIVIDENDS.len() * LARGE_DIVISORS.len();
        let dividends: Vec<f64> = (0..pairs)
            .map(|index| LARGE_DIVIDENDS[index / LARGE_DIVISORS.len()])
            .collect();
        let divisors: Vec<f64> = (0..pairs)
            .map(|index| LARGE_DIVISORS[index % LARGE_DIVISORS.len()])
            .collect();
        let name = format!("half_quotient_{half}_large");

        rows.push(Spec::of(
            format!("{name}_general"),
            Operand::new(half, &[pairs], &dividends),
            Operand::new(half, &[pairs], &divisors),
        ));

        let left = Operand::new(half, &[LARGE_DIVIDENDS.len()], &LARGE_DIVIDENDS);
        for (label, divisor) in [("positive", 3.0), ("negative", -3.0), ("fraction", 0.7)] {
            rows.push(Spec::of(
                format!("{name}_single_{label}"),
                left.clone(),
                Operand::new(half, &[], &[divisor]),
            ));
        }
    }

    rows
}

/// Every operand specification of the half `div_floor` oracle: the shared half rows, the
/// floor-specific large rows and the extent rows of half `div_trunc`: rank nine, the
/// four empty shapes, quotient overflow and underflow and the IEEE classes against both divisor
/// layouts.
fn specs() -> Vec<Spec> {
    let mut rows = shared_specs();
    rows.extend(large_specs());
    rows.extend(super::quotient::extent_specs());
    rows
}

/// The `div_floor` scenario of one operand specification.
pub(super) fn scenario(spec: &Spec) -> Scenario {
    let half = spec.half();
    let rounding = rounding_of(&spec.fixture);
    let rule = |rounding: Rounding, dividend: f64, divisor: f64| {
        element(rounding, half, dividend, divisor)
    };

    // A clone of a zero-stride view with more than one element is contiguous, so the divisor
    // would reach ATen as a vector: the single-element class cannot be observed through it.
    let materialized = rounding == Rounding::SingleElement
        && spec.fixture.tensors()[1].shape().iter().product::<usize>() > 1;

    Scenario {
        name: spec.name.replacen("half_quotient_", "half_div_floor_", 1),
        half,
        rounding,
        fixture: spec.fixture.clone(),
        expected: result_with(spec, false, rule),
        native: (!spec.has_wide_integer() && !materialized).then(|| result_with(spec, true, rule)),
    }
}

/// Every `div_floor` fixture of the half operand rows, with its expectations.
pub fn scenarios() -> Vec<Scenario> {
    specs().iter().map(scenario).collect()
}

pub mod gradient;

pub mod mixed;

pub mod pin;

#[cfg(test)]
mod tests;
