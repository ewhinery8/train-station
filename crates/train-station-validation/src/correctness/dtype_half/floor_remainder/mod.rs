//! Independent F32/F64 floor `remainder` fixtures, forward and seeded VJP. PyTorch v2.14.0
//! `torch.remainder` keeps the divisor's sign (the Python modulo), where the workspace `%`
//! truncates its quotient like C `fmod`. The fixtures keep the final expectation of every cell
//! separate from any capability: today no floor operation exists and `%` still truncates.
//!
//! Forward (`native/cpu/BinaryOpsKernel.cpp::remainder_kernel`): both operands are converted to
//! the common dtype first (the dimensioned operand wins inside a category, so a rank-zero F64
//! beside an F32 vector is an F32 value; the kernel has no single-element divisor path), the
//! result is `fmod(a, b)`, plus `b` when it is nonzero and its sign differs from the divisor's.
//! `fmod` is exact, so only that final addition rounds. The sign of an exact multiple's zero
//! stays the dividend's, a zero divisor, an infinite dividend or a NaN gives NaN, and a finite
//! dividend over an infinite divisor of the other sign is the infinite divisor.
//!
//! Backward (`tools/autograd/derivatives.yaml`): `self: grad` and
//! `other: -grad * self.div(other, "floor")`. The quotient is c10's `div_floor_floating`
//! sequence in the common dtype (`fmod`, the rounded `(a - mod) / b`, the sign correction, the
//! floor with its 0.5 adjustment, a zero quotient signed like `a / b`, and `a / b` for a zero
//! divisor), never `a - b * floor(a / b)`. A broadcast operand receives the sum over the
//! broadcast result positions and the engine casts each gradient to its operand's dtype.

use std::ops::{Add, Div, Mul, Neg, Rem, Sub};

use crate::Fixture;
use crate::correctness::dtype_half::equality::{
    Operand, common, encoding, is_float, number, pair_fixture,
};
use crate::correctness::dtype_half::fmod::{
    Cotangent, SIGNED_SEED, SPECIAL_SEED, Vjp, gradient_slots, is_plain,
};
use crate::correctness::oracle::{broadcast_shape, for_each_broadcast};
use crate::worker::EncodedTensor;

mod rows;
pub(super) use rows::specs;
pub mod div_floor;
mod trunc_extent_rows;

/// The IEEE arithmetic the c10 kernels run in: one implementation serves both widths.
pub(in crate::correctness) trait Ieee:
    Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Rem<Output = Self>
    + Neg<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;
    const HALF: Self;

    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
    fn floor(self) -> Self;
    /// The truncating quotient: the `div_trunc` control and the gradient fault checks.
    fn trunc(self) -> Self;
    fn copysign(self, sign: Self) -> Self;
}

macro_rules! impl_ieee {
    ($float:ty) => {
        impl Ieee for $float {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const HALF: Self = 0.5;

            fn from_f64(value: f64) -> Self {
                value as $float
            }

            fn to_f64(self) -> f64 {
                f64::from(self)
            }

            fn floor(self) -> Self {
                <$float>::floor(self)
            }

            fn trunc(self) -> Self {
                <$float>::trunc(self)
            }

            fn copysign(self, sign: Self) -> Self {
                <$float>::copysign(self, sign)
            }
        }
    };
}

impl_ieee!(f32);
impl_ieee!(f64);

/// `remainder_kernel`: the truncating `fmod`, moved onto the divisor's side of zero.
fn floor_remainder<T: Ieee>(dividend: T, divisor: T) -> T {
    let modulus = dividend % divisor;
    let signs_differ = (divisor < T::ZERO) != (modulus < T::ZERO);

    if modulus != T::ZERO && signs_differ {
        modulus + divisor
    } else {
        modulus
    }
}

/// c10 `div_floor_floating`, the quotient of the divisor's cotangent.
pub(in crate::correctness) fn floor_quotient<T: Ieee>(dividend: T, divisor: T) -> T {
    if divisor == T::ZERO {
        return dividend / divisor;
    }

    let modulus = dividend % divisor;
    let mut quotient = (dividend - modulus) / divisor;
    if modulus != T::ZERO && (divisor < T::ZERO) != (modulus < T::ZERO) {
        quotient = quotient - T::ONE;
    }

    if quotient == T::ZERO {
        return T::ZERO.copysign(dividend / divisor);
    }

    // Rounding of the quotient can land just below an integer; the adjustment restores it.
    let floored = quotient.floor();
    if quotient - floored > T::HALF {
        floored + T::ONE
    } else {
        floored
    }
}

/// One exact fixture with its independent, native and incumbent expectations.
#[derive(Clone, Debug)]
pub struct Scenario {
    pub name: String,
    /// The common dtype of the result: `f32` or `f64`.
    pub dtype: &'static str,
    pub fixture: Fixture,
    /// The floor remainder of the operands converted to the common dtype.
    pub expected: EncodedTensor,
    /// Whether a finite pair has a quotient that overflows the dtype. ATen's vector `fmod` lane
    /// answers NaN there although `std::fmod` is defined (the recorded exception), so the row is
    /// judged by the independent expectation; the probe observes the lane directly.
    pub wide_quotient: bool,
    /// The truncating `fmod` of the same operands, which `%` returned before d02c: the control
    /// that is never the floor result.
    pub truncating: EncodedTensor,
    /// Seeded VJPs; empty for a fixture with a view operand.
    pub vjps: Vec<Vjp>,
}

impl Scenario {
    /// The operand slots that can request a gradient, as a bit mask (dividend 1, divisor 2).
    pub fn gradient_slots(&self) -> u8 {
        gradient_slots(&self.fixture)
    }

    /// The native forward expectation, absent where the vector lane cannot be compared.
    pub fn native(&self) -> Option<&EncodedTensor> {
        (!self.wide_quotient).then_some(&self.expected)
    }
}

/// The operands and layout of one fixture, before an operation gives it an expectation.
#[derive(Clone, Debug)]
pub(super) struct Spec {
    pub(super) name: String,
    pub(super) left: Operand,
    pub(super) right: Operand,
    pub(super) fixture: Fixture,
}

impl Spec {
    /// The fixture of two contiguous operands.
    pub(super) fn of(name: String, left: Operand, right: Operand) -> Self {
        let fixture = pair_fixture(&left, &right);

        Self {
            name,
            left,
            right,
            fixture,
        }
    }

    fn shapes(&self) -> [Vec<usize>; 2] {
        [self.left.shape.clone(), self.right.shape.clone()]
    }

    /// The common dtype of the pair, which must be F32 or F64.
    fn dtype(&self) -> &'static str {
        let dtype = common(&self.left, &self.right, false);
        assert!(
            matches!(dtype, "f32" | "f64"),
            "{} is not a floating pair",
            self.name
        );

        dtype
    }

    /// The operand values converted to the common dtype.
    fn values(&self, dtype: &'static str) -> [Vec<f64>; 2] {
        [
            self.left.values(dtype, false),
            self.right.values(dtype, false),
        ]
    }
}

fn tensor(shape: &[usize], bytes: Vec<u8>) -> EncodedTensor {
    EncodedTensor::new(shape.iter().map(|&dim| dim as u64).collect(), bytes)
}

/// `element(a, b)` over the broadcast of two operands, in result order.
fn elementwise<T: Ieee>(
    shapes: &[Vec<usize>; 2],
    values: &[Vec<f64>; 2],
    element: impl Fn(T, T) -> T,
) -> Vec<T> {
    let mut results = Vec::new();
    for_each_broadcast(shapes, |_, first, second| {
        let dividend = T::from_f64(values[0][first]);
        let divisor = T::from_f64(values[1][second]);
        results.push(element(dividend, divisor));
    });

    results
}

fn encode_all<T: Ieee>(dtype: &str, results: &[T]) -> Vec<u8> {
    results
        .iter()
        .flat_map(|result| encoding(dtype, result.to_f64()))
        .collect()
}

/// Whether any finite pair of the broadcast operands has an overflowing quotient in `T`.
fn overflows<T: Ieee>(shapes: &[Vec<usize>; 2], values: &[Vec<f64>; 2]) -> bool {
    let mut overflow = false;
    for_each_broadcast(shapes, |_, first, second| {
        let dividend = T::from_f64(values[0][first]);
        let divisor = T::from_f64(values[1][second]);
        overflow |= dividend.to_f64().is_finite()
            && divisor.to_f64().is_finite()
            && divisor != T::ZERO
            && (dividend / divisor).to_f64().is_infinite();
    });

    overflow
}

/// The cotangents of `spec`'s operands for one seed pattern, cycled over the result.
///
/// `quotient` is the divisor's multiplier: the floor quotient of `remainder` or the truncating
/// quotient of `fmod`.
fn vjp<T: Ieee>(
    spec: &Spec,
    dtype: &'static str,
    (name, pattern): (&'static str, &[f64]),
    quotient: fn(T, T) -> T,
) -> Vjp {
    let shapes = spec.shapes();
    let result_shape = broadcast_shape(&shapes);
    let seed = Operand::new(dtype, &result_shape, pattern);
    let seeds: Vec<T> = seed
        .bytes
        .chunks_exact(encoding(dtype, 0.0).len())
        .map(|bytes| T::from_f64(number(dtype, bytes)))
        .collect();

    let values = spec.values(dtype);
    let quotients = elementwise::<T>(&shapes, &values, quotient);

    // `-grad * quotient`: the negation is exact and the product rounds once in the dtype.
    let products: Vec<f64> = seeds
        .iter()
        .zip(&quotients)
        .map(|(&seed, &quotient)| ((-seed) * quotient).to_f64())
        .collect();
    let dividend_contributions: Vec<f64> = seeds.iter().map(|seed| seed.to_f64()).collect();

    Vjp {
        seed_name: name,
        seed: tensor(&result_shape, seed.bytes.clone()),
        dividend: is_float(spec.left.dtype).then(|| Cotangent {
            dtype: spec.left.dtype,
            expected: reduced(&spec.left, 0, (&shapes, &dividend_contributions)),
            native: Some(reduced(&spec.left, 0, (&shapes, &dividend_contributions))),
        }),
        divisor: is_float(spec.right.dtype).then(|| Cotangent {
            dtype: spec.right.dtype,
            expected: reduced(&spec.right, 1, (&shapes, &products)),
            native: (!overflows::<T>(&shapes, &values))
                .then(|| reduced(&spec.right, 1, (&shapes, &products))),
        }),
    }
}

/// The sum of `contributions` (one per result position, in result order) landing on each element
/// of the operand in `slot`, cast to the operand's dtype: the engine's `sum_to_size` followed by
/// its cotangent dtype cast. The fixtures keep every partial sum exact, so the order of a real
/// reduction is not observable.
fn reduced(
    operand: &Operand,
    slot: usize,
    (shapes, contributions): (&[Vec<usize>; 2], &[f64]),
) -> EncodedTensor {
    // `sum_to_size` is the identity when the operand has the result's shape, which keeps a
    // negative zero; a real reduction starts its sum from positive zero.
    let sums: Vec<f64> = if operand.shape == broadcast_shape(shapes) {
        contributions.to_vec()
    } else {
        let mut sums = vec![0.0f64; operand.shape.iter().product()];
        let mut position = 0;
        for_each_broadcast(shapes, |_, first, second| {
            sums[[first, second][slot]] += contributions[position];
            position += 1;
        });
        sums
    };

    let bytes = sums
        .into_iter()
        .flat_map(|sum| encoding(operand.dtype, sum))
        .collect();

    tensor(&operand.shape, bytes)
}

fn scenario_of<T: Ieee>(spec: &Spec, dtype: &'static str) -> Scenario {
    let shapes = spec.shapes();
    let values = spec.values(dtype);
    let result_shape = broadcast_shape(&shapes);
    let expected = elementwise::<T>(&shapes, &values, floor_remainder);
    let truncating = elementwise::<T>(&shapes, &values, |dividend, divisor| dividend % divisor);

    Scenario {
        name: spec.name.clone(),
        dtype,
        fixture: spec.fixture.clone(),
        expected: tensor(&result_shape, encode_all(dtype, &expected)),
        wide_quotient: overflows::<T>(&shapes, &values),
        truncating: tensor(&result_shape, encode_all(dtype, &truncating)),
        vjps: if is_plain(&spec.fixture) {
            vec![
                vjp::<T>(spec, dtype, ("signed", &SIGNED_SEED), floor_quotient),
                vjp::<T>(spec, dtype, ("special", &SPECIAL_SEED), floor_quotient),
            ]
        } else {
            Vec::new()
        },
    }
}

fn scenario(spec: &Spec) -> Scenario {
    match spec.dtype() {
        "f32" => scenario_of::<f32>(spec, "f32"),
        _ => scenario_of::<f64>(spec, "f64"),
    }
}

/// Every floor `remainder` fixture with its expectations: the grid, then the rank-nine, empty and
/// quotient-class extent fixtures, which `div_floor` and `div_trunc` share
/// (`div_floor::scenarios`) and `fmod` reuses with its own truncating expectation.
pub fn scenarios() -> Vec<Scenario> {
    specs()
        .iter()
        .chain(trunc_extent_rows::specs().iter())
        .map(scenario)
        .collect()
}

/// The truncating quotient of the divisor's `fmod` cotangent: ATen's `div(self, other, "trunc")`,
/// c10 `div_trunc_floating` (`trunc(a / b)`, the IEEE `+-inf` or NaN for a zero divisor).
fn trunc_quotient<T: Ieee>(dividend: T, divisor: T) -> T {
    (dividend / divisor).trunc()
}

/// The `fmod` scenario of a floating pair: `expected` is the truncating `fmod` (exact, so the
/// workspace `%` is its definition) and the seeded VJPs follow `derivatives.yaml`
/// `fmod.Tensor`: `self: grad`, `other: -grad * self.div(other, rounding_mode="trunc")`.
fn fmod_scenario<T: Ieee>(spec: &Spec, dtype: &'static str) -> Scenario {
    let shapes = spec.shapes();
    let values = spec.values(dtype);
    let result_shape = broadcast_shape(&shapes);
    let truncating = elementwise::<T>(&shapes, &values, |dividend, divisor| dividend % divisor);
    let bytes = encode_all(dtype, &truncating);

    Scenario {
        name: spec
            .name
            .replacen("floor_remainder_", &format!("fmod_{dtype}_gradient_"), 1),
        dtype,
        fixture: spec.fixture.clone(),
        expected: tensor(&result_shape, bytes.clone()),
        wide_quotient: overflows::<T>(&shapes, &values),
        truncating: tensor(&result_shape, bytes),
        vjps: if is_plain(&spec.fixture) {
            vec![
                vjp::<T>(spec, dtype, ("signed", &SIGNED_SEED), trunc_quotient),
                vjp::<T>(spec, dtype, ("special", &SPECIAL_SEED), trunc_quotient),
            ]
        } else {
            Vec::new()
        },
    }
}

/// Every pair whose common dtype is F64 (F64 pairs and the rank-zero or dimensioned mixed pairs
/// that promote to it) as an `fmod` scenario with independent truncating cotangents.
pub fn fmod_f64_scenarios() -> Vec<Scenario> {
    specs()
        .iter()
        .chain(trunc_extent_rows::specs().iter())
        .filter(|spec| spec.dtype() == "f64")
        .map(|spec| fmod_scenario::<f64>(spec, "f64"))
        .collect()
}

/// The missing F32 rank-nine, empty and quotient-class `fmod` seeded-gradient fixtures.
pub(super) fn fmod_f32_extent_scenarios() -> Vec<Scenario> {
    trunc_extent_rows::specs()
        .iter()
        .filter(|spec| spec.dtype() == "f32")
        .map(|spec| fmod_scenario::<f32>(spec, "f32"))
        .collect()
}

/// Whether `actual` is the expected tensor: same dtype, shape and bytes, with any NaN equal to
/// any NaN (hardware NaN payloads are not part of the contract).
pub fn matches(expected: &EncodedTensor, dtype: (&str, &str), actual: &EncodedTensor) -> bool {
    let (want_dtype, got_dtype) = dtype;
    let width = encoding(want_dtype, 0.0).len();

    want_dtype == got_dtype
        && actual.shape() == expected.shape()
        && expected.bytes().len() == actual.bytes().len()
        && expected
            .bytes()
            .chunks_exact(width)
            .zip(actual.bytes().chunks_exact(width))
            .all(|(want, got)| {
                want == got
                    || (number(want_dtype, want).is_nan() && number(got_dtype, got).is_nan())
            })
}

pub use super::fmod::matches_cotangent;

#[cfg(test)]
mod tests;
