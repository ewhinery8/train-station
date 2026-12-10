//! Independent F16/BF16 `div_trunc` fixtures. The incumbent refuses a common-half pair and
//! promotes an integer/Bool-half pair to F32; the fixtures keep the final half expectation
//! of every cell separate from any capability.
//!
//! PyTorch v2.14.0 truncates a half quotient in one of two ways, selected by the divisor's
//! layout. A divisor that `TensorIterator::is_scalar` finds single-element (one element, or
//! every stride zero) takes the scalar path, `narrow(trunc(f32(a) / f32(b)))`. Every other
//! divisor takes the vector path, `trunc(narrow(f32(a) / f32(b)))`, which rounds the quotient to
//! half before truncating. The two differ wherever half rounding carries a quotient across an
//! integer, so each class has its own fixtures built from the same operand values.
//!
//! The scalar path also reads the divisor's *original* value (`original_scalar_value`), so a
//! divisor whose dtype is not the result half (an integer, Bool, F32 or F64) reaches the
//! quotient as `f32(original)`, never rounded to the half first; the vector path divides the
//! half-converted divisor. The independent expectation reproduces both.

use super::{decode, encode};
use crate::Fixture;
use crate::correctness::dtype_half::equality::{Operand, common, encoding, pair_fixture};
use crate::correctness::dtype_half::floor_remainder::div_floor;
use crate::correctness::dtype_half::fmod::{Cotangent, Vjp, gradient_slots};
use crate::correctness::oracle::{broadcast_shape, for_each_broadcast};
use crate::worker::EncodedTensor;

/// How PyTorch truncates a half quotient, selected by the divisor's layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rounding {
    /// `trunc(narrow(f32 a / f32 b))`: the quotient is rounded to half, then truncated.
    General,
    /// `narrow(trunc(f32 a / f32 b))`: the quotient is truncated in F32, then rounded to half.
    SingleElement,
}

impl Rounding {
    /// The independent half result bits of `dividend / divisor`: the dividend is a half value and
    /// the divisor is the half value (general) or the F32 value of the original (single-element).
    pub fn element(self, half: &str, dividend: f64, divisor: f64) -> u16 {
        let brain = half == "bf16";
        let quotient = f64::from(dividend as f32 / divisor as f32);

        if quotient.is_nan() {
            return encode(f64::NAN, brain);
        }

        match self {
            Self::General => encode(decode(encode(quotient, brain), brain).trunc(), brain),
            Self::SingleElement => encode(quotient.trunc(), brain),
        }
    }
}

/// What the pre-half `div_trunc` does with the pair.
#[derive(Clone, Debug)]
pub enum Incumbent {
    /// The pair promotes to F32, truncates there and returns this F32 tensor.
    Float32(EncodedTensor),
    /// The pair's common dtype is a half, which the incumbent refuses.
    Refused,
}

/// One exact fixture with distinct independent, native-conversion and incumbent expectations.
#[derive(Clone, Debug)]
pub struct Scenario {
    pub name: String,
    /// The half dtype of the result.
    pub half: &'static str,
    pub rounding: Rounding,
    pub fixture: Fixture,
    /// The half result with every operand converted by a single mathematical rounding.
    pub expected: EncodedTensor,
    /// The same result with integers converted through F32 as PyTorch does; absent for I128/U128,
    /// which the native ABI does not carry, and for a zero-stride divisor view, which the native
    /// harness materializes.
    pub native: Option<EncodedTensor>,
    pub incumbent: Incumbent,
}

/// The divisor's rounding class from its layout: one element or every extent above one at stride
/// zero.
pub fn rounding_of(fixture: &Fixture) -> Rounding {
    let divisor = &fixture.tensors()[1];
    let single = divisor.shape().iter().product::<usize>() <= 1
        || divisor
            .shape()
            .iter()
            .zip(divisor.byte_strides())
            .all(|(&extent, &stride)| extent == 1 || stride == 0);

    if single {
        Rounding::SingleElement
    } else {
        Rounding::General
    }
}

fn half_result(
    rounding: Rounding,
    half: &str,
    shapes: &[Vec<usize>; 2],
    values: [Vec<f64>; 2],
) -> EncodedTensor {
    let [dividends, divisors] = values;
    let mut bytes = Vec::new();

    for_each_broadcast(shapes, |_, first, second| {
        let bits = rounding.element(half, dividends[first], divisors[second]);
        bytes.extend(bits.to_le_bytes());
    });
    let shape = broadcast_shape(shapes);

    EncodedTensor::new(shape.iter().map(|&dim| dim as u64).collect(), bytes)
}

/// What the pre-half operation does with the pair: `quotient` computes the F32 result of a
/// promoted pair; a pair whose common dtype is a half is refused.
pub(super) fn incumbent(
    operands: (&Operand, &Operand),
    shapes: &[Vec<usize>; 2],
    quotient: impl Fn(f32, f32) -> f32,
) -> Incumbent {
    let (left, right) = operands;
    match common(left, right, true) {
        "f32" => {
            let (dividends, divisors) = (left.values("f32", false), right.values("f32", false));
            let mut bytes = Vec::new();

            for_each_broadcast(shapes, |_, first, second| {
                let result = quotient(dividends[first] as f32, divisors[second] as f32);
                let result = if result.is_nan() { f32::NAN } else { result };
                bytes.extend(result.to_le_bytes());
            });
            let shape = broadcast_shape(shapes);

            Incumbent::Float32(EncodedTensor::new(
                shape.iter().map(|&dim| dim as u64).collect(),
                bytes,
            ))
        }
        "f16" | "bf16" => Incumbent::Refused,
        other => unreachable!("a half pair never promotes to {other}"),
    }
}

/// The operands and layout of one half fixture, before an operation gives it an expectation.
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
        pair(name, &left, &right)
    }

    /// The shapes of the two operands.
    pub(super) fn shapes(&self) -> [Vec<usize>; 2] {
        [self.left.shape.clone(), self.right.shape.clone()]
    }

    /// The half dtype of the result; the pair must have one.
    pub(super) fn half(&self) -> &'static str {
        let half = common(&self.left, &self.right, false);
        assert!(
            matches!(half, "f16" | "bf16"),
            "{} is not a half pair",
            self.name
        );

        half
    }

    /// Whether the native ABI cannot carry an operand (I128/U128).
    pub(super) fn has_wide_integer(&self) -> bool {
        [self.left.dtype, self.right.dtype]
            .iter()
            .any(|dtype| matches!(*dtype, "i128" | "u128"))
    }

    /// The `div_trunc` scenario of `left / right`, whose result dtype is a half.
    pub(super) fn division(&self) -> Scenario {
        let (left, right) = (&self.left, &self.right);
        let half = self.half();
        let rounding = rounding_of(&self.fixture);
        let shapes = self.shapes();

        // The scalar path divides by the divisor's original value in F32, not its half conversion.
        let values = |native| {
            let divisor = match rounding {
                Rounding::General => right.values(half, native),
                Rounding::SingleElement => right.values("f32", false),
            };

            [left.values(half, native), divisor]
        };

        // The native harness clones every input, and a clone of a zero-stride view with more than
        // one element is contiguous: the divisor would reach ATen as a vector, so the
        // single-element class cannot be observed through such a view (a broadcast `[1]` divisor
        // observes it).
        let materialized = rounding == Rounding::SingleElement
            && self.fixture.tensors()[1].shape().iter().product::<usize>() > 1;

        Scenario {
            name: self.name.clone(),
            half,
            rounding,
            expected: half_result(rounding, half, &shapes, values(false)),
            native: (!self.has_wide_integer() && !materialized)
                .then(|| half_result(rounding, half, &shapes, values(true))),
            incumbent: incumbent((left, right), &shapes, |dividend, divisor| {
                (dividend / divisor).trunc()
            }),
            fixture: self.fixture.clone(),
        }
    }
}

fn scenario(name: String, operands: (&Operand, &Operand), fixture: Fixture) -> Spec {
    let (left, right) = operands;

    Spec {
        name,
        left: left.clone(),
        right: right.clone(),
        fixture,
    }
}

fn pair(name: String, left: &Operand, right: &Operand) -> Spec {
    scenario(name, (left, right), pair_fixture(left, right))
}

mod extents;
mod rows;
pub use rows::contrast_dividends;
pub(super) use rows::specs;

/// The extent rows of the half `div_trunc` oracle (rank nine, empty shapes, overflow, underflow and
/// the IEEE classes with both divisor layouts), which half `remainder` reuses under its own name
/// because the operand rows do not depend on the operation.
pub(super) fn extent_specs() -> Vec<Spec> {
    extents::specs()
}

/// Every `div_trunc` fixture with its independent, native and incumbent expectations: the shared
/// half fixtures and the extent rows that only `div_trunc` owns.
pub fn scenarios() -> Vec<Scenario> {
    specs()
        .iter()
        .chain(&extents::specs())
        .map(Spec::division)
        .collect()
}

/// A truncating-division fixture with independent present-zero gradients, which the candidate
/// pin observes and the native probe states.
#[derive(Clone, Debug)]
pub struct GradientScenario {
    name: String,
    dtype: &'static str,
    fixture: Fixture,
    expected: EncodedTensor,
    /// Native forward values retain the existing integer-conversion and layout limitations.
    native: Option<EncodedTensor>,
    vjps: Vec<Vjp>,
    slots: u8,
}

impl GradientScenario {
    /// A half-result fixture of another rounded division (`div_floor`) with the independent
    /// present-zero gradients of every floating operand. The forward `expected` and `native`
    /// values belong to that operation; the gradients do not depend on them. A fixture with no
    /// plain operands has no gradients and an empty `vjps`.
    pub fn half_row(
        name: String,
        half: &'static str,
        fixture: Fixture,
        (expected, native): (EncodedTensor, Option<EncodedTensor>),
    ) -> Self {
        Self {
            slots: gradient_slots(&fixture),
            vjps: div_floor::zero_vjps(&fixture, half),
            name,
            dtype: half,
            fixture,
            expected,
            native,
        }
    }

    #[inline]
    pub const fn name(&self) -> &str {
        self.name.as_str()
    }

    #[inline]
    pub const fn dtype(&self) -> &'static str {
        self.dtype
    }

    #[inline]
    pub const fn fixture(&self) -> &Fixture {
        &self.fixture
    }

    #[inline]
    pub const fn expected(&self) -> &EncodedTensor {
        &self.expected
    }

    #[inline]
    pub const fn native(&self) -> Option<&EncodedTensor> {
        self.native.as_ref()
    }

    #[inline]
    pub const fn vjps(&self) -> &[Vjp] {
        self.vjps.as_slice()
    }

    /// Floating operand slots that may request gradients (dividend 1, divisor 2).
    #[inline]
    pub const fn gradient_slots(&self) -> u8 {
        self.slots
    }
}

/// Reuses the float truncating controls and every half fixture. This prepares gradient
/// expectations only; it adds no support-ledger obligation or runtime derivative claim.
pub fn gradient_scenarios() -> Vec<GradientScenario> {
    let floats = div_floor::scenarios()
        .into_iter()
        .map(|row| GradientScenario {
            slots: gradient_slots(&row.fixture),
            name: row.name.replacen("div_floor_", "div_trunc_", 1),
            dtype: row.dtype,
            fixture: row.fixture,
            expected: row.truncating.clone(),
            native: Some(row.truncating),
            vjps: row.vjps,
        });

    let halves = scenarios().into_iter().map(|row| GradientScenario {
        slots: gradient_slots(&row.fixture),
        vjps: div_floor::zero_vjps(&row.fixture, row.half),
        name: row.name,
        dtype: row.half,
        fixture: row.fixture,
        expected: row.expected,
        native: row.native,
    });

    let scalars = ["f32", "f64"].into_iter().map(|dtype| {
        let fixture = pair_fixture(
            &Operand::new(dtype, &[], &[-7.5]),
            &Operand::new(dtype, &[], &[3.0]),
        );
        let expected = EncodedTensor::new(Vec::new(), encoding(dtype, -2.0));

        GradientScenario {
            slots: 3,
            name: format!("div_trunc_{dtype}_rank0"),
            dtype,
            vjps: div_floor::zero_vjps(&fixture, dtype),
            fixture,
            expected: expected.clone(),
            native: Some(expected),
        }
    });

    floats
        .chain(scalars)
        .chain(halves)
        .filter(|row| !row.vjps.is_empty())
        .collect()
}

/// A finite, nonuniform pre-existing operand gradient. Adding a positive-zero adjoint preserves
/// these exact values; the operand's own shape and dtype remain observable.
pub fn existing_gradient(cotangent: &Cotangent) -> EncodedTensor {
    let shape: Vec<_> = cotangent
        .expected
        .shape()
        .iter()
        .map(|&dim| dim as usize)
        .collect();
    let operand = Operand::new(cotangent.dtype, &shape, &[0.25, -1.5, 3.0, 2.0]);

    EncodedTensor::new(cotangent.expected.shape().to_vec(), operand.bytes)
}

/// Whether `actual` is the expected tensor: same shape and bytes, with any NaN equal to any NaN
/// (hardware NaN payloads are not part of the contract). The dtype is checked separately because
/// `EncodedTensor` stores only shape and bytes.
pub fn matches(expected: &EncodedTensor, half: &str, dtype: &str, actual: &EncodedTensor) -> bool {
    let brain = half == "bf16";

    if dtype != half || actual.shape() != expected.shape() {
        return false;
    }

    let bits = |bytes: &[u8]| -> Vec<u16> {
        let (pairs, _) = bytes.as_chunks::<2>();

        pairs.iter().map(|pair| u16::from_le_bytes(*pair)).collect()
    };
    let (expected, actual) = (bits(expected.bytes()), bits(actual.bytes()));

    expected.len() == actual.len()
        && expected.iter().zip(&actual).all(|(&want, &got)| {
            want == got || (decode(want, brain).is_nan() && decode(got, brain).is_nan())
        })
}

/// Whether the F32 tensor equals `expected` with any NaN equal to any NaN.
pub fn matches_float32(expected: &EncodedTensor, dtype: &str, actual: &EncodedTensor) -> bool {
    let words = |bytes: &[u8]| -> Vec<f32> {
        let (words, _) = bytes.as_chunks::<4>();

        words.iter().map(|word| f32::from_le_bytes(*word)).collect()
    };
    let (expected_words, actual_words) = (words(expected.bytes()), words(actual.bytes()));

    dtype == "f32"
        && actual.shape() == expected.shape()
        && expected_words.len() == actual_words.len()
        && expected_words
            .iter()
            .zip(&actual_words)
            .all(|(want, got)| want.to_bits() == got.to_bits() || (want.is_nan() && got.is_nan()))
}

#[cfg(test)]
mod tests;
