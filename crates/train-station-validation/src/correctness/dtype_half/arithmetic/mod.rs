//! Independent F16/BF16 `add`, `sub`, `mul` and true `div` fixtures with an integer/Bool or
//! rank-zero operand, forward and seeded VJP. The incumbent promotes an integer/Bool-half pair
//! to F32 and accepts a pair whose rank rule already selects the half; LibTorch 2.14 gives
//! the half for every such pair. The fixtures keep the final half expectation of every cell
//! separate from any capability, over the operand set of [`super::quotient`].
//!
//! Forward: both operands are converted to the result half first (an integer converts directly,
//! never through a narrower integer), the F32 values are combined and the result is narrowed.
//! `add` and `sub` read the converted operands everywhere (`ufunc` kernels, `scalar_value`).
//! ATen's `mul_kernel` and `div_true_kernel` instead read a single-element second operand
//! (`TensorIterator::is_scalar`) through `original_scalar_value`, so an integer, Bool, F32 or F64
//! second operand reaches the kernel as `f32(original)`, never rounded to the half first.
//! `sub` refuses a Bool operand (`sub_check`).
//!
//! Backward (`tools/autograd/derivatives.yaml`, `FunctionsManual.cpp`): `add` gives `grad` to
//! both operands; `sub` gives `grad` and `-grad`; `mul` gives `grad * other`; `div` gives
//! `grad / other` and `-grad * ((self / other) / other)`. Each product or quotient is a half
//! kernel call whose second operand is the saved original, so it follows the same layout class
//! as the forward; a broadcast operand receives the half sum over the broadcast result
//! positions, and the engine casts each gradient to its operand's dtype.

use super::decode;
use crate::correctness::dtype_half::equality::{Operand, encoding, is_float, number};
use crate::correctness::dtype_half::fmod::{
    Cotangent, SIGNED_SEED, SPECIAL_SEED, gradient_slots, half_values, narrow, reduced,
    seed_fixture,
};
use crate::correctness::dtype_half::quotient::{
    Incumbent as Promotion, Rounding, Spec, incumbent, rounding_of, specs,
};
use crate::correctness::oracle::{broadcast_shape, for_each_broadcast};
use crate::worker::EncodedTensor;
use crate::{Fixture, ViewRecipe};

/// The arithmetic operation whose independent half expectation a fixture set carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arithmetic {
    Add,
    Sub,
    Mul,
    Div,
}

impl Arithmetic {
    pub const ALL: [Self; 4] = [Self::Add, Self::Sub, Self::Mul, Self::Div];

    /// The fixture-name infix.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
        }
    }

    /// The F32 combination of two converted values.
    #[inline]
    pub fn apply(self, first: f32, second: f32) -> f32 {
        match self {
            Self::Add => first + second,
            Self::Sub => first - second,
            Self::Mul => first * second,
            Self::Div => first / second,
        }
    }

    /// Whether the kernel reads a single-element second operand's original value.
    #[inline]
    const fn reads_original(self) -> bool {
        matches!(self, Self::Mul | Self::Div)
    }

    /// The class of a kernel call whose second operand is single-element or not.
    #[inline]
    fn class(self, single_element: bool) -> Rounding {
        if self.reads_original() && single_element {
            Rounding::SingleElement
        } else {
            Rounding::General
        }
    }

    /// Whether the operation refuses the pair (`sub_check` refuses a Bool operand).
    fn refuses(self, operands: (&Operand, &Operand)) -> bool {
        self == Self::Sub && [operands.0.dtype, operands.1.dtype].contains(&"bool")
    }
}

/// What the incumbent F32 path does with the pair.
#[derive(Clone, Debug)]
pub enum Incumbent {
    /// The pair promotes to F32, combines there and returns this F32 tensor.
    Float32(EncodedTensor),
    /// The pair's common dtype is already the half, which the incumbent accepts and computes as
    /// the expectation does.
    Half,
    /// The incumbent accepts the half pair but half-converts a single-element second operand of
    /// `mul`/`div` that is not already the half, where ATen reads its original F32 value
    /// (`original_scalar_value`); this is the incumbent's result. The switch must read the
    /// original value, as the half `div_trunc` does.
    ConvertedScalar(EncodedTensor),
    /// The operation refuses the pair (a Bool subtraction).
    Refused,
}

/// One seeded vector-Jacobian product over a fixture.
#[derive(Clone, Debug)]
pub struct Vjp {
    pub seed_name: &'static str,
    /// The cotangent of the result, in the result half.
    pub seed: EncodedTensor,
    /// Present exactly when the first operand is floating and can request a gradient.
    pub first: Option<Cotangent>,
    /// Present exactly when the second operand is floating and can request a gradient.
    pub second: Option<Cotangent>,
}

impl Vjp {
    /// A fixture whose first tensor is the seed, so the native ABI can carry it as a half.
    pub fn seed_fixture(&self, half: &'static str) -> Fixture {
        seed_fixture(&self.seed, half)
    }
}

/// One exact fixture with distinct independent, native-conversion and incumbent expectations.
#[derive(Clone, Debug)]
pub struct Scenario {
    pub operation: Arithmetic,
    pub name: String,
    /// The half dtype of the result.
    pub half: &'static str,
    /// Whether the kernel reads the second operand's original value (`SingleElement`).
    pub rounding: Rounding,
    pub fixture: Fixture,
    /// The half result with every operand converted by a single mathematical rounding; absent
    /// where the operation refuses the pair.
    pub expected: Option<EncodedTensor>,
    /// The same result with integers converted through F32 as PyTorch does; absent for I128/U128
    /// (not carried by the native ABI), for a refused pair, and for a zero-stride second operand
    /// view of `mul`/`div`, which the native harness materializes.
    pub native: Option<EncodedTensor>,
    pub incumbent: Incumbent,
    /// Seeded VJPs; empty for a refused pair.
    pub vjps: Vec<Vjp>,
    /// All-ones result cotangent, the seed a literal timing clock casts onto the output dtype.
    /// Present for the same fixtures as `vjps`.
    pub clock: Option<Vjp>,
}

impl Scenario {
    /// The operand slots that can request a gradient, as a bit mask (first 1, second 2).
    pub fn gradient_slots(&self) -> u8 {
        gradient_slots(&self.fixture)
    }
}

/// The values of one operand under one conversion policy: converted to the result half, and the
/// F32 value of the original.
struct Side {
    converted: Vec<f64>,
    original: Vec<f64>,
}

impl Side {
    fn new(operand: &Operand, half: &'static str, native: bool) -> Self {
        Self {
            converted: operand.values(half, native),
            original: operand.values("f32", false),
        }
    }

    #[inline]
    fn value(&self, index: usize, original: bool) -> f32 {
        (if original {
            &self.original
        } else {
            &self.converted
        })[index] as f32
    }
}

/// The two operands' values and the operand elements each broadcast result position combines.
struct Data {
    half: &'static str,
    shapes: [Vec<usize>; 2],
    sides: [Side; 2],
    positions: Vec<(usize, usize)>,
}

impl Data {
    fn new(spec: &Spec, native: bool) -> Self {
        let half = spec.half();
        let shapes = spec.shapes();
        let mut positions = Vec::new();
        for_each_broadcast(&shapes, |_, first, second| positions.push((first, second)));

        Self {
            half,
            shapes,
            sides: [
                Side::new(&spec.left, half, native),
                Side::new(&spec.right, half, native),
            ],
            positions,
        }
    }

    /// `narrow(operation(first, second))` per result position; the second operand reads its
    /// original value when `original` holds.
    fn forward(&self, operation: Arithmetic, original: bool) -> EncodedTensor {
        let brain = self.half == "bf16";
        let mut bytes = Vec::new();
        for &(first, second) in &self.positions {
            let result = operation.apply(
                self.sides[0].value(first, false),
                self.sides[1].value(second, original),
            );
            bytes.extend(narrow(result, brain).to_le_bytes());
        }

        EncodedTensor::new(
            broadcast_shape(&self.shapes)
                .iter()
                .map(|&dim| dim as u64)
                .collect(),
            bytes,
        )
    }

    /// The per-position cotangent of each operand for `seed`, before the broadcast reduction.
    /// `single` marks the operands that are single-element, whose original value the saved-operand
    /// kernel calls of `mul` and `div` read.
    fn contributions(
        &self,
        operation: Arithmetic,
        seed: &[f64],
        single: [bool; 2],
    ) -> [Vec<f64>; 2] {
        let brain = self.half == "bf16";
        let round = |value: f32| decode(narrow(value, brain), brain);
        let original = [0, 1].map(|slot| operation.reads_original() && single[slot]);
        let mut contributions = [Vec::new(), Vec::new()];
        for (&(first, second), &seed) in self.positions.iter().zip(seed) {
            let seed = seed as f32;
            let saved = [
                self.sides[0].value(first, original[0]),
                self.sides[1].value(second, original[1]),
            ];
            let (left, right) = match operation {
                Arithmetic::Add => (seed, seed),
                Arithmetic::Sub => (seed, -seed),
                Arithmetic::Mul => (round(seed * saved[1]) as f32, round(seed * saved[0]) as f32),
                Arithmetic::Div => {
                    let quotient = round(self.sides[0].value(first, false) / saved[1]) as f32;
                    let again = round(quotient / saved[1]) as f32;
                    (round(seed / saved[1]) as f32, round(-seed * again) as f32)
                }
            };
            contributions[0].push(f64::from(left));
            contributions[1].push(f64::from(right));
        }

        contributions
    }
}

fn is_single(operand: &Operand) -> bool {
    operand.shape.iter().product::<usize>() <= 1
}

/// Scatter an already rounded logical cotangent onto the fixture's original storage leaf.
fn stored_cotangent(fixture: &Fixture, slot: usize, logical: EncodedTensor) -> EncodedTensor {
    let tensor = &fixture.tensors()[slot];
    if matches!(tensor.view_recipe(), ViewRecipe::Identity) {
        return logical;
    }

    let base = fixture
        .bases()
        .iter()
        .find(|base| base.id() == tensor.base_id())
        .expect("arithmetic operand storage");
    let dtype = base.dtype();
    let width = crate::fixture::FixtureDtype::named(dtype).unwrap().width;
    let mut values = vec![0.0; base.bytes().len() / width];
    for (index, word) in logical.bytes().chunks_exact(width).enumerate() {
        let mut remainder = index;
        let mut byte = tensor.byte_offset() as isize;
        for (&extent, &stride) in tensor.shape().iter().zip(tensor.byte_strides()).rev() {
            byte += (remainder % extent) as isize * stride;
            remainder /= extent;
        }

        let destination = byte as usize / width;
        let value = number(dtype, word);

        if matches!(tensor.view_recipe(), ViewRecipe::Expand { .. }) {
            values[destination] += value;
        } else {
            values[destination] = value;
        }
    }

    EncodedTensor::new(
        base.shape().iter().map(|&extent| extent as u64).collect(),
        values
            .into_iter()
            .flat_map(|value| encoding(dtype, value))
            .collect(),
    )
}

/// The cotangents of one seed over the broadcast of `spec`'s operands.
fn vjp(operation: Arithmetic, spec: &Spec, seed_name: &'static str, pattern: &[f64]) -> Vjp {
    let half = spec.half();
    let materialized = operation.reads_original()
        && rounding_of(&spec.fixture) == Rounding::SingleElement
        && spec.fixture.tensors()[1].shape().iter().product::<usize>() > 1;
    let (exact, native) = (
        Data::new(spec, false),
        (!spec.has_wide_integer() && !materialized).then(|| Data::new(spec, true)),
    );
    let result_shape = broadcast_shape(&exact.shapes);
    let seed = Operand::new(half, &result_shape, pattern);
    let values = half_values(half, &EncodedTensor::new(Vec::new(), seed.bytes.clone()));
    let single = [is_single(&spec.left), is_single(&spec.right)];
    let exact_parts = exact.contributions(operation, &values, single);
    let native_parts = native
        .as_ref()
        .map(|data| data.contributions(operation, &values, single));
    let cotangent = |slot: usize, operand: &Operand| {
        is_float(operand.dtype).then(|| Cotangent {
            dtype: operand.dtype,
            expected: stored_cotangent(
                &spec.fixture,
                slot,
                reduced(half, operand, slot, (&exact.shapes, &exact_parts[slot])),
            ),
            native: native_parts.as_ref().map(|parts| {
                stored_cotangent(
                    &spec.fixture,
                    slot,
                    reduced(half, operand, slot, (&exact.shapes, &parts[slot])),
                )
            }),
        })
    };

    Vjp {
        seed_name,
        seed: EncodedTensor::new(
            result_shape.iter().map(|&dim| dim as u64).collect(),
            seed.bytes,
        ),
        first: cotangent(0, &spec.left),
        second: cotangent(1, &spec.right),
    }
}

/// The `operation` scenario of `spec`, whose result dtype is a half.
fn scenario(operation: Arithmetic, spec: &Spec) -> Scenario {
    let half = spec.half();
    let refused = operation.refuses((&spec.left, &spec.right));
    let class = operation.class(rounding_of(&spec.fixture) == Rounding::SingleElement);
    let original = class == Rounding::SingleElement;
    // The native harness clones every input, and a clone of a zero-stride view with more than
    // one element is contiguous: the operand would reach ATen as a vector.
    let materialized = original && spec.fixture.tensors()[1].shape().iter().product::<usize>() > 1;
    let pin = incumbent(
        (&spec.left, &spec.right),
        &spec.shapes(),
        |first, second| operation.apply(first, second),
    );
    let half_pin = || {
        let accepted = Data::new(spec, !spec.has_wide_integer()).forward(operation, false);
        let wanted = Data::new(spec, !spec.has_wide_integer()).forward(operation, original);

        if original && !matches(&wanted, half, half, &accepted) {
            Incumbent::ConvertedScalar(accepted)
        } else {
            Incumbent::Half
        }
    };

    Scenario {
        operation,
        name: spec
            .name
            .replacen("half_quotient_", &format!("half_{}_", operation.name()), 1),
        half,
        rounding: class,
        expected: (!refused).then(|| Data::new(spec, false).forward(operation, original)),
        native: (!refused && !spec.has_wide_integer() && !materialized)
            .then(|| Data::new(spec, true).forward(operation, original)),
        incumbent: match pin {
            _ if refused => Incumbent::Refused,
            Promotion::Float32(promoted) => Incumbent::Float32(promoted),
            Promotion::Refused => half_pin(),
        },
        vjps: if !refused {
            let mut seeds = vec![
                vjp(operation, spec, "signed", &SIGNED_SEED),
                vjp(operation, spec, "special", &SPECIAL_SEED),
            ];
            // A cotangent at the largest finite half overflows a `mul` gradient of an operand
            // above one, and an `add` or `sub` gradient stays the seed.
            if spec.name.contains("_edge_overflow") {
                let (max, _) = edges::largest(half);
                seeds.push(vjp(
                    operation,
                    spec,
                    "saturating",
                    &[max, -max, 1.0, 0.5 * max],
                ));
            }
            seeds
        } else {
            Vec::new()
        },
        // The timing clock's cotangent is ones of the result dtype. The pattern cycles, and
        // `1.0` is exact in both halves, so this is the half seed that clock casts.
        clock: (!refused).then(|| vjp(operation, spec, "ones", &[1.0])),
        fixture: spec.fixture.clone(),
    }
}

/// Every operand fixture of the half `div_trunc` oracle as an `operation` fixture, then for `add`,
/// `sub` and `mul` the extra edge fixtures of `edges` and for `div` its own.
pub fn scenarios(operation: Arithmetic) -> Vec<Scenario> {
    let extra = if operation == Arithmetic::Div {
        edges::div_specs()
    } else {
        edges::specs()
    };

    specs()
        .iter()
        .chain(&extra)
        .map(|spec| scenario(operation, spec))
        .collect()
}

mod edges;

pub use super::fmod::matches_cotangent;
pub use super::quotient::{matches, matches_float32};

#[cfg(test)]
mod tests;
