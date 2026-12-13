//! Independent F16/BF16 `fmod` fixtures, forward and seeded VJP. The workspace `fmod`
//! truncates its quotient (C `fmod`), the operation PyTorch v2.14.0 calls
//! `fmod`. The incumbent refuses a common-half pair and promotes an integer/Bool-half pair to
//! F32; the fixtures keep the final half expectation of every cell separate from any
//! capability.
//!
//! Forward: both operands are converted to the result half first, the F32 values are combined by
//! `fmod` and the result is narrowed. `fmod` of two F32 values is exact and its result is a
//! multiple of the smaller operand's ulp, so the narrowing is exact: the sign follows the
//! dividend (`±0` stays signed), a zero divisor, an infinite dividend or a NaN gives NaN, and
//! `fmod(x, ±inf)` is `x`. Unlike `div_trunc`, ATen's `fmod_kernel` has no single-element
//! divisor path, so a rank-zero divisor is half-converted like any other divisor.
//!
//! Backward: `tools/autograd/derivatives.yaml` gives `self: grad` and
//! `other: -grad * self.div(other, "trunc")`. The quotient is the half `div_trunc` of the same
//! operands, so it follows the divisor-layout class of [`super::quotient`]; the product with the
//! half gradient rounds once to half; a broadcast operand receives the half sum over the
//! broadcast result positions; and the engine casts each gradient to its operand's dtype.

use super::{decode, encode};
use crate::Fixture;
use crate::correctness::dtype_half::equality::encoding;
use crate::correctness::dtype_half::equality::{Operand, is_float, number, pair_fixture};
use crate::correctness::dtype_half::quotient::{
    Incumbent, Rounding, Scenario as Division, Spec, incumbent, specs,
};
use crate::correctness::oracle::{broadcast_shape, for_each_broadcast};
use crate::fixture::FixtureDtype;
use crate::worker::EncodedTensor;

/// Nonuniform signed finite cotangent seeds, cycled over the result.
pub(super) const SIGNED_SEED: [f64; 7] = [1.5, -2.0, 0.5, -0.25, 3.0, -1.0, 0.75];

/// Cotangent seeds with signed zeros, NaN and infinities, cycled over the result.
pub(super) const SPECIAL_SEED: [f64; 8] = [
    1.0,
    -1.0,
    0.0,
    -0.0,
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    2.5,
];

/// Element counts around the vector loop of ATen's CPU kernels: below, at and past two vectors.
const WIDE_QUOTIENT_COUNTS: [usize; 7] = [8, 31, 32, 33, 64, 65, 128];

/// The gradient of one operand for one seed: its dtype is the operand's, not the result's.
#[derive(Clone, Debug)]
pub struct Cotangent {
    pub dtype: &'static str,
    /// The independent result: the half sum of single-rounded products.
    pub expected: EncodedTensor,
    /// The same result from the native quotient, which converts wide integers through F32; absent
    /// where the native ABI cannot carry the operands or observe the divisor's layout.
    pub native: Option<EncodedTensor>,
}

/// One seeded vector-Jacobian product over a fixture.
#[derive(Clone, Debug)]
pub struct Vjp {
    pub seed_name: &'static str,
    /// The cotangent of the result, in the result half.
    pub seed: EncodedTensor,
    /// Present exactly when the dividend is floating and can request a gradient.
    pub dividend: Option<Cotangent>,
    /// Present exactly when the divisor is floating and can request a gradient.
    pub divisor: Option<Cotangent>,
}

impl Vjp {
    /// A fixture whose first tensor is the seed, so the native ABI can carry it as a half.
    pub fn seed_fixture(&self, half: &'static str) -> Fixture {
        seed_fixture(&self.seed, half)
    }
}

/// A fixture whose first tensor is `seed`, so the native ABI can carry it as a half.
pub(super) fn seed_fixture(seed: &EncodedTensor, half: &'static str) -> Fixture {
    let seed = Operand {
        dtype: half,
        shape: seed.shape().iter().map(|&dim| dim as usize).collect(),
        bytes: seed.bytes().to_vec(),
    };

    pair_fixture(&seed, &seed)
}

/// One exact fixture with distinct independent, native-conversion and incumbent expectations.
#[derive(Clone, Debug)]
pub struct Scenario {
    pub name: String,
    /// The half dtype of the result.
    pub half: &'static str,
    /// The `div_trunc` class the backward quotient takes, from the divisor's layout.
    pub rounding: Rounding,
    pub fixture: Fixture,
    /// The half result with every operand converted by a single mathematical rounding.
    pub expected: EncodedTensor,
    /// The same result with integers converted through F32 as PyTorch does; absent for I128/U128
    /// and for a result whose F32 quotient overflows (`wide_quotient`).
    pub native: Option<EncodedTensor>,
    /// Whether a finite pair has an overflowing F32 quotient. ATen's vector `fmod` lane answers
    /// NaN there although `std::fmod` is defined (the recorded exception, possible for BF16 only),
    /// so
    /// the row is judged by the independent expectation; the probe observes the lane directly.
    pub wide_quotient: bool,
    pub incumbent: Incumbent,
    /// Seeded VJPs; empty for a fixture with a view operand.
    pub vjps: Vec<Vjp>,
}

impl Scenario {
    /// The operand slots that can request a gradient, as a bit mask (dividend 1, divisor 2).
    pub fn gradient_slots(&self) -> u8 {
        gradient_slots(&self.fixture)
    }
}

/// The operand slots of `fixture` that can request a gradient, as a bit mask (first 1, second 2).
pub(super) fn gradient_slots(fixture: &Fixture) -> u8 {
    fixture
        .bases()
        .iter()
        .enumerate()
        .fold(0, |mask, (slot, base)| {
            mask | (u8::from(is_float(base.dtype())) << slot)
        })
}

/// Whether any finite pair of the broadcast operands has an overflowing F32 quotient.
fn overflows(shapes: &[Vec<usize>; 2], values: &[Vec<f64>; 2]) -> bool {
    let mut overflow = false;
    for_each_broadcast(shapes, |_, first, second| {
        let (dividend, divisor) = (values[0][first] as f32, values[1][second] as f32);
        overflow |= dividend.is_finite()
            && divisor.is_finite()
            && divisor != 0.0
            && (dividend / divisor).is_infinite();
    });

    overflow
}

pub(super) fn narrow(value: f32, brain: bool) -> u16 {
    if value.is_nan() {
        encode(f64::NAN, brain)
    } else {
        encode(f64::from(value), brain)
    }
}

/// `fmod` of the half values, narrowed to the result half.
fn fmod_result(half: &str, shapes: &[Vec<usize>; 2], values: &[Vec<f64>; 2]) -> EncodedTensor {
    let brain = half == "bf16";
    let mut bytes = Vec::new();
    for_each_broadcast(shapes, |_, first, second| {
        let fmod = values[0][first] as f32 % values[1][second] as f32;
        bytes.extend(narrow(fmod, brain).to_le_bytes());
    });
    let shape = broadcast_shape(shapes);

    EncodedTensor::new(shape.iter().map(|&dim| dim as u64).collect(), bytes)
}

pub(super) fn half_values(half: &str, tensor: &EncodedTensor) -> Vec<f64> {
    let (pairs, _) = tensor.bytes().as_chunks::<2>();

    pairs.iter().map(|pair| number(half, pair)).collect()
}

/// The half sum of `contributions` (one per result position, in result order) landing on each
/// element of the operand in `slot`, cast to the operand's dtype: the engine's `sum_to_size`
/// followed by its cotangent dtype cast.
pub(super) fn reduced(
    half: &str,
    operand: &Operand,
    slot: usize,
    (shapes, contributions): (&[Vec<usize>; 2], &[f64]),
) -> EncodedTensor {
    let brain = half == "bf16";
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
        .flat_map(|sum| encoding(operand.dtype, decode(encode(sum, brain), brain)))
        .collect();

    EncodedTensor::new(operand.shape.iter().map(|&dim| dim as u64).collect(), bytes)
}

/// `-seed * quotient`, rounded once to the half.
fn products(half: &str, seed: &[f64], quotient: &EncodedTensor) -> Vec<f64> {
    let brain = half == "bf16";

    half_values(half, quotient)
        .iter()
        .zip(seed)
        .map(|(&quotient, &seed)| decode(narrow(-(seed as f32) * quotient as f32, brain), brain))
        .collect()
}

/// The cotangents of one seed over the broadcast of `spec`'s operands.
fn vjp(spec: &Spec, division: &Division, seed_name: &'static str, pattern: &[f64]) -> Vjp {
    let half = division.half;
    let shapes = spec.shapes();
    let result_shape = broadcast_shape(&shapes);
    let seed = Operand::new(half, &result_shape, pattern);
    let seed_values = half_values(half, &EncodedTensor::new(Vec::new(), seed.bytes.clone()));
    let wide = spec.has_wide_integer();

    // The dividend receives the seed itself; the divisor receives `-seed * quotient`, whose
    // quotient is the half `div_trunc` of the operands and so needs its own native observation.
    let dividend = is_float(spec.left.dtype).then(|| Cotangent {
        dtype: spec.left.dtype,
        expected: reduced(half, &spec.left, 0, (&shapes, &seed_values)),
        native: (!wide).then(|| reduced(half, &spec.left, 0, (&shapes, &seed_values))),
    });
    let divisor = is_float(spec.right.dtype).then(|| Cotangent {
        dtype: spec.right.dtype,
        expected: reduced(
            half,
            &spec.right,
            1,
            (&shapes, &products(half, &seed_values, &division.expected)),
        ),
        native: division.native.as_ref().map(|quotient| {
            reduced(
                half,
                &spec.right,
                1,
                (&shapes, &products(half, &seed_values, quotient)),
            )
        }),
    });

    Vjp {
        seed_name,
        seed: EncodedTensor::new(
            result_shape.iter().map(|&dim| dim as u64).collect(),
            seed.bytes,
        ),
        dividend,
        divisor,
    }
}

/// Whether every operand is a whole contiguous base. The leaf of a view is its storage, so a
/// view's gradient has the storage's shape (the view family owns that contract); the cotangents
/// here are per logical element and are stated only for plain operands.
pub(super) fn is_plain(fixture: &Fixture) -> bool {
    fixture
        .tensors()
        .iter()
        .zip(fixture.bases())
        .all(|(tensor, base)| {
            let width = FixtureDtype::named(base.dtype()).unwrap().width as isize;
            let mut stride = width;
            let mut row_major = vec![0; tensor.shape().len()];
            for axis in (0..row_major.len()).rev() {
                row_major[axis] = stride;
                stride *= tensor.shape()[axis] as isize;
            }

            base.shape() == tensor.shape() && tensor.byte_strides() == row_major
        })
}

/// The `fmod` scenario of `spec`, whose result dtype is a half.
fn scenario(spec: &Spec) -> Scenario {
    let half = spec.half();
    let division = spec.division();
    let shapes = spec.shapes();
    let exact = [
        spec.left.values(half, false),
        spec.right.values(half, false),
    ];
    let converted = [spec.left.values(half, true), spec.right.values(half, true)];
    let wide_quotient = overflows(&shapes, &converted);

    Scenario {
        name: spec.name.replacen("half_quotient_", "half_fmod_", 1),
        half,
        rounding: division.rounding,
        expected: fmod_result(half, &shapes, &exact),
        native: (!spec.has_wide_integer() && !wide_quotient)
            .then(|| fmod_result(half, &shapes, &converted)),
        wide_quotient,
        incumbent: incumbent((&spec.left, &spec.right), &shapes, |dividend, divisor| {
            dividend % divisor
        }),
        vjps: if is_plain(&spec.fixture) {
            vec![
                vjp(spec, &division, "signed", &SIGNED_SEED),
                vjp(spec, &division, "special", &SPECIAL_SEED),
            ]
        } else {
            Vec::new()
        },
        fixture: spec.fixture.clone(),
    }
}

/// A dividend and divisor of one half whose F32 quotient overflows for BF16 (not for F16) in
/// vectors of `count` pairs, around the vector loop of ATen's CPU kernels.
pub(super) fn wide_quotient_specs(half: &'static str) -> Vec<Spec> {
    let largest = if half == "f16" { 65504.0 } else { 3.0e38 };
    let smallest = decode(1, half == "bf16");

    WIDE_QUOTIENT_COUNTS
        .iter()
        .map(|&count| {
            let left = Operand::new(half, &[count], &[largest, -largest]);
            let right = Operand::new(half, &[count], &[smallest, 1.0e-30, 7.0]);

            Spec::of(
                format!("half_quotient_{half}_wide_quotient_{count}"),
                left,
                right,
            )
        })
        .collect()
}

/// Shared half and extent operands as `fmod` fixtures, followed by the wide-quotient rows.
pub fn scenarios() -> Vec<Scenario> {
    let mut specs = specs();
    specs.extend(super::quotient::extent_specs());
    for half in ["f16", "bf16"] {
        specs.extend(wide_quotient_specs(half));
    }

    specs.iter().map(scenario).collect()
}

/// Whether `actual` is the expected cotangent: the operand's dtype, shape and bytes, with any NaN
/// equal to any NaN.
pub fn matches_cotangent(expected: &Cotangent, dtype: &str, actual: &EncodedTensor) -> bool {
    let width = FixtureDtype::named(expected.dtype).unwrap().width;
    let (want, got) = (expected.expected.bytes(), actual.bytes());

    dtype == expected.dtype
        && actual.shape() == expected.expected.shape()
        && want.len() == got.len()
        && want
            .chunks_exact(width)
            .zip(got.chunks_exact(width))
            .all(|(want, got)| {
                want == got || (number(dtype, want).is_nan() && number(dtype, got).is_nan())
            })
}

pub use super::quotient::matches;
pub use super::quotient::matches_float32;

#[cfg(test)]
mod tests;
