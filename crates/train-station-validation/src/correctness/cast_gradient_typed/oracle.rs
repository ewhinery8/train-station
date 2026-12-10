//! Independent expectations of a cast gradient from an F16, BF16, F32, F64, C64 or C128 source, written
//! from definitions and never by calling the library's cast: Rust's own correctly rounded
//! `f64 as f32` for the F64 cotangent of an F32 source, the exact widening of every narrower
//! cotangent for an F64 source, one round-to-nearest-even cut from the exact cotangent value
//! for an F16 or BF16 source, the real component of a complex pair, a half pattern decoded from its
//! fields, the scatter of a logical gradient onto its storage leaf, and the exact-integer
//! conversion oracle for the Bool and integer targets.
use std::ops::AddAssign;

use train_station::ErrorKind;

use super::{Expected, Seed, Source, View};
use crate::correctness::oracle::int_cast::{Mode, convert_all};
use crate::correctness::oracle::int_cast_f16::numeric_or_half;

/// Field widths of a half format: fraction bits and exponent bias.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct HalfFormat {
    fraction: u32,
    bias: i32,
}

pub(super) const BINARY16: HalfFormat = HalfFormat {
    fraction: 10,
    bias: 15,
};
pub(super) const BFLOAT16: HalfFormat = HalfFormat {
    fraction: 7,
    bias: 127,
};

impl HalfFormat {
    /// The value of a stored pattern, widened exactly: infinities and NaNs keep their class.
    pub(super) fn decode(self, bits: u16) -> f32 {
        let exponent_ones = (1u16 << (15 - self.fraction)) - 1;
        let field = (bits >> self.fraction) & exponent_ones;
        let mantissa = f64::from(bits & ((1 << self.fraction) - 1));
        let magnitude = if field == exponent_ones {
            if mantissa == 0.0 {
                f64::INFINITY
            } else {
                f64::NAN
            }
        } else if field == 0 {
            mantissa * 2f64.powi(1 - self.bias - self.fraction as i32)
        } else {
            (f64::from(1u32 << self.fraction) + mantissa)
                * 2f64.powi(i32::from(field) - self.bias - self.fraction as i32)
        };

        let value = if bits & 0x8000 != 0 {
            -magnitude
        } else {
            magnitude
        };

        value as f32
    }
}

impl HalfFormat {
    /// The pattern of a value the format holds exactly; any other value is a table error.
    pub(super) fn encode_exact(self, value: f32) -> u16 {
        let sign = if value.is_sign_negative() { 0x8000 } else { 0 };
        if value == 0.0 {
            return sign;
        }

        let magnitude = f64::from(value).abs();
        let exponent = (((magnitude.to_bits() >> 52) & 0x7ff) as i32 - 1023).max(1 - self.bias);
        let units = magnitude / 2f64.powi(exponent - self.fraction as i32);
        assert!(units == units.trunc(), "{value} is not exact in the format");
        let units = units as u32;
        let bits = if exponent == 1 - self.bias && units < (1 << self.fraction) {
            units
        } else {
            (((exponent + self.bias) as u32) << self.fraction) | (units - (1 << self.fraction))
        };

        sign | bits as u16
    }
}

impl HalfFormat {
    /// The pattern nearest `value`, ties to the even pattern, written from the format's
    /// fields: the value is a whole number of quanta (the spacing of its binade, or of the
    /// subnormals), the quanta round half to even, and the rounded value is placed by
    /// `encode_exact`. Magnitudes at or beyond the midpoint above the largest finite value
    /// are infinite; a NaN keeps its sign and is quiet.
    pub(super) fn round(self, value: f64) -> u16 {
        let sign = if value.is_sign_negative() { 0x8000 } else { 0 };
        let infinity = ((1u16 << (15 - self.fraction)) - 1) << self.fraction;
        if value.is_nan() {
            return sign | infinity | (1 << (self.fraction - 1));
        }

        let magnitude = value.abs();
        // The largest finite value is (2 - 2^-fraction) * 2^bias and the spacing at the top
        // is 2^(bias - fraction): the midpoint above is half a spacing beyond the largest.
        let spacing = 2f64.powi(self.bias - self.fraction as i32);
        let largest = (2.0 - 2f64.powi(-(self.fraction as i32))) * 2f64.powi(self.bias);

        if magnitude >= largest + spacing / 2.0 {
            return sign | infinity;
        }

        let exponent = (((magnitude.to_bits() >> 52) & 0x7ff) as i32 - 1023).max(1 - self.bias);
        let quantum = 2f64.powi(exponent - self.fraction as i32);
        let rounded = (magnitude / quantum).round_ties_even() * quantum;

        sign | (self.encode_exact(rounded as f32) & 0x7fff)
    }
}

/// One binary16 gradient lane: it adds as the format does, one rounding of the exact sum.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct HalfLane(pub(super) u16);

impl AddAssign for HalfLane {
    fn add_assign(&mut self, other: Self) {
        self.0 = BINARY16.sum(self.0, other.0);
    }
}

/// One bfloat16 gradient lane: it adds as the format does, one rounding of the exact sum.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct Bf16Lane(pub(super) u16);

impl AddAssign for Bf16Lane {
    fn add_assign(&mut self, other: Self) {
        self.0 = BFLOAT16.sum(self.0, other.0);
    }
}

impl HalfFormat {
    /// The pattern of the exact sum of two patterns, rounded once.
    fn sum(self, left: u16, right: u16) -> u16 {
        self.round(f64::from(self.decode(left)) + f64::from(self.decode(right)))
    }

    /// The lane patterns a cotangent in the target's dtype returns to a leaf of this format:
    /// each lane is rounded once from its exact value (an F32, F64 or other half cotangent as
    /// it is, a complex one by its real part); overflow is infinity, and no F32 step comes
    /// between. The format's own dtype is the source's own, which the table never carries.
    fn cast_back(self, seed: &Seed) -> Vec<u16> {
        let round = |value: f64| self.round(value);

        match seed {
            Seed::F32(values) => values
                .iter()
                .map(|&value| round(f64::from(value)))
                .collect(),
            Seed::F64(values) => values.iter().map(|&value| round(value)).collect(),
            Seed::F16(bits) => bits
                .iter()
                .map(|&pattern| round(f64::from(BINARY16.decode(pattern))))
                .collect(),
            Seed::Bf16(bits) => bits
                .iter()
                .map(|&pattern| round(f64::from(BFLOAT16.decode(pattern))))
                .collect(),
            Seed::C64(pairs) => pairs
                .iter()
                .map(|&[real, _]| round(f64::from(real)))
                .collect(),
            Seed::C128(pairs) => pairs.iter().map(|&[real, _]| round(real)).collect(),
        }
    }

    /// The lane patterns LibTorch returns for a wide cotangent: `c10::Half` is built from a
    /// float, so an F64 cotangent (or a C128 real part) narrows to F32 first and the F32 value
    /// rounds to the format, two roundings where `cast_back` has one. Only a wide cotangent has
    /// this step.
    pub(super) fn cast_back_through_f32(self, seed: &Seed) -> Option<Vec<u16>> {
        let round = |value: f64| self.round(f64::from(value as f32));

        match seed {
            Seed::F64(values) => Some(values.iter().map(|&value| round(value)).collect()),
            Seed::C128(pairs) => Some(pairs.iter().map(|&[real, _]| round(real)).collect()),
            _ => None,
        }
    }
}

/// The binary16 gradient lanes a cotangent returns to an F16 source (a binary16 cotangent is
/// the source's own dtype, which the table never carries).
pub(super) fn cast_back_half(seed: &Seed) -> Vec<HalfLane> {
    BINARY16.cast_back(seed).into_iter().map(HalfLane).collect()
}

/// The bfloat16 gradient lanes a cotangent returns to a BF16 source.
pub(super) fn cast_back_bf16(seed: &Seed) -> Vec<Bf16Lane> {
    BFLOAT16.cast_back(seed).into_iter().map(Bf16Lane).collect()
}

/// One C64 gradient lane, a (real, imaginary) pair of F32 components: lanes add component by
/// component, each sum one F32 rounding.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct ComplexLane(pub(super) [f32; 2]);

impl AddAssign for ComplexLane {
    fn add_assign(&mut self, other: Self) {
        self.0[0] += other.0[0];
        self.0[1] += other.0[1];
    }
}

/// The C64 gradient lanes a cotangent in the target's dtype returns to a C64 source: a real
/// cotangent (F32, F64 rounded once to F32, a half widened exactly) returns as the real
/// component beside an imaginary component of positive zero; a C128 cotangent returns with each
/// component rounded once to F32, the imaginary one kept. The C64 cotangent is the source's own
/// dtype, which the table never carries.
pub(super) fn cast_back_complex(seed: &Seed) -> Vec<ComplexLane> {
    let with_zero_imaginary = |value: f32| ComplexLane([value, 0.0]);

    match seed {
        Seed::C64(pairs) => pairs.iter().map(|&pair| ComplexLane(pair)).collect(),
        Seed::C128(pairs) => pairs
            .iter()
            .map(|&[real, imaginary]| ComplexLane([real as f32, imaginary as f32]))
            .collect(),
        _ => cast_back(seed)
            .into_iter()
            .map(with_zero_imaginary)
            .collect(),
    }
}

/// One C128 gradient lane, a (real, imaginary) pair of F64 components: lanes add component by
/// component, each sum one F64 rounding.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct WideComplexLane(pub(super) [f64; 2]);

impl AddAssign for WideComplexLane {
    fn add_assign(&mut self, other: Self) {
        self.0[0] += other.0[0];
        self.0[1] += other.0[1];
    }
}

/// The C128 gradient lanes a cotangent in the target's dtype returns to a C128 source: nothing
/// rounds on the way back. A real cotangent (F32 or a half widened exactly, F64 as it is)
/// returns as the real component beside an imaginary component of positive zero; a C64
/// cotangent widens each component exactly, the imaginary one kept. The C128 cotangent is the
/// source's own dtype, which the table never carries.
pub(super) fn cast_back_wide_complex(seed: &Seed) -> Vec<WideComplexLane> {
    match seed {
        Seed::C128(pairs) => pairs.iter().map(|&pair| WideComplexLane(pair)).collect(),
        Seed::C64(pairs) => pairs
            .iter()
            .map(|&[real, imaginary]| WideComplexLane([f64::from(real), f64::from(imaginary)]))
            .collect(),
        _ => cast_back_wide(seed)
            .into_iter()
            .map(|real| WideComplexLane([real, 0.0]))
            .collect(),
    }
}

/// The F32 gradient lanes a cotangent in the target's dtype returns, one per logical element.
pub(super) fn cast_back(seed: &Seed) -> Vec<f32> {
    match seed {
        Seed::F32(values) => values.clone(),
        Seed::F64(values) => values.iter().map(|&value| value as f32).collect(),
        Seed::F16(bits) => bits
            .iter()
            .map(|&pattern| BINARY16.decode(pattern))
            .collect(),
        Seed::Bf16(bits) => bits
            .iter()
            .map(|&pattern| BFLOAT16.decode(pattern))
            .collect(),
        Seed::C64(pairs) => pairs.iter().map(|&[real, _]| real).collect(),
        Seed::C128(pairs) => pairs.iter().map(|&[real, _]| real as f32).collect(),
    }
}

/// The F64 gradient lanes a cotangent in the target's dtype returns to an F64 source: every
/// narrower cotangent widens exactly, a complex one returns its real part, an F64 one (a C128
/// result's real part) is itself.
pub(super) fn cast_back_wide(seed: &Seed) -> Vec<f64> {
    match seed {
        Seed::F32(values) => values.iter().map(|&value| f64::from(value)).collect(),
        Seed::F64(values) => values.clone(),
        Seed::F16(_) | Seed::Bf16(_) | Seed::C64(_) => {
            cast_back(seed).into_iter().map(f64::from).collect()
        }
        Seed::C128(pairs) => pairs.iter().map(|&[real, _]| real).collect(),
    }
}

/// Row-major flat index into `shape` of `coordinates`.
fn flat(shape: &[usize], coordinates: &[usize]) -> usize {
    shape
        .iter()
        .zip(coordinates)
        .fold(0, |index, (&extent, &coordinate)| {
            index * extent + coordinate
        })
}

/// Every coordinate of `shape` in row-major order.
fn coordinates(shape: &[usize]) -> Vec<Vec<usize>> {
    let count: usize = shape.iter().product();
    (0..count)
        .map(|mut index| {
            let mut at = vec![0; shape.len()];
            for axis in (0..shape.len()).rev() {
                at[axis] = index % shape[axis];
                index /= shape[axis];
            }
            at
        })
        .collect()
}

/// The gradient of the source leaf: the logical `lanes` scattered through the view onto the
/// storage elements. The leaf holds zero outside an offset view, a broadcast element sums its
/// copies in the lane type (exact for the dyadic seeds the table uses on an expanded view) and
/// a transposed view stores the transpose.
pub(super) fn leaf_gradient<T: Copy + Default + AddAssign>(
    source: &Source,
    lanes: &[T],
) -> (Vec<usize>, Vec<T>) {
    let shape = &source.shape;

    match &source.view {
        View::Identity => (shape.clone(), lanes.to_vec()),
        View::Offset(pad) => {
            let mut leaf = vec![T::default(); *pad];
            leaf.extend_from_slice(lanes);

            (vec![shape[0] + pad], leaf)
        }
        View::Transposed => {
            let stored = vec![shape[1], shape[0]];
            let mut leaf = vec![T::default(); lanes.len()];
            for (lane, at) in lanes.iter().zip(coordinates(shape)) {
                leaf[flat(&stored, &[at[1], at[0]])] = *lane;
            }

            (stored, leaf)
        }
        View::Expanded(target) => {
            let lead = target.len() - shape.len();
            let mut leaf = vec![T::default(); shape.iter().product()];
            for (lane, at) in lanes.iter().zip(coordinates(target)) {
                let own: Vec<usize> = (0..shape.len())
                    .map(|axis| if shape[axis] == 1 { 0 } else { at[lead + axis] })
                    .collect();
                leaf[flat(shape, &own)] += *lane;
            }

            (shape.clone(), leaf)
        }
    }
}

/// What a cast of `source` to the Bool or integer `target` does: the forward conversion error
/// the mode prescribes for the lowest rejected element, otherwise a refused backward pass
/// (the result is not differentiable). The exact-integer matrix oracle decides the conversion.
pub(super) fn detached(source: &Source, target: &str, mode: Mode) -> Expected {
    let raw = source.raw_bytes();

    match convert_all(
        numeric_or_half(source.dtype.name()),
        numeric_or_half(target),
        mode,
        &raw,
    ) {
        Ok(_) => Expected::Refused(ErrorKind::Gradient),
        Err(_) => Expected::Refused(ErrorKind::Execution),
    }
}
