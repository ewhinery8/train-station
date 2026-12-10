//! The F16, BF16, F32, F64, C64 or C128 source operand and the cotangent of a typed cast-gradient scenario, with their
//! wire encodings. The source is the one tracked leaf of the fixture; the cotangent is carried
//! in the result's own element type: four bytes for an F32 result, eight for an F64 result,
//! four for a half (its F32 widening, which the candidate casts back to the half and which is
//! exact for every half pattern), a real and imaginary pair of F32 or F64 for a complex result.
use crate::ValidationError;
use crate::correctness::cast_gradient_typed::oracle::{BFLOAT16, BINARY16};
use crate::correctness::dtype_f64::{Operand, fixture};
use crate::worker::EncodedTensor;
use crate::{Fixture, ValidationErrorKind};

/// How the source tensor reads its storage.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) enum View {
    Identity,
    /// The storage holds this many leading elements the view skips (a one-dimensional slice).
    Offset(usize),
    /// The storage is the transpose of the logical `[rows, cols]` shape.
    Transposed,
    /// The logical shape broadcasts the storage shape to this one.
    Expanded(&'static [usize]),
}

/// The floating-point or complex dtype of the tracked source leaf.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum SourceDtype {
    F16,
    Bf16,
    F32,
    F64,
    C64,
    C128,
}

impl SourceDtype {
    /// The manifest name of the dtype.
    #[inline]
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::C64 => "c64",
            Self::C128 => "c128",
        }
    }

    /// The element width in bytes.
    #[inline]
    pub(crate) const fn width(self) -> usize {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::F32 => 4,
            Self::F64 | Self::C64 => 8,
            Self::C128 => 16,
        }
    }

    /// The number of 64-bit words that hold one element: a C128 element is a real and an
    /// imaginary word, every other dtype one.
    #[inline]
    pub(crate) const fn words(self) -> usize {
        match self {
            Self::C128 => 2,
            _ => 1,
        }
    }

    /// The bytes of one word.
    #[inline]
    pub(crate) const fn word_width(self) -> usize {
        self.width() / self.words()
    }
}

/// The source: its dtype, its logical shape, its view and the exact bit pattern of every
/// logical element (an F16, BF16 or F32 pattern fills the low 16 or 32 bits of its word; a C64
/// element holds its real component's F32 pattern in the low 32 bits and its imaginary one's in
/// the high 32, the order the leaf stores them; a C128 element holds two words, the real
/// component's F64 pattern, then the imaginary one's).
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) struct Source {
    pub(super) dtype: SourceDtype,
    pub(super) shape: Vec<usize>,
    pub(super) view: View,
    pub(super) bits: Vec<u64>,
}

impl Source {
    /// An F16 source holding exactly these binary16 patterns.
    pub(super) fn f16(shape: &[usize], view: View, bits: &[u16]) -> Self {
        Self {
            dtype: SourceDtype::F16,
            shape: shape.to_vec(),
            view,
            bits: bits.iter().map(|&word| u64::from(word)).collect(),
        }
    }

    /// A BF16 source holding exactly these bfloat16 patterns.
    pub(super) fn bf16(shape: &[usize], view: View, bits: &[u16]) -> Self {
        Self {
            dtype: SourceDtype::Bf16,
            shape: shape.to_vec(),
            view,
            bits: bits.iter().map(|&word| u64::from(word)).collect(),
        }
    }

    /// An F32 source holding exactly these bit patterns.
    pub(super) fn f32(shape: &[usize], view: View, bits: &[u32]) -> Self {
        Self {
            dtype: SourceDtype::F32,
            shape: shape.to_vec(),
            view,
            bits: bits.iter().map(|&word| u64::from(word)).collect(),
        }
    }

    /// An F64 source holding exactly these bit patterns.
    pub(super) fn f64(shape: &[usize], view: View, bits: &[u64]) -> Self {
        Self {
            dtype: SourceDtype::F64,
            shape: shape.to_vec(),
            view,
            bits: bits.to_vec(),
        }
    }

    /// A C64 source holding exactly these (real, imaginary) F32 components.
    pub(super) fn c64(shape: &[usize], view: View, pairs: &[[f32; 2]]) -> Self {
        Self {
            dtype: SourceDtype::C64,
            shape: shape.to_vec(),
            view,
            bits: pairs
                .iter()
                .map(|&[real, imaginary]| {
                    u64::from(real.to_bits()) | (u64::from(imaginary.to_bits()) << 32)
                })
                .collect(),
        }
    }

    /// A C128 source holding exactly these (real, imaginary) F64 components.
    pub(super) fn c128(shape: &[usize], view: View, pairs: &[[f64; 2]]) -> Self {
        Self {
            dtype: SourceDtype::C128,
            shape: shape.to_vec(),
            view,
            bits: pairs
                .iter()
                .flat_map(|&[real, imaginary]| [real.to_bits(), imaginary.to_bits()])
                .collect(),
        }
    }

    /// The number of elements of the source's storage.
    fn elements(&self) -> usize {
        self.bits.len() / self.dtype.words()
    }

    /// The F64 component patterns of a C128 element: the real one, then the imaginary one.
    fn wide_components(&self, index: usize) -> [u64; 2] {
        [self.bits[2 * index], self.bits[2 * index + 1]]
    }

    /// The F32 components of a C64 element: the real one, then the imaginary one.
    fn components(&self, index: usize) -> [u32; 2] {
        let word = self.bits[index];

        [word as u32, (word >> 32) as u32]
    }

    /// Element `index` as an F64 value (a half or F32 element widens exactly, a complex element
    /// by its real component).
    fn value(&self, index: usize) -> f64 {
        match self.dtype {
            SourceDtype::F16 => f64::from(BINARY16.decode(self.bits[index] as u16)),
            SourceDtype::Bf16 => f64::from(BFLOAT16.decode(self.bits[index] as u16)),
            SourceDtype::F32 => f64::from(f32::from_bits(self.bits[index] as u32)),
            SourceDtype::F64 => f64::from_bits(self.bits[index]),
            SourceDtype::C64 => f64::from(f32::from_bits(self.components(index)[0])),
            SourceDtype::C128 => f64::from_bits(self.wide_components(index)[0]),
        }
    }

    /// The little-endian bytes of the elements in the source's own width.
    pub(super) fn raw_bytes(&self) -> Vec<u8> {
        let width = self.dtype.word_width();

        self.bits
            .iter()
            .flat_map(|bits| bits.to_le_bytes()[..width].to_vec())
            .collect()
    }

    /// The shape of the cast result (and of its cotangent): the view's logical shape.
    pub(crate) fn view_shape(&self) -> Vec<usize> {
        match &self.view {
            View::Expanded(target) => target.to_vec(),
            _ => self.shape.clone(),
        }
    }

    /// The number of elements of the cast result.
    pub(crate) fn lanes(&self) -> usize {
        self.view_shape().iter().product()
    }

    /// Every layout other than the identity needs finite elements: its storage is written
    /// through the operand's value path, which keeps no NaN payload. A C64 element is finite
    /// when both of its components are.
    pub(super) fn is_finite(&self) -> bool {
        (0..self.elements()).all(|index| match self.dtype {
            SourceDtype::C128 => self
                .wide_components(index)
                .iter()
                .all(|&bits| f64::from_bits(bits).is_finite()),
            SourceDtype::C64 => self
                .components(index)
                .iter()
                .all(|&bits| f32::from_bits(bits).is_finite()),
            _ => self.value(index).is_finite(),
        })
    }

    /// The fixture of the call: one tracked leaf of the source dtype viewed as declared.
    pub(crate) fn fixture(&self) -> Result<Fixture, ValidationError> {
        let values: Vec<f64> = (0..self.elements())
            .map(|index| self.value(index))
            .collect();
        let base = match (self.dtype, &self.view) {
            (SourceDtype::F16 | SourceDtype::Bf16, _) => {
                let words: Vec<u16> = self.bits.iter().map(|&word| word as u16).collect();
                let dtype = self.dtype.name();
                Operand::half_bits("input", &self.shape, (dtype, &words, values))
            }
            (SourceDtype::F32, View::Identity) => {
                let words: Vec<u32> = self.bits.iter().map(|&word| word as u32).collect();
                Operand::narrow_bits("input", &self.shape, &words)
            }
            (SourceDtype::F32, _) => Operand::narrow("input", &self.shape, values),
            (SourceDtype::F64, _) => Operand::wide("input", &self.shape, values),
            (SourceDtype::C64, _) => {
                let pairs: Vec<[u32; 2]> = (0..self.elements())
                    .map(|index| self.components(index))
                    .collect();
                Operand::complex_bits("input", &self.shape, &pairs)
            }
            (SourceDtype::C128, _) => {
                let pairs: Vec<[u64; 2]> = (0..self.elements())
                    .map(|index| self.wide_components(index))
                    .collect();
                Operand::wide_complex_bits("input", &self.shape, &pairs)
            }
        };

        let operand = match &self.view {
            View::Identity => base,
            View::Offset(pad) => base.offset(*pad),
            View::Transposed => base.transposed(),
            View::Expanded(target) => base.expanded(target),
        };

        fixture(&[operand.tracked()])
    }
}

/// The cotangent of a differentiable result, per element, in the result's element type.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Seed {
    /// The cotangent of an F32 result (an F64 source's directional cast).
    F32(Vec<f32>),
    F64(Vec<f64>),
    /// IEEE binary16 patterns.
    F16(Vec<u16>),
    /// bfloat16 patterns.
    Bf16(Vec<u16>),
    /// Real and imaginary components, each exactly an F32.
    C64(Vec<[f32; 2]>),
    C128(Vec<[f64; 2]>),
}

impl Seed {
    /// The manifest name of the dtype the cotangent belongs to.
    pub(crate) const fn target(&self) -> &'static str {
        match self {
            Self::F32(_) => "f32",
            Self::F64(_) => "f64",
            Self::F16(_) => "f16",
            Self::Bf16(_) => "bf16",
            Self::C64(_) => "c64",
            Self::C128(_) => "c128",
        }
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::F64(values) => values.len(),
            Self::F16(bits) | Self::Bf16(bits) => bits.len(),
            Self::C64(pairs) => pairs.len(),
            Self::C128(pairs) => pairs.len(),
        }
    }

    /// The little-endian bytes the seed travels as.
    pub(crate) fn wire_bytes(&self) -> Vec<u8> {
        match self {
            Self::F32(values) => values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
            Self::F64(values) => values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
            Self::F16(bits) => bits
                .iter()
                .flat_map(|&pattern| BINARY16.decode(pattern).to_le_bytes())
                .collect(),
            Self::Bf16(bits) => bits
                .iter()
                .flat_map(|&pattern| BFLOAT16.decode(pattern).to_le_bytes())
                .collect(),
            Self::C64(pairs) => pairs
                .iter()
                .flat_map(|pair| pair.iter().flat_map(|part| part.to_le_bytes()))
                .collect(),
            Self::C128(pairs) => pairs
                .iter()
                .flat_map(|pair| pair.iter().flat_map(|part| part.to_le_bytes()))
                .collect(),
        }
    }

    /// The seed as the worker request carries it, in the shape of the result.
    pub(crate) fn encoded(&self, shape: &[usize]) -> EncodedTensor {
        EncodedTensor::new(
            shape.iter().map(|&extent| extent as u64).collect(),
            self.wire_bytes(),
        )
    }
}

/// The element width in bytes of a differentiable target's result, `None` for another dtype.
pub(crate) fn result_width(target: &str) -> Option<usize> {
    match target {
        "f16" | "bf16" => Some(2),
        "f32" => Some(4),
        "f64" | "c64" => Some(8),
        "c128" => Some(16),
        _ => None,
    }
}

pub(super) fn setup(message: impl Into<String>) -> ValidationError {
    ValidationError::new(ValidationErrorKind::Setup, message)
}
