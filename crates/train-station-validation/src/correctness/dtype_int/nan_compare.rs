//! The NaN-tolerant comparison of a float or complex result.
//!
//! The sign and payload of a NaN are no part of a conversion's contract, so two results agree
//! when every element is bit-equal or its NaN components are NaN on both sides. A complex
//! element compares component by component: a NaN real part never excuses a different imaginary
//! part. `Scenario::float_width` names one float width and cannot express a bfloat16 or a
//! complex element; this comparison takes the float format and whether elements are pairs.
//! The shipped integer-matrix rows compare through it.

use crate::correctness::oracle::int_cast::FloatFormat;

/// How the elements of a result hold floats.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::correctness) struct Floats {
    pub format: FloatFormat,
    /// Each element is a real and an imaginary float.
    pub complex: bool,
}

impl Floats {
    /// The real elements of `width` bytes: F32 for 4 and F64 for 8, or `None` for a result that
    /// is no float and compares byte for byte.
    #[inline]
    pub(in crate::correctness) const fn real_of_width(width: usize) -> Option<Self> {
        let format = match width {
            4 => FloatFormat {
                precision: 24,
                exponent_bits: 8,
            },
            8 => FloatFormat {
                precision: 53,
                exponent_bits: 11,
            },
            _ => return None,
        };

        Some(Self {
            format,
            complex: false,
        })
    }

    /// Bytes of one float.
    #[inline]
    pub(super) const fn component_width(self) -> usize {
        ((self.format.precision + self.format.exponent_bits) as usize).div_ceil(8)
    }

    /// Bytes of one element.
    #[inline]
    pub(in crate::correctness) const fn width(self) -> usize {
        self.component_width() * if self.complex { 2 } else { 1 }
    }

    /// Whether a float of `component_width` bytes is a NaN: exponent all ones, fraction nonzero.
    fn is_nan(self, component: &[u8]) -> bool {
        let bits = component
            .iter()
            .rev()
            .fold(0u64, |acc, byte| (acc << 8) | u64::from(*byte));
        let fraction_bits = self.format.precision - 1;
        let exponent = (bits >> fraction_bits) & ((1 << self.format.exponent_bits) - 1);

        exponent == (1 << self.format.exponent_bits) - 1 && bits & ((1 << fraction_bits) - 1) != 0
    }

    /// Whether two elements agree: equal bytes, or each component equal or NaN on both sides.
    pub(super) fn element_agrees(self, ours: &[u8], theirs: &[u8]) -> bool {
        ours.chunks_exact(self.component_width())
            .zip(theirs.chunks_exact(self.component_width()))
            .all(|(ours_component, theirs_component)| {
                ours_component == theirs_component
                    || (self.is_nan(ours_component) && self.is_nan(theirs_component))
            })
    }

    /// The index of the first element at which the two outputs differ, or `None` when they
    /// agree. Outputs of different lengths differ at the shorter length.
    pub(in crate::correctness) fn first_disagreement(
        self,
        ours: &[u8],
        theirs: &[u8],
    ) -> Option<usize> {
        let width = self.width();
        if ours.len() != theirs.len() {
            return Some(ours.len().min(theirs.len()) / width);
        }

        ours.chunks_exact(width)
            .zip(theirs.chunks_exact(width))
            .position(|(ours_element, theirs_element)| {
                !self.element_agrees(ours_element, theirs_element)
            })
    }
}

#[cfg(test)]
mod tests;
