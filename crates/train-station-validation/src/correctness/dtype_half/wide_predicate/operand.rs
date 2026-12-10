//! Operands of the wide predicate rows: logical values plus the storage layout that holds them.

use super::{Element, Predicate};
use crate::correctness::dtype_half::{decode, encode};
use crate::{FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Layout {
    Dense,
    /// A one-dimensional slice one element into its base.
    Offset,
    /// A rank-two transpose of a base stored with the axes swapped.
    Transposed,
    /// A single row broadcast to several rows by a zero stride.
    Expanded,
}

/// One operand: the logical values in row-major order, and how storage holds them.
#[derive(Clone, Debug)]
pub(super) struct Operand {
    pub(super) dtype: &'static str,
    pub(super) shape: Vec<usize>,
    values: Values,
    layout: Layout,
}

#[derive(Clone, Debug)]
enum Values {
    Rounded(Vec<Element>),
    HalfBits(Vec<u16>),
}

impl Operand {
    pub(super) fn new(
        dtype: &'static str,
        shape: &[usize],
        values: Vec<Element>,
        layout: Layout,
    ) -> Self {
        Self {
            dtype,
            shape: shape.to_vec(),
            values: Values::Rounded(values),
            layout,
        }
    }

    pub(super) fn half_bits(
        dtype: &'static str,
        shape: &[usize],
        bits: Vec<u16>,
        layout: Layout,
    ) -> Self {
        Self {
            dtype,
            shape: shape.to_vec(),
            values: Values::HalfBits(bits),
            layout,
        }
    }

    const fn width(&self) -> usize {
        match self.dtype.as_bytes() {
            b"f16" | b"bf16" => 2,
            b"c64" | b"f64" => 8,
            _ => 16,
        }
    }

    /// A stored component rounded to the dtype, as a double.
    fn rounded(&self, value: f64) -> f64 {
        match self.dtype {
            "f16" => decode(encode(value, false), false),
            "bf16" => decode(encode(value, true), true),
            "c64" => f64::from(value as f32),
            _ => value,
        }
    }

    /// The logical values as the predicate reads them.
    pub(super) fn read(&self) -> Vec<Element> {
        match &self.values {
            Values::Rounded(values) => values
                .iter()
                .map(|&(real, imaginary)| (self.rounded(real), self.rounded(imaginary)))
                .collect(),
            Values::HalfBits(bits) => bits
                .iter()
                .map(|&bits| (decode(bits, self.dtype == "bf16"), 0.0))
                .collect(),
        }
    }

    /// Raw fixtures use exponent/fraction fields independently of half conversion code.
    pub(super) fn classify(&self, predicate: Predicate) -> Vec<u8> {
        if let Values::HalfBits(bits) = &self.values {
            let (exponent, fraction) = if self.dtype == "f16" {
                (0x7c00, 0x03ff)
            } else {
                (0x7f80, 0x007f)
            };

            return bits
                .iter()
                .map(|&bits| {
                    let special = bits & exponent == exponent;
                    u8::from(match predicate {
                        Predicate::IsNan => special && bits & fraction != 0,
                        Predicate::IsInf => special && bits & fraction == 0,
                        Predicate::IsFinite => !special,
                        Predicate::Eq | Predicate::Ne => unreachable!("classification fixture"),
                    })
                })
                .collect();
        }

        self.read()
            .into_iter()
            .map(|element| u8::from(predicate.holds(element, element)))
            .collect()
    }

    fn element_bytes(&self, index: usize) -> Vec<u8> {
        let (real, imaginary) = match &self.values {
            Values::HalfBits(bits) => return bits[index].to_le_bytes().to_vec(),
            Values::Rounded(values) => values[index],
        };

        match self.dtype {
            "f16" | "bf16" => encode(real, self.dtype == "bf16").to_le_bytes().to_vec(),
            "f64" => real.to_le_bytes().to_vec(),
            "c64" => [real as f32, imaginary as f32]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
            _ => [real, imaginary]
                .into_iter()
                .flat_map(f64::to_le_bytes)
                .collect(),
        }
    }

    /// The base storage and the tensor view of this operand under `name`.
    pub(super) fn tensors(&self, name: &str) -> (StorageBase, FixtureTensor) {
        let width = self.width();
        let stride = width as isize;
        let bytes_of = |indices: std::ops::Range<usize>| -> Vec<u8> {
            indices
                .flat_map(|index| self.element_bytes(index))
                .collect()
        };
        let count = self.shape.iter().product::<usize>();
        let columns = self.shape.last().copied().unwrap_or(1);
        let rows = self.shape.first().copied().unwrap_or(1);

        let (base_shape, bytes, strides, offset, recipe) = match self.layout {
            Layout::Dense => {
                let mut strides = vec![stride; self.shape.len()];
                for axis in (0..self.shape.len().saturating_sub(1)).rev() {
                    strides[axis] = strides[axis + 1] * self.shape[axis + 1] as isize;
                }
                (
                    self.shape.clone(),
                    bytes_of(0..count),
                    strides,
                    0,
                    ViewRecipe::Identity,
                )
            }
            Layout::Offset => {
                let mut bytes = vec![0x55; width];
                bytes.extend(bytes_of(0..count));
                (
                    vec![count + 1],
                    bytes,
                    vec![stride],
                    width,
                    ViewRecipe::Slice {
                        dim: 0,
                        start: 1,
                        end: count + 1,
                    },
                )
            }
            Layout::Transposed => {
                let stored: Vec<u8> = (0..rows * columns)
                    .flat_map(|index| self.element_bytes((index % rows) * columns + index / rows))
                    .collect();
                (
                    vec![columns, rows],
                    stored,
                    vec![stride, rows as isize * stride],
                    0,
                    ViewRecipe::Transpose { dim0: 0, dim1: 1 },
                )
            }
            Layout::Expanded => (
                vec![1, columns],
                bytes_of(0..columns),
                vec![0, stride],
                0,
                ViewRecipe::Expand {
                    shape: self.shape.clone(),
                },
            ),
        };

        (
            StorageBase::typed(name, self.dtype, (base_shape, bytes)),
            FixtureTensor::new(
                name,
                TensorLayout {
                    shape: self.shape.clone(),
                    byte_strides: strides,
                    byte_offset: offset,
                },
                TensorIdentity {
                    base_id: name.to_string(),
                    leaf_id: None,
                    view_recipe: recipe,
                },
            ),
        )
    }
}
