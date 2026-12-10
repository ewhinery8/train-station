//! F64 and F32 fixture operands with the view shapes the F64 matrix needs.

use crate::correctness::operand_view::Read;
use crate::{Fixture, FixtureTensor, StorageBase, ValidationError};

/// Garbage written into storage the view does not read (it must never reach a result).
const SENTINEL: f64 = 1234.5;
/// The binary16 pattern of 1234.0, the nearest half to the sentinel (same purpose).
const HALF_SENTINEL: u16 = 0x64d2;
/// The bfloat16 pattern of 1232.0, the nearest bfloat16 to the sentinel (same purpose).
const BFLOAT_SENTINEL: u16 = 0x449a;
/// The binary32 pattern of 1234.5 beside a zero imaginary part, the C64 sentinel (same purpose).
const COMPLEX_SENTINEL: [u32; 2] = [0x449a_5000, 0];
/// The binary64 pattern of 1234.5 beside a zero imaginary part, the C128 sentinel (same purpose).
const WIDE_COMPLEX_SENTINEL: [u64; 2] = [0x4093_4a00_0000_0000, 0];

/// One operand: its storage dtype, logical values and how it is viewed.
#[derive(Clone, Debug, PartialEq)]
pub(in crate::correctness) struct Operand {
    name: String,
    base_id: String,
    wide: bool,
    shape: Vec<usize>,
    /// Logical row-major values of the view.
    values: Vec<f64>,
    read: Read,
    tracked: bool,
    /// Exact F32 bit patterns (NaN payloads survive); the values are their widenings.
    raw: Option<Vec<u32>>,
    /// The dtype name and exact 16-bit patterns of a half operand (binary16 or bfloat16: the
    /// values are their widenings).
    half: Option<(&'static str, Vec<u16>)>,
    /// Exact binary32 patterns of the real and imaginary components of a C64 operand (the
    /// values are the real components widened).
    complex: Option<Vec<[u32; 2]>>,
    /// Exact binary64 patterns of the real and imaginary components of a C128 operand (the
    /// values are the real components).
    wide_complex: Option<Vec<[u64; 2]>>,
    /// Exact class-index targets; these operands are never tracked.
    integer: Option<Vec<i64>>,
    /// Exact Byte class-index targets; these operands are never tracked.
    byte: Option<Vec<u8>>,
}

impl Operand {
    /// An F64 operand with the given logical values.
    pub(in crate::correctness) fn wide(name: &str, shape: &[usize], values: Vec<f64>) -> Self {
        Self {
            name: name.to_string(),
            base_id: name.to_string(),
            wide: true,
            shape: shape.to_vec(),
            values,
            read: Read::Identity,
            tracked: false,
            raw: None,
            half: None,
            complex: None,
            wide_complex: None,
            integer: None,
            byte: None,
        }
    }

    /// An untracked Byte class-index operand.
    pub(in crate::correctness) fn byte(name: &str, shape: &[usize], values: Vec<u8>) -> Self {
        Self {
            wide: false,
            byte: Some(values.clone()),
            ..Self::wide(name, shape, values.into_iter().map(f64::from).collect())
        }
    }

    /// An untracked I64 class-index operand.
    pub(in crate::correctness) fn integer(name: &str, shape: &[usize], values: Vec<i64>) -> Self {
        Self {
            wide: false,
            integer: Some(values.clone()),
            ..Self::wide(
                name,
                shape,
                values.into_iter().map(|value| value as f64).collect(),
            )
        }
    }

    /// An F32 operand: every value is rounded to F32 first so the operand is exactly what it says.
    pub(in crate::correctness) fn narrow(name: &str, shape: &[usize], values: Vec<f64>) -> Self {
        let values = values
            .into_iter()
            .map(|value| f64::from(value as f32))
            .collect();
        Self {
            wide: false,
            ..Self::wide(name, shape, values)
        }
    }

    /// An F32 operand holding exactly these bit patterns (identity view only).
    pub(in crate::correctness) fn narrow_bits(name: &str, shape: &[usize], bits: &[u32]) -> Self {
        Self {
            wide: false,
            raw: Some(bits.to_vec()),
            ..Self::wide(
                name,
                shape,
                bits.iter()
                    .map(|word| f64::from(f32::from_bits(*word)))
                    .collect(),
            )
        }
    }

    /// A half operand of dtype `f16` (binary16) or `bf16` (bfloat16) holding exactly these bit
    /// patterns; `decoded` are their values, widened exactly, in the same order (any view
    /// applies to both).
    pub(in crate::correctness) fn half_bits(
        name: &str,
        shape: &[usize],
        (dtype, bits, decoded): (&'static str, &[u16], Vec<f64>),
    ) -> Self {
        Self {
            wide: false,
            half: Some((dtype, bits.to_vec())),
            ..Self::wide(name, shape, decoded)
        }
    }

    /// A C64 operand holding exactly these (real, imaginary) binary32 patterns; any view
    /// applies to both components.
    pub(in crate::correctness) fn complex_bits(
        name: &str,
        shape: &[usize],
        pairs: &[[u32; 2]],
    ) -> Self {
        Self {
            wide: false,
            complex: Some(pairs.to_vec()),
            ..Self::wide(
                name,
                shape,
                pairs
                    .iter()
                    .map(|&[real, _]| f64::from(f32::from_bits(real)))
                    .collect(),
            )
        }
    }

    /// A C128 operand holding exactly these (real, imaginary) binary64 patterns; any view
    /// applies to both components.
    pub(in crate::correctness) fn wide_complex_bits(
        name: &str,
        shape: &[usize],
        pairs: &[[u64; 2]],
    ) -> Self {
        Self {
            wide_complex: Some(pairs.to_vec()),
            ..Self::wide(
                name,
                shape,
                pairs
                    .iter()
                    .map(|&[real, _]| f64::from_bits(real))
                    .collect(),
            )
        }
    }

    pub(in crate::correctness) fn tracked(mut self) -> Self {
        self.tracked = true;
        self
    }

    /// Read the 2-D logical values through the transpose of a `[cols, rows]` storage.
    pub(in crate::correctness) fn transposed(mut self) -> Self {
        debug_assert_eq!(self.shape.len(), 2);
        self.read = Read::Transposed;
        self
    }

    /// Read the logical values through a storage transpose on the named axes.
    pub(in crate::correctness) fn transposed_axes(mut self, first: usize, second: usize) -> Self {
        self.read = Read::TransposedAxes(first, second);
        self
    }

    /// Read the logical values after `pad` filler slices on axis zero.
    pub(in crate::correctness) fn offset(mut self, pad: usize) -> Self {
        debug_assert!(!self.shape.is_empty());
        self.read = Read::Offset(pad);
        self
    }

    /// Store the values at `self.shape` and view them expanded to `target`.
    /// `values` must be the small tensor's own values (not the expanded ones).
    pub(in crate::correctness) fn expanded(mut self, target: &[usize]) -> Self {
        self.read = Read::Expanded(target.to_vec());
        self
    }

    /// A second tensor over the same storage and leaf (the shared-leaf graph shape).
    pub(super) fn alias(&self, name: &str) -> Self {
        Self {
            name: name.to_string(),
            ..self.clone()
        }
    }

    #[cfg(test)]
    pub(super) fn is_wide(&self) -> bool {
        self.wide
    }

    /// The operand as the oracle reads it: logical shape and values, widened exactly.
    pub(super) fn wide_operand(&self) -> crate::correctness::oracle::WideOperand {
        crate::correctness::oracle::WideOperand {
            shape: self.view_shape(),
            values: self.logical_values(),
            wide: self.wide,
        }
    }

    fn width(&self) -> usize {
        if self.wide_complex.is_some() {
            16
        } else if self.half.is_some() {
            2
        } else if self.byte.is_some() {
            1
        } else if self.wide || self.complex.is_some() || self.integer.is_some() {
            8
        } else {
            4
        }
    }

    /// Logical shape of the view.
    pub(in crate::correctness) fn view_shape(&self) -> Vec<usize> {
        self.read.view_shape(&self.shape)
    }

    /// Logical values of the view in row-major order.
    pub(super) fn logical_values(&self) -> Vec<f64> {
        self.read.logical(&self.shape, &self.values)
    }

    /// The logical elements laid out as the storage holds them.
    fn arranged<T: Copy>(&self, logical: &[T], filler: T) -> Vec<T> {
        self.read.arranged((&self.shape, logical), filler)
    }

    fn base_values(&self) -> Vec<f64> {
        self.arranged(&self.values, SENTINEL)
    }

    fn storage(&self) -> StorageBase {
        let mut bytes = Vec::new();
        if let Some(values) = &self.byte {
            bytes.extend(self.arranged(values, 0));
            return StorageBase::typed(
                &self.base_id,
                "u8",
                (self.read.base_shape(&self.shape), bytes),
            );
        }

        if let Some(values) = &self.integer {
            for value in self.arranged(values, 0) {
                bytes.extend_from_slice(&value.to_le_bytes());
            }

            return StorageBase::typed(
                &self.base_id,
                "i64",
                (self.read.base_shape(&self.shape), bytes),
            );
        }

        if let Some((dtype, half)) = &self.half {
            let filler = if *dtype == "bf16" {
                BFLOAT_SENTINEL
            } else {
                HALF_SENTINEL
            };
            for bits in self.arranged(half, filler) {
                bytes.extend_from_slice(&bits.to_le_bytes());
            }

            return StorageBase::typed(
                &self.base_id,
                *dtype,
                (self.read.base_shape(&self.shape), bytes),
            );
        }

        if let Some(complex) = &self.complex {
            for component in self.arranged(complex, COMPLEX_SENTINEL).iter().flatten() {
                bytes.extend_from_slice(&component.to_le_bytes());
            }

            return StorageBase::typed(
                &self.base_id,
                "c64",
                (self.read.base_shape(&self.shape), bytes),
            );
        }

        if let Some(complex) = &self.wide_complex {
            for component in self
                .arranged(complex, WIDE_COMPLEX_SENTINEL)
                .iter()
                .flatten()
            {
                bytes.extend_from_slice(&component.to_le_bytes());
            }

            return StorageBase::typed(
                &self.base_id,
                "c128",
                (self.read.base_shape(&self.shape), bytes),
            );
        }

        if let Some(raw) = &self.raw {
            for bits in raw {
                bytes.extend_from_slice(&bits.to_le_bytes());
            }

            return StorageBase::typed(
                &self.base_id,
                "f32",
                (self.read.base_shape(&self.shape), bytes),
            );
        }

        for value in self.base_values() {
            if self.wide {
                bytes.extend_from_slice(&value.to_le_bytes());
            } else {
                bytes.extend_from_slice(&(value as f32).to_le_bytes());
            }
        }

        StorageBase::typed(
            &self.base_id,
            if self.wide { "f64" } else { "f32" },
            (self.read.base_shape(&self.shape), bytes),
        )
    }

    fn tensor(&self) -> FixtureTensor {
        let leaf_id = self.tracked.then(|| format!("leaf-{}", self.base_id));
        self.read.tensor(
            (&self.shape, self.width()),
            (&self.name, &self.base_id, leaf_id),
        )
    }
}

/// Assemble the fixture; aliases share their storage and leaf.
pub(in crate::correctness) fn fixture(operands: &[Operand]) -> Result<Fixture, ValidationError> {
    let mut bases: Vec<StorageBase> = Vec::new();
    for operand in operands {
        if !bases.iter().any(|base| base.id() == operand.base_id) {
            bases.push(operand.storage());
        }
    }

    Ok(Fixture::new(
        bases,
        operands.iter().map(Operand::tensor).collect(),
    ))
}

#[cfg(test)]
mod tests;
