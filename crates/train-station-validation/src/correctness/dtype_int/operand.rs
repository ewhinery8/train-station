//! Integer, Bool and float fixture operands as raw logical bytes with the view shapes the
//! integer matrix needs. The bytes are the exact encodings the library reads, so the oracle
//! and the candidate start from the same bits.

use crate::correctness::dtype_int::values::SENTINEL;
use crate::correctness::operand_view::Read;
use crate::correctness::oracle::int_cast_f16::numeric_or_half;
use crate::{Fixture, FixtureTensor, StorageBase, ValidationError};

/// One operand: its dtype, logical elements and how it is viewed.
#[derive(Clone, Debug, PartialEq)]
pub(in crate::correctness) struct Operand {
    name: String,
    dtype: &'static str,
    width: usize,
    shape: Vec<usize>,
    /// Logical row-major element bytes of the view's source shape.
    raw: Vec<u8>,
    read: Read,
}

impl Operand {
    /// An operand of manifest dtype `dtype` whose logical elements are `elements` (each exactly
    /// the dtype's width) laid out row-major in `shape`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(name: &str, dtype: &str, shape: &[usize], elements: &[Vec<u8>]) -> Self {
        let entry = numeric_or_half(dtype);
        let width = entry.width();

        assert_eq!(elements.len(), shape.iter().product::<usize>(), "{name}");
        assert!(
            elements.iter().all(|element| element.len() == width),
            "{name}"
        );

        Self {
            name: name.to_string(),
            dtype: entry.name,
            width,
            shape: shape.to_vec(),
            raw: elements.concat(),
            read: Read::Identity,
        }
    }

    /// An operand of manifest dtype `dtype` from its row-major element bytes.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn raw(name: &str, dtype: &str, shape: &[usize], raw: Vec<u8>) -> Self {
        let entry = numeric_or_half(dtype);
        assert_eq!(
            raw.len(),
            shape.iter().product::<usize>() * entry.width(),
            "{name}"
        );

        Self {
            name: name.to_string(),
            dtype: entry.name,
            width: entry.width(),
            shape: shape.to_vec(),
            raw,
            read: Read::Identity,
        }
    }

    /// An I64 operand.
    pub(super) fn indices(name: &str, shape: &[usize], values: &[i64]) -> Self {
        let elements: Vec<Vec<u8>> = values
            .iter()
            .map(|value| value.to_le_bytes().to_vec())
            .collect();
        Self::new(name, "i64", shape, &elements)
    }

    /// A Bool operand from truth flags.
    pub(super) fn flags(name: &str, shape: &[usize], values: &[bool]) -> Self {
        let elements: Vec<Vec<u8>> = values.iter().map(|value| vec![u8::from(*value)]).collect();
        Self::new(name, "bool", shape, &elements)
    }

    /// Read the 2-D logical values through the transpose of a `[cols, rows]` storage.
    pub(super) fn transposed(mut self) -> Self {
        assert_eq!(self.shape.len(), 2);
        self.read = Read::Transposed;
        self
    }

    /// Read the 1-D logical values from `pad` elements into the storage.
    pub(super) fn offset(mut self, pad: usize) -> Self {
        assert_eq!(self.shape.len(), 1);
        self.read = Read::Offset(pad);
        self
    }

    /// Store the values at `self.shape` and view them expanded to `target`.
    pub(super) fn expanded(mut self, target: &[usize]) -> Self {
        self.read = Read::Expanded(target.to_vec());
        self
    }

    pub(super) fn dtype(&self) -> &'static str {
        self.dtype
    }

    /// Logical shape of the view.
    pub(super) fn view_shape(&self) -> Vec<usize> {
        self.read.view_shape(&self.shape)
    }

    /// Logical elements of the view in row-major order.
    pub(super) fn logical(&self) -> Vec<Vec<u8>> {
        let elements: Vec<&[u8]> = self.raw.chunks_exact(self.width).collect();
        self.read
            .logical(&self.shape, &elements)
            .into_iter()
            .map(<[u8]>::to_vec)
            .collect()
    }

    fn base_bytes(&self) -> Vec<u8> {
        let sentinel = if self.dtype == "bool" { 1 } else { SENTINEL };
        let filler = vec![sentinel; self.width];
        let elements: Vec<&[u8]> = self.raw.chunks_exact(self.width).collect();

        self.read
            .arranged((&self.shape, &elements), &filler)
            .concat()
    }

    fn storage(&self) -> StorageBase {
        StorageBase::typed(
            &self.name,
            self.dtype,
            (self.read.base_shape(&self.shape), self.base_bytes()),
        )
    }

    fn tensor(&self) -> FixtureTensor {
        self.read
            .tensor((&self.shape, self.width), (&self.name, &self.name, None))
    }
}

/// Assemble the fixture (every operand owns its storage).
pub(super) fn fixture(operands: &[Operand]) -> Result<Fixture, ValidationError> {
    Ok(Fixture::new(
        operands.iter().map(Operand::storage).collect(),
        operands.iter().map(Operand::tensor).collect(),
    ))
}

#[cfg(test)]
mod tests;
