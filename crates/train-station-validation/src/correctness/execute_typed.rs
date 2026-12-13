//! Dtypes and exact integers of a fixture, beside the F32 logical form the oracle reads.
//!
//! The logical form widens an I64 index to `f32`, which is exact only below
//! `2^24`. Selection oracles read the integers from this channel instead, walked
//! through each tensor's own strides and offset so a transposed or reversed index
//! gives the order the operation sees.

use crate::correctness::oracle::TypedInputs;
use crate::{Fixture, FixtureTensor, StorageBase, ValidationError};

/// Dtype per input and the exact values of every I64 input.
pub(super) fn typed_inputs(fixture: &Fixture) -> Result<TypedInputs, ValidationError> {
    let mut typed = TypedInputs::default();

    for tensor in fixture.tensors() {
        let base = fixture
            .bases()
            .iter()
            .find(|base| base.id() == tensor.base_id())
            .ok_or_else(|| ValidationError::setup("fixture tensor base missing"))?;
        typed.dtypes.push(match base.dtype() {
            "bool" => "bool",
            "i64" => "i64",
            _ => "f32",
        });
        typed.exact_i64.push(if base.dtype() == "i64" {
            Some(integers(base, tensor)?)
        } else {
            None
        });
    }

    Ok(typed)
}

/// The I64 elements of `tensor` in row-major logical order.
fn integers(base: &StorageBase, tensor: &FixtureTensor) -> Result<Vec<i64>, ValidationError> {
    let shape = tensor.shape();
    let count: usize = shape.iter().product();
    let mut values = Vec::with_capacity(count);
    let mut coords = vec![0usize; shape.len()];

    for _ in 0..count {
        let mut at = tensor.byte_offset() as isize;
        for (&coord, &stride) in coords.iter().zip(tensor.byte_strides()) {
            at += coord as isize * stride;
        }
        let word = usize::try_from(at)
            .ok()
            .and_then(|at| base.bytes().get(at..at + 8))
            .ok_or_else(|| ValidationError::setup("i64 fixture element is outside its storage"))?;
        values.push(i64::from_le_bytes(
            word.try_into()
                .map_err(|_| ValidationError::setup("i64 width"))?,
        ));

        for axis in (0..shape.len()).rev() {
            coords[axis] += 1;
            if coords[axis] < shape[axis] {
                break;
            }
            coords[axis] = 0;
        }
    }

    Ok(values)
}

#[cfg(test)]
mod tests;
