//! Native descriptors for uniform one-valued timing leaves of every dtype.

use std::mem::size_of;

use super::super::ffi::{ABI_VERSION, DTYPE_BOOL, DTYPE_F32, DTYPE_F64, TensorDescriptor};
use super::{OwnedInputs, ShapePair, shape_dims};
use crate::ValidationError;

#[cfg(test)]
pub(in crate::worker) fn owned_ones(
    pair: &ShapePair,
    config: (bool, u8, bool),
) -> Result<OwnedInputs, ValidationError> {
    owned_ones_of(pair, config, false)
}

/// As [`owned_ones`], with F64 ones when `wide` (the F64 matrix times F64 operands).
pub(in crate::worker) fn owned_ones_of(
    pair: &ShapePair,
    config: (bool, u8, bool),
    wide: bool,
) -> Result<OwnedInputs, ValidationError> {
    let (boolean, tracking, transposed) = config;
    let (dtype, one): (u32, &[u8]) = if boolean {
        (DTYPE_BOOL, &[1])
    } else if wide {
        (DTYPE_F64, &1.0f64.to_le_bytes())
    } else {
        (DTYPE_F32, &[0, 0, 0x80, 0x3f])
    };

    owned_encoded(pair, (tracking, transposed), (dtype, one))
}

/// I32 leaves matching the integer timing rows, built outside the timed scope.
pub(in crate::worker) fn owned_integer_inputs(
    pair: &ShapePair,
    transposed: bool,
) -> Result<OwnedInputs, ValidationError> {
    let mut owned = owned_encoded(
        pair,
        (0, transposed),
        (crate::worker::ffi::DTYPE_I32, &1i32.to_le_bytes()),
    )?;
    for (operand_index, bytes) in owned._bytes.iter_mut().enumerate() {
        for (index, value) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *value = crate::worker::timed_values::integer_input_value(operand_index, index)
                .to_le_bytes();
        }
    }

    Ok(owned)
}

pub(in crate::worker) fn owned_half_inputs(
    pair: &ShapePair,
    config: (u8, bool),
    brain: bool,
) -> Result<OwnedInputs, ValidationError> {
    let encoding: (u32, &[u8]) = if brain {
        (crate::worker::ffi::DTYPE_BF16, &[0x80, 0x3f])
    } else {
        (crate::worker::ffi::DTYPE_F16, &[0, 0x3c])
    };
    owned_encoded(pair, config, encoding)
}

pub(in crate::worker) fn owned_complex_inputs(
    pair: &ShapePair,
    config: (u8, bool),
    narrow: bool,
) -> Result<OwnedInputs, ValidationError> {
    if narrow {
        let mut one = [0; 8];
        one[..4].copy_from_slice(&1.0f32.to_le_bytes());
        one[4..].copy_from_slice(&0.125f32.to_le_bytes());
        owned_encoded(pair, config, (crate::worker::ffi::DTYPE_C64, &one))
    } else {
        let mut one = [0; 16];
        one[..8].copy_from_slice(&1.0f64.to_le_bytes());
        one[8..].copy_from_slice(&0.125f64.to_le_bytes());
        owned_encoded(pair, config, (crate::worker::ffi::DTYPE_C128, &one))
    }
}

fn owned_encoded(
    pair: &ShapePair,
    config: (u8, bool),
    encoding: (u32, &[u8]),
) -> Result<OwnedInputs, ValidationError> {
    let (tracking, transposed) = config;
    let (dtype, one) = encoding;
    let width = one.len() as i64;
    let mut shapes = Vec::new();
    let mut strides = Vec::new();
    let mut bytes = Vec::new();

    for (rank, dims) in [pair.left, pair.right] {
        if rank == 0 {
            continue;
        }
        let shape = shape_dims(rank, dims);
        let count = shape.iter().map(|dim| *dim as usize).product::<usize>();

        let mut row = vec![0i64; shape.len()];
        let mut acc = width;
        for axis in (0..shape.len()).rev() {
            row[axis] = acc;
            acc *= i64::from(shape[axis]);
        }

        if transposed {
            if shape.len() != 2 || shape[0] != shape[1] {
                return Err(ValidationError::process(
                    "transposed timing requires square rank-two inputs",
                ));
            }
            row.swap(0, 1);
        }

        shapes.push(shape.into_iter().map(i64::from).collect::<Vec<_>>());
        strides.push(row);
        bytes.push(one.repeat(count));
    }

    let mut descriptors = Vec::new();
    for index in 0..shapes.len() {
        descriptors.push(TensorDescriptor {
            abi_version: ABI_VERSION,
            struct_size: size_of::<TensorDescriptor>() as u32,
            dtype,
            rank: shapes[index].len() as u32,
            shape: shapes[index].as_ptr(),
            byte_strides: strides[index].as_ptr(),
            byte_offset: 0,
            storage: bytes[index].as_ptr(),
            storage_bytes: bytes[index].len() as u64,
            requires_grad: u32::from(tracking & (1 << index) != 0),
            storage_key: (index as u32).saturating_add(1),
            leaf_key: if tracking & (1 << index) != 0 {
                (index as u32).saturating_add(1)
            } else {
                0
            },
            view_kind: 0,
            base_rank: shapes[index].len() as u32,
            base_shape: shapes[index].as_ptr(),
        });
    }

    Ok(OwnedInputs {
        _shapes: shapes,
        _strides: strides,
        _bytes: bytes,
        _base_shapes: Vec::new(),
        descriptors,
    })
}
