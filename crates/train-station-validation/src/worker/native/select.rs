//! Native descriptors for the timed selection and scatter operations: an F32
//! target or source of ones, the frozen I64 index or Bool mask, and a scatter's F32
//! source of ones, built from the same leaf functions the candidate worker uses.

use std::mem::size_of;

use super::super::TimingPattern;
use super::super::ffi::{ABI_VERSION, DTYPE_BOOL, DTYPE_F32, DTYPE_I64, TensorDescriptor};
use super::super::select_leaves::{Leaf, index_at, indexed_extent, mask_at, operand_shapes};
use super::{OwnedInputs, ShapePair, shape_dims};
use crate::ValidationError;

/// Descriptors for the `(operation, attributes)` request under a selection
/// `(pattern, tracking)` mode. Bit `n` of `tracking` requests a gradient for operand
/// `n` when it is F32; the index or mask never has one.
pub(in crate::worker) fn owned_selected(
    pair: &ShapePair,
    request: (&str, &[u8]),
    mode: (TimingPattern, u8),
) -> Result<OwnedInputs, ValidationError> {
    let (operation, attributes) = request;
    let (pattern, tracking) = mode;

    let leaves = pattern
        .select_leaves(operation)
        .ok_or_else(|| ValidationError::process("selection pattern needs a selection operation"))?;

    if pair.right.0 == 0 {
        return Err(ValidationError::process(
            "selection timing needs an index or mask operand",
        ));
    }

    let mut shapes = Vec::new();
    let mut strides = Vec::new();
    let mut bytes = Vec::new();
    let operand_list = operand_shapes(operation, pair.left, pair.right);

    for (operand, (&leaf, (rank, dims))) in leaves.iter().zip(operand_list).enumerate() {
        let shape = shape_dims(rank, dims);
        let count = shape.iter().map(|dim| *dim as usize).product::<usize>();
        let width = leaf.width() as i64;

        let mut row = vec![0i64; shape.len()];
        let mut acc = width;
        for axis in (0..shape.len()).rev() {
            row[axis] = acc;
            acc *= i64::from(shape[axis]);
        }

        if operand == 0 && pattern.source_transposed() {
            if shape.len() != 2 || shape[0] != shape[1] {
                return Err(ValidationError::process(
                    "transposed timing requires square rank-two inputs",
                ));
            }
            row.swap(0, 1);
        }

        let data = match leaf {
            Leaf::F32 => 1.0f32.to_le_bytes().repeat(count),
            Leaf::Bool => (0..count)
                .map(|position| mask_at(position, pattern.mask_percent()))
                .collect(),
            Leaf::I64 => {
                let extent = indexed_extent(attributes, pair.left.0, pair.left.1)
                    .filter(|extent| *extent <= 1 << 24)
                    .ok_or_else(|| {
                        ValidationError::process("selection timing needs an exact axis extent")
                    })?;
                (0..count)
                    .flat_map(|position| index_at(position, extent).to_le_bytes())
                    .collect()
            }
        };

        shapes.push(shape.into_iter().map(i64::from).collect::<Vec<_>>());
        strides.push(row);
        bytes.push(data);
    }

    let dtype_of = |operand: usize| match leaves[operand] {
        Leaf::F32 => DTYPE_F32,
        Leaf::Bool => DTYPE_BOOL,
        Leaf::I64 => DTYPE_I64,
    };

    let mut descriptors = Vec::new();
    for index in 0..shapes.len() {
        let tracked = leaves[index] == Leaf::F32 && tracking & (1 << index) != 0;
        descriptors.push(TensorDescriptor {
            abi_version: ABI_VERSION,
            struct_size: size_of::<TensorDescriptor>() as u32,
            dtype: dtype_of(index),
            rank: shapes[index].len() as u32,
            shape: shapes[index].as_ptr(),
            byte_strides: strides[index].as_ptr(),
            byte_offset: 0,
            storage: bytes[index].as_ptr(),
            storage_bytes: bytes[index].len() as u64,
            requires_grad: u32::from(tracked),
            storage_key: (index as u32).saturating_add(1),
            leaf_key: if tracked {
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
