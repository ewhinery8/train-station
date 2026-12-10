//! Native tensor metadata, seed leases and convolution timing leaves.
use std::mem::size_of;

use super::super::{
    EncodedTensor,
    ffi::{ABI_VERSION, DTYPE_F32, DTYPE_F64, TensorDescriptor},
};
use super::{OwnedInputs, ShapePair, owned_inputs};
use crate::ValidationError;
pub(in crate::worker) fn decode_shape(meta: &[u8]) -> Result<Vec<u64>, ValidationError> {
    if meta.len() < 8 {
        return Err(ValidationError::process("metadata too small"));
    }

    let rank = u32::from_le_bytes(meta[4..8].try_into().expect("rank")) as usize;
    let mut shape = Vec::with_capacity(rank);
    let mut offset = 8;
    for _ in 0..rank {
        if meta.len() < offset + 8 {
            return Err(ValidationError::process("metadata shape truncated"));
        }
        shape.push(u64::from_le_bytes(
            meta[offset..offset + 8].try_into().expect("dim"),
        ));
        offset += 8;
    }

    Ok(shape)
}

pub(in crate::worker) fn owned_seed(
    seed: &EncodedTensor,
    complex: Option<u32>,
) -> Result<OwnedInputs, ValidationError> {
    let shape: Vec<i64> = seed
        .shape()
        .iter()
        .map(|dim| i64::try_from(*dim).unwrap_or(i64::MAX))
        .collect();

    // The wire carries no dtype: the byte count per element is the dtype (F32 or F64).
    let elements: i64 = shape.iter().product();
    let width: i64 = if complex == Some(super::super::ffi::DTYPE_C128) {
        16
    } else if complex.is_some() || (elements > 0 && seed.bytes().len() as i64 == elements * 8) {
        8
    } else {
        4
    };

    let mut strides = vec![width; shape.len()];
    let mut acc = width;
    for axis in (0..shape.len()).rev() {
        strides[axis] = acc;
        acc *= shape[axis];
    }

    let bytes = seed.bytes().to_vec();
    let shapes = vec![shape];
    let stride_store = vec![strides];
    let byte_store = vec![bytes];

    let descriptors = vec![TensorDescriptor {
        abi_version: ABI_VERSION,
        struct_size: size_of::<TensorDescriptor>() as u32,
        dtype: complex.unwrap_or(if width == 8 { DTYPE_F64 } else { DTYPE_F32 }),
        rank: seed.shape().len() as u32,
        shape: shapes[0].as_ptr(),
        byte_strides: stride_store[0].as_ptr(),
        byte_offset: 0,
        storage: byte_store[0].as_ptr(),
        storage_bytes: byte_store[0].len() as u64,
        requires_grad: 0,
        storage_key: 1,
        leaf_key: 0,
        view_kind: 0,
        base_rank: shapes[0].len() as u32,
        base_shape: base_shape_ptr(&shapes[0]),
    }];

    Ok(OwnedInputs {
        _shapes: shapes,
        _strides: stride_store,
        _bytes: byte_store,
        _base_shapes: Vec::new(),
        descriptors,
    })
}

/// Same physical convolution leaves as the candidate timing grammar.
pub(in crate::worker) fn owned_convolution_inputs(
    pair: &ShapePair,
    (tracking, channels_last): (u8, bool),
) -> Result<OwnedInputs, ValidationError> {
    let shapes = super::super::timed::convolution_shapes(pair.left.1, pair.right.1);
    let mut bases = Vec::new();
    let mut tensors = Vec::new();

    for (ordinal, shape) in shapes.into_iter().enumerate() {
        let id = format!("convolution-{ordinal}");
        let logical = shape.clone();
        let permuted = channels_last && ordinal == 0;
        let shape = if permuted {
            vec![logical[1], logical[2], logical[0]]
        } else {
            shape
        };

        let count = shape.iter().product::<usize>();
        let bytes = vec![1f32; count]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();

        let mut strides = vec![4isize; shape.len()];
        let mut next = 4;
        for axis in (0..shape.len()).rev() {
            strides[axis] = next;
            next *= shape[axis] as isize;
        }

        bases.push(crate::StorageBase::new(&id, shape.clone(), bytes));
        tensors.push(crate::FixtureTensor::new(
            &id,
            crate::TensorLayout {
                shape: logical,
                byte_strides: if permuted {
                    vec![strides[2], strides[0], strides[1]]
                } else {
                    strides
                },
                byte_offset: 0,
            },
            crate::TensorIdentity {
                base_id: id.clone(),
                leaf_id: (tracking & (1 << ordinal) != 0).then_some(id.clone()),
                view_recipe: if permuted {
                    crate::ViewRecipe::Permute {
                        dims: vec![2, 0, 1],
                    }
                } else {
                    crate::ViewRecipe::Identity
                },
            },
        ));
    }
    let mut owned = owned_inputs(&crate::Fixture::new(bases, tensors))?;

    // Timing tracks each logical operand as a leaf, exactly as candidate track_inputs.
    // Imported layout views must not add a separate base-leaf VJP to this scope.
    for descriptor in &mut owned.descriptors {
        descriptor.leaf_key = 0;
        descriptor.storage_key = 0;
    }

    Ok(owned)
}

pub(in crate::worker) fn owned_structured(
    shapes: &[Vec<usize>],
    (tracking, transposed): (u8, bool),
) -> Result<OwnedInputs, ValidationError> {
    let mut owned = owned_inputs(&crate::developer::structured::timing_fixture(
        shapes, transposed,
    ))?;
    for (ordinal, descriptor) in owned.descriptors.iter_mut().enumerate() {
        descriptor.requires_grad = u32::from(tracking & (1 << ordinal) != 0);
        // Timing tracks the logical input, without an additional base/view VJP.
        descriptor.leaf_key = 0;
        descriptor.storage_key = 0;
    }

    Ok(owned)
}

pub(in crate::worker) fn owned_optimizer(
    optimizer: crate::developer::optimizer::Optimizer,
    n: usize,
) -> Result<OwnedInputs, ValidationError> {
    owned_inputs(&crate::developer::optimizer::fixture(optimizer, n, false))
}

/// Direct literal-byte import; timed tracking is owned by the ticket, not fixture leaves.
pub(in crate::worker) fn owned_literal_inputs(
    fixture: &crate::Fixture,
    tracking: u8,
) -> Result<OwnedInputs, ValidationError> {
    let mut owned = owned_inputs(fixture)?;
    for (index, descriptor) in owned.descriptors.iter_mut().enumerate() {
        let tracked = tracking & 1u8.checked_shl(index as u32).unwrap_or(0) != 0;
        descriptor.requires_grad = u32::from(tracked);
        descriptor.leaf_key = if tracked { index as u32 + 1 } else { 0 };
    }

    Ok(owned)
}

pub(super) fn base_shape_ptr(shape: &[i64]) -> *const i64 {
    if shape.is_empty() {
        std::ptr::null()
    } else {
        shape.as_ptr()
    }
}

/// Matched training leaves preserve logical layouts without an extra base/view adjoint.
pub(in crate::worker) fn owned_training(
    request: &crate::worker::CaseRequest,
    ticket: crate::worker::TimingTicket,
    tracking: u8,
) -> Result<OwnedInputs, ValidationError> {
    let fixture = super::super::training_timing::fixture(request, ticket)?;
    owned_published_inputs(&fixture, tracking)
}

/// Public logical leaf publication without an added storage-view adjoint.
pub(in crate::worker) fn owned_published_inputs(
    fixture: &crate::Fixture,
    tracking: u8,
) -> Result<OwnedInputs, ValidationError> {
    let mut owned = owned_literal_inputs(fixture, tracking)?;
    for descriptor in &mut owned.descriptors {
        descriptor.leaf_key = 0;
        descriptor.storage_key = 0;
    }

    Ok(owned)
}
