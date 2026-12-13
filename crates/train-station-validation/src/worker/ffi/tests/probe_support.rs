//! Shared plumbing of the `ffi` probe tests: a packed tensor, and a recipe run against the shim that
//! returns the first output's dtype code and bytes.

use std::mem::size_of;
use std::ptr;

use super::super::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeCase, NativeContext,
    PART_METADATA, PART_VALUES, RunDescriptor, TensorDescriptor,
};
use crate::ValidationError;
use crate::fixture::FixtureDtype;
use crate::worker::RecipeId;

pub(in super::super) struct Packed {
    pub(in super::super) code: u32,
    pub(in super::super) shape: Vec<i64>,
    pub(in super::super) strides: Vec<i64>,
    pub(in super::super) bytes: Vec<u8>,
}

/// A contiguous `[count]` tensor of `dtype` whose elements are the little-endian `values`.
pub(in super::super) fn packed(dtype: &str, values: &[i128]) -> Packed {
    let dtype = FixtureDtype::named(dtype).expect("built-in dtype");
    let mut bytes = Vec::new();
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes()[..dtype.width]);
    }
    Packed {
        code: dtype.code,
        shape: vec![values.len() as i64],
        strides: vec![dtype.width as i64],
        bytes,
    }
}

/// The dtype code and bytes of the first output.
pub(in super::super) fn run_typed(
    recipe: RecipeId,
    inputs: &[Packed],
    attributes: &[u8],
) -> Result<(u32, Vec<u8>), ValidationError> {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu())?;

    run_typed_in(&context, (recipe, inputs, attributes))
}

/// [`run_typed`] on an existing context, for probes that observe many rows under one budget.
pub(in super::super) fn run_typed_in(
    context: &NativeContext,
    request: (RecipeId, &[Packed], &[u8]),
) -> Result<(u32, Vec<u8>), ValidationError> {
    run_shaped_in(context, request).map(|(code, _, values)| (code, values))
}

/// The dtype code, shape and bytes of the first output.
pub(in super::super) fn run_shaped_in(
    context: &NativeContext,
    (recipe, inputs, attributes): (RecipeId, &[Packed], &[u8]),
) -> Result<(u32, Vec<i64>, Vec<u8>), ValidationError> {
    let descriptors = describe(inputs, &vec![false; inputs.len()]);
    let case = prepare_in(context, (recipe, &descriptors, attributes))?;
    let result = case.run(&RunDescriptor::forward())?;

    let metadata = result.export(ExportQuery {
        ordinal: 0,
        part: PART_METADATA,
    })?;

    let code = u32::from_le_bytes(metadata[..4].try_into().expect("dtype metadata"));
    let rank = u32::from_le_bytes(metadata[4..8].try_into().expect("rank metadata")) as usize;
    let shape = (0..rank)
        .map(|axis| {
            let extent = &metadata[8 + axis * 8..16 + axis * 8];
            i64::from_le_bytes(extent.try_into().expect("extent metadata"))
        })
        .collect();

    let values = result.export(ExportQuery {
        ordinal: 0,
        part: PART_VALUES,
    })?;

    Ok((code, shape, values))
}

/// A seeded vector-Jacobian product asking for a gradient of the inputs `tracked` marks (an index
/// operand is never a leaf): whether LibTorch runs the backward pass of `recipe` for these
/// operands (a refusal is the error it raises, for example on an integer leaf).
pub(in super::super) fn run_vjp_in(
    context: &NativeContext,
    (recipe, inputs, attributes): (RecipeId, &[Packed], &[u8]),
    (tracked, seed): (&[bool], &Packed),
) -> Result<(), ValidationError> {
    let descriptors = describe(inputs, tracked);
    let seeds = describe(std::slice::from_ref(seed), &[false]);
    let case = prepare_in(context, (recipe, &descriptors, attributes))?;

    case.run(&RunDescriptor::vjp(seeds.as_ptr(), 1)).map(drop)
}

/// Forward values and the first input gradient for a single-output seeded recipe.
pub(in super::super) fn run_vjp_values_in(
    context: &NativeContext,
    (recipe, inputs, attributes): (RecipeId, &[Packed], &[u8]),
    (tracked, seed): (&[bool], &Packed),
) -> Result<(Vec<u8>, Vec<u8>), ValidationError> {
    let descriptors = describe(inputs, tracked);
    let seeds = describe(std::slice::from_ref(seed), &[false]);
    let case = prepare_in(context, (recipe, &descriptors, attributes))?;

    let result = case.run(&RunDescriptor::vjp(seeds.as_ptr(), 1))?;
    let values = |ordinal| {
        result.export(ExportQuery {
            ordinal,
            part: PART_VALUES,
        })
    };

    Ok((values(0)?, values(1)?))
}

/// One descriptor per packed tensor; `tracked` asks LibTorch for a gradient of each it marks.
fn describe(inputs: &[Packed], tracked: &[bool]) -> Vec<TensorDescriptor> {
    inputs
        .iter()
        .enumerate()
        .map(|(index, tensor)| TensorDescriptor {
            abi_version: ABI_VERSION,
            struct_size: size_of::<TensorDescriptor>() as u32,
            dtype: tensor.code,
            rank: tensor.shape.len() as u32,
            shape: tensor.shape.as_ptr(),
            byte_strides: tensor.strides.as_ptr(),
            byte_offset: 0,
            storage: tensor.bytes.as_ptr(),
            storage_bytes: tensor.bytes.len() as u64,
            requires_grad: u32::from(tracked[index]),
            storage_key: index as u32 + 1,
            leaf_key: 0,
            view_kind: 0,
            base_rank: tensor.shape.len() as u32,
            base_shape: tensor.shape.as_ptr(),
        })
        .collect()
}

fn prepare_in(
    context: &NativeContext,
    (recipe, descriptors, attributes): (RecipeId, &[TensorDescriptor], &[u8]),
) -> Result<NativeCase, ValidationError> {
    let case = CaseDescriptor {
        abi_version: ABI_VERSION,
        struct_size: size_of::<CaseDescriptor>() as u32,
        recipe_id: recipe.as_u32(),
        input_count: descriptors.len() as u32,
        inputs: descriptors.as_ptr(),
        attributes: if attributes.is_empty() {
            ptr::null()
        } else {
            attributes.as_ptr()
        },
        attributes_bytes: attributes.len() as u64,
    };

    context.prepare(&case)
}

pub(in super::super) fn code_of(dtype: &str) -> u32 {
    FixtureDtype::named(dtype).expect("built-in dtype").code
}
