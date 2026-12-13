//! Import validated fixtures through actual Tensor views.
use std::collections::HashMap;

use train_station::{Element, IndexSpec, SliceRange, Tensor};

use super::{FixtureTensor, StorageBase, ViewRecipe, tensor_setup};
use crate::ValidationError;
pub(super) fn import_tensor(
    descriptor: &FixtureTensor,
    sources: (&HashMap<String, Tensor>, &HashMap<String, Tensor>),
    leaves: &mut HashMap<String, Tensor>,
) -> Result<Tensor, ValidationError> {
    let (bases, base_leaves) = sources;
    let base = bases
        .get(descriptor.base_id())
        .ok_or_else(|| ValidationError::setup("fixture tensor references unknown base"))?;

    if matches!(descriptor.view_recipe(), ViewRecipe::DetachAlias) {
        return Ok(base_leaves
            .get(descriptor.base_id())
            .unwrap_or(base)
            .detach());
    }

    if let Some(leaf_id) = descriptor.leaf_id() {
        if let Some(existing) = leaves.get(leaf_id) {
            return apply_recipe(existing, descriptor.view_recipe());
        }
        if let Some(storage_leaf) = base_leaves.get(descriptor.base_id()) {
            leaves.insert(leaf_id.to_string(), storage_leaf.clone());
            return apply_recipe(storage_leaf, descriptor.view_recipe());
        }

        let leaf = base.clone().requires_grad(true).map_err(tensor_setup)?;
        leaves.insert(leaf_id.to_string(), leaf.clone());
        return apply_recipe(&leaf, descriptor.view_recipe());
    }

    let source = match descriptor.view_recipe() {
        ViewRecipe::Identity => base,
        _ => base_leaves.get(descriptor.base_id()).unwrap_or(base),
    };
    apply_recipe(source, descriptor.view_recipe())
}

pub(crate) fn apply_recipe(base: &Tensor, recipe: &ViewRecipe) -> Result<Tensor, ValidationError> {
    match recipe {
        ViewRecipe::Identity => Ok(base.clone()),
        ViewRecipe::DetachAlias => Ok(base.detach()),
        ViewRecipe::Transpose { dim0, dim1 } => base.transpose(*dim0, *dim1).map_err(tensor_setup),
        ViewRecipe::Permute { dims } => base.permute(dims).map_err(tensor_setup),
        ViewRecipe::Slice { dim, start, end } => base
            .slice(*dim, SliceRange::new(*start, *end))
            .map_err(tensor_setup),
        ViewRecipe::Unsqueeze { dim } => base.unsqueeze(*dim).map_err(tensor_setup),
        ViewRecipe::Squeeze { dim } => base.squeeze(*dim).map_err(tensor_setup),
        ViewRecipe::Expand { shape } => base.expand(shape).map_err(tensor_setup),
        ViewRecipe::Reshape { shape } => base.reshape(shape).map_err(tensor_setup),
        ViewRecipe::Reverse { dim } => reverse_axis(base, *dim),
    }
}

/// `base[..., ::-1, ...]` with the reversed axis at `dim`: a negative-stride view.
fn reverse_axis(base: &Tensor, dim: usize) -> Result<Tensor, ValidationError> {
    let full = IndexSpec::Slice {
        start: None,
        end: None,
        step: 1,
    };
    let mut specs = vec![full; dim];
    specs.push(IndexSpec::Slice {
        start: None,
        end: None,
        step: -1,
    });
    base.index(&specs).map_err(tensor_setup)
}

pub(super) fn tensor_from_base(base: &StorageBase) -> Result<Tensor, ValidationError> {
    match base.dtype() {
        "f32" => tensor_from_le(base, f32::from_le_bytes),
        "f16" => tensor_from_le(base, |bytes| train_station::F16(u16::from_le_bytes(bytes))),
        "bf16" => tensor_from_le(base, |bytes| train_station::Bf16(u16::from_le_bytes(bytes))),
        "c64" => tensor_from_le(base, |bytes: [u8; 8]| {
            train_station::C64::new(
                f32::from_le_bytes(bytes[..4].try_into().unwrap()),
                f32::from_le_bytes(bytes[4..].try_into().unwrap()),
            )
        }),
        "c128" => tensor_from_le(base, |bytes: [u8; 16]| {
            train_station::C128::new(
                f64::from_le_bytes(bytes[..8].try_into().unwrap()),
                f64::from_le_bytes(bytes[8..].try_into().unwrap()),
            )
        }),
        "f64" => tensor_from_le(base, f64::from_le_bytes),
        "bool" => tensor_from_bool(base),
        "i64" => tensor_from_le(base, i64::from_le_bytes),
        "i8" => tensor_from_le(base, i8::from_le_bytes),
        "u8" => tensor_from_le(base, u8::from_le_bytes),
        "i16" => tensor_from_le(base, i16::from_le_bytes),
        "u16" => tensor_from_le(base, u16::from_le_bytes),
        "i32" => tensor_from_le(base, i32::from_le_bytes),
        "u32" => tensor_from_le(base, u32::from_le_bytes),
        "u64" => tensor_from_le(base, u64::from_le_bytes),
        "i128" => tensor_from_le(base, i128::from_le_bytes),
        "u128" => tensor_from_le(base, u128::from_le_bytes),
        _ => Err(ValidationError::setup(
            "fixture dtype is not one of the thirteen built-in dtypes",
        )),
    }
}

/// Little-endian element bytes to a contiguous tensor of `T`.
fn tensor_from_le<T: Element, const WIDTH: usize>(
    base: &StorageBase,
    decode: fn([u8; WIDTH]) -> T,
) -> Result<Tensor, ValidationError> {
    let (chunks, remainder) = base.bytes().as_chunks::<WIDTH>();

    if !remainder.is_empty() {
        return Err(ValidationError::setup(
            "fixture base bytes are not a whole number of elements",
        ));
    }

    let values: Vec<T> = chunks.iter().map(|chunk| decode(*chunk)).collect();
    Tensor::from_iter(values, base.shape()).map_err(tensor_setup)
}

fn tensor_from_bool(base: &StorageBase) -> Result<Tensor, ValidationError> {
    let mut values = Vec::with_capacity(base.bytes().len());
    for byte in base.bytes() {
        if *byte > 1 {
            return Err(ValidationError::setup("bool fixture bytes must be 0 or 1"));
        }
        values.push(train_station::Bool(*byte));
    }

    Tensor::from_iter(values, base.shape()).map_err(tensor_setup)
}

pub(super) fn check_layout(
    tensor: &Tensor,
    descriptor: &FixtureTensor,
) -> Result<(), ValidationError> {
    if tensor.shape() != descriptor.shape()
        || tensor.layout().byte_strides() != descriptor.byte_strides()
        || tensor.layout().byte_offset() != descriptor.byte_offset()
    {
        return Err(ValidationError::setup(
            "imported tensor layout does not match fixture",
        ));
    }

    Ok(())
}
