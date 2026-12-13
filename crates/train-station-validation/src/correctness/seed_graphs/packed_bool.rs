//! Packed Bool fixtures: whole-storage and offset-slice graphs over `bool` bytes.

use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationError, ViewRecipe,
};

pub(in crate::correctness) fn packed_bool_pair(
    left: (&[usize], &[u8]),
    right: (&[usize], &[u8]),
) -> Result<Fixture, ValidationError> {
    let left_t = packed_bool("left", left)?;
    let right_t = packed_bool("right", right)?;
    Ok(Fixture::new(
        vec![left_t.0, right_t.0],
        vec![left_t.1, right_t.1],
    ))
}

pub(in crate::correctness) fn packed_bool_one(
    id: &str,
    shape: &[usize],
    values: &[u8],
) -> Result<Fixture, ValidationError> {
    let tensor = packed_bool(id, (shape, values))?;
    Ok(Fixture::new(vec![tensor.0], vec![tensor.1]))
}

pub(in crate::correctness) fn packed_bool(
    id: &str,
    body: (&[usize], &[u8]),
) -> Result<(StorageBase, FixtureTensor), ValidationError> {
    let (shape, values) = body;
    let numel: usize = shape.iter().product();

    if numel != values.len() {
        return Err(ValidationError::setup("fixture numel mismatch"));
    }
    if values.iter().any(|byte| *byte > 1) {
        return Err(ValidationError::setup("bool fixture bytes must be 0 or 1"));
    }

    let mut strides = vec![1isize; shape.len()];
    let mut acc = 1isize;
    for axis in (0..shape.len()).rev() {
        strides[axis] = acc;
        acc *= isize::try_from(shape[axis]).unwrap_or(0);
    }

    let base = StorageBase::typed(id, "bool", (shape.to_vec(), values.to_vec()));
    let tensor = FixtureTensor::new(
        id,
        TensorLayout {
            shape: shape.to_vec(),
            byte_strides: strides,
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: id.to_string(),
            leaf_id: None,
            view_recipe: ViewRecipe::Identity,
        },
    );

    Ok((base, tensor))
}

pub(in crate::correctness) fn offset_bool_pair(width: usize) -> Result<Fixture, ValidationError> {
    let storage = width + 1;
    let left: Vec<u8> = (0..storage).map(|index| (index % 2) as u8).collect();
    let right: Vec<u8> = (0..storage).map(|index| ((index / 2) % 2) as u8).collect();
    let left_base = packed_bool("left", (&[storage], &left))?;
    let right_base = packed_bool("right", (&[storage], &right))?;
    Ok(Fixture::new(
        vec![left_base.0, right_base.0],
        vec![
            sliced_bool_vector(("left", "left"), (1, storage)),
            sliced_bool_vector(("right", "right"), (1, storage)),
        ],
    ))
}

pub(in crate::correctness) fn offset_bool_one(width: usize) -> Result<Fixture, ValidationError> {
    let storage = width + 1;
    let values: Vec<u8> = (0..storage).map(|index| (index % 2) as u8).collect();
    let base = packed_bool("input", (&[storage], &values))?;
    Ok(Fixture::new(
        vec![base.0],
        vec![sliced_bool_vector(("input", "input"), (1, storage))],
    ))
}

fn sliced_bool_vector(names: (&str, &str), span: (usize, usize)) -> FixtureTensor {
    let (id, base_id) = names;
    let (start, end) = span;
    FixtureTensor::new(
        id,
        TensorLayout {
            shape: vec![end - start],
            byte_strides: vec![1],
            byte_offset: start,
        },
        TensorIdentity {
            base_id: base_id.to_string(),
            leaf_id: None,
            view_recipe: ViewRecipe::Slice { dim: 0, start, end },
        },
    )
}
