//! Fixture eligibility mirrors the byte-copy specialists' source geometry.

use crate::{Fixture, ValidationError};

pub(super) fn family(family: &str) -> bool {
    matches!(
        family,
        "copy" | "copy_f32" | "copy_f64" | "copy_host" | "stack" | "concatenate" | "compact"
    )
}

pub(super) fn eligible(family: &str, fixture: &Fixture) -> Result<bool, ValidationError> {
    let tensors = fixture
        .import()
        .map_err(|error| ValidationError::setup(error.to_string()))?;

    let tensors = if matches!(family, "copy" | "copy_f32" | "copy_f64" | "copy_host") {
        if let [destination, source] = tensors.as_slice() {
            if family == "copy" && source.dtype().identity() != destination.dtype().identity() {
                return Ok(false);
            }
            vec![if family == "copy" {
                source
                    .expand(destination.shape())
                    .map_err(|error| ValidationError::setup(error.to_string()))?
            } else {
                source.clone()
            }]
        } else {
            tensors
        }
    } else {
        tensors
    };

    let output_dtype = if matches!(family, "stack" | "concatenate") {
        let mut bases = Vec::new();
        let mut views = Vec::new();

        for (ordinal, tensor) in tensors.iter().enumerate() {
            let id = ordinal.to_string();
            bases.push(crate::StorageBase::typed(
                &id,
                tensor.dtype().identity().name,
                (vec![0], Vec::new()),
            ));
            views.push(crate::FixtureTensor::new(
                &id,
                crate::TensorLayout {
                    shape: vec![0],
                    byte_strides: vec![tensor.layout().element_stride() as isize],
                    byte_offset: 0,
                },
                crate::TensorIdentity {
                    base_id: id.clone(),
                    leaf_id: None,
                    view_recipe: crate::ViewRecipe::Identity,
                },
            ));
        }

        let empty = Fixture::new(bases, views)
            .import()
            .map_err(|error| ValidationError::setup(error.to_string()))?;
        let inputs: Vec<_> = empty.iter().collect();
        let output = train_station::Tensor::concatenate(&inputs, 0)
            .map_err(|error| ValidationError::setup(error.to_string()))?;
        output.dtype().identity()
    } else {
        let Some(first) = tensors.first() else {
            return Ok(false);
        };
        first.dtype().identity()
    };

    Ok(tensors.iter().any(|tensor| {
        let layout = tensor.layout();
        let rank = layout.rank();
        rank >= 2
            && layout.shape()[rank - 2] >= 4
            && layout.shape()[rank - 1] >= 16
            && layout.byte_strides()[rank - 2] == layout.element_stride() as isize
            && layout.byte_strides()[rank - 1].unsigned_abs() > layout.element_stride()
            && tensor.dtype().identity() == output_dtype
    }))
}
