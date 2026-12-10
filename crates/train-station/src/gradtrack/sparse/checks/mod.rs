//! Validation and region-intersection checks for sparse item gradients.
use crate::dtype::{BF16_DTYPE, C64_DTYPE, C128_DTYPE, F16_DTYPE, F32_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::sparse::{ItemPosition, ItemSave, Region};
use crate::tensor::Tensor;

pub(super) const HOST_MEMORY_REQUIRED: &str = "item cotangent accumulation requires host memory";

/// Whether two different positions of one family cover no common cell.
pub(super) fn disjoint(held: ItemPosition, next: ItemPosition) -> bool {
    match (held, next) {
        (ItemPosition::Element { .. }, ItemPosition::Element { .. }) => true,
        (ItemPosition::Slab { dim: left, .. }, ItemPosition::Slab { dim: right, .. }) => {
            left == right
        }
        _ => false,
    }
}

/// Validates `gradient` against the item and returns the region it covers.
pub(super) fn check_item(item: &ItemSave, gradient: &Tensor) -> Result<Region, TensorError> {
    let region = Region::of(&item.parent, item.position)?;
    let parent = item.parent.shape();
    let expected_shape = match item.position {
        ItemPosition::Element { .. } => gradient.shape().is_empty(),
        ItemPosition::Slab { dim, .. } => {
            gradient.shape().len() + 1 == parent.len()
                && gradient.shape()[..dim] == parent[..dim]
                && gradient.shape()[dim..] == parent[dim + 1..]
        }
    };

    if !expected_shape {
        return Err(TensorError::gradient(
            "VJP contribution shape does not match input",
        ));
    }

    let supported = [
        &F32_DTYPE,
        &F16_DTYPE,
        &BF16_DTYPE,
        &F64_DTYPE,
        &C64_DTYPE,
        &C128_DTYPE,
    ]
    .iter()
    .any(|dtype| dtype.identity() == gradient.dtype().identity());

    if !supported
        || gradient.layout().element_stride() != gradient.dtype().width()
        || item.parent.element_stride() != gradient.dtype().width()
    {
        // An unsupported real encoding is a dtype error; a non-floating contribution is invalid.
        let kind = if gradient.dtype().caps().real_float {
            ErrorKind::Dtype
        } else {
            ErrorKind::Gradient
        };
        return Err(TensorError::new(
            kind,
            "iterator item gradient dtype or element width is unsupported",
        ));
    }

    Ok(region)
}

#[cfg(test)]
mod tests;
