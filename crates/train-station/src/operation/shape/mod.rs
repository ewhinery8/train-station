//! Shape rules shared by builtin and downstream operations.
//!
//! Shape compatibility is independent of dtype and device. Construct the output
//! [`Layout`] with the selected dtype's element stride after resolving all operands.

mod reduced;

pub use reduced::ReducedShape;

use crate::error::{ErrorKind, TensorError};
use crate::layout::Layout;
use crate::ops::shared::small::Small;

/// Right-aligned N-ary broadcasting. No operands produce the scalar shape `[]`.
/// A zero extent and a singleton resolve to zero. Storage geometry is checked
/// only after every operand has contributed, so a final empty shape cannot
/// overflow through a nonempty intermediate shape.
///
/// # Errors
/// [`ErrorKind::Shape`] for incompatible axes or a nonempty logical element count that overflows.
pub fn broadcast_shapes(shapes: &[&[usize]]) -> Result<Vec<usize>, TensorError> {
    let rank = shapes.iter().map(|shape| shape.len()).max().unwrap_or(0);
    let mut output = vec![1; rank];
    fill_broadcast_shapes(shapes, &mut output)?;
    Ok(output)
}

/// Resolves one aligned broadcast axis.
///
/// # Errors
/// [`ErrorKind::Shape`] unless the extents are equal or one is a singleton.
#[inline]
pub fn broadcast_dim(left: usize, right: usize) -> Result<usize, TensorError> {
    if left == right || right == 1 {
        Ok(left)
    } else if left == 1 {
        Ok(right)
    } else {
        Err(TensorError::shape(format!(
            "broadcast_dim(): extents {left} and {right} are not broadcastable; extents must be equal or one must be 1"
        )))
    }
}

/// Whether `shape` broadcasts to exactly `target`, without growing its rank or extents.
#[inline]
pub fn fits_target(shape: &[usize], target: &[usize]) -> bool {
    shape.len() <= target.len()
        && shape
            .iter()
            .rev()
            .zip(target.iter().rev())
            .all(|(&input, &output)| input == output || input == 1)
}

/// Wraps a negative dimension once. Scalars accept dimension `0` or `-1`.
///
/// # Errors
/// [`ErrorKind::Index`] for a dimension outside `[-max(rank, 1), max(rank, 1))`.
#[inline]
pub fn wrap_dim(dim: isize, rank: usize) -> Result<usize, TensorError> {
    crate::layout::wrap_dim_for("wrap_dim", dim, rank)
}

/// Whether a packed output shape is representable by [`Layout::from_shape`].
/// This includes element stride, logical size, byte strides and address span;
/// empty shapes retain the layout constructor's unused-stride exception.
#[inline]
pub fn is_valid_shape(shape: &[usize], element_stride: usize) -> bool {
    Layout::from_shape(shape, element_stride).is_ok()
}

/// Validates a normalization's trailing and affine shapes and return its output shape.
/// Affine operands, when present, must equal `normalized_shape` exactly.
///
/// # Errors
/// [`ErrorKind::Shape`] for an empty, overflowing or mismatching normalized shape or affine shape.
pub fn normalization_shape<'a, 'b>(
    input: &'a [usize],
    normalized_shape: &[usize],
    affine_shapes: impl IntoIterator<Item = &'b [usize]>,
) -> Result<&'a [usize], TensorError> {
    if normalized_shape.is_empty() {
        return Err(TensorError::shape(
            "normalization requires a nonempty normalized shape",
        ));
    }
    checked_numel(normalized_shape)?;
    if !input.ends_with(normalized_shape) {
        return Err(TensorError::shape(
            "normalized shape must match the input's trailing dimensions",
        ));
    }
    if affine_shapes
        .into_iter()
        .any(|shape| shape != normalized_shape)
    {
        return Err(TensorError::shape(
            "normalization affine shape must equal normalized shape",
        ));
    }

    Ok(input)
}

/// Resolves attention output geometry, independent of dtype and storage.
/// The empty value/query boundary keeps the query prefix and ignores contraction,
/// mask and GQA geometry, as the public attention operation does.
///
/// # Errors
/// [`ErrorKind::Shape`] for invalid ranks, contraction, head divisibility, batch broadcast or mask
/// shape.
pub fn attention_shape(
    operands: (&[usize], &[usize], &[usize]),
    mask: Option<&[usize]>,
    enable_gqa: bool,
) -> Result<Vec<usize>, TensorError> {
    Ok(attention_shape_buffer(operands, mask, enable_gqa)?
        .as_slice()
        .to_vec())
}

/// Shared shape rule for kernel admission without a heap allocation at ordinary ranks.
pub(crate) fn attention_shape_buffer(
    operands: (&[usize], &[usize], &[usize]),
    mask: Option<&[usize]>,
    enable_gqa: bool,
) -> Result<Small<usize, 8>, TensorError> {
    let (query, key, value) = operands;
    if [query, key, value].iter().any(|shape| shape.len() < 2) {
        return Err(TensorError::shape(
            "attention query, key and value require rank at least two",
        ));
    }
    if value.contains(&0) || query[query.len() - 2] == 0 {
        let mut output = Small::filled(query.len(), 1);
        output.as_mut_slice().copy_from_slice(query);
        output.as_mut_slice()[query.len() - 1] = value[value.len() - 1];
        return Ok(output);
    }

    let matrix_axes = if enable_gqa { 3 } else { 2 };
    if enable_gqa {
        if [query, key, value].iter().any(|shape| shape.len() < 3) {
            return Err(TensorError::shape("grouped attention requires a head axis"));
        }
        let query_heads = query[query.len() - 3];
        for shape in [key, value] {
            let heads = shape[shape.len() - 3];
            if heads == 0 || !query_heads.is_multiple_of(heads) {
                return Err(TensorError::shape(
                    "attention key/value heads must be positive divisors of query heads",
                ));
            }
        }
    }

    if query[query.len() - 1] != key[key.len() - 1] || key[key.len() - 2] != value[value.len() - 2]
    {
        return Err(TensorError::shape(
            "attention contraction or key/value sequence dimensions differ",
        ));
    }

    let score_rank = query.len().max(key.len());
    let mut scores = Small::<usize, 8>::filled(score_rank, 1);
    fill_broadcast_shapes(
        &[
            &query[..query.len() - matrix_axes],
            &key[..key.len() - matrix_axes],
        ],
        &mut scores.as_mut_slice()[..score_rank - matrix_axes],
    )?;
    if enable_gqa {
        scores.as_mut_slice()[score_rank - 3] = query[query.len() - 3];
    }
    scores.as_mut_slice()[score_rank - 2..]
        .copy_from_slice(&[query[query.len() - 2], key[key.len() - 2]]);

    if mask.is_some_and(|shape| !fits_target(shape, scores.as_slice())) {
        return Err(TensorError::shape(
            "attention mask must broadcast to the query/key score shape",
        ));
    }

    let output_rank = score_rank.max(value.len());
    let mut output = Small::filled(output_rank, 1);
    fill_broadcast_shapes(
        &[
            &scores.as_slice()[..score_rank - matrix_axes],
            &value[..value.len() - matrix_axes],
        ],
        &mut output.as_mut_slice()[..output_rank - matrix_axes],
    )?;
    if enable_gqa {
        output.as_mut_slice()[output_rank - 3] = query[query.len() - 3];
    }
    output.as_mut_slice()[output_rank - 2..]
        .copy_from_slice(&[query[query.len() - 2], value[value.len() - 1]]);

    Ok(output)
}

/// Caller supplies exactly the maximum operand rank; inline builtin inference
/// uses this same rule without allocating a temporary shape vector.
pub(crate) fn fill_broadcast_shapes(
    shapes: &[&[usize]],
    output: &mut [usize],
) -> Result<(), TensorError> {
    output.fill(1);
    let rank = output.len();
    let Some((first, remaining)) = shapes.split_first() else {
        return Ok(());
    };

    output[rank - first.len()..].copy_from_slice(first);
    for shape in remaining {
        for (axis, &extent) in output[rank - shape.len()..].iter_mut().zip(*shape) {
            *axis = broadcast_dim(*axis, extent).map_err(|error| {
                TensorError::new(
                    error.kind(),
                    format!(
                        "broadcast_shapes(): shapes {shapes:?} are not broadcastable; {}",
                        error.message()
                    ),
                )
            })?;
        }
    }

    checked_numel(output)?;
    Ok(())
}

fn checked_numel(shape: &[usize]) -> Result<usize, TensorError> {
    if shape.contains(&0) {
        return Ok(0);
    }

    shape.iter().try_fold(1usize, |count, &extent| {
        count
            .checked_mul(extent)
            .ok_or_else(|| TensorError::new(ErrorKind::Shape, "shape element count overflowed"))
    })
}
