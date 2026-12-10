//! Exact logical oracles for stack, concatenate, select, unfold, and compact.

use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::oracle::eval::{OracleValues, exact};
use crate::correctness::oracle::eval_broadcast::unravel;
use crate::correctness::oracle::eval_index::ravel;

pub(super) fn stack_values(
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> Option<OracleValues> {
    let shape = shapes.first()?;
    if inputs.len() != shapes.len() || shapes.iter().any(|item| item != shape) {
        return None;
    }

    let dim = wrap(shape.len() + 1, read_i64(attributes, 0)?)?;
    let mut out_shape = shape.clone();
    out_shape.insert(dim, inputs.len());
    let count = shape_numel(&out_shape);
    let mut values = vec![0.0; count];

    for (index, value) in values.iter_mut().enumerate() {
        let mut coords = unravel(index, &out_shape);
        let source = coords[dim];
        coords.remove(dim);
        *value = inputs[source][ravel(&coords, shape)];
    }

    Some(exact(values, "compose_exact"))
}

pub(super) fn concatenate_values(
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> Option<OracleValues> {
    let shape = shapes.first()?.clone();
    if shape.is_empty() || inputs.len() != shapes.len() {
        return None;
    }

    let dim = wrap(shape.len(), read_i64(attributes, 0)?)?;
    if shapes.iter().any(|item| item.len() != shape.len()) {
        return None;
    }

    for item in shapes {
        for axis in 0..shape.len() {
            if axis != dim && item[axis] != shape[axis] {
                return None;
            }
        }
    }

    let mut out_shape = shape.clone();
    out_shape[dim] = shapes.iter().map(|item| item[dim]).sum();
    let count = shape_numel(&out_shape);
    let mut values = vec![0.0; count];

    for (index, value) in values.iter_mut().enumerate() {
        let coords = unravel(index, &out_shape);
        let (source, local) = locate(coords[dim], shapes, dim)?;
        let mut source_coords = coords;
        source_coords[dim] = local;
        *value = inputs[source][ravel(&source_coords, &shapes[source])];
    }

    Some(exact(values, "compose_exact"))
}

pub(super) fn select_shape(shape: &[usize], attributes: &[u8]) -> Option<Vec<usize>> {
    let dim = wrap(shape.len(), read_i64(attributes, 0)?)?;
    wrap_index(shape[dim], read_i64(attributes, 8)?)?;

    let mut result = shape.to_vec();
    result.remove(dim);

    Some(result)
}

pub(super) fn select_values(
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> Option<OracleValues> {
    let shape = shapes.first()?;
    let values = inputs.first()?;
    if shape.is_empty() {
        return None;
    }

    let dim = wrap(shape.len(), read_i64(attributes, 0)?)?;
    let index = wrap_index(shape[dim], read_i64(attributes, 8)?)?;
    let mut out_shape = shape.clone();
    out_shape.remove(dim);
    let count = shape_numel(&out_shape);
    let mut output = vec![0.0; count];

    for (slot, value) in output.iter_mut().enumerate() {
        let mut coords = unravel(slot, &out_shape);
        coords.insert(dim, index);
        *value = values[ravel(&coords, shape)];
    }

    Some(exact(output, "compose_exact"))
}

pub(super) fn unfold_values(
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> Option<OracleValues> {
    let shape = shapes.first()?.clone();
    let values = inputs.first()?;
    let dim = read_i64(attributes, 0)?;
    let size = usize::try_from(read_i64(attributes, 8)?).ok()?;
    let step = usize::try_from(read_i64(attributes, 16)?).ok()?;

    let (out_shape, parent_dim) = unfold_shape(&shape, (dim, size, step))?;
    let count = shape_numel(&out_shape);
    let mut output = vec![0.0; count];

    for (index, value) in output.iter_mut().enumerate() {
        let coords = unravel(index, &out_shape);
        let slot = parent_slot(&coords, &shape, (parent_dim, step));
        *value = values[slot];
    }

    Some(exact(output, "compose_exact"))
}

pub(super) fn compact_values(inputs: &[Vec<f64>]) -> Option<OracleValues> {
    Some(exact(inputs.first()?.clone(), "compose_exact"))
}

pub(super) fn stack_vjp(
    samples: (&[Vec<f64>], &[Vec<usize>]),
    seed: &[f64],
    attributes: &[u8],
) -> Option<Vec<Vec<f64>>> {
    let (inputs, shapes) = samples;
    let shape = shapes.first()?.clone();
    let dim = wrap(shape.len() + 1, read_i64(attributes, 0)?)?;
    let mut out_shape = shape.clone();
    out_shape.insert(dim, inputs.len());
    let mut grads = vec![vec![0.0; shape_numel(&shape)]; inputs.len()];

    for (index, value) in seed.iter().enumerate() {
        let mut coords = unravel(index, &out_shape);
        let source = coords[dim];
        coords.remove(dim);
        grads[source][ravel(&coords, &shape)] += *value;
    }

    Some(grads)
}

pub(super) fn concatenate_vjp(
    shapes: &[Vec<usize>],
    seed: &[f64],
    attributes: &[u8],
) -> Option<Vec<Vec<f64>>> {
    let shape = shapes.first()?.clone();
    let dim = wrap(shape.len(), read_i64(attributes, 0)?)?;
    let mut out_shape = shape;
    out_shape[dim] = shapes.iter().map(|item| item[dim]).sum();
    let mut grads: Vec<Vec<f64>> = shapes
        .iter()
        .map(|item| vec![0.0; shape_numel(item)])
        .collect();

    for (index, value) in seed.iter().enumerate() {
        let coords = unravel(index, &out_shape);
        let (source, local) = locate(coords[dim], shapes, dim)?;
        let mut source_coords = coords;
        source_coords[dim] = local;
        grads[source][ravel(&source_coords, &shapes[source])] += *value;
    }

    Some(grads)
}

pub(super) fn select_vjp(
    shapes: &[Vec<usize>],
    seed: &[f64],
    attributes: &[u8],
) -> Option<Vec<Vec<f64>>> {
    let shape = shapes.first()?.clone();
    let dim = wrap(shape.len(), read_i64(attributes, 0)?)?;
    let index = wrap_index(shape[dim], read_i64(attributes, 8)?)?;
    let mut out_shape = shape.clone();
    out_shape.remove(dim);
    let mut grad = vec![0.0; shape_numel(&shape)];

    for (slot, value) in seed.iter().enumerate() {
        let mut coords = unravel(slot, &out_shape);
        coords.insert(dim, index);
        grad[ravel(&coords, &shape)] += *value;
    }

    Some(vec![grad])
}

pub(super) fn unfold_vjp(
    shapes: &[Vec<usize>],
    seed: &[f64],
    attributes: &[u8],
) -> Option<Vec<Vec<f64>>> {
    let shape = shapes.first()?.clone();
    let dim = read_i64(attributes, 0)?;
    let size = usize::try_from(read_i64(attributes, 8)?).ok()?;
    let step = usize::try_from(read_i64(attributes, 16)?).ok()?;
    let (out_shape, parent_dim) = unfold_shape(&shape, (dim, size, step))?;
    let mut grad = vec![0.0; shape_numel(&shape)];

    for (index, value) in seed.iter().enumerate() {
        let coords = unravel(index, &out_shape);
        let slot = parent_slot(&coords, &shape, (parent_dim, step));
        grad[slot] += *value;
    }

    Some(vec![grad])
}

pub(super) fn compact_vjp(seed: &[f64]) -> Option<Vec<Vec<f64>>> {
    Some(vec![seed.to_vec()])
}

pub(super) fn unfold_shape(
    shape: &[usize],
    window: (i64, usize, usize),
) -> Option<(Vec<usize>, usize)> {
    let (dim, size, step) = window;
    if step == 0 {
        return None;
    }

    let rank = shape.len();
    let axis = wrap(rank.max(1), dim)?;
    let max_size = if rank == 0 { 1 } else { shape[axis] };
    if size > max_size {
        return None;
    }

    let mut out = shape.to_vec();
    out.push(size);

    if axis < rank {
        out[axis] = (out[axis] - size) / step + 1;
    }

    Some((out, axis))
}

fn parent_slot(coords: &[usize], parent: &[usize], window: (usize, usize)) -> usize {
    let (dim, step) = window;
    if parent.is_empty() {
        return 0;
    }

    let mut mapped = coords[..parent.len()].to_vec();
    mapped[dim] = coords[dim] * step + coords[coords.len() - 1];
    ravel(&mapped, parent)
}

fn locate(position: usize, shapes: &[Vec<usize>], dim: usize) -> Option<(usize, usize)> {
    let mut cursor = 0usize;

    for (index, shape) in shapes.iter().enumerate() {
        let extent = shape[dim];
        if position < cursor + extent {
            return Some((index, position - cursor));
        }
        cursor += extent;
    }

    None
}

fn wrap(rank: usize, dim: i64) -> Option<usize> {
    let extent = i64::try_from(rank).ok()?;

    let wrapped = if dim < 0 {
        dim.checked_add(extent)?
    } else {
        dim
    };

    if wrapped < 0 || wrapped >= extent {
        None
    } else {
        usize::try_from(wrapped).ok()
    }
}

fn wrap_index(size: usize, index: i64) -> Option<usize> {
    let size = i64::try_from(size).ok()?;

    let wrapped = if index < 0 {
        index.checked_add(size)?
    } else {
        index
    };

    if wrapped < 0 || wrapped >= size {
        None
    } else {
        usize::try_from(wrapped).ok()
    }
}

fn read_i64(bytes: &[u8], at: usize) -> Option<i64> {
    let slice = bytes.get(at..at + 8)?;
    let bytes: [u8; 8] = slice.try_into().ok()?;
    Some(i64::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests;
