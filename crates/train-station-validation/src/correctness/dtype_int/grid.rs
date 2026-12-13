//! Row-major index arithmetic and the exact structural expectations of the `*_host` families.
//!
//! Elements are opaque byte strings: these operations move elements, never inspect them, so the
//! expectation is index arithmetic on the logical operands and is the same for every dtype.

use crate::correctness::gradient_leaf::shape_numel;

pub(super) type Elements = Vec<Vec<u8>>;

pub(super) fn strides(shape: &[usize]) -> Vec<usize> {
    let mut out = vec![1usize; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        out[axis] = out[axis + 1] * shape[axis + 1];
    }
    out
}

pub(super) fn unravel(mut index: usize, shape: &[usize]) -> Vec<usize> {
    let mut coords = vec![0usize; shape.len()];
    for axis in (0..shape.len()).rev() {
        coords[axis] = index % shape[axis].max(1);
        index /= shape[axis].max(1);
    }
    coords
}

pub(super) fn ravel(coords: &[usize], shape: &[usize]) -> usize {
    coords
        .iter()
        .zip(strides(shape))
        .map(|(coord, stride)| coord * stride)
        .sum()
}

/// `out[p] = source[p with coordinate dim replaced by index[p]]`, over the index's shape.
pub(super) fn gather(
    dim: usize,
    source: (&[usize], &Elements),
    index: (&[usize], &[i64]),
) -> Elements {
    (0..shape_numel(index.0))
        .map(|position| {
            let mut coords = unravel(position, index.0);
            coords[dim] = usize::try_from(index.1[position]).expect("index in range");
            source.1[ravel(&coords, source.0)].clone()
        })
        .collect()
}

/// The slices `source[.., indices[k], ..]` along `dim`, stacked in order.
pub(super) fn index_select(
    dim: usize,
    source: (&[usize], &Elements),
    indices: &[i64],
) -> (Vec<usize>, Elements) {
    let mut shape = source.0.to_vec();
    shape[dim] = indices.len();

    let elements = (0..shape_numel(&shape))
        .map(|position| {
            let mut coords = unravel(position, &shape);
            coords[dim] = usize::try_from(indices[coords[dim]]).expect("index in range");
            source.1[ravel(&coords, source.0)].clone()
        })
        .collect();

    (shape, elements)
}

/// Position in a tensor of `small` shape that broadcasts to `target` at `position` of `target`.
pub(super) fn broadcast_source(position: usize, small: &[usize], target: &[usize]) -> usize {
    let coords = unravel(position, target);
    let lead = target.len() - small.len();

    let own: Vec<usize> = (0..small.len())
        .map(|axis| {
            if small[axis] == 1 {
                0
            } else {
                coords[lead + axis]
            }
        })
        .collect();

    ravel(&own, small)
}

pub(super) fn broadcast_shape(left: &[usize], right: &[usize]) -> Vec<usize> {
    let rank = left.len().max(right.len());
    (0..rank)
        .map(|axis| {
            let pick = |shape: &[usize]| {
                (axis + shape.len() >= rank).then(|| shape[axis + shape.len() - rank])
            };
            match (pick(left), pick(right)) {
                (Some(left_extent), Some(right_extent)) => {
                    if left_extent == 1 {
                        right_extent
                    } else {
                        left_extent
                    }
                }
                (Some(extent), None) | (None, Some(extent)) => extent,
                (None, None) => 1,
            }
        })
        .collect()
}

/// The source elements, broadcast with the mask, where the mask is true, row-major.
pub(super) fn masked_select(source: (&[usize], &Elements), mask: (&[usize], &[bool])) -> Elements {
    let shape = broadcast_shape(source.0, mask.0);
    (0..shape_numel(&shape))
        .filter(|position| mask.1[broadcast_source(*position, mask.0, &shape)])
        .map(|position| source.1[broadcast_source(position, source.0, &shape)].clone())
        .collect()
}

/// The target with every true mask position (mask broadcast to the target) taking the next
/// source element in row-major order.
pub(super) fn masked_scatter(
    target: (&[usize], &Elements),
    mask: (&[usize], &[bool]),
    source: &Elements,
) -> Elements {
    let mut next = 0usize;
    (0..shape_numel(target.0))
        .map(|position| {
            if mask.1[broadcast_source(position, mask.0, target.0)] {
                next += 1;
                source[next - 1].clone()
            } else {
                target.1[position].clone()
            }
        })
        .collect()
}

/// The target with `source` written at `index` along `dim`; a later write to a slot wins.
#[allow(clippy::too_many_arguments)]
pub(super) fn scatter(
    dim: usize,
    target: (&[usize], &Elements),
    index: (&[usize], &[i64]),
    source: (&[usize], &Elements),
) -> Elements {
    let mut out = target.1.clone();

    for position in 0..shape_numel(index.0) {
        let mut coords = unravel(position, index.0);
        let value = source.1[ravel(&coords, source.0)].clone();
        coords[dim] = usize::try_from(index.1[position]).expect("index in range");
        out[ravel(&coords, target.0)] = value;
    }

    out
}

/// `inputs` joined along `dim`, or stacked on a new axis there.
pub(super) fn join(
    dim: usize,
    inputs: &[(&[usize], &Elements)],
    stacked: bool,
) -> (Vec<usize>, Elements) {
    let mut shape = inputs[0].0.to_vec();
    if stacked {
        shape.insert(dim, inputs.len());
    } else {
        shape[dim] = inputs.iter().map(|input| input.0[dim]).sum();
    }

    let elements = (0..shape_numel(&shape))
        .map(|position| {
            let mut coords = unravel(position, &shape);
            let (which, local) = if stacked {
                let which = coords.remove(dim);
                (which, coords)
            } else {
                let mut offset = coords[dim];
                let mut which = 0;
                while offset >= inputs[which].0[dim] {
                    offset -= inputs[which].0[dim];
                    which += 1;
                }
                coords[dim] = offset;
                (which, coords)
            };

            inputs[which].1[ravel(&local, inputs[which].0)].clone()
        })
        .collect();

    (shape, elements)
}

/// One component of a basic index.
#[derive(Clone, Copy, Debug)]
pub(super) enum Spec {
    Index(i64),
    Slice { start: i64, end: i64, step: i64 },
}

/// The destination with `value` (shaped as the selection) written through `specs` on the
/// leading axes.
pub(super) fn set_index(dest: (&[usize], &Elements), specs: &[Spec], value: &Elements) -> Elements {
    let mut axes: Vec<Vec<usize>> = (0..dest.0.len())
        .map(|axis| (0..dest.0[axis]).collect())
        .collect();

    for (axis, spec) in specs.iter().enumerate() {
        axes[axis] = match *spec {
            Spec::Index(at) => vec![usize::try_from(at).expect("index in range")],
            Spec::Slice { start, end, step } => (usize::try_from(start).expect("start")
                ..usize::try_from(end).expect("end").min(dest.0[axis]))
                .step_by(usize::try_from(step).expect("step"))
                .collect(),
        };
    }

    let selected: Vec<usize> = axes.iter().map(Vec::len).collect();
    let mut out = dest.1.clone();
    for (position, element) in value.iter().enumerate() {
        let local = unravel(position, &selected);
        let coords: Vec<usize> = local
            .iter()
            .enumerate()
            .map(|(axis, at)| axes[axis][*at])
            .collect();

        out[ravel(&coords, dest.0)] = element.clone();
    }

    out
}

/// Attribute bytes of a basic index (`IndexWords` on the wire): a count, then four words each.
pub(super) fn index_attributes(specs: &[Spec]) -> Vec<u8> {
    let mut words: Vec<i64> = vec![i64::try_from(specs.len()).expect("count")];
    for spec in specs {
        match *spec {
            Spec::Index(at) => words.extend([0, at, 0, 1]),
            Spec::Slice { start, end, step } => words.extend([1, start, end, step]),
        }
    }

    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests;
