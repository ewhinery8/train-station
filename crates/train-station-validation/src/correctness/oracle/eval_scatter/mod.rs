//! Exact logical oracle for `scatter`, `scatter_add` and `masked_scatter_`.
//!
//! Each operation is stated as the list of *writes* its definition makes, in the
//! order the definition makes them:
//!
//! - `scatter` / `scatter_add`: for every index position in row-major order,
//!   `target[.., index[p], ..] <- source[p]` (assign) or `+=` (add), with explicit
//!   coordinates and a sequential loop. The last write to a slot is the last one
//!   in this list, and `scatter_add` adds in this list's order in `f32`.
//! - `masked_scatter_`: walk the target's positions in row-major order and hand
//!   out the source's elements in its row-major order to the true ones.
//!
//! The kernels walk strides, columns and block tables; none of that is shared.
//! A gradient follows from the definition, not from a kernel formula: an
//! assignment's source gradient goes to a write only if no later write names the
//! same slot, and the target gradient is zero at every written slot.

use std::collections::HashMap;

use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::oracle::eval::{OracleValues, exact};
use crate::correctness::oracle::eval_select::{
    SELECT_EXACT, TypedInputs, at_least_one_axis, broadcast_position, common_shape, coordinates,
    position, wrapped_axis,
};

/// Exactness label of `scatter_add`: `f32` additions in ascending write order.
pub(super) const ASCENDING_F32: &str = "scatter_add_ascending_f32";

const FAMILIES: [&str; 3] = ["scatter", "scatter_add", "masked_scatter"];

/// Whether `family` is evaluated here.
pub(super) fn handles(family: &str) -> bool {
    FAMILIES.contains(&family)
}

/// One write: the target slot and the source element, both row-major positions.
#[derive(Clone, Copy, Debug)]
struct Write {
    slot: usize,
    source: usize,
}

/// The writes of a `scatter` / `scatter_add`, in definition order; `None` when the
/// case is outside the definition (bad rank, extent or index).
fn writes(shapes: &[Vec<usize>], index: &[i64], attributes: &[u8]) -> Option<Vec<Write>> {
    let (target, index_shape, source) = (shapes.first()?, shapes.get(1)?, shapes.get(2)?);
    let dim = wrapped_axis(attributes, target.len())?;
    let (target_axes, index_axes, source_axes) = (
        at_least_one_axis(target),
        at_least_one_axis(index_shape),
        at_least_one_axis(source),
    );

    if shape_numel(index_shape) != 0 {
        let off_axis_fits = index_axes
            .iter()
            .zip(&target_axes)
            .enumerate()
            .all(|(axis, (wanted, available))| axis == dim || wanted <= available);
        let source_fits = index_axes
            .iter()
            .zip(&source_axes)
            .all(|(wanted_extent, source_extent)| wanted_extent <= source_extent);
        if target_axes.len() != index_axes.len()
            || source_axes.len() != index_axes.len()
            || !off_axis_fits
            || !source_fits
        {
            return None;
        }
    }

    let mut list = Vec::with_capacity(index.len());
    for (flat, &picked) in index.iter().enumerate() {
        let mut coords = coordinates(flat, &index_axes);
        let source_at = position(&coords, &source_axes);
        coords[dim] = usize::try_from(picked)
            .ok()
            .filter(|&slot| slot < target_axes[dim])?;

        list.push(Write {
            slot: position(&coords, &target_axes),
            source: source_at,
        });
    }

    Some(list)
}

/// Row-major flags of the target positions the mask selects (`None` when the mask
/// does not expand to the target exactly).
fn selected_flags(shapes: &[Vec<usize>], mask: &[f64]) -> Option<Vec<bool>> {
    let (target, mask_shape) = (shapes.first()?, shapes.get(1)?);
    if common_shape(target, mask_shape)? != *target {
        return None;
    }
    Some(
        (0..shape_numel(target))
            .map(|flat| mask[broadcast_position(&coordinates(flat, target), mask_shape)] != 0.0)
            .collect(),
    )
}

/// For each target position the source element it takes, or `None` if it keeps its own.
fn source_of_slot(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
    typed: &TypedInputs,
) -> Option<Vec<Option<usize>>> {
    let slots = shape_numel(shapes.first()?);
    let mut taken = vec![None; slots];

    if family == "masked_scatter" {
        let flags = selected_flags(shapes, inputs.get(1)?)?;
        let mut next = 0;

        for (slot, selected) in flags.into_iter().enumerate() {
            if selected {
                if next >= shape_numel(shapes.get(2)?) {
                    return None;
                }
                taken[slot] = Some(next);
                next += 1;
            }
        }
        return Some(taken);
    }

    let index = typed.integers(1, inputs.get(1)?);
    for write in writes(shapes, &index, attributes)? {
        taken[write.slot] = Some(write.source);
    }

    Some(taken)
}

/// [`forward`] for the finite-difference probes, which perturb F64 points: the
/// sums stay in F64 so the function is the smooth one the derivative describes.
pub(super) fn forward_f64_logical(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> Option<OracleValues> {
    let typed = TypedInputs::default();

    if family == "scatter_add" {
        let list = writes_of(inputs, shapes, attributes, &typed)?;
        let mut sums = inputs.first()?.clone();
        for write in list {
            sums[write.slot] += inputs.get(2)?[write.source];
        }
        return Some(exact(sums, "scatter_add_f64_sum"));
    }

    forward(family, inputs, shapes, attributes, &typed)
}

/// Forward values of `family`, or `None` when the case is outside the definition.
pub(super) fn forward(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
    typed: &TypedInputs,
) -> Option<OracleValues> {
    let (target, source) = (inputs.first()?, inputs.get(2)?);

    if family == "scatter_add" {
        if typed.dtype(0) != "f32" {
            return None;
        }
        return scatter_add_values(
            target,
            source,
            writes_of(inputs, shapes, attributes, typed)?,
        );
    }

    let taken = source_of_slot(family, inputs, shapes, attributes, typed)?;
    let values: Vec<f64> = taken
        .iter()
        .enumerate()
        .map(|(slot, from)| from.map_or(target[slot], |at| source[at]))
        .collect();

    let mut oracle = exact(values, SELECT_EXACT);

    match typed.dtype(0) {
        "f32" => {}
        "bool" => {
            oracle.bool_bytes = Some(
                taken
                    .iter()
                    .enumerate()
                    .map(|(slot, from)| u8::from(from.map_or(target[slot], |at| source[at]) != 0.0))
                    .collect(),
            );
        }
        _ => {
            let (own, other) = (typed.integers(0, target), typed.integers(2, source));
            oracle.bool_bytes = Some(
                taken
                    .iter()
                    .enumerate()
                    .flat_map(|(slot, from)| from.map_or(own[slot], |at| other[at]).to_le_bytes())
                    .collect(),
            );
        }
    }

    Some(oracle)
}

fn writes_of(
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
    typed: &TypedInputs,
) -> Option<Vec<Write>> {
    writes(shapes, &typed.integers(1, inputs.get(1)?), attributes)
}

/// `target + c1 + c2 + ...` per slot in `f32`, in write order. The values are the
/// sequential `f32` result the definition names (ascending logical source order).
fn scatter_add_values(target: &[f64], source: &[f64], list: Vec<Write>) -> Option<OracleValues> {
    let mut sums: Vec<f32> = target.iter().map(|&value| value as f32).collect();

    for write in list {
        sums[write.slot] += source[write.source] as f32;
    }

    let mut oracle = exact(sums.into_iter().map(f64::from).collect(), ASCENDING_F32);
    oracle.signed_zeros = super::types::SignedZeroRule::Exact;

    Some(oracle)
}

/// Gradients of `family` for a cotangent `seed` of the output: one entry per
/// input, empty for the index or mask.
pub(super) fn vjp(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    seed: &[f64],
    (attributes, typed): (&[u8], &TypedInputs),
) -> Option<Vec<Vec<f64>>> {
    let slots = shape_numel(shapes.first()?);
    let source_len = shape_numel(shapes.get(2)?);

    if seed.len() != slots {
        return None;
    }

    let mut base = seed.to_vec();
    let mut source = vec![0.0; source_len];

    if family == "masked_scatter" {
        let flags = selected_flags(shapes, inputs.get(1)?)?;
        let mut next = 0;

        for (slot, selected) in flags.into_iter().enumerate() {
            if selected {
                if next >= source_len {
                    return None;
                }
                source[next] = seed[slot];
                base[slot] = 0.0;
                next += 1;
            }
        }
        return Some(vec![base, Vec::new(), source]);
    }

    let list = writes_of(inputs, shapes, attributes, typed)?;
    // The last write to each slot, by the definition's order.
    let mut last: HashMap<usize, usize> = HashMap::new();

    for (at, write) in list.iter().enumerate() {
        last.insert(write.slot, at);
    }

    for (at, write) in list.iter().enumerate() {
        if family == "scatter_add" {
            source[write.source] = seed[write.slot];
        } else {
            base[write.slot] = 0.0;
            if last[&write.slot] == at {
                source[write.source] = seed[write.slot];
            }
        }
    }

    Some(vec![base, Vec::new(), source])
}

#[cfg(test)]
mod tests;
