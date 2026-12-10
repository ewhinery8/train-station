//! Exact logical oracle for `gather`, `index_select`, `masked_select` and `masked_fill_`.
//!
//! Each operation is stated as a *source map*: for output position `k`, the
//! row-major position of the source element it reads. The map comes straight
//! from the definition (`out[i][j][k] = self[index[i][j][k]][j][k]`, an
//! `index_select` row for every index, the true positions of the broadcast
//! common shape in row-major order) with explicit coordinates, so it shares no
//! traversal with the kernels, which walk strides and blocks. Forward values
//! are the source read through the map; the gradient adds the cotangent back
//! through it.
//!
//! Indices arrive through [`TypedInputs`]: the logical F32 form of an I64 index
//! is exact only below `2^24`, so the exact integers ride beside it.

use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::oracle::eval::{OracleValues, exact};

/// Exactness label of a selection: every output element is a copy of one input element.
pub(super) const SELECT_EXACT: &str = "select_exact";

const FAMILIES: [&str; 4] = ["gather", "index_select", "masked_select", "masked_fill"];

/// Dtypes and exact integers of the fixture inputs that the F32 logical form cannot carry.
///
/// An empty value means every input is F32, which is what the legacy callers pass.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TypedInputs {
    /// Dtype name of each input (`"f32"`, `"bool"` or `"i64"`).
    pub dtypes: Vec<&'static str>,
    /// Exact values of each I64 input, `None` for the others.
    pub exact_i64: Vec<Option<Vec<i64>>>,
}

impl TypedInputs {
    pub(super) fn dtype(&self, slot: usize) -> &'static str {
        self.dtypes.get(slot).copied().unwrap_or("f32")
    }

    /// The integers of input `slot`: the exact channel, else its logical values.
    pub(super) fn integers(&self, slot: usize, logical: &[f64]) -> Vec<i64> {
        match self.exact_i64.get(slot) {
            Some(Some(values)) => values.clone(),
            _ => logical.iter().map(|value| *value as i64).collect(),
        }
    }
}

/// Whether `family` is evaluated here.
pub(super) fn handles(family: &str) -> bool {
    FAMILIES.contains(&family) || super::eval_scatter::handles(family)
}

/// Row-major coordinates of `flat` in `shape` (a scalar has none).
pub(super) fn coordinates(flat: usize, shape: &[usize]) -> Vec<usize> {
    let mut left = flat;
    let mut coords = vec![0; shape.len()];

    for axis in (0..shape.len()).rev() {
        coords[axis] = left % shape[axis];
        left /= shape[axis];
    }

    coords
}

/// Row-major position of `coords` in `shape`.
pub(super) fn position(coords: &[usize], shape: &[usize]) -> usize {
    coords
        .iter()
        .zip(shape)
        .fold(0, |flat, (&coord, &extent)| flat * extent + coord)
}

/// Position in an operand of `shape` of the common-shape position `coords`
/// (right-aligned; an extent of one repeats).
pub(super) fn broadcast_position(coords: &[usize], shape: &[usize]) -> usize {
    let lead = coords.len() - shape.len();
    let own: Vec<usize> = shape
        .iter()
        .enumerate()
        .map(|(axis, &extent)| if extent == 1 { 0 } else { coords[lead + axis] })
        .collect();

    position(&own, shape)
}

pub(super) fn common_shape(left: &[usize], right: &[usize]) -> Option<Vec<usize>> {
    let rank = left.len().max(right.len());
    (0..rank)
        .map(|back| {
            let at = |shape: &[usize]| {
                shape
                    .len()
                    .checked_sub(rank - back)
                    .map_or(1, |axis| shape[axis])
            };
            let (left_extent, right_extent) = (at(left), at(right));
            (left_extent == right_extent || left_extent == 1 || right_extent == 1).then_some(
                if left_extent == 1 {
                    right_extent
                } else {
                    left_extent
                },
            )
        })
        .collect()
}

/// A rank-0 shape as the one-axis shape ATen treats it as.
pub(super) fn at_least_one_axis(shape: &[usize]) -> Vec<usize> {
    if shape.is_empty() {
        vec![1]
    } else {
        shape.to_vec()
    }
}

pub(super) fn wrapped_axis(attributes: &[u8], rank: usize) -> Option<usize> {
    let bytes: [u8; 8] = attributes.get(..8)?.try_into().ok()?;
    let extent = rank.max(1) as i64;
    let dim = i64::from_le_bytes(bytes);
    (-extent..extent)
        .contains(&dim)
        .then(|| usize::try_from(if dim < 0 { dim + extent } else { dim }).ok())?
}

/// `out[k] = self[source[k]]`.
struct SourceMap {
    source: Vec<usize>,
}

fn gather_map(shapes: &[Vec<usize>], index: &[i64], attributes: &[u8]) -> Option<SourceMap> {
    let (table, index_shape) = (shapes.first()?, shapes.get(1)?);
    let dim = wrapped_axis(attributes, table.len())?;
    let (table_axes, index_axes) = (at_least_one_axis(table), at_least_one_axis(index_shape));

    if shape_numel(index_shape) != 0
        && (table_axes.len() != index_axes.len()
            || index_axes
                .iter()
                .zip(&table_axes)
                .enumerate()
                .any(|(axis, (wanted, available))| axis != dim && wanted > available))
    {
        return None;
    }

    let mut source = Vec::with_capacity(index.len());
    for (k, &picked) in index.iter().enumerate() {
        let mut coords = coordinates(k, &index_axes);
        coords[dim] = usize::try_from(picked)
            .ok()
            .filter(|&position| position < table_axes[dim])?;
        source.push(position(&coords, &table_axes));
    }

    Some(SourceMap { source })
}

fn index_select_map(shapes: &[Vec<usize>], index: &[i64], attributes: &[u8]) -> Option<SourceMap> {
    let (table, index_shape) = (shapes.first()?, shapes.get(1)?);
    let dim = wrapped_axis(attributes, table.len())?;

    if index_shape.len() > 1 || (table.is_empty() && index.len() != 1) {
        return None;
    }

    let table_axes = at_least_one_axis(table);
    let mut out_axes = table_axes.clone();
    out_axes[dim] = index.len();

    let mut source = Vec::with_capacity(shape_numel(&out_axes));

    for k in 0..shape_numel(&out_axes) {
        let mut coords = coordinates(k, &out_axes);
        coords[dim] = usize::try_from(index[coords[dim]])
            .ok()
            .filter(|&position| position < table_axes[dim])?;
        source.push(position(&coords, &table_axes));
    }

    Some(SourceMap { source })
}

fn masked_select_map(shapes: &[Vec<usize>], mask: &[f64]) -> Option<SourceMap> {
    let (table, mask_shape) = (shapes.first()?, shapes.get(1)?);
    let common = common_shape(table, mask_shape)?;
    let source = (0..shape_numel(&common))
        .filter_map(|flat| {
            let coords = coordinates(flat, &common);
            (mask[broadcast_position(&coords, mask_shape)] != 0.0)
                .then(|| broadcast_position(&coords, table))
        })
        .collect::<Vec<_>>();
    Some(SourceMap { source })
}

/// The map of `family` (not `masked_fill`, which keeps every position).
fn source_map(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
    typed: &TypedInputs,
) -> Option<SourceMap> {
    let second = inputs.get(1)?;

    match family {
        "gather" => gather_map(shapes, &typed.integers(1, second), attributes),
        "index_select" => index_select_map(shapes, &typed.integers(1, second), attributes),
        _ => masked_select_map(shapes, second),
    }
}

/// Mask positions of `masked_fill`: whether each self position is filled.
fn fill_flags(shapes: &[Vec<usize>], mask: &[f64]) -> Option<Vec<bool>> {
    let (table, mask_shape) = (shapes.first()?, shapes.get(1)?);
    if common_shape(table, mask_shape)? != *table {
        return None;
    }

    Some(
        (0..shape_numel(table))
            .map(|flat| mask[broadcast_position(&coordinates(flat, table), mask_shape)] != 0.0)
            .collect(),
    )
}

fn fill_value(attributes: &[u8]) -> Option<f64> {
    let bytes: [u8; 4] = attributes.get(..4)?.try_into().ok()?;
    Some(f64::from(f32::from_le_bytes(bytes)))
}

/// [`forward`] for callers that carry only F32 logical values (finite differences);
/// `None` for a family that is not a selection.
pub(super) fn forward_f32_logical(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> Option<OracleValues> {
    if super::eval_scatter::handles(family) {
        return super::eval_scatter::forward_f64_logical(family, inputs, shapes, attributes);
    }
    handles(family).then(|| forward(family, inputs, shapes, attributes, &TypedInputs::default()))?
}

/// [`vjp`] for callers that carry only F32 logical values; `None` for a family that
/// is not a selection.
pub(super) fn vjp_f32_logical(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    seed: &[f64],
    attributes: &[u8],
) -> Option<Vec<Vec<f64>>> {
    if !handles(family) {
        return None;
    }
    vjp(
        family,
        inputs,
        shapes,
        seed,
        (attributes, &TypedInputs::default()),
    )
}

/// Forward values of `family`, or `None` when the case is outside the definition.
pub(super) fn forward(
    family: &str,
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
    typed: &TypedInputs,
) -> Option<OracleValues> {
    if super::eval_scatter::handles(family) {
        return super::eval_scatter::forward(family, inputs, shapes, attributes, typed);
    }

    let table = inputs.first()?;
    if family == "masked_fill" {
        if typed.dtype(0) != "f32" {
            return None;
        }
        let flags = fill_flags(shapes, inputs.get(1)?)?;
        let value = fill_value(attributes)?;
        let out = table
            .iter()
            .zip(flags)
            .map(|(&kept, filled)| if filled { value } else { kept })
            .collect();
        return Some(exact(out, SELECT_EXACT));
    }

    let map = source_map(family, inputs, shapes, attributes, typed)?;
    let values: Vec<f64> = map.source.iter().map(|&at| table[at]).collect();
    let mut oracle = exact(values, SELECT_EXACT);

    match typed.dtype(0) {
        "f32" => {}
        "bool" => {
            oracle.bool_bytes = Some(
                map.source
                    .iter()
                    .map(|&at| u8::from(table[at] != 0.0))
                    .collect(),
            );
        }
        _ => {
            let words = typed.integers(0, table);
            oracle.bool_bytes = Some(
                map.source
                    .iter()
                    .flat_map(|&at| words[at].to_le_bytes())
                    .collect(),
            );
        }
    }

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
    if super::eval_scatter::handles(family) {
        return super::eval_scatter::vjp(family, inputs, shapes, seed, (attributes, typed));
    }

    let table_shape = shapes.first()?;
    let mut grad = vec![0.0; shape_numel(table_shape)];

    if family == "masked_fill" {
        let flags = fill_flags(shapes, inputs.get(1)?)?;
        if seed.len() != grad.len() {
            return None;
        }
        for ((slot, filled), &cotangent) in grad.iter_mut().zip(flags).zip(seed) {
            *slot = if filled { 0.0 } else { cotangent };
        }
        return Some(vec![grad, Vec::new()]);
    }

    let map = source_map(family, inputs, shapes, attributes, typed)?;
    if seed.len() != map.source.len() {
        return None;
    }

    if family == "masked_select" {
        masked_select_gradient(shapes, inputs.get(1)?, seed, &mut grad)?;
    } else {
        for (&at, &cotangent) in map.source.iter().zip(seed) {
            grad[at] += cotangent;
        }
    }

    Some(vec![grad, Vec::new()])
}

/// A selected position carries its cotangent, an unselected one `+0`; a source
/// that was broadcast sums the positions it fed, one that was not keeps its own.
fn masked_select_gradient(
    shapes: &[Vec<usize>],
    mask: &[f64],
    seed: &[f64],
    grad: &mut [f64],
) -> Option<()> {
    let (table, mask_shape) = (shapes.first()?, shapes.get(1)?);
    let common = common_shape(table, mask_shape)?;

    let mut next = 0;

    for flat in 0..shape_numel(&common) {
        let coords = coordinates(flat, &common);
        let contribution = if mask[broadcast_position(&coords, mask_shape)] != 0.0 {
            next += 1;
            seed[next - 1]
        } else {
            0.0
        };

        let slot = &mut grad[broadcast_position(&coords, table)];
        if *table == common {
            *slot = contribution;
        } else {
            *slot += contribution;
        }
    }

    Some(())
}

#[cfg(test)]
mod tests;

pub(in crate::correctness) mod typed;
