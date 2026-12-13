//! Exact logical oracle for basic index and snapshot assignment.
//!
//! The oracle works from the parent side. It lists the coordinates each slice
//! keeps with the Python `range(start, stop, step)` rule, then asks of every
//! parent position whether a spec selects it and which region position it
//! feeds. The candidate walks the other way, from the region to the parent, and
//! uses closed-form lengths, so the two share no formula. A gradient is a
//! gather, never a sum, wherever the map is injective, so `-0` stays `-0`.
//!
//! Slice bounds follow NumPy. ATen 2.14 rejects a negative step, so that path
//! is checked here and not against LibTorch.

use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::oracle::eval::{OracleValues, exact};
use crate::correctness::oracle::eval_broadcast::unravel;

const OMITTED: i64 = i64::MIN;

pub(super) fn index_shape(shape: &[usize], attributes: &[u8]) -> Option<Vec<usize>> {
    Some(Selection::of(shape, attributes)?.region)
}

pub(super) fn index_values(
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> Option<OracleValues> {
    let shape = shapes.first()?;
    let values = inputs.first()?;
    let selection = Selection::of(shape, attributes)?;
    let mut output = vec![0.0; shape_numel(&selection.region)];

    for (position, value) in values.iter().enumerate() {
        if let Some(coords) = selection.region_coords(&unravel(position, shape)) {
            output[ravel(&coords, &selection.region)] = *value;
        }
    }

    Some(exact(output, "index_exact"))
}

pub(super) fn index_vjp(
    shapes: &[Vec<usize>],
    seed: &[f64],
    attributes: &[u8],
) -> Option<Vec<Vec<f64>>> {
    let shape = shapes.first()?;
    let selection = Selection::of(shape, attributes)?;

    if seed.len() != shape_numel(&selection.region) {
        return None;
    }
    let mut grad = vec![0.0; shape_numel(shape)];

    for (position, slot) in grad.iter_mut().enumerate() {
        if let Some(coords) = selection.region_coords(&unravel(position, shape)) {
            *slot = seed[ravel(&coords, &selection.region)];
        }
    }

    Some(vec![grad])
}

pub(super) fn set_index_values(
    inputs: &[Vec<f64>],
    shapes: &[Vec<usize>],
    attributes: &[u8],
) -> Option<OracleValues> {
    let (base_shape, value_shape) = (shapes.first()?, shapes.get(1)?);
    let selection = Selection::of(base_shape, attributes)?;

    if !selection.accepts(value_shape) {
        return None;
    }

    let mut output = inputs.first()?.clone();

    for (position, slot) in output.iter_mut().enumerate() {
        if let Some(coords) = selection.region_coords(&unravel(position, base_shape)) {
            *slot = inputs.get(1)?[value_slot(&coords, value_shape)];
        }
    }

    Some(exact(output, "index_exact"))
}

pub(super) fn set_index_vjp(
    shapes: &[Vec<usize>],
    seed: &[f64],
    attributes: &[u8],
) -> Option<Vec<Vec<f64>>> {
    let (base_shape, value_shape) = (shapes.first()?, shapes.get(1)?);
    let selection = Selection::of(base_shape, attributes)?;

    if seed.len() != shape_numel(base_shape) || !selection.accepts(value_shape) {
        return None;
    }

    let mut base = seed.to_vec();
    let mut value = vec![0.0; shape_numel(value_shape)];

    for (position, slot) in base.iter_mut().enumerate() {
        if let Some(coords) = selection.region_coords(&unravel(position, base_shape)) {
            value[value_slot(&coords, value_shape)] += seed[position];
            *slot = 0.0;
        }
    }

    Some(vec![base, value])
}

/// What one parent axis contributes.
enum ParentAxis {
    /// Fixed at this coordinate; the axis is dropped.
    Fixed(usize),
    /// Keeps these coordinates, in order, as region axis `region`.
    Listed { kept: Vec<i128>, region: usize },
}

/// A basic index resolved against a parent shape.
struct Selection {
    axes: Vec<ParentAxis>,
    /// Region extents in order, new axes included.
    region: Vec<usize>,
}

impl Selection {
    fn of(shape: &[usize], attributes: &[u8]) -> Option<Self> {
        let terms = decode(attributes)?;
        let ellipses = terms
            .iter()
            .filter(|term| matches!(term, Term::Ellipsis))
            .count();
        let consumed = terms
            .iter()
            .filter(|term| matches!(term, Term::Pick(_) | Term::Slice(..)))
            .count();

        if ellipses > 1 || consumed > shape.len() {
            return None;
        }

        let full = || Term::Slice(None, None, 1);
        let mut expanded = Vec::new();

        for term in terms {
            if matches!(term, Term::Ellipsis) {
                expanded.extend((0..shape.len() - consumed).map(|_| full()));
            } else {
                expanded.push(term);
            }
        }

        if ellipses == 0 {
            expanded.extend((0..shape.len() - consumed).map(|_| full()));
        }

        let mut selection = Self {
            axes: Vec::new(),
            region: Vec::new(),
        };

        let mut sizes = shape.iter();
        for term in expanded {
            match term {
                Term::NewAxis => selection.region.push(1),
                Term::Pick(index) => {
                    let size = i128::from(i64::try_from(*sizes.next()?).ok()?);
                    let wrapped = if index < 0 {
                        i128::from(index) + size
                    } else {
                        i128::from(index)
                    };

                    if !(0..size).contains(&wrapped) {
                        return None;
                    }
                    selection
                        .axes
                        .push(ParentAxis::Fixed(usize::try_from(wrapped).ok()?));
                }
                Term::Slice(start, stop, step) => {
                    let size = i128::from(i64::try_from(*sizes.next()?).ok()?);
                    let kept = kept_coordinates(size, (start, stop, step))?;
                    let region = selection.region.len();
                    selection.region.push(kept.len());
                    selection.axes.push(ParentAxis::Listed { kept, region });
                }
                Term::Ellipsis => return None,
            }
        }

        Some(selection)
    }

    /// Region coordinates a parent position feeds, or `None` when unselected.
    fn region_coords(&self, parent: &[usize]) -> Option<Vec<usize>> {
        let mut coords = vec![0; self.region.len()];

        for (&coordinate, axis) in parent.iter().zip(&self.axes) {
            match axis {
                ParentAxis::Fixed(index) if *index == coordinate => {}
                ParentAxis::Fixed(_) => return None,
                ParentAxis::Listed { kept, region } => {
                    coords[*region] = kept.iter().position(|&kept| kept == coordinate as i128)?;
                }
            }
        }

        Some(coords)
    }

    /// Whether `value` broadcasts onto the region: aligned on the right, every
    /// dimension equal or 1, and every extra leading dimension 1.
    fn accepts(&self, value: &[usize]) -> bool {
        value.iter().rev().enumerate().all(|(from_end, &extent)| {
            let region = self
                .region
                .len()
                .checked_sub(from_end + 1)
                .map(|axis| self.region[axis]);
            extent == 1 || region == Some(extent)
        })
    }
}

/// Coordinates `range(start, stop, step)` visits after Python's clamping.
fn kept_coordinates(size: i128, bounds: (Option<i64>, Option<i64>, i64)) -> Option<Vec<i128>> {
    let (start, stop, step) = bounds;

    if step == 0 {
        return None;
    }

    let step = i128::from(step);
    let clamp = |bound: Option<i64>, default: i128| match bound {
        None => default,
        Some(value) => {
            let value = i128::from(value);
            let value = if value < 0 { value + size } else { value };
            if value < 0 {
                if step < 0 { -1 } else { 0 }
            } else if value >= size {
                if step < 0 { size - 1 } else { size }
            } else {
                value
            }
        }
    };

    let first = clamp(start, if step < 0 { size - 1 } else { 0 });
    let end = clamp(stop, if step < 0 { -1 } else { size });

    let mut kept = Vec::new();
    let mut at = first;
    while (step > 0 && at < end) || (step < 0 && at > end) {
        kept.push(at);
        at += step;
    }

    Some(kept)
}

/// Flat value slot for a region position: extent-1 and missing dimensions broadcast.
fn value_slot(region: &[usize], value: &[usize]) -> usize {
    let mut slot = 0usize;

    for (from_end, &extent) in value.iter().rev().enumerate() {
        let coordinate = match region.len().checked_sub(from_end + 1) {
            Some(axis) if extent != 1 => region[axis],
            _ => 0,
        };
        let stride: usize = value[value.len() - from_end..].iter().product();
        slot += coordinate * stride;
    }

    slot
}

enum Term {
    Pick(i64),
    Slice(Option<i64>, Option<i64>, i64),
    Ellipsis,
    NewAxis,
}

/// Terms from `count` then four words each: tag, first, second, step.
/// Tags: 0 integer, 1 slice, 2 ellipsis, 3 new axis. `i64::MIN` omits an endpoint.
fn decode(attributes: &[u8]) -> Option<Vec<Term>> {
    let count = usize::try_from(read_i64(attributes, 0)?).ok()?;

    if attributes.len() != 8 + count * 32 {
        return None;
    }

    let omitted = |value: i64| (value != OMITTED).then_some(value);

    (0..count)
        .map(|term| {
            let at = 8 + term * 32;
            let (first, second) = (
                read_i64(attributes, at + 8)?,
                read_i64(attributes, at + 16)?,
            );

            match read_i64(attributes, at)? {
                0 => Some(Term::Pick(first)),
                1 => Some(Term::Slice(
                    omitted(first),
                    omitted(second),
                    read_i64(attributes, at + 24)?,
                )),
                2 => Some(Term::Ellipsis),
                3 => Some(Term::NewAxis),
                _ => None,
            }
        })
        .collect()
}

fn read_i64(bytes: &[u8], at: usize) -> Option<i64> {
    let slice = bytes.get(at..at + 8)?;
    Some(i64::from_le_bytes(slice.try_into().ok()?))
}

pub(super) fn ravel(coords: &[usize], shape: &[usize]) -> usize {
    coords
        .iter()
        .zip(shape)
        .fold(0, |slot, (&coordinate, &extent)| slot * extent + coordinate)
}

#[cfg(test)]
mod tests;
