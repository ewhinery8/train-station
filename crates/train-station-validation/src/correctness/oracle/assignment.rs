//! Typed assignment oracle: marker maps from the exact basic-index evaluator say which
//! operand supplies each destination position. Callers gather encoded bytes and fold
//! cotangents from that map, so no Tensor arithmetic or conversion decides the expectation.

use crate::correctness::oracle::eval_index;

/// The operand element a destination position holds after `set_index_`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::correctness) enum Source {
    /// The destination's own logical element.
    Dest(usize),
    /// The value's logical element, after broadcasting onto the region.
    Value(usize),
}

/// Per destination logical position, the operand element it holds. `None` when the exact
/// evaluator rejects the specs or the value does not broadcast onto the region.
pub(in crate::correctness) fn sources(
    shapes: (&[usize], &[usize]),
    attributes: &[u8],
) -> Option<Vec<Source>> {
    let (dest, value) = shapes;
    let dest_count: usize = dest.iter().product();
    let value_count: usize = value.iter().product();
    let markers = [
        (0..dest_count).map(|index| index as f64).collect(),
        (0..value_count)
            .map(|index| (dest_count + index) as f64)
            .collect(),
    ];

    let located =
        eval_index::set_index_values(&markers, &[dest.to_vec(), value.to_vec()], attributes)?;

    Some(
        located
            .values
            .into_iter()
            .map(|marker| {
                let marker = marker as usize;
                if marker < dest_count {
                    Source::Dest(marker)
                } else {
                    Source::Value(marker - dest_count)
                }
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests;
