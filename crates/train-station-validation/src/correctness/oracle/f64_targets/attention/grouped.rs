//! Grouped attention is ordinary attention after repeating contiguous head groups.

use super::{AttentionWords, Evaluation, Interval, WideOperand};

pub(super) fn evaluate(
    operands: &[WideOperand],
    (attributes, seed): (&[u8], Option<&[f64]>),
    half: bool,
) -> Option<Evaluation> {
    let query = operands.first()?;
    let heads = *query.shape.get(query.shape.len().checked_sub(3)?)?;
    let mut expanded = operands.to_vec();
    let mut locations = Vec::new();

    for slot in [1, 2] {
        let input = operands.get(slot)?;
        let axis = input.shape.len().checked_sub(3)?;
        let own_heads = input.shape[axis];

        if own_heads == 0 || heads % own_heads != 0 {
            return None;
        }

        let repetitions = heads / own_heads;
        let row: usize = input.shape[axis + 1..].iter().product();
        let count = input.values.len() * repetitions;
        let indices: Vec<_> = (0..count)
            .map(|index| {
                let prefix = index / (heads * row);
                let head = index / row % heads / repetitions;
                (prefix * own_heads + head) * row + index % row
            })
            .collect();

        expanded[slot].shape[axis] = heads;
        expanded[slot].values = indices.iter().map(|&index| input.values[index]).collect();
        locations.push(indices);
    }

    let mut words = AttentionWords::decode(attributes).ok()?;
    words.0[0] &= !4;
    let mut result = super::evaluate(&expanded, (&words.encode(), seed), half)?;

    for (slot, indices) in [1, 2].into_iter().zip(locations) {
        let mut gradient = vec![Interval::point(0.0); operands[slot].values.len()];

        for (index, contribution) in indices.into_iter().zip(&result.gradients[slot]) {
            let combined = gradient[index].add(*contribution);
            gradient[index] = if half { combined.f32() } else { combined };
        }

        result.gradients[slot] = gradient;
    }

    Some(result)
}
