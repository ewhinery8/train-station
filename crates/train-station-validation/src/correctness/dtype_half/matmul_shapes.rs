//! Small dyadic contractions isolate shape and leaf accumulation from numerical error.

use super::{Scenario, operand, packed};
use crate::correctness::operand_view::Read;
use crate::{Fixture, StorageBase};

pub(in crate::correctness) mod native_zero;

#[cfg(all(test, feature = "libtorch-reference"))]
mod tests;

pub(super) fn scenarios(brain: bool) -> Vec<Scenario> {
    [
        ("dot", vec![3], vec![3], false),
        ("vector_matrix", vec![3], vec![3, 2], false),
        ("matrix_vector", vec![2, 3], vec![3], false),
        ("broadcast", vec![2, 2, 3], vec![3, 2], false),
        (
            "heap_rank",
            vec![2, 1, 1, 1, 1, 1, 1, 2, 3],
            vec![3, 2],
            false,
        ),
        (
            "expanded_leaf",
            vec![1, 1, 1, 1, 1, 1, 1, 2, 3],
            vec![3, 2],
            true,
        ),
        ("empty_batch", vec![0, 2, 3], vec![3, 2], false),
        ("empty_m", vec![0, 3], vec![3, 2], false),
        (
            "huge_empty",
            vec![1usize << 32, 0, 1usize << 32, 2, 3],
            vec![3, 2],
            false,
        ),
    ]
    .into_iter()
    .map(|(name, left, right, expanded)| make(brain, name, (left, right, expanded)))
    .collect()
}

fn make(brain: bool, name: &str, shapes: (Vec<usize>, Vec<usize>, bool)) -> Scenario {
    let (left_shape, right_shape, expanded) = shapes;
    let left: Vec<_> = (0..left_shape.iter().product())
        .map(|index| (index % 7) as f32 * 0.125 - 0.375)
        .collect();
    let right: Vec<_> = (0..right_shape.iter().product())
        .map(|index| (index % 5) as f32 * 0.25 - 0.5)
        .collect();

    let read = if expanded {
        Read::Expanded(vec![2, 1, 1, 1, 1, 1, 1, 2, 3])
    } else {
        Read::Identity
    };
    let logical_shape = read.view_shape(&left_shape);
    let logical = read.logical(&left_shape, &left);
    let vector_left = left_shape.len() == 1;
    let vector_right = right_shape.len() == 1;

    let rows = if vector_left {
        1
    } else {
        left_shape[left_shape.len() - 2]
    };
    let inner = *left_shape.last().unwrap();
    let columns = if vector_right {
        1
    } else {
        *right_shape.last().unwrap()
    };

    let prefix = &logical_shape[..logical_shape.len().saturating_sub(2)];
    let batches: usize = prefix.iter().product();
    let mut shape = prefix.to_vec();
    if !vector_left {
        shape.push(rows);
    }
    if !vector_right {
        shape.push(columns);
    }

    let seed: Vec<_> = (0..batches * rows * columns)
        .map(|index| [0.5, -0.75, 1.25, -0.25][index % 4])
        .collect();

    let mut output = vec![0.0; seed.len()];
    let mut left_gradient = vec![0.0; left.len()];
    let mut right_gradient = vec![0.0; right.len()];

    for batch in 0..batches {
        for row in 0..rows {
            for column in 0..columns {
                let out = (batch * rows + row) * columns + column;
                for step in 0..inner {
                    let logical_index = (batch * rows + row) * inner + step;
                    let stored_index = if expanded {
                        row * inner + step
                    } else {
                        logical_index
                    };
                    let right_index = step * columns + column;
                    output[out] += logical[logical_index] * right[right_index];
                    left_gradient[stored_index] += seed[out] * right[right_index];
                    right_gradient[right_index] += seed[out] * logical[logical_index];
                }
            }
        }
    }

    let (left_base, _) = operand("left", &left, &left_shape, (brain, false));
    let left_tensor = read.tensor((&left_shape, 2), ("left", "left", Some("leaf-left".into())));
    let (right_base, right_tensor) = operand("right", &right, &right_shape, (brain, false));
    let bases: Vec<StorageBase> = vec![left_base, right_base];

    Scenario {
        name: format!("half_{}_shape_{name}", if brain { "bf16" } else { "f16" }),
        fixture: Fixture::new(bases, vec![left_tensor, right_tensor]),
        output: packed(&output, &shape, brain, false),
        gradients: vec![
            packed(&left_gradient, &left_shape, brain, false),
            packed(&right_gradient, &right_shape, brain, false),
        ],
        attributes: vec![],
        seed,
        brain,
    }
}
