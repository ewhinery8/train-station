//! Exact dyadic shape fixtures for half sums, means and products.

use train_station::ReduceOptions;

use super::{Scenario, packed};
use crate::correctness::dtype_f64::{Operand, fixture};

pub(super) fn scenarios(family: &str, brain: bool) -> Vec<Scenario> {
    let dtype = if brain { "bf16" } else { "f16" };
    let mut rows = Vec::new();

    for (name, shape, dims, keepdim, expanded) in [
        ("scalar", vec![], vec![], false, false),
        (
            "heap_rank",
            vec![2, 1, 2, 1, 2, 1, 2, 1, 2],
            vec![0, 4, -1],
            false,
            false,
        ),
        (
            "heap_rank_keepdim",
            vec![2, 1, 2, 1, 2, 1, 2, 1, 2],
            vec![-1, 0, 4],
            true,
            false,
        ),
        (
            "expanded_heap_leaf",
            vec![1, 1, 2, 1, 2, 1, 2, 1, 2],
            vec![0, 4, -1],
            false,
            true,
        ),
        (
            "large_empty",
            vec![1 << 30, 1 << 30, 0],
            vec![0, 1],
            false,
            false,
        ),
    ] {
        if family == "sum" && keepdim {
            continue;
        }

        let count = shape.iter().product();
        let words = vec![super::encode(1.0, brain); count];
        let mut input =
            Operand::half_bits("input", &shape, (dtype, &words, vec![1.0; count])).tracked();
        let mut logical_shape = shape.clone();
        if expanded {
            logical_shape[0] = 2;
            input = input.expanded(&logical_shape);
        }

        let axes: Vec<_> = if family == "sum" || dims.is_empty() {
            (0..logical_shape.len()).collect()
        } else {
            dims.iter()
                .map(|&axis: &isize| axis.rem_euclid(logical_shape.len() as isize) as usize)
                .collect()
        };

        let output_shape: Vec<_> = logical_shape
            .iter()
            .enumerate()
            .filter_map(|(axis, &extent)| {
                if axes.contains(&axis) {
                    keepdim.then_some(1)
                } else {
                    Some(extent)
                }
            })
            .collect();

        let outputs = output_shape.iter().product();
        let extent: usize = axes.iter().map(|&axis| logical_shape[axis]).product();

        let seed: Vec<_> = (0..outputs)
            .map(|index| [-0.5, 1.5, 0.0, -1.0][index % 4])
            .collect();

        let output = vec![
            if matches!(family, "sum" | "sum_dims") {
                extent as f32
            } else if family == "mean" && extent == 0 {
                f32::NAN
            } else {
                1.0
            };
            outputs
        ];

        let gradients: Vec<_> = (0..count)
            .map(|index| {
                let group = if outputs <= 1 {
                    0
                } else {
                    ((index >> 3) & 1) * 2 + ((index >> 1) & 1)
                };
                let partial = if family == "mean" {
                    seed[group] / extent as f32
                } else {
                    seed[group]
                };
                partial * if expanded { 2.0 } else { 1.0 }
            })
            .collect();

        rows.push(Scenario {
            name: format!("half_{dtype}_n10_reduce_{name}"),
            fixture: fixture(&[input]).expect("half reduction shape fixture"),
            output: packed(&output, &output_shape, brain, false),
            gradients: vec![packed(&gradients, &shape, brain, false)],
            attributes: if family == "sum" {
                Vec::new()
            } else {
                ReduceOptions::new(dims, keepdim).encode()
            },
            seed,
            brain,
        });
    }

    rows
}
