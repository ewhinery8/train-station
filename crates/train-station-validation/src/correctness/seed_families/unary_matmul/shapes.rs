//! Heap-rank and empty-batch contractions keep their stored leaf identities.

use crate::contract::{MatmulValidation, SumValidation};
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::dtype_f64::{Operand, fixture};
use crate::correctness::seed_families::spec;
use crate::correctness::{EquivalenceKind, FORWARD_VALUES, VJP_VALUES};
use crate::{ValidationError, ValidationOperation};

pub(super) fn matmul() -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = Vec::new();

    for (name, shape, expanded) in [
        ("shape_heap_rank", vec![2, 1, 1, 1, 1, 1, 1, 2, 3], false),
        ("shape_expanded_leaf", vec![1, 1, 1, 1, 1, 1, 1, 2, 3], true),
        ("shape_empty_batch", vec![0, 2, 3], false),
        (
            "shape_huge_empty",
            vec![1usize << 32, 0, 1usize << 32, 2, 3],
            false,
        ),
    ] {
        let values = (0..shape.iter().product())
            .map(|index| (index % 7) as f64 * 0.25 - 0.75)
            .collect();
        let mut left = Operand::narrow("left", &shape, values).tracked();
        if expanded {
            left = left.expanded(&[2, 1, 1, 1, 1, 1, 1, 2, 3]);
        }

        let right =
            Operand::narrow("right", &[3, 2], vec![1.0, -0.5, 0.25, 2.0, -1.0, 0.5]).tracked();
        let fixture = fixture(&[left, right])?;

        let seed = if shape.contains(&0) {
            vec![]
        } else {
            vec![0.5, -0.75, 1.25, -0.25, -1.0, 0.25, 0.75, -0.5]
        };

        for order in [0, 1] {
            cases.push(order_case(
                MatmulValidation::contract(),
                ("matmul", "matmul_cpu_scalar", name),
                spec(
                    &fixture,
                    (Vec::new(), order, (order == 1).then(|| seed.clone()), false),
                    (
                        if order == 0 {
                            FORWARD_VALUES
                        } else {
                            VJP_VALUES
                        },
                        EquivalenceKind::Direct,
                    ),
                ),
            ));
        }
    }

    Ok(cases)
}

pub(super) fn sum() -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = Vec::new();

    for (name, shape) in [
        ("shape_heap_rank", vec![2, 1, 2, 1, 2, 1, 2, 1, 3]),
        ("shape_huge_empty", vec![1usize << 32, 0, 1usize << 32]),
    ] {
        let values = (0..shape.iter().product())
            .map(|index| (index % 7) as f64 * 0.125 - 0.375)
            .collect();
        let fixture = fixture(&[Operand::narrow("input", &shape, values).tracked()])?;

        for order in [0, 1] {
            cases.push(order_case(
                SumValidation::contract(),
                ("sum", "sum_cpu_scalar", name),
                spec(
                    &fixture,
                    (Vec::new(), order, (order == 1).then(|| vec![-0.75]), false),
                    (
                        if order == 0 {
                            FORWARD_VALUES
                        } else {
                            VJP_VALUES
                        },
                        EquivalenceKind::Direct,
                    ),
                ),
            ));
        }
    }

    Ok(cases)
}
