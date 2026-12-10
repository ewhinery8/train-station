//! Batch broadcasting, heap-rank metadata and expanded integer operands.

use super::{Scenario, encode, operand, square, value};

pub(super) fn matmul(dtype: &'static str) -> Vec<Scenario> {
    let left = [1, 2, 3, 4].map(|number| encode(dtype, number));
    let right = [5, 6, 7, 8].map(|number| encode(dtype, number));
    let expected = square(dtype).bytes().repeat(2);
    let heap = [2, 1, 1, 1, 1, 1, 1, 2, 2];
    let stored = [1, 1, 1, 1, 1, 1, 1, 2, 2];
    let huge = 1usize << 32;

    vec![
        value(
            "matmul",
            dtype,
            "shape_broadcast",
            vec![
                operand("left", dtype, &[2, 2], &left),
                operand("right", dtype, &[2, 2, 2], &[right.as_slice(); 2].concat()),
            ],
            &[2, 2, 2],
            expected.clone(),
        ),
        value(
            "matmul",
            dtype,
            "shape_heap_rank",
            vec![
                operand("left", dtype, &heap, &[left.as_slice(); 2].concat()),
                operand("right", dtype, &[2, 2], &right),
            ],
            &heap,
            expected.clone(),
        ),
        value(
            "matmul",
            dtype,
            "shape_expanded",
            vec![
                operand("left", dtype, &stored, &left).expanded(&heap),
                operand("right", dtype, &[2, 2], &right),
            ],
            &heap,
            expected,
        ),
        value(
            "matmul",
            dtype,
            "shape_huge_empty",
            vec![
                operand("left", dtype, &[huge, 0, huge, 2, 2], &[]),
                operand("right", dtype, &[2, 2], &right),
            ],
            &[huge, 0, huge, 2, 2],
            vec![],
        ),
    ]
}
