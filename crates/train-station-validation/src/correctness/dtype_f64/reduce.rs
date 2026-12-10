//! Scenario tables of the F64 reductions: full-reduce `sum` and `matmul`.

use train_station::ErrorKind;

use super::{Operand, Scenario};
use crate::correctness::dtype_f64::values::{
    TEAM_ELEMENTS, TEAM_GRAD_ELEMENTS, ordinary, reduction,
};

/// Block and lane boundaries of the canonical tree (`W = 32` lanes, `B = 512` elements).
const SUM_SIZES: &[usize] = &[
    0, 1, 2, 3, 7, 8, 9, 31, 32, 33, 63, 64, 65, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025,
    2047, 2048, 2049,
];

/// Scenarios of `sum_f64`.
pub(super) fn sum() -> Vec<Scenario> {
    let mut out = vec![
        Scenario::forward(
            "full_reduce",
            vec![Operand::wide("input", &[6], reduction(6, 1))],
        ),
        // 1 plus a million 1e-9 steps cannot survive an F32 accumulator (or F32 operands).
        Scenario::forward(
            "accumulation",
            vec![Operand::wide(
                "input",
                &[1 << 16],
                std::iter::once(1.0)
                    .chain(std::iter::repeat_n(2.0f64.powi(-34), (1 << 16) - 1))
                    .collect(),
            )],
        ),
        // Cancellation: the exact sum is 1 while partial sums reach 1e16.
        Scenario::forward(
            "cancellation",
            vec![Operand::wide(
                "input",
                &[8],
                vec![
                    1.0e16,
                    1.0,
                    -1.0e16,
                    0.25,
                    3.0e15,
                    -3.0e15,
                    0.5,
                    2.0f64.powi(-20),
                ],
            )],
        ),
        Scenario::forward(
            "nan_inf",
            vec![Operand::wide(
                "input",
                &[6],
                vec![1.0, f64::NAN, 3.0, 4.0, 5.0, 6.0],
            )],
        ),
        Scenario::forward(
            "infinity",
            vec![Operand::wide(
                "input",
                &[5],
                vec![1.0, f64::INFINITY, 3.0, 4.0, f64::INFINITY],
            )],
        ),
        Scenario::forward(
            "infinity_cancel",
            vec![Operand::wide(
                "input",
                &[4],
                vec![1.0, f64::INFINITY, f64::NEG_INFINITY, 4.0],
            )],
        ),
        Scenario::forward(
            "view",
            vec![Operand::wide("input", &[9, 64], reduction(576, 2)).transposed()],
        ),
        Scenario::forward(
            "strided_blocks",
            vec![Operand::wide("input", &[600, 40], reduction(24_000, 3)).transposed()],
        ),
        Scenario::forward(
            "offset",
            vec![Operand::wide("input", &[1030], reduction(1030, 4)).offset(3)],
        ),
        Scenario::forward(
            "expanded",
            vec![Operand::wide("input", &[1, 700], reduction(700, 5)).expanded(&[3, 700])],
        ),
        Scenario::forward(
            "large_team",
            vec![Operand::wide(
                "input",
                &[TEAM_ELEMENTS],
                reduction(TEAM_ELEMENTS, 6),
            )],
        ),
        Scenario::forward(
            "automatic",
            vec![Operand::wide("input", &[4], reduction(4, 7))],
        )
        .dispatch(),
    ];

    for &count in SUM_SIZES {
        out.push(Scenario::forward(
            format!("width_{count}"),
            vec![Operand::wide(
                "input",
                &[count],
                reduction(count, 100 + count as u64),
            )],
        ));
    }

    let vjp = |name: &str, input: Operand| Scenario::vjp("sum_f64", name, vec![input]);
    out.push(vjp(
        "full_reduce",
        Operand::wide("input", &[37], reduction(37, 9)).tracked(),
    ));
    out.push(vjp(
        "view",
        Operand::wide("input", &[5, 7], reduction(35, 10))
            .transposed()
            .tracked(),
    ));
    out.push(vjp(
        "expanded",
        Operand::wide("input", &[1, 9], reduction(9, 11))
            .expanded(&[4, 9])
            .tracked(),
    ));
    out.push(vjp(
        "team4_grad",
        Operand::wide(
            "input",
            &[TEAM_GRAD_ELEMENTS],
            reduction(TEAM_GRAD_ELEMENTS, 12),
        )
        .tracked(),
    ));

    for (name, shape, values) in [
        (
            "n10_heap_rank",
            vec![2, 1, 2, 1, 2, 1, 2, 1, 2],
            reduction(32, 117),
        ),
        ("n10_large_empty", vec![1 << 30, 1 << 30, 0], vec![]),
    ] {
        let input = Operand::wide("input", &shape, values);
        out.push(Scenario::forward(name, vec![input.clone()]));
        out.push(vjp(name, input.tracked()).seeded(vec![-0.75]));
    }

    out
}

fn shape_of(name: &str, shape: &[usize], seed: u64) -> Operand {
    Operand::wide(name, shape, ordinary(shape.iter().product(), seed))
}

/// Matrix products that cover the 6x8 (AVX2) and 14x16 (AVX-512) tile edges, K tails, vectors,
/// batches and the empty reductions.
const MATMUL_FORWARD: &[(&str, &[usize], &[usize])] = &[
    ("matrix", &[5, 7], &[7, 6]),
    ("vector_matrix", &[7], &[7, 6]),
    ("matrix_vector", &[5, 7], &[7]),
    ("dot", &[9], &[9]),
    ("batch", &[3, 5, 7], &[3, 7, 6]),
    ("batch_broadcast", &[3, 5, 7], &[7, 6]),
    ("batch_broadcast_left", &[5, 7], &[3, 7, 6]),
    ("k_1", &[4, 1], &[1, 5]),
    ("k_2", &[4, 2], &[2, 5]),
    ("k_9", &[6, 9], &[9, 8]),
    ("m_edge_7", &[7, 8], &[8, 16]),
    ("m_edge_13", &[13, 5], &[5, 16]),
    ("m_edge_15", &[15, 5], &[5, 16]),
    ("n_edge_9", &[6, 5], &[5, 9]),
    ("n_edge_17", &[14, 5], &[5, 17]),
    ("n_edge_33", &[14, 5], &[5, 33]),
    ("skinny_m", &[1, 64], &[64, 70]),
    ("skinny_n", &[70, 64], &[64, 1]),
    ("tile_14x16", &[14, 33], &[33, 16]),
    ("tile_15x17", &[15, 33], &[33, 17]),
    ("square_70", &[70, 70], &[70, 70]),
    ("tall_k", &[3, 600], &[600, 4]),
    ("empty_k", &[3, 0], &[0, 4]),
    ("empty_m", &[0, 3], &[3, 4]),
    ("empty_n", &[3, 3], &[3, 0]),
    ("blocked_160", &[160, 160], &[160, 160]),
];

/// Scenarios of `matmul_f64`.
pub(super) fn matmul() -> Vec<Scenario> {
    let mut out = Vec::new();
    for (index, &(name, left, right)) in MATMUL_FORWARD.iter().enumerate() {
        out.push(Scenario::forward(
            name,
            vec![
                shape_of("left", left, 10 + index as u64),
                shape_of("right", right, 50 + index as u64),
            ],
        ));
    }

    out.push(Scenario::forward(
        "transposed_left",
        vec![
            shape_of("left", &[5, 7], 70).transposed(),
            shape_of("right", &[7, 6], 71),
        ],
    ));
    out.push(Scenario::forward(
        "transposed_right",
        vec![
            shape_of("left", &[5, 7], 72),
            shape_of("right", &[7, 6], 73).transposed(),
        ],
    ));
    out.push(Scenario::forward(
        "transposed_both",
        vec![
            shape_of("left", &[17, 9], 74).transposed(),
            shape_of("right", &[9, 40], 75).transposed(),
        ],
    ));
    out.push(Scenario::forward(
        "collapse",
        vec![
            Operand::wide(
                "left",
                &[2, 3],
                vec![
                    1.0 + 2.0f64.powi(-30),
                    2.0,
                    3.0,
                    4.0,
                    5.0,
                    -6.0 - 2.0f64.powi(-31),
                ],
            ),
            Operand::wide(
                "right",
                &[3, 2],
                vec![1.0, 1.0 + 2.0f64.powi(-29), 2.0, -2.0, 0.5, 1.0],
            ),
        ],
    ));
    out.push(Scenario::forward(
        "cancellation",
        vec![
            Operand::wide(
                "left",
                &[1, 6],
                vec![1.0e8, 1.0, -1.0e8, 0.5, 1.0e7, -1.0e7],
            ),
            Operand::wide("right", &[6, 1], vec![1.0e8, 1.0, 1.0e8, 0.5, 1.0e7, 1.0e7]),
        ],
    ));
    out.push(Scenario::forward(
        "nan_inf",
        vec![
            Operand::wide("left", &[2, 2], vec![1.0, f64::NAN, f64::INFINITY, 2.0]),
            Operand::wide("right", &[2, 2], vec![1.0, 2.0, 3.0, 4.0]),
        ],
    ));
    out.push(Scenario::forward(
        "offset",
        vec![
            Operand::wide("left", &[35], ordinary(35, 76)).offset(2),
            shape_of("right", &[35, 3], 77),
        ],
    ));
    out.push(Scenario::forward(
        "large_team",
        vec![
            shape_of("left", &[256, 192], 78),
            shape_of("right", &[192, 256], 79),
        ],
    ));
    out.push(
        Scenario::forward(
            "automatic",
            vec![
                shape_of("left", &[4, 4], 80),
                shape_of("right", &[4, 4], 81),
            ],
        )
        .dispatch(),
    );
    out.push(Scenario::error(
        "mixed_dtype",
        vec![
            Operand::narrow("left", &[3, 4], ordinary(12, 82)),
            shape_of("right", &[4, 5], 83),
        ],
        ErrorKind::Dtype,
    ));
    out.push(Scenario::error(
        "inner_mismatch",
        vec![
            shape_of("left", &[3, 4], 84),
            shape_of("right", &[5, 6], 85),
        ],
        ErrorKind::Shape,
    ));

    // Gradients.
    let vjp = |name: &str, left: Operand, right: Operand| {
        Scenario::vjp("matmul_f64", name, vec![left, right])
    };
    let tracked = |operand: Operand| operand.tracked();
    out.push(vjp(
        "matrix",
        tracked(shape_of("left", &[5, 7], 90)),
        tracked(shape_of("right", &[7, 6], 91)),
    ));
    out.push(vjp(
        "vector_matrix",
        tracked(shape_of("left", &[7], 92)),
        tracked(shape_of("right", &[7, 6], 93)),
    ));
    out.push(vjp(
        "matrix_vector",
        tracked(shape_of("left", &[5, 7], 94)),
        tracked(shape_of("right", &[7], 95)),
    ));
    out.push(vjp(
        "dot",
        tracked(shape_of("left", &[9], 96)),
        tracked(shape_of("right", &[9], 97)),
    ));
    out.push(vjp(
        "batch",
        tracked(shape_of("left", &[3, 5, 7], 98)),
        tracked(shape_of("right", &[3, 7, 6], 99)),
    ));
    out.push(vjp(
        "batch_broadcast",
        tracked(shape_of("left", &[3, 5, 7], 100)),
        tracked(shape_of("right", &[7, 6], 101)),
    ));
    out.push(vjp(
        "batch_broadcast_left",
        tracked(shape_of("left", &[5, 7], 102)),
        tracked(shape_of("right", &[3, 7, 6], 103)),
    ));
    out.push(vjp(
        "transposed",
        tracked(shape_of("left", &[5, 7], 104).transposed()),
        tracked(shape_of("right", &[7, 6], 105).transposed()),
    ));
    out.push(vjp(
        "left_only",
        tracked(shape_of("left", &[5, 7], 106)),
        shape_of("right", &[7, 6], 107),
    ));
    out.push(vjp(
        "right_only",
        shape_of("left", &[5, 7], 108),
        tracked(shape_of("right", &[7, 6], 109)),
    ));
    out.push(vjp(
        "team4_grad",
        tracked(shape_of("left", &[192, 128], 110)),
        tracked(shape_of("right", &[128, 192], 111)),
    ));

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
        let mut left = shape_of("left", &shape, 121);
        if expanded {
            left = left.expanded(&[2, 1, 1, 1, 1, 1, 1, 2, 3]);
        }

        let right = shape_of("right", &[3, 2], 122);
        out.push(Scenario::forward(name, vec![left.clone(), right.clone()]));
        out.push(vjp(name, left.tracked(), right.tracked()));
    }

    out
}
