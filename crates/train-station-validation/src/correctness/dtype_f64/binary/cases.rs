//! The extent, mixed-dtype, zero-divisor and VJP scenario groups of the F64 binary families.

use super::pair;
use crate::correctness::dtype_f64::values::{
    TEAM_ELEMENTS, TEAM_GRAD_ELEMENTS, collapsing_pair, ordinary,
};
use crate::correctness::dtype_f64::{Operand, Scenario};

/// Rank 9 above the inline rank 8 with a size-1 axis broadcasting on each side (2^9 outputs), and
/// a `0` extent against a `1` extent.
const HEAP_LEFT: [usize; 9] = [2, 1, 2, 1, 2, 1, 2, 1, 2];
const HEAP_RIGHT: [usize; 9] = [1, 2, 1, 2, 1, 2, 1, 2, 1];

pub(super) fn extent_forward() -> Vec<Scenario> {
    let rows: [(&str, &[usize], &[usize]); 3] = [
        ("heap_rank", &HEAP_LEFT, &HEAP_RIGHT),
        ("zero_size", &[0, 3], &[1, 3]),
        ("zero_size_inner", &[2, 0], &[2, 1]),
    ];
    rows.into_iter()
        .zip(120..)
        .map(|((name, left, right), seed)| {
            let operands = vec![
                Operand::wide("left", left, ordinary(left.iter().product(), seed)),
                Operand::wide("right", right, ordinary(right.iter().product(), seed + 10)),
            ];
            Scenario::forward(name, operands)
        })
        .collect()
}

/// Gradients of the rank-9 broadcast, a signed nonuniform cotangent and nonfinite cotangents and
/// operands. The F64 oracle scores the nonfinite gradient of `add` and `sub` where every element
/// receives one partial (`oracle/f64_vjp.rs`); `mul` and `div` multiply by the other operand, so
/// their nonfinite rows are judged against LibTorch alone. An empty F64 output has no gradient row: the
/// process wire infers an F64 seed from eight bytes per element and cannot seed zero elements.
pub(super) fn extent_vjp(family: &str) -> Vec<Scenario> {
    let product = matches!(family, "mul_f64" | "div_f64");
    let tracked = |ops: Vec<Operand>| ops.into_iter().map(Operand::tracked).collect::<Vec<_>>();
    let vjp = |name: &str, operands: Vec<Operand>| Scenario::vjp(family, name, operands);
    let signed_seed: Vec<f64> = (0..24).map(|i| f64::from(i % 7) * 0.25 - 0.6).collect();
    let nonfinite_seed = vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0];

    vec![
        vjp(
            "heap_rank",
            tracked(vec![
                Operand::wide("left", &HEAP_LEFT, ordinary(2usize.pow(5), 130)),
                Operand::wide("right", &HEAP_RIGHT, ordinary(2usize.pow(4), 131)),
            ]),
        ),
        vjp(
            "signed_seed",
            tracked(vec![
                Operand::wide("left", &[4, 1, 3], ordinary(12, 133)),
                Operand::wide("right", &[2, 1], ordinary(2, 134)),
            ]),
        )
        .seeded(signed_seed),
        vjp(
            "nonfinite_seed",
            tracked(vec![
                Operand::wide("left", &[4], vec![1.5, -2.0, 0.5, 3.0]),
                Operand::wide("right", &[4], vec![0.5, 1.25, -1.5, 2.0]),
            ]),
        )
        .seeded(nonfinite_seed)
        .parity_if(product),
        vjp(
            "nonfinite_values",
            tracked(vec![
                Operand::wide(
                    "left",
                    &[6],
                    vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0, 1.0],
                ),
                Operand::wide(
                    "right",
                    &[6],
                    vec![1.0, f64::NAN, 2.0, f64::INFINITY, f64::NEG_INFINITY, -3.0],
                ),
            ]),
        )
        .parity_if(product),
    ]
}

pub(super) fn mixed_forward() -> Vec<Scenario> {
    let narrow = |name: &str, shape: &[usize], seed| {
        Operand::narrow(name, shape, ordinary(shape.iter().product(), seed))
    };
    let (_, collapse_right) = collapsing_pair();
    vec![
        Scenario::forward(
            "mixed_left_f32",
            vec![
                narrow("left", &[6], 70),
                Operand::wide("right", &[6], ordinary(6, 71)),
            ],
        ),
        Scenario::forward(
            "mixed_right_f32",
            vec![
                Operand::wide("left", &[6], ordinary(6, 72)),
                narrow("right", &[6], 73),
            ],
        ),
        Scenario::forward(
            "mixed_broadcast",
            vec![
                narrow("left", &[2, 1], 74),
                Operand::wide("right", &[1, 3], ordinary(3, 75)),
            ],
        ),
        Scenario::forward(
            "mixed_collapse",
            vec![
                Operand::narrow("left", &[4], vec![1.0, -2.0, 0.5, 3.0]),
                Operand::wide("right", &[4], collapse_right),
            ],
        ),
        // A dimensioned F64 operand dominates a 0-dim F32 scalar in LibTorch too.
        Scenario::forward(
            "mixed_zero_dim_f32",
            vec![
                Operand::wide("left", &[4], ordinary(4, 76)),
                narrow("right", &[], 77),
            ],
        ),
        // A 0-dim F64 scalar does not outrank a dimensioned F32 operand (ATen `result_type`): the
        // result is F32 and the scalar rounds to F32 first, as in LibTorch.
        Scenario::forward(
            "mixed_zero_dim_f64",
            vec![
                narrow("left", &[4], 78),
                Operand::wide("right", &[], ordinary(1, 79)),
            ],
        ),
    ]
}

/// A zero divisor of either sign is no error: the quotient is `+-inf` (NaN for `0 / 0`), as in
/// LibTorch. The rows put it first, in a vector tail and in
/// a later worker partition, and the gradient at a zero divisor is judged against LibTorch.
pub(super) fn zero_divisors(family: &str) -> Vec<Scenario> {
    let mut late = ordinary(TEAM_ELEMENTS, 80);
    let last = late.len() - 1;
    late[last] = 0.0;

    let mut tail = ordinary(9, 81);
    tail[8] = -0.0;

    let mut base = ordinary(6, 82);
    base[2] = 0.0;

    let mut rows: Vec<Scenario> = [
        ("zero_divisor", 6usize, base),
        ("invalid_tail", 9, tail),
        ("invalid_late_partition", TEAM_ELEMENTS, late),
    ]
    .into_iter()
    .map(|(name, count, divisor)| {
        Scenario::forward(
            name,
            vec![
                Operand::wide("left", &[count], ordinary(count, 83)),
                Operand::wide("right", &[count], divisor),
            ],
        )
    })
    .collect();

    // `0 / 0`, `x / 0`, `inf / inf` and `x / inf`, each sign of the zero and of the infinity.
    let inf = f64::INFINITY;
    rows.push(Scenario::forward(
        "divisor_classes",
        vec![
            Operand::wide(
                "left",
                &[12],
                vec![
                    0.0, -0.0, 1.0, -1.0, inf, -inf, inf, 1.0, -1.0, 0.0, 1.0e300, 1.0e-300,
                ],
            ),
            Operand::wide(
                "right",
                &[12],
                vec![
                    0.0, -0.0, 0.0, -0.0, inf, inf, -inf, inf, inf, -inf, 1.0e-300, 1.0e300,
                ],
            ),
        ],
    ));

    rows.push(
        Scenario::vjp(
            family,
            "zero_divisor_gradient",
            vec![
                Operand::wide("left", &[5], vec![1.5, -2.0, 0.0, f64::INFINITY, 3.0]).tracked(),
                Operand::wide("right", &[5], vec![0.0, 0.0, -0.0, 0.0, 2.0]).tracked(),
            ],
        )
        .parity(),
    );

    rows
}

pub(super) fn vjp_cases(family: &str) -> Vec<Scenario> {
    let vjp = |name: &str, operands: Vec<Operand>| Scenario::vjp(family, name, operands);
    let tracked = |ops: Vec<Operand>| ops.into_iter().map(Operand::tracked).collect::<Vec<_>>();
    let narrow = |name: &str, shape: &[usize], seed| {
        Operand::narrow(name, shape, ordinary(shape.iter().product(), seed))
    };

    let shared = Operand::wide("left", &[5], ordinary(5, 90)).tracked();
    let alias = shared.alias("right");

    vec![
        vjp("contiguous", tracked(pair(&[6], 91))),
        vjp(
            "broadcast",
            tracked(vec![
                Operand::wide("left", &[2, 1], ordinary(2, 92)),
                Operand::wide("right", &[1, 3], ordinary(3, 93)),
            ]),
        ),
        vjp(
            "row_broadcast",
            tracked(vec![
                Operand::wide("left", &[3, 5], ordinary(15, 94)),
                Operand::wide("right", &[5], ordinary(5, 95)),
            ]),
        ),
        vjp(
            "view",
            tracked(vec![
                Operand::wide("left", &[3, 4], ordinary(12, 96)).transposed(),
                Operand::wide("right", &[3, 4], ordinary(12, 97)),
            ]),
        ),
        vjp(
            "expanded",
            tracked(vec![
                Operand::wide("left", &[1, 5], ordinary(5, 98)).expanded(&[4, 5]),
                Operand::wide("right", &[4, 5], ordinary(20, 99)),
            ]),
        ),
        vjp("left_only", {
            let [left, right] = <[Operand; 2]>::try_from(pair(&[6], 100)).expect("pair");
            vec![left.tracked(), right]
        }),
        vjp("right_only", {
            let [left, right] = <[Operand; 2]>::try_from(pair(&[6], 101)).expect("pair");
            vec![left, right.tracked()]
        }),
        vjp("shared_leaf", vec![shared, alias]),
        vjp(
            "zero_dim",
            tracked(vec![
                Operand::wide("left", &[], ordinary(1, 102)),
                Operand::wide("right", &[5], ordinary(5, 103)),
            ]),
        ),
        vjp("team4_grad", tracked(pair(&[TEAM_GRAD_ELEMENTS], 104))),
        // Mixed: the gradient of the F32 source is rounded to F32, the F64 source's stays F64.
        vjp(
            "mixed_both",
            tracked(vec![
                narrow("left", &[6], 105),
                Operand::wide("right", &[6], ordinary(6, 106)),
            ]),
        ),
        vjp("mixed_left_only", {
            vec![
                narrow("left", &[6], 107).tracked(),
                Operand::wide("right", &[6], ordinary(6, 108)),
            ]
        }),
        vjp("mixed_right_only", {
            vec![
                narrow("left", &[6], 109),
                Operand::wide("right", &[6], ordinary(6, 110)).tracked(),
            ]
        }),
        vjp(
            "mixed_broadcast",
            tracked(vec![
                narrow("left", &[2, 1], 111),
                Operand::wide("right", &[1, 3], ordinary(3, 112)),
            ]),
        ),
        vjp(
            "mixed_right_f32",
            tracked(vec![
                Operand::wide("left", &[6], ordinary(6, 113)),
                narrow("right", &[6], 114),
            ]),
        ),
        Scenario::vjp(
            family,
            "mixed_zero_dim_f64",
            tracked(vec![
                narrow("left", &[4], 115),
                Operand::wide("right", &[], ordinary(1, 116)),
            ]),
        ),
    ]
}
