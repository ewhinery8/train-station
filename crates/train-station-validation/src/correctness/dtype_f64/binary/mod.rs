//! Scenario tables of the F64 elementwise families: `add`, `sub`, `mul`, `div`, `square`.

use train_station::ErrorKind;

use super::{Operand, Scenario};
use crate::correctness::dtype_f64::values::{
    TEAM_ELEMENTS, TEAM_GRAD_ELEMENTS, TILE_WIDTHS, WIDTHS, collapsing_pair, non_finite_left,
    non_finite_right, ordinary, overflow_left, overflow_right, subnormal_left, subnormal_right,
};

mod cases;

use self::cases::{extent_forward, extent_vjp, mixed_forward, vjp_cases, zero_divisors};

fn pair(shape: &[usize], seed: u64) -> Vec<Operand> {
    let count: usize = shape.iter().product();
    vec![
        Operand::wide("left", shape, ordinary(count, seed)),
        Operand::wide("right", shape, ordinary(count, seed + 1)),
    ]
}

/// Scenarios of `add_f64`, `sub_f64`, `mul_f64` and `div_f64`.
pub(super) fn binary(family: &str) -> Vec<Scenario> {
    let div = family == "div_f64";
    let mut out = Vec::new();
    // Forward values against LibTorch and the oracle.
    out.push(Scenario::forward("contiguous", pair(&[6], 1)));
    let (collapse_left, collapse_right) = collapsing_pair();
    out.push(Scenario::forward(
        "collapse",
        vec![
            Operand::wide("left", &[4], collapse_left),
            Operand::wide("right", &[4], collapse_right),
        ],
    ));
    out.push(Scenario::forward(
        "broadcast",
        vec![
            Operand::wide("left", &[2, 1], ordinary(2, 3)),
            Operand::wide("right", &[1, 3], ordinary(3, 4)),
        ],
    ));
    out.push(Scenario::forward(
        "row_broadcast",
        vec![
            Operand::wide("left", &[3, 5], ordinary(15, 5)),
            Operand::wide("right", &[5], ordinary(5, 6)),
        ],
    ));
    out.push(Scenario::forward(
        "zero_dim",
        vec![
            Operand::wide("left", &[], ordinary(1, 7)),
            Operand::wide("right", &[5], ordinary(5, 8)),
        ],
    ));
    out.push(Scenario::forward(
        "view",
        vec![
            Operand::wide("left", &[3, 4], ordinary(12, 9)).transposed(),
            Operand::wide("right", &[3, 4], ordinary(12, 10)),
        ],
    ));
    out.push(Scenario::forward(
        "offset",
        vec![
            Operand::wide("left", &[17], ordinary(17, 11)).offset(1),
            Operand::wide("right", &[17], ordinary(17, 12)),
        ],
    ));
    out.push(Scenario::forward(
        "expanded",
        vec![
            Operand::wide("left", &[1, 5], ordinary(5, 13)).expanded(&[4, 5]),
            Operand::wide("right", &[4, 5], ordinary(20, 14)),
        ],
    ));

    let zero_sign_right = if div {
        vec![1.0, 1.0, -1.0, -1.0, -1.0, 1.0]
    } else {
        vec![0.0, 0.0, -0.0, -0.0, -1.0, 1.0]
    };
    out.push(Scenario::forward(
        "signed_zero",
        vec![
            Operand::wide("left", &[6], vec![0.0, -0.0, 0.0, -0.0, 1.0, -1.0]),
            Operand::wide("right", &[6], zero_sign_right),
        ],
    ));

    // Only `add` pins which payload wins when both operands are NaN; the other operations
    // leave the choice to the hardware, so their NaN lanes never hold two NaNs.
    let mut right_non_finite = non_finite_right();

    if family != "add_f64" {
        right_non_finite[0] = 1.0;
        right_non_finite[1] = 1.0;
    }

    out.push(Scenario::forward(
        "nan_inf",
        vec![
            Operand::wide("left", &[9], non_finite_left()),
            Operand::wide("right", &[9], right_non_finite),
        ],
    ));
    out.push(Scenario::forward(
        "subnormal",
        vec![
            Operand::wide("left", &[6], subnormal_left()),
            Operand::wide("right", &[6], subnormal_right()),
        ],
    ));
    out.push(Scenario::forward(
        "overflow",
        vec![
            Operand::wide("left", &[5], overflow_left()),
            Operand::wide("right", &[5], overflow_right()),
        ],
    ));

    for &count in WIDTHS {
        out.push(Scenario::forward(
            format!("width_{count}"),
            pair(&[count], 20 + count as u64),
        ));
    }

    for &count in TILE_WIDTHS {
        out.push(Scenario::forward(
            format!("tile_{count}"),
            pair(&[count], 40 + count as u64),
        ));
    }

    out.push(Scenario::forward("large_team", pair(&[TEAM_ELEMENTS], 60)));
    out.push(Scenario::error(
        "invalid_broadcast",
        vec![
            Operand::wide("left", &[2], ordinary(2, 61)),
            Operand::wide("right", &[3], ordinary(3, 62)),
        ],
        ErrorKind::Shape,
    ));
    out.push(Scenario::forward("automatic", pair(&[4], 63)).dispatch());
    out.extend(extent_forward());
    // Mixed F32/F64: the F32 operand is promoted exactly and the result is F64.
    out.extend(mixed_forward());

    if div {
        out.extend(zero_divisors(family));
        out.push(Scenario::forward(
            "divisor_magnitude",
            vec![
                Operand::wide("left", &[4], vec![1.0e300, 1.0e-300, 3.0, -5.0e100]),
                Operand::wide("right", &[4], vec![1.0e-8, 1.0e8, 7.0e307, 2.0e-100]),
            ],
        ));
    }

    // Gradients: every tracked source returns its gradient in its own dtype.
    out.extend(vjp_cases(family));
    out.extend(extent_vjp(family));

    out
}

/// Scenarios of `square_f64`.
pub(super) fn square() -> Vec<Scenario> {
    let one = |shape: &[usize], seed: u64| {
        let count: usize = shape.iter().product();
        vec![Operand::wide("input", shape, ordinary(count, seed))]
    };

    let mut out = vec![
        Scenario::forward("contiguous", one(&[6], 1)),
        Scenario::forward(
            "collapse",
            vec![Operand::wide(
                "input",
                &[4],
                vec![
                    1.0 + 2.0f64.powi(-30),
                    -3.0 - 2.0f64.powi(-31),
                    0.1,
                    1.0e-160,
                ],
            )],
        ),
        Scenario::forward(
            "special_values",
            vec![Operand::wide(
                "input",
                &[16],
                [
                    non_finite_left(),
                    vec![5e-324, 1.5e-160, 1.0e200, -1.0e200, 1.0e154, 3.0, -0.0],
                ]
                .concat(),
            )],
        ),
        Scenario::forward(
            "view",
            vec![Operand::wide("input", &[3, 4], ordinary(12, 2)).transposed()],
        ),
        Scenario::forward(
            "offset",
            vec![Operand::wide("input", &[17], ordinary(17, 3)).offset(1)],
        ),
        Scenario::forward(
            "expanded",
            vec![Operand::wide("input", &[1, 5], ordinary(5, 4)).expanded(&[4, 5])],
        ),
    ];

    for &count in WIDTHS {
        out.push(Scenario::forward(
            format!("width_{count}"),
            one(&[count], 20 + count as u64),
        ));
    }

    for &count in TILE_WIDTHS {
        out.push(Scenario::forward(
            format!("tile_{count}"),
            one(&[count], 40 + count as u64),
        ));
    }

    out.push(Scenario::forward("large_team", one(&[TEAM_ELEMENTS], 60)));
    out.push(Scenario::forward("automatic", one(&[4], 63)).dispatch());

    let vjp = |name: &str, operands: Vec<Operand>| Scenario::vjp("square_f64", name, operands);
    out.push(vjp(
        "same_shape",
        vec![Operand::wide("input", &[6], ordinary(6, 91)).tracked()],
    ));
    out.push(vjp(
        "view",
        vec![
            Operand::wide("input", &[3, 4], ordinary(12, 92))
                .transposed()
                .tracked(),
        ],
    ));
    out.push(vjp(
        "expanded",
        vec![
            Operand::wide("input", &[1, 5], ordinary(5, 93))
                .expanded(&[4, 5])
                .tracked(),
        ],
    ));
    out.push(vjp(
        "team4_grad",
        vec![
            Operand::wide(
                "input",
                &[TEAM_GRAD_ELEMENTS],
                ordinary(TEAM_GRAD_ELEMENTS, 94),
            )
            .tracked(),
        ],
    ));

    out
}
