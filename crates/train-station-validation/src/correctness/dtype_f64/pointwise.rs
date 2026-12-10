//! Real binary transcendental fixtures, with saved operands and nonuniform cotangents.

use super::{Operand, Scenario};

fn pair(count: usize, tracked: bool) -> Vec<Operand> {
    let left = (0..count)
        .map(|index| [0.25, -0.5, 1.0, -2.0, 4.0][index % 5])
        .collect();
    let right = (0..count)
        .map(|index| [1.0, 2.0, -0.25, -1.0, 0.5][index % 5])
        .collect();

    let operands = vec![
        Operand::wide("left", &[count], left),
        Operand::wide("right", &[count], right),
    ];

    if tracked {
        operands.into_iter().map(Operand::tracked).collect()
    } else {
        operands
    }
}

pub(super) fn scenarios(family: &str) -> Vec<Scenario> {
    let mut rows = Vec::new();
    if matches!(family, "maximum_f64" | "minimum_f64") {
        let operands = vec![
            Operand::wide(
                "left",
                &[7],
                vec![-0.0, 0.0, 1.0, 2.0, f64::NAN, 1.0, f64::INFINITY],
            ),
            Operand::wide(
                "right",
                &[7],
                vec![0.0, -0.0, 1.0, 1.0, 1.0, f64::NAN, f64::INFINITY],
            ),
        ];

        rows.push(Scenario::forward(
            "extremum_tie_unordered",
            operands.clone(),
        ));
        rows.push(
            Scenario::vjp(
                family,
                "extremum_tie_unordered",
                operands.into_iter().map(Operand::tracked).collect(),
            )
            .parity(),
        );

        let operands = vec![
            Operand::wide("left", &[3], vec![-0.0, 0.0, 1.0]),
            Operand::wide("right", &[3], vec![0.0, -0.0, 1.0]),
        ];
        rows.push(Scenario::vjp(
            family,
            "extremum_finite_ties",
            operands.into_iter().map(Operand::tracked).collect(),
        ));
    }

    rows.push(Scenario::forward("contiguous", pair(17, false)));
    rows.push(Scenario::forward("large_team", pair(131_075, false)));
    rows.push(Scenario::vjp(family, "large_team", pair(131_075, true)));

    for count in [0, 1, 17, 33, 1025] {
        rows.push(Scenario::forward(
            format!("tail_{count}"),
            pair(count, false),
        ));
        rows.push(Scenario::vjp(
            family,
            format!("tail_{count}"),
            pair(count, true),
        ));
    }

    let edges = vec![
        Operand::wide(
            "left",
            &[9],
            vec![
                0.0,
                -0.0,
                0.0,
                -0.0,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
                f64::from_bits(1),
                f64::MAX,
            ],
        ),
        Operand::wide(
            "right",
            &[9],
            vec![
                1.0,
                1.0,
                -1.0,
                -1.0,
                f64::INFINITY,
                f64::NEG_INFINITY,
                1.0,
                1.0,
                f64::MAX,
            ],
        ),
    ];

    rows.push(Scenario::forward(
        "signed_zero_extreme_nan_inf",
        edges.clone(),
    ));
    rows.push(
        Scenario::vjp(
            family,
            "signed_zero_extreme_nan_inf",
            edges.into_iter().map(Operand::tracked).collect(),
        )
        .parity(),
    );

    let offset = pair(17, false)
        .into_iter()
        .map(|operand| operand.offset(1))
        .collect();
    rows.push(Scenario::forward("offset", offset));

    let offset = pair(17, true)
        .into_iter()
        .map(|operand| operand.offset(1))
        .collect();
    rows.push(Scenario::vjp(family, "offset", offset));

    let broadcast = vec![
        Operand::wide("left", &[2, 1], vec![0.5, -2.0]),
        Operand::wide("right", &[1, 3], vec![1.0, -0.25, 4.0]),
    ];
    rows.push(Scenario::forward("broadcast", broadcast.clone()));
    rows.push(Scenario::vjp(
        family,
        "broadcast",
        broadcast.into_iter().map(Operand::tracked).collect(),
    ));

    if family == "logaddexp_f64" {
        let zero_infinite = vec![
            Operand::wide(
                "left",
                &[4],
                vec![-0.0, 0.0, f64::NEG_INFINITY, f64::NEG_INFINITY],
            ),
            Operand::wide(
                "right",
                &[4],
                vec![f64::NEG_INFINITY, f64::NEG_INFINITY, -0.0, 0.0],
            ),
        ];
        rows.push(Scenario::forward("zero_infinite", zero_infinite.clone()));
        rows.push(
            Scenario::vjp(
                family,
                "zero_infinite",
                zero_infinite.into_iter().map(Operand::tracked).collect(),
            )
            .parity(),
        );
        let cancellation = vec![
            Operand::wide(
                "left",
                &[7],
                vec![
                    0.0,
                    -std::f64::consts::LN_2,
                    -0.25,
                    -0.5,
                    1.0,
                    -1000.0,
                    700.0,
                ],
            ),
            Operand::wide(
                "right",
                &[7],
                vec![
                    0.0,
                    -std::f64::consts::LN_2,
                    -1.5,
                    -1.0,
                    -2.0,
                    -1001.0,
                    -700.0,
                ],
            ),
        ];
        rows.push(Scenario::forward("cancellation", cancellation.clone()));
        rows.push(Scenario::vjp(
            family,
            "cancellation",
            cancellation.into_iter().map(Operand::tracked).collect(),
        ));
    }

    rows
}
