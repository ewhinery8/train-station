//! Real-power cells: precise scalar attributes, broadcast adjoints and IEEE boundaries.

use super::{Operand, Scenario};

pub(super) fn scenarios(family: &str) -> Vec<Scenario> {
    if family == "pow_scalar_f64" {
        return scalar_scenarios();
    }

    let mut rows = Vec::new();
    for count in [0, 1, 9, 33] {
        let base = Operand::wide(
            "base",
            &[count],
            (0..count)
                .map(|index| 0.5 + (index % 7) as f64 / 4.0)
                .collect(),
        );
        let exponent = Operand::wide(
            "exponent",
            &[count],
            (0..count)
                .map(|index| (index % 9) as f64 / 4.0 - 1.0)
                .collect(),
        );

        let inputs = vec![
            base.clone().offset(if count == 0 { 0 } else { 3 }),
            exponent.clone().offset(if count == 0 { 0 } else { 1 }),
        ];
        let name = if count == 33 {
            "contiguous".to_string()
        } else {
            format!("offset_tail_{count}")
        };

        rows.push(Scenario::forward(&name, inputs));
        rows.push(Scenario::vjp(
            family,
            name,
            vec![base.tracked(), exponent.tracked()],
        ));
    }

    let inputs = vec![
        Operand::wide("base", &[2, 1], vec![0.5, 2.0]).tracked(),
        Operand::wide("exponent", &[1, 3], vec![-1.0, 0.5, 3.0]).tracked(),
    ];
    rows.push(Scenario::forward("broadcast", inputs.clone()));
    rows.push(Scenario::vjp(family, "broadcast", inputs));

    let inputs = vec![
        Operand::wide(
            "base",
            &[12],
            vec![
                0.0,
                -0.0,
                -2.0,
                0.0,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
                1.0,
                f64::from_bits(1),
                f64::MAX,
                -2.0,
                0.0,
            ],
        ),
        Operand::wide(
            "exponent",
            &[12],
            vec![
                0.0,
                3.0,
                0.5,
                -1.0,
                -1.0,
                3.0,
                0.0,
                f64::NAN,
                1.0,
                2.0,
                3.0,
                -0.5,
            ],
        ),
    ];
    rows.push(Scenario::forward("special_classes", inputs.clone()));
    rows.push(
        Scenario::vjp(
            family,
            "special_classes",
            inputs.into_iter().map(Operand::tracked).collect(),
        )
        .seeded(vec![
            0.5, -2.0, 1.5, -0.25, 0.75, -1.0, 2.0, 0.125, -0.5, 0.25, -1.5, 3.0,
        ])
        .parity(),
    );

    rows
}

fn scalar_scenarios() -> Vec<Scenario> {
    let mut rows = Vec::new();
    for (index, exponent) in [
        0.0,
        1.0,
        2.0,
        3.0,
        -2.0,
        -1.0,
        0.5,
        -0.5,
        1.0 + 2.0f64.powi(-40),
        1.25,
    ]
    .into_iter()
    .enumerate()
    {
        let attributes = exponent.to_le_bytes().to_vec();
        for count in [0, 1, 9, 33] {
            let base = Operand::wide(
                "base",
                &[count],
                (0..count)
                    .map(|index| 0.5 + (index % 7) as f64 / 4.0)
                    .collect(),
            );
            let name = if index == 0 && count == 33 {
                "contiguous".to_string()
            } else {
                format!("scalar_{index}_tail_{count}")
            };

            rows.push(
                Scenario::forward(
                    &name,
                    vec![base.clone().offset(if count == 0 { 0 } else { 3 })],
                )
                .with_attributes(attributes.clone()),
            );
            rows.push(
                Scenario::vjp("pow_scalar_f64", name, vec![base.tracked()])
                    .with_attributes(attributes.clone()),
            );
        }

        let special = vec![Operand::wide(
            "base",
            &[10],
            vec![
                0.0,
                -0.0,
                f64::from_bits(1),
                -2.0,
                f64::MAX,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
                1.0,
                f64::from_bits(0x5ff0_0000_0000_0000),
            ],
        )];
        let name = format!("scalar_{index}_special_classes");
        rows.push(Scenario::forward(&name, special.clone()).with_attributes(attributes.clone()));

        if matches!(exponent, 0.0 | 0.5 | -1.0 | 3.0) {
            rows.push(
                Scenario::vjp(
                    "pow_scalar_f64",
                    name,
                    special.into_iter().map(Operand::tracked).collect(),
                )
                .with_attributes(attributes)
                .seeded(vec![
                    0.5, -2.0, 1.5, -0.25, 0.75, -1.0, 2.0, 0.125, -0.5, 1.0,
                ])
                .parity(),
            );
        }
    }

    rows
}
