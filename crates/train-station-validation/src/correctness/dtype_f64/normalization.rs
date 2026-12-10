//! Typed normalization boundaries and nonuniform cotangents, with optional affine demands.

use super::{Operand, Scenario};
use crate::contract::NormalizationWords;

pub(super) fn scenarios(family: &str) -> Vec<Scenario> {
    let layer = family == "layer_norm_f64";
    let mut cases = Vec::new();
    for (name, rows, extent) in [
        ("empty", 0, 7),
        ("singleton", 2, 1),
        ("tail", 3, 65),
        ("offset", 1, 7),
        ("strided", 3, 7),
        ("multiple_axes", 2, 6),
        ("zero", 2, 7),
        ("subnormal", 2, 7),
        ("nonfinite", 2, 7),
        ("large_constant", 2, 7),
        ("f32_epsilon", 2, 7),
        ("rank_five", 4, 4),
        ("heap_rank", 4, 4),
        ("zero_width", 4, 0),
        ("expanded_rank_five", 1, 4),
        ("expanded_heap_rank", 1, 4),
        ("expanded_zero_width", 1, 0),
    ] {
        let shape = match name {
            "multiple_axes" => vec![rows, 2, 3],
            "offset" => vec![extent],
            "rank_five" => vec![2, 1, 2, 1, extent],
            "heap_rank" => vec![2, 1, 1, 1, 1, 1, 2, 1, extent],
            "zero_width" => vec![2, 1, 2, 1, 0],
            _ => vec![rows, extent],
        };
        let affine_shape = if name == "multiple_axes" {
            vec![2, 3]
        } else {
            vec![extent]
        };

        let input: Vec<_> = (0..rows * extent)
            .map(|index| match name {
                "zero" => -0.0,
                "subnormal" => f64::from_bits(1 + index as u64),
                "nonfinite" if index == 0 => f64::NAN,
                "large_constant" => 1e100,
                _ => ((index % 13) as f64 - 6.0) * 0.125,
            })
            .collect();

        let mut source = Operand::wide("input", &shape, input);
        if name == "offset" {
            source = source.offset(3);
        }
        if name == "strided" {
            source = source.transposed();
        }
        if name.starts_with("expanded_") {
            let target = if name == "expanded_heap_rank" {
                vec![2, 1, 1, 1, 1, 1, 2, 1, extent]
            } else {
                vec![2, 1, 2, 1, extent]
            };
            source = source.expanded(&target);
        }

        let mut operands = vec![
            source,
            Operand::wide(
                "weight",
                &affine_shape,
                (0..extent)
                    .map(|index| 0.5 + (index % 5) as f64 * 0.25)
                    .collect(),
            ),
        ];
        if layer {
            operands.push(Operand::wide("bias", &affine_shape, vec![-0.25; extent]));
        }

        let epsilon = if layer {
            1e-5
        } else if name == "f32_epsilon" {
            f64::from(f32::EPSILON)
        } else {
            f64::EPSILON
        };

        let attributes = NormalizationWords([
            if name == "multiple_axes" { 2 } else { 1 },
            if layer { 3 } else { 1 },
            epsilon.to_bits(),
        ])
        .encode();

        cases.push(Scenario::forward(name, operands.clone()).with_attributes(attributes.clone()));
        if name != "large_constant" {
            cases.push(
                Scenario::vjp(
                    family,
                    name,
                    operands.into_iter().map(Operand::tracked).collect(),
                )
                .with_attributes(attributes),
            );
        }
    }

    for (name, slot) in [("input_only", 0), ("weight_only", 1), ("bias_only", 2)] {
        if !layer && slot == 2 {
            continue;
        }

        let mut operands = vec![
            Operand::wide(
                "input",
                &[2, 7],
                (0..14).map(|index| index as f64 * 0.125).collect(),
            ),
            Operand::wide("weight", &[7], vec![1.0; 7]),
        ];
        if layer {
            operands.push(Operand::wide("bias", &[7], vec![0.25; 7]));
        }

        let operands = operands
            .into_iter()
            .enumerate()
            .map(|(index, operand)| {
                if index == slot {
                    operand.tracked()
                } else {
                    operand
                }
            })
            .collect();

        cases.push(
            Scenario::vjp(family, name, operands).with_attributes(
                NormalizationWords([
                    1,
                    if layer { 3 } else { 1 },
                    (if layer { 1e-5 } else { f64::EPSILON }).to_bits(),
                ])
                .encode(),
            ),
        );
    }

    cases
}
