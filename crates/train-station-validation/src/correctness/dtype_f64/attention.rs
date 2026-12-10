//! Typed attention boundaries, masks, broadcast prefixes and nonuniform cotangents.

use super::{Operand, Scenario};
use crate::contract::AttentionWords;
use crate::correctness::oracle::WideOperand;

pub(in crate::correctness) type FixtureRow = (String, Vec<WideOperand>, Vec<u8>, Vec<f64>);

pub(in crate::correctness) fn fixtures() -> Vec<FixtureRow> {
    let mut cases = Vec::new();
    for (name, queries, keys, depth, columns) in [
        ("empty", 0, 3, 2, 2),
        ("singleton", 1, 1, 1, 1),
        ("tail", 3, 7, 3, 5),
        ("zero", 2, 3, 2, 2),
        ("subnormal", 2, 3, 2, 2),
        ("nonfinite", 2, 3, 2, 2),
        ("floating_mask", 2, 3, 2, 2),
        ("all_masked", 2, 3, 2, 2),
        ("causal", 2, 3, 2, 2),
        ("negative_scale", 2, 3, 2, 2),
        ("broadcast", 2, 3, 2, 2),
        ("rank_five", 2, 3, 2, 2),
        ("heap_rank", 2, 3, 2, 2),
        ("blhe_transposed", 2, 3, 2, 2),
        ("gqa_rank_five", 2, 3, 2, 2),
        ("gqa_heap_rank", 2, 3, 2, 2),
        ("gqa_blhe_transposed", 2, 3, 2, 2),
    ] {
        let grouped = name.starts_with("gqa_");
        let shapes =
            if name.contains("rank_five") || name.contains("heap_rank") || name.contains("blhe") {
                let prefix = if name.contains("heap_rank") {
                    vec![1, 1, 1, 1, 1, 2]
                } else if name.contains("rank_five") {
                    vec![1, 2]
                } else {
                    vec![2]
                };
                let shaped =
                    |heads, rows, width| [prefix.as_slice(), &[heads, rows, width]].concat();

                vec![
                    shaped(4, queries, depth),
                    shaped(if grouped { 2 } else { 4 }, keys, depth),
                    shaped(if grouped { 2 } else { 4 }, keys, columns),
                ]
            } else if name == "broadcast" {
                vec![
                    vec![2, queries, depth],
                    vec![1, keys, depth],
                    vec![2, keys, columns],
                ]
            } else {
                vec![vec![queries, depth], vec![keys, depth], vec![keys, columns]]
            };

        let mut operands: Vec<_> = shapes
            .into_iter()
            .enumerate()
            .map(|(slot, shape)| {
                let count: usize = shape.iter().product();
                let values = (0..count)
                    .map(|index| match name {
                        "zero" => -0.0,
                        "subnormal" if slot == 2 => f64::from_bits(1 + index as u64),
                        "nonfinite" if slot == 0 && index == 0 => f64::NAN,
                        _ => ((index + slot * 3) % 11) as f64 * 0.125 - 0.5,
                    })
                    .collect();

                WideOperand {
                    shape,
                    values,
                    wide: true,
                }
            })
            .collect();

        let masked = matches!(name, "floating_mask" | "all_masked");
        if masked {
            operands.push(WideOperand {
                shape: vec![1, keys],
                values: (0..keys)
                    .map(|index| {
                        if name == "all_masked" {
                            f64::NEG_INFINITY
                        } else {
                            index as f64 * -0.125
                        }
                    })
                    .collect(),
                wide: true,
            });
        }

        let scale = if name == "negative_scale" {
            -0.5f64
        } else {
            0.5f64
        };

        let attributes = AttentionWords([
            if name == "causal" {
                3
            } else if name == "singleton" {
                0
            } else {
                2
            },
            if masked { 2 } else { 0 },
            scale.to_bits(),
        ])
        .with_enable_gqa(grouped)
        .encode();

        let output = if grouped {
            let mut output = operands[0].shape.clone();
            *output.last_mut().unwrap() = columns;
            output
        } else {
            crate::correctness::oracle::training_attention::output_shape(
                &operands
                    .iter()
                    .map(|operand| operand.shape.clone())
                    .collect::<Vec<_>>(),
            )
        };

        let seed = (0..output.iter().product::<usize>())
            .map(|index| [-1.0, 0.25, 0.5, -0.75, 1.5][index % 5])
            .collect();

        cases.push((name.to_string(), operands, attributes, seed));
    }

    cases
}

pub(super) fn scenarios() -> Vec<Scenario> {
    fixtures()
        .into_iter()
        .flat_map(|(name, inputs, attributes, seed)| {
            let operands: Vec<_> = inputs
                .into_iter()
                .enumerate()
                .map(|(slot, input)| {
                    let operand = Operand::wide(
                        ["query", "key", "value", "mask"][slot],
                        &input.shape,
                        input.values,
                    );
                    if name.contains("blhe") {
                        operand.transposed_axes(1, 2)
                    } else {
                        operand
                    }
                })
                .collect();

            let forward =
                Scenario::forward(&name, operands.clone()).with_attributes(attributes.clone());

            let mut backward =
                Scenario::forward(&name, operands.into_iter().map(Operand::tracked).collect())
                    .with_attributes(attributes)
                    .seeded(seed);

            backward.order = 1;
            backward.checks = crate::correctness::shipping::VJP_CHECKS;

            [forward, backward]
        })
        .collect()
}
