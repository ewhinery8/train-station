//! Half class losses use I64 targets and independent F32-opmath enclosures.

use super::{Scenario, decode, encode, packed};
use crate::contract::CrossEntropyWords;
use crate::correctness::dtype_f64::Operand;
use crate::correctness::oracle::{WideOperand, typed_cross_entropy};
use crate::correctness::{CheckStatus, ComparisonOutcome, compare_structure};
use crate::worker::EncodedTensor;

pub(in crate::correctness) mod native_staging;
mod probability;

fn rounded_inputs(name: &str, inputs: &mut [WideOperand], brain: bool) {
    for (index, value) in inputs[0].values.iter_mut().enumerate() {
        *value = if name == "subnormal" {
            decode(1 + index as u16, brain)
        } else {
            decode(encode(*value, brain), brain)
        };
    }

    inputs[0].wide = false;
}

pub(super) fn scenarios(brain: bool) -> Vec<Scenario> {
    crate::correctness::dtype_f64::cross_entropy::fixtures()
        .into_iter()
        .map(|(name, mut inputs, attributes, seed)| {
            rounded_inputs(&name, &mut inputs, brain);
            let mut logits = Operand::half_bits(
                "logits",
                &inputs[0].shape,
                (
                    if brain { "bf16" } else { "f16" },
                    &inputs[0]
                        .values
                        .iter()
                        .map(|&value| encode(value, brain))
                        .collect::<Vec<_>>(),
                    inputs[0].values.clone(),
                ),
            )
            .tracked();
            if name == "strided" {
                logits = logits.transposed();
            }

            let targets = Operand::integer(
                "targets",
                &inputs[1].shape,
                inputs[1].values.iter().map(|&value| value as i64).collect(),
            );

            let fixture = crate::correctness::dtype_f64::fixture(&[logits, targets])
                .expect("half class-index fixture");

            let reduction = CrossEntropyWords::decode(&attributes).unwrap().0[0];
            let shape = if reduction == 0 {
                inputs[1].shape.clone()
            } else {
                vec![]
            };

            let evaluation = typed_cross_entropy::staged_half::evaluate(
                &inputs,
                (&attributes, Some(&seed)),
                brain,
            )
            .expect("half class loss oracle");
            let (output, mut gradients) = evaluation.midpoints();

            let mut gradient_shape = inputs[0].shape.clone();
            if name == "strided" {
                gradients[0] = crate::correctness::operand_view::Read::Transposed
                    .arranged((&inputs[0].shape, &gradients[0]), 0.0);
                gradient_shape.swap(0, 1);
            }

            Scenario {
                name: format!("half_{}_{name}", if brain { "bf16" } else { "f16" }),
                output: packed(
                    &output.iter().map(|&value| value as f32).collect::<Vec<_>>(),
                    &shape,
                    brain,
                    false,
                ),
                gradients: vec![packed(
                    &gradients[0]
                        .iter()
                        .map(|&value| value as f32)
                        .collect::<Vec<_>>(),
                    &gradient_shape,
                    brain,
                    false,
                )],
                fixture,
                attributes,
                seed: seed.into_iter().map(|value| value as f32).collect(),
                brain,
            }
        })
        .chain(probability::scenarios(brain))
        .collect()
}

pub(in crate::correctness) fn compare(
    scenario: &Scenario,
    actual: &[EncodedTensor],
    slot: Option<usize>,
) -> ComparisonOutcome {
    if scenario.name.contains("_form_probability_weight_") {
        return probability::compare(scenario, actual, slot);
    }

    let expected = slot.map_or(&scenario.output, |index| &scenario.gradients[index]);
    let structure = compare_structure(actual, std::slice::from_ref(expected));

    if structure.status() != CheckStatus::Pass {
        return structure;
    }

    let prefix = format!("half_{}_", if scenario.brain { "bf16" } else { "f16" });
    let name = scenario
        .name
        .strip_prefix(&prefix)
        .expect("half class loss name");

    let (_, mut inputs, _, _) = crate::correctness::dtype_f64::cross_entropy::fixtures()
        .into_iter()
        .find(|(label, ..)| label == name)
        .expect("class loss fixture");
    rounded_inputs(name, &mut inputs, scenario.brain);

    let seed = scenario
        .seed
        .iter()
        .map(|&value| f64::from(value))
        .collect::<Vec<_>>();
    let evaluation = typed_cross_entropy::staged_half::evaluate(
        &inputs,
        (&scenario.attributes, Some(&seed)),
        scenario.brain,
    )
    .expect("half class loss oracle");

    let transposed;
    let bytes = if slot == Some(0) && name == "strided" {
        let rows = inputs[0].shape[0];
        let classes = inputs[0].shape[1];
        transposed = (0..rows * classes)
            .flat_map(|index| {
                let source = (index % classes * rows + index / classes) * 2;
                actual[0].bytes()[source..source + 2].iter().copied()
            })
            .collect::<Vec<_>>();
        transposed.as_slice()
    } else {
        actual[0].bytes()
    };

    let accepted = evaluation.accepts_half(bytes, slot, scenario.brain);

    ComparisonOutcome {
        status: if accepted {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        reason: (!accepted).then(|| "class loss outside independent opmath enclosure".into()),
        metrics: None,
    }
}

#[cfg(test)]
mod tests;
