//! F16/BF16 attention fixtures with F32 saves and one final half conversion.

use super::{Scenario, decode, packed};
use crate::contract::AttentionWords;
use crate::correctness::dtype_f64::Operand;
use crate::correctness::oracle::{WideOperand, typed_attention};
use crate::correctness::{CheckStatus, ComparisonOutcome, compare_structure};
use crate::worker::EncodedTensor;

pub(in crate::correctness) mod native_midpoint;
pub(in crate::correctness) mod shape_paths;
#[cfg(test)]
mod tests;

pub(super) fn scenarios(brain: bool) -> Vec<Scenario> {
    crate::correctness::dtype_f64::attention::fixtures()
        .into_iter()
        .map(|(name, mut inputs, attributes, seed)| {
            // Each fixture starts from stored half bytes, including the subnormal boundary.
            if name == "subnormal" {
                for (index, value) in inputs[2].values.iter_mut().enumerate() {
                    *value = decode(1 + index as u16, brain);
                }
            }

            let mut operands = Vec::new();
            for (slot, input) in inputs.iter_mut().enumerate() {
                for value in &mut input.values {
                    *value = decode(super::encode(*value, brain), brain);
                }
                input.wide = false;

                let bits: Vec<_> = input
                    .values
                    .iter()
                    .map(|&value| super::encode(value, brain))
                    .collect();

                let mut operand = Operand::half_bits(
                    ["query", "key", "value", "mask"][slot],
                    &input.shape,
                    (
                        if brain { "bf16" } else { "f16" },
                        &bits,
                        input.values.clone(),
                    ),
                )
                .tracked();
                if name.contains("blhe") {
                    operand = operand.transposed_axes(1, 2);
                }

                operands.push(operand);
            }

            let fixture =
                crate::correctness::dtype_f64::fixture(&operands).expect("half attention view");
            let shape = if AttentionWords::decode(&attributes).unwrap().0[0] & 4 != 0 {
                let mut shape = inputs[0].shape.clone();
                *shape.last_mut().unwrap() = *inputs[2].shape.last().unwrap();
                shape
            } else {
                crate::correctness::oracle::training_attention::output_shape(
                    &inputs
                        .iter()
                        .map(|input| input.shape.clone())
                        .collect::<Vec<_>>(),
                )
            };

            let evaluation = typed_attention::evaluate(&inputs, (&attributes, Some(&seed)), true)
                .expect("half attention fixture")
                .stored_gradients(&fixture, brain);
            let (output, gradients) = evaluation.midpoints();

            Scenario {
                name: format!("half_{}_{name}", if brain { "bf16" } else { "f16" }),
                output: packed(
                    &output.iter().map(|&value| value as f32).collect::<Vec<_>>(),
                    &shape,
                    brain,
                    false,
                ),
                gradients: gradients
                    .iter()
                    .zip(fixture.bases())
                    .map(|(values, base)| {
                        packed(
                            &values.iter().map(|&value| value as f32).collect::<Vec<_>>(),
                            base.shape(),
                            brain,
                            false,
                        )
                    })
                    .collect(),
                fixture,
                attributes,
                seed: seed.into_iter().map(|value| value as f32).collect(),
                brain,
            }
        })
        .collect()
}

fn operands(scenario: &Scenario) -> Vec<WideOperand> {
    crate::correctness::oracle::half_storage::logical_operands(&scenario.fixture, scenario.brain)
}

pub(in crate::correctness) fn compare(
    scenario: &Scenario,
    actual: &[EncodedTensor],
    slot: Option<usize>,
) -> ComparisonOutcome {
    let expected = slot.map_or(&scenario.output, |slot| &scenario.gradients[slot]);
    let structure = compare_structure(actual, std::slice::from_ref(expected));

    if structure.status() != CheckStatus::Pass {
        return structure;
    }

    let inputs = operands(scenario);
    let seed: Vec<_> = scenario
        .seed
        .iter()
        .map(|&value| f64::from(value))
        .collect();
    let evaluation = typed_attention::evaluate(&inputs, (&scenario.attributes, Some(&seed)), true)
        .expect("half attention fixture")
        .stored_gradients(&scenario.fixture, scenario.brain);
    let accepted = evaluation.accepts_half(actual[0].bytes(), slot, scenario.brain);

    ComparisonOutcome {
        status: if accepted {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        reason: (!accepted).then(|| "attention outside independent opmath enclosure".into()),
        metrics: None,
    }
}

pub(super) fn is_divergence(family: &str, scenario: &Scenario, order: u32) -> bool {
    native_midpoint::is_divergence(family, scenario, order)
        || shape_paths::is_divergence(family, scenario, order)
}
