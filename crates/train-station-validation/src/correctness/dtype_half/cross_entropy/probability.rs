//! Shape-class probability losses and the independently staged target/weight adjoints.

use super::{
    ComparisonOutcome, EncodedTensor, Operand, Scenario, decode, encode, packed,
    typed_cross_entropy,
};
use crate::contract::CrossEntropyWords;
use crate::correctness::{CheckStatus, compare_structure};

pub(super) fn scenarios(brain: bool) -> Vec<Scenario> {
    let mut fixtures = crate::correctness::dtype_f64::cross_entropy::shape_fixtures(true);
    fixtures.push((
        "form_probability_weight_mean_three_rows_r1_s1".into(),
        vec![
            crate::correctness::oracle::WideOperand {
                shape: vec![3, 4],
                values: vec![0.0; 12],
                wide: false,
            },
            crate::correctness::oracle::WideOperand {
                shape: vec![3, 4],
                values: [0.125, 0.25, 0.375, 0.25].repeat(3),
                wide: false,
            },
            crate::correctness::oracle::WideOperand {
                shape: vec![4],
                values: vec![0.5, 2.0, 1.0, 0.25],
                wide: false,
            },
        ],
        CrossEntropyWords([1, (-100i64) as u64, 0.25f64.to_bits()]).encode(),
        vec![-0.75],
    ));

    fixtures
        .into_iter()
        .map(|(name, mut inputs, attributes, seed)| {
            let operands: Vec<_> = inputs
                .iter_mut()
                .enumerate()
                .map(|(slot, input)| {
                    for value in &mut input.values {
                        *value = decode(encode(*value, brain), brain);
                    }
                    input.wide = false;
                    let bits: Vec<_> = input
                        .values
                        .iter()
                        .map(|&value| encode(value, brain))
                        .collect();

                    Operand::half_bits(
                        ["logits", "targets", "weight"][slot],
                        &input.shape,
                        (
                            if brain { "bf16" } else { "f16" },
                            &bits,
                            input.values.clone(),
                        ),
                    )
                    .tracked()
                })
                .collect();

            let fixture = crate::correctness::dtype_f64::fixture(&operands).unwrap();

            let evaluation = typed_cross_entropy::staged_probability::evaluate(
                &inputs,
                (&attributes, &seed),
                brain,
            )
            .expect("probability shape oracle");
            let (output, gradients) = evaluation.midpoints();

            let shape = if CrossEntropyWords::decode(&attributes).unwrap().0[0] == 0 {
                inputs[0]
                    .shape
                    .iter()
                    .enumerate()
                    .filter_map(|(axis, &extent)| {
                        (axis != usize::from(inputs[0].shape.len() > 1)).then_some(extent)
                    })
                    .collect()
            } else {
                vec![]
            };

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

pub(super) fn compare(
    scenario: &Scenario,
    actual: &[EncodedTensor],
    slot: Option<usize>,
) -> ComparisonOutcome {
    let inputs = crate::correctness::oracle::half_storage::logical_operands(
        &scenario.fixture,
        scenario.brain,
    );

    // The composite model is scoped to four equal zero logits per row.
    let source = &inputs[0];
    if source.shape[usize::from(source.shape.len() > 1)] != 4
        || source.values.iter().any(|&value| value != 0.0)
    {
        return ComparisonOutcome {
            status: CheckStatus::Fail,
            reason: Some(
                "probability shape fixture left its uniform four-class oracle domain".into(),
            ),
            metrics: None,
        };
    }

    let expected = slot.map_or(&scenario.output, |slot| &scenario.gradients[slot]);
    let structure = compare_structure(actual, std::slice::from_ref(expected));

    if structure.status() != CheckStatus::Pass {
        return structure;
    }

    let seed: Vec<_> = scenario
        .seed
        .iter()
        .map(|&value| f64::from(value))
        .collect();
    let evaluation = typed_cross_entropy::staged_probability::evaluate(
        &inputs,
        (&scenario.attributes, &seed),
        scenario.brain,
    )
    .unwrap();
    let accepted = evaluation.accepts_half(actual[0].bytes(), slot, scenario.brain);

    ComparisonOutcome {
        status: if accepted {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        reason: (!accepted).then(|| "probability loss outside independent enclosure".into()),
        metrics: None,
    }
}
