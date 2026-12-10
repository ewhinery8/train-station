use super::*;
use crate::correctness::oracle::{
    OracleStatus, forward_targets_with, score_targets, vjp_targets_with,
};

#[test]
fn probability_forms_track_targets_and_weights_but_index_forms_track_only_logits() {
    let mut checked = 0;
    for scenario in extended_scenarios()
        .into_iter()
        .filter(|case| case.order == 1)
    {
        let fixture = super::super::fixture(&scenario.operands).unwrap();
        let probability = scenario.name.starts_with("form_probability");

        for (ordinal, operand) in fixture.tensors().iter().enumerate() {
            assert_eq!(
                operand.leaf_id().is_some(),
                ordinal == 0 || probability,
                "{} operand {ordinal}",
                scenario.name,
            );
        }

        checked += 1;
    }

    assert_eq!(checked, 12);
}

#[test]
fn probability_target_and_weight_oracles_accept_seeded_gradients_and_reject_faults() {
    let operands = [
        Operand::wide("logits", &[2, 2], vec![0.0; 4]),
        Operand::wide("targets", &[2, 2], vec![0.25, 0.75, 0.5, 0.5]),
        Operand::wide("weight", &[2], vec![0.5, 2.0]),
    ];

    let fixture = super::super::fixture(&operands).unwrap();
    let logical = super::super::logical_operands(&fixture).unwrap();

    for reduction in [0, 1, 2] {
        for weighted in [false, true] {
            let seed = if reduction == 0 {
                vec![0.5, -0.75]
            } else {
                vec![-0.75]
            };
            let inputs = &logical[..if weighted { 3 } else { 2 }];
            let gradients = vjp_targets_with(
                "cross_entropy_f64",
                inputs,
                &seed,
                &words(reduction, -100, 0.25),
            )
            .unwrap();

            let mut target = vec![0.0; 4];
            let mut weight = vec![0.0; 2];
            for row in 0..2 {
                let scale = seed[if reduction == 0 { row } else { 0 }]
                    / if reduction == 1 { 2.0 } else { 1.0 };

                for class in 0..2 {
                    let index = row * 2 + class;
                    let class_weight = if weighted { [0.5, 2.0][class] } else { 1.0 };
                    target[index] = scale * 2.0f64.ln() * class_weight * 0.75;
                    weight[class] +=
                        scale * 2.0f64.ln() * ([0.25, 0.75, 0.5, 0.5][index] * 0.75 + 0.125);
                }
            }

            for (ordinal, expected) in [(1, target), (2, weight)] {
                if ordinal == 2 && !weighted {
                    continue;
                }

                let bytes: Vec<_> = expected
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
                assert_eq!(
                    score_targets(&gradients[ordinal].targets, &bytes, false).status,
                    OracleStatus::Pass,
                );

                let fault: Vec<_> = expected
                    .iter()
                    .flat_map(|value| (value + 1.0).to_le_bytes())
                    .collect();
                assert_eq!(
                    score_targets(&gradients[ordinal].targets, &fault, false).status,
                    OracleStatus::Fail,
                );
            }
        }
    }
}

#[test]
fn cross_entropy_f64_targets_are_i64_and_large_output_faults_are_rejected() {
    for scenario in scenarios() {
        if scenario.name.starts_with("form_") {
            continue;
        }
        let fixture = super::super::fixture(&scenario.operands).unwrap();
        assert_eq!(fixture.bases()[0].dtype(), "f64");
        assert_eq!(fixture.bases()[1].dtype(), "i64");
        assert!(fixture.tensors()[1].leaf_id().is_none());

        let logical = super::super::logical_operands(&fixture).unwrap();
        let expected = forward_targets_with("cross_entropy_f64", &logical, &scenario.attributes)
            .expect("class loss oracle");

        if scenario.name == "tail" {
            let fault = vec![100.0f64.to_le_bytes(); expected.targets.len()].concat();
            assert_eq!(
                score_targets(&expected.targets, &fault, false).status,
                OracleStatus::Fail
            );
        }
    }
}

#[test]
fn weight_byte_and_probability_forms_have_oracles_and_reject_a_large_fault() {
    for scenario in scenarios() {
        if !scenario.name.starts_with("form_") || scenario.order != 0 {
            continue;
        }
        let fixture = super::super::fixture(&scenario.operands).unwrap();
        let target = if scenario.name.starts_with("form_probability") {
            "f64"
        } else if scenario.name == "form_byte_smooth" {
            "u8"
        } else {
            "i64"
        };
        assert_eq!(fixture.bases()[1].dtype(), target, "{}", scenario.name);

        let logical = super::super::logical_operands(&fixture).unwrap();
        let expected = forward_targets_with("cross_entropy_f64", &logical, &scenario.attributes)
            .expect("extended class loss oracle");

        if scenario.name == "form_weight_mean" {
            let fault = vec![100.0f64.to_le_bytes(); expected.targets.len()].concat();
            assert_eq!(
                score_targets(&expected.targets, &fault, false).status,
                OracleStatus::Fail
            );
        }
    }
}
