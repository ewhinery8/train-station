use super::{rows, scenario_of};
use crate::correctness::execute::helpers::SplitOutcome;
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::{EncodedTensor, GradSlot};

#[test]
fn all_constant_obligations_have_seed_cases_and_reject_output_gradient_and_native_faults() {
    let mut count = 0;

    for family in ["ones", "full", "fill"] {
        for case in crate::correctness::seed_cases_for(family, false)
            .unwrap()
            .into_iter()
            .filter(|case| case.contract.semantic_version() == "typed-1.0.0")
        {
            count += 1;
            let scenario = scenario_of(&case).unwrap();

            let honest = SplitOutcome {
                outputs: vec![scenario.expected()],
                grads: if scenario.gradient {
                    vec![GradSlot::Defined(scenario.expected_gradient())]
                } else {
                    vec![]
                },
                paths: vec![],
            };

            assert!(
                rows((&case, &scenario), (&honest, Some(&honest)), true)
                    .iter()
                    .all(|row| row.status == CheckStatus::Pass)
            );

            let wrong = SplitOutcome {
                outputs: vec![EncodedTensor::new(vec![99], vec![])],
                grads: vec![],
                paths: vec![],
            };
            assert!(
                rows((&case, &scenario), (&wrong, Some(&honest)), true)
                    .iter()
                    .all(|row| row.status == CheckStatus::Fail)
            );

            let native_fault = rows((&case, &scenario), (&honest, Some(&wrong)), true);
            if scenario.has_reference() {
                assert!(native_fault.iter().any(|row| matches!(
                    row.kind,
                    CheckKind::ForwardValues | CheckKind::Vjp
                ) && row.status == CheckStatus::Fail));
            }

            if scenario.gradient {
                let undefined = SplitOutcome {
                    outputs: honest.outputs.clone(),
                    grads: vec![GradSlot::Unused],
                    paths: vec![],
                };
                assert!(
                    rows((&case, &scenario), (&undefined, Some(&honest)), true)
                        .iter()
                        .all(|row| row.status == CheckStatus::Fail)
                );
                if scenario.count != 0 {
                    let mut bytes = scenario.expected_gradient().bytes().to_vec();
                    bytes[0] = 1;
                    let nonzero = SplitOutcome {
                        outputs: honest.outputs.clone(),
                        grads: vec![GradSlot::Defined(EncodedTensor::new(
                            vec![scenario.count as u64],
                            bytes,
                        ))],
                        paths: vec![],
                    };
                    assert!(
                        rows((&case, &scenario), (&nonzero, Some(&honest)), true)
                            .iter()
                            .all(|row| row.status == CheckStatus::Fail)
                    );
                }
            }

            let invariant_fault = rows((&case, &scenario), (&honest, Some(&honest)), false);
            assert!(
                invariant_fault
                    .iter()
                    .any(|row| row.kind == CheckKind::CanonicalInvariance
                        && row.status == CheckStatus::Fail)
            );

            let mut wrong_wire = case.clone();
            wrong_wire.attributes.pop();
            assert!(scenario_of(&wrong_wire).is_err());
            let mut wrong_fixture = case;
            wrong_fixture.fixture = crate::Fixture::new(vec![], vec![]);
            if family == "fill" {
                assert!(scenario_of(&wrong_fixture).is_err());
            }
        }
    }

    assert_eq!(count, 375);
}
