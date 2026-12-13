use super::{rows, scenario_of};
use crate::correctness::cases::allocation::{AllocationScenario, scenarios};
use crate::correctness::execute::helpers::SplitOutcome;
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::EncodedTensor;

#[test]
fn allocation_cases_cover_all_dtypes_layouts_and_reject_independent_and_native_faults() {
    let scenarios = scenarios();
    assert_eq!(scenarios.len(), 833);
    let ids: std::collections::HashSet<_> = scenarios
        .iter()
        .map(|scenario| scenario.row().id().to_owned())
        .collect();
    assert_eq!(ids.len(), scenarios.len());
    for scenario in scenarios {
        let case = scenario.case();
        assert_eq!(scenario_of(&case).unwrap(), scenario);
        assert_eq!(
            AllocationScenario::decode(scenario.family, &scenario.attributes()).unwrap(),
            scenario
        );
        let inputs = scenario.fixture().import().unwrap();
        let before = inputs
            .iter()
            .map(|input| crate::worker::process::encode_tensor_bytes(input).unwrap())
            .collect::<Vec<_>>();
        let output = scenario.candidate(&inputs).unwrap();
        for (input, before) in inputs.iter().zip(before) {
            assert_eq!(
                crate::worker::process::encode_tensor_bytes(input).unwrap(),
                before
            );
            assert_eq!(output[0].device(), input.device());
        }
        if matches!(
            scenario.dtype,
            "f16" | "bf16" | "f32" | "f64" | "c64" | "c128"
        ) {
            let seed = output[0].ones_like().unwrap();
            let error = output[0]
                .backward_with(
                    train_station::BackwardOptions::new()
                        .with_seed(seed)
                        .with_retain(false),
                )
                .unwrap_err();
            assert_eq!(error.kind(), train_station::ErrorKind::Gradient);
            assert!(inputs.iter().all(|input| input.grad().is_none()));
        }
        assert_eq!(
            crate::worker::process::encode_tensor_bytes(&output[0]).unwrap(),
            scenario.expected().bytes()
        );
        let honest = SplitOutcome {
            outputs: vec![scenario.expected()],
            grads: vec![],
            paths: vec![],
        };
        assert!(
            rows((&case, scenario), (&honest, Some(&honest)), true)
                .iter()
                .all(|row| row.status == CheckStatus::Pass)
        );
        let wrong = SplitOutcome {
            outputs: vec![EncodedTensor::new(vec![99], vec![])],
            grads: vec![],
            paths: vec![],
        };
        assert!(
            rows((&case, scenario), (&wrong, Some(&honest)), true)
                .iter()
                .all(|row| row.status == CheckStatus::Fail)
        );
        if scenario.has_reference() {
            assert!(
                rows((&case, scenario), (&honest, Some(&wrong)), true)
                    .iter()
                    .any(|row| row.kind == CheckKind::ForwardValues
                        && row.status == CheckStatus::Fail)
            );
        }
        assert!(
            rows((&case, scenario), (&honest, Some(&honest)), false)
                .iter()
                .any(|row| row.kind == CheckKind::CanonicalInvariance
                    && row.status == CheckStatus::Fail)
        );
        if !scenario.expected().bytes().is_empty() {
            let mut bytes = scenario.expected().bytes().to_vec();
            bytes[0] ^= 1;
            let fault = SplitOutcome {
                outputs: vec![EncodedTensor::new(
                    scenario.expected().shape().to_vec(),
                    bytes,
                )],
                grads: vec![],
                paths: vec![],
            };
            assert!(
                rows((&case, scenario), (&fault, Some(&honest)), true)
                    .iter()
                    .all(|row| row.status == CheckStatus::Fail)
            );
        }
        let mut malformed = case;
        malformed.attributes.pop();
        assert!(scenario_of(&malformed).is_err());
    }
}
