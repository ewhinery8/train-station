//! Independent-gradient acceptance and fault controls for the native path conflicts.

use train_station::{BackwardOptions, Tensor};

use crate::correctness::dtype_f64::{family_cases, leaf_targets, logical_operands};
use crate::correctness::oracle::{OracleStatus, score_targets, vjp_targets_with};
use crate::worker::{CandidateCall, CandidateRegistry, ProtocolLimits};

fn check_gradient_and_fault(family: &str, scenario: &str) {
    let case = family_cases(family)
        .unwrap()
        .into_iter()
        .find(|case| case.scenario == scenario && case.derivative_order == 1)
        .unwrap();
    let imported = case
        .fixture
        .import_tracked(ProtocolLimits::DEFAULT)
        .unwrap();
    let registry = CandidateRegistry::seed().unwrap();
    let outputs = registry
        .invoke(CandidateCall {
            name: case.contract.name(),
            version: case.contract.semantic_version(),
            attributes: &case.attributes,
            inputs: &imported.inputs,
        })
        .unwrap();

    let seed = case.seed_wide.as_ref().unwrap();
    let cotangent = Tensor::from_iter(seed.iter().copied(), outputs[0].shape()).unwrap();

    outputs[0]
        .backward_with(
            BackwardOptions::new()
                .with_seed(cotangent)
                .with_retain(false),
        )
        .unwrap();

    let logical = logical_operands(&case.fixture).unwrap();
    let targets = vjp_targets_with(family, &logical, seed, &case.attributes).unwrap();
    let expected = leaf_targets(&case.fixture, &targets).unwrap();
    let mut checked = 0;
    for (leaf, expected) in imported.leaves.iter().zip(&expected) {
        let Some(expected) = expected else { continue };
        let gradient = leaf.as_ref().unwrap().grad().unwrap();
        assert_eq!(gradient.shape(), expected.shape);
        let mut values = gradient.to_vec::<f64>().unwrap();
        let bytes: Vec<_> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let score = score_targets(&expected.targets, &bytes, expected.narrow);
        assert_eq!(score.status, OracleStatus::Pass, "{}", case.case_id);

        values[0] += 1.0;
        let fault: Vec<_> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let rejected = score_targets(&expected.targets, &fault, expected.narrow);
        assert_eq!(rejected.status, OracleStatus::Fail, "{}", case.case_id);
        checked += 1;
    }

    assert_eq!(checked, if family == "linear_f64" { 3 } else { 2 });
}

#[test]
fn linear_large_team_and_neighbor_keep_independent_gradient_and_fault_gates() {
    for scenario in ["large_team", "matrix"] {
        check_gradient_and_fault("linear_f64", scenario);
    }
}

#[test]
fn bmm_large_team_and_neighbor_keep_independent_gradient_and_fault_gates() {
    for scenario in ["large_team", "matrix"] {
        check_gradient_and_fault("bmm_f64", scenario);
    }
}
