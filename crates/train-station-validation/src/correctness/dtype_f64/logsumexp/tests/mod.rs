use super::scenarios;
use crate::correctness::oracle::{
    OracleStatus, forward_targets_with, score_targets, vjp_targets_with,
};

#[test]
fn logsumexp_seeds_match_output_count_and_oracle_rejects_faults() {
    for scenario in scenarios("logsumexp_f64") {
        let operands: Vec<_> = scenario
            .operands
            .iter()
            .map(|operand| operand.wide_operand())
            .collect();
        let forward =
            forward_targets_with("logsumexp_f64", &operands, &scenario.attributes).unwrap();

        if let Some(seed) = &scenario.seed {
            assert_eq!(seed.len(), forward.targets.len(), "{}", scenario.name);
            assert!(
                vjp_targets_with("logsumexp_f64", &operands, seed, &scenario.attributes).is_some()
            );
        }
    }

    let input = crate::correctness::oracle::WideOperand {
        shape: vec![2, 2],
        values: vec![0.0; 4],
        wide: true,
    };
    let attributes = train_station::ReduceOptions::new([1], false).encode();

    let targets =
        forward_targets_with("logsumexp_f64", std::slice::from_ref(&input), &attributes).unwrap();

    let expected: Vec<_> = [2.0f64.ln(); 2]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    assert_eq!(
        score_targets(&targets.targets, &expected, false).status,
        OracleStatus::Pass
    );

    let fault: Vec<_> = [0.0f64; 2].into_iter().flat_map(f64::to_le_bytes).collect();
    assert_eq!(
        score_targets(&targets.targets, &fault, false).status,
        OracleStatus::Fail
    );

    let targets = vjp_targets_with("logsumexp_f64", &[input], &[-0.5, 1.5], &attributes).unwrap();

    let expected: Vec<_> = [-0.25f64, -0.25, 0.75, 0.75]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    assert_eq!(
        score_targets(&targets[0].targets, &expected, false).status,
        OracleStatus::Pass
    );
    assert_eq!(
        score_targets(&targets[0].targets, &[0; 32], false).status,
        OracleStatus::Fail
    );
}

#[test]
fn logsumexp_masked_reference_has_finite_mass_and_zero_mask_gradients() {
    let input = crate::correctness::oracle::WideOperand {
        shape: vec![3],
        values: vec![f64::NEG_INFINITY, 2.0, 1.0],
        wide: true,
    };
    let attributes = train_station::ReduceOptions::new([0], false).encode();

    let forward =
        forward_targets_with("logsumexp_f64", std::slice::from_ref(&input), &attributes).unwrap();

    let expected = 2.0 + (1.0 + (-1.0f64).exp()).ln();
    assert!(expected.is_finite());
    assert_eq!(
        score_targets(&forward.targets, &expected.to_le_bytes(), false).status,
        OracleStatus::Pass
    );
    assert_eq!(
        score_targets(&forward.targets, &f64::NAN.to_le_bytes(), false).status,
        OracleStatus::Fail
    );

    let gradients = vjp_targets_with("logsumexp_f64", &[input], &[1.0], &attributes).unwrap();
    assert_eq!(
        gradients[0].targets[0],
        crate::correctness::oracle::Target::Bits(0)
    );
}
