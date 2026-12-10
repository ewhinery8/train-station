use super::{evaluate, forward, vjp};
use crate::contract::CrossEntropyWords;
use crate::correctness::oracle::{OracleStatus, WideOperand, score_targets};

fn operands(classes: usize) -> Vec<WideOperand> {
    vec![
        WideOperand {
            shape: vec![2, classes],
            values: vec![0.0; 2 * classes],
            wide: true,
        },
        WideOperand {
            shape: vec![2],
            values: vec![0.0, (classes - 1) as f64],
            wide: false,
        },
    ]
}

fn bytes(values: &[f64]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

#[test]
fn uniform_class_loss_and_nonuniform_seeded_gradients_reject_faults_in_each_dtype() {
    let operands = operands(2);
    let attributes = CrossEntropyWords([0, (-100i64) as u64, 0]).encode();
    let targets = forward(&operands, &attributes).unwrap();

    assert_eq!(
        score_targets(&targets.targets, &bytes(&[2.0f64.ln(); 2]), false).status,
        OracleStatus::Pass
    );
    assert_eq!(
        score_targets(&targets.targets, &bytes(&[100.0; 2]), false).status,
        OracleStatus::Fail
    );

    let gradients = vjp(&operands, &[0.25, -1.5], &attributes).unwrap();
    let expected = [-0.125, 0.125, -0.75, 0.75];

    assert_eq!(
        score_targets(&gradients[0].targets, &bytes(&expected), false).status,
        OracleStatus::Pass
    );
    assert_eq!(
        score_targets(&gradients[0].targets, &bytes(&[100.0; 4]), false).status,
        OracleStatus::Fail
    );

    for brain in [false, true] {
        let evaluation = evaluate(&operands, (&attributes, Some(&[0.25, -1.5])), true).unwrap();
        let half = |values: &[f64]| {
            values
                .iter()
                .flat_map(|&value| {
                    crate::correctness::dtype_half::encode(value, brain).to_le_bytes()
                })
                .collect::<Vec<_>>()
        };

        assert!(evaluation.accepts_half(&half(&[2.0f64.ln(); 2]), None, brain));
        assert!(!evaluation.accepts_half(&half(&[100.0; 2]), None, brain));
        assert!(evaluation.accepts_half(&half(&expected), Some(0), brain));
        assert!(!evaluation.accepts_half(&half(&[100.0; 4]), Some(0), brain));
    }
}

#[test]
fn f64_seed_information_below_f32_precision_reaches_the_oracle() {
    let operands = operands(2);
    let attributes = CrossEntropyWords([0, (-100i64) as u64, 0]).encode();
    let seed = [0.25 + 2.0f64.powi(-30), -1.5];
    let targets = vjp(&operands, &seed, &attributes).unwrap();
    let expected = [-seed[0] * 0.5, seed[0] * 0.5, -0.75, 0.75];

    assert_eq!(
        score_targets(&targets[0].targets, &bytes(&expected), false).status,
        OracleStatus::Pass
    );

    let narrowed = [-0.125, 0.125, -0.75, 0.75];

    assert_eq!(
        score_targets(&targets[0].targets, &bytes(&narrowed), false).status,
        OracleStatus::Fail
    );
}

#[test]
fn singleton_signed_zero_and_block_boundary_enclosures_keep_the_loss_contract() {
    let attributes = CrossEntropyWords([0, (-100i64) as u64, 0]).encode();
    let singleton = operands(1);
    let targets = forward(&singleton, &attributes).unwrap();

    assert_eq!(
        score_targets(&targets.targets, &bytes(&[-0.0; 2]), false).status,
        OracleStatus::Pass
    );
    assert_eq!(
        score_targets(&targets.targets, &bytes(&[0.0; 2]), false).status,
        OracleStatus::Fail
    );

    for classes in [513, 1025] {
        let operands = operands(classes);
        let targets = forward(&operands, &attributes).unwrap();

        assert_eq!(
            score_targets(&targets.targets, &bytes(&[(classes as f64).ln(); 2]), false).status,
            OracleStatus::Pass
        );
    }
}
