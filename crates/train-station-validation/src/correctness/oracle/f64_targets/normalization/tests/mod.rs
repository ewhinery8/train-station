use super::*;
use crate::correctness::oracle::{OracleStatus, score_targets};

#[test]
fn half_point_enclosures_reject_the_opposite_zero_sign() {
    for brain in [false, true] {
        for negative in [false, true] {
            let bits = if negative { 0x8000u16 } else { 0 };
            let evaluation = Evaluation {
                output: vec![Interval::point(if negative { -0.0 } else { 0.0 })],
                gradients: Vec::new(),
            };

            assert!(evaluation.accepts_half(&bits.to_le_bytes(), None, brain));
            assert!(!evaluation.accepts_half(&(bits ^ 0x8000).to_le_bytes(), None, brain));
        }
    }
}

#[test]
fn normalization_forward_and_vjp_enclosures_reject_faults() {
    let operands = [WideOperand {
        shape: vec![1, 2],
        values: vec![-1.0, 1.0],
        wide: true,
    }];

    for family in ["layer_norm_f64", "rms_norm_f64"] {
        let attributes = NormalizationWords([1, 0, 3.0f64.to_bits()]).encode();
        let expected = forward(family, &operands, &attributes).unwrap();
        let bytes: Vec<_> = [-0.5f64, 0.5]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();

        assert_eq!(
            score_targets(&expected.targets, &bytes, false).status,
            OracleStatus::Pass
        );

        let fault: Vec<_> = [100.0f64, 0.5]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();

        assert_eq!(
            score_targets(&expected.targets, &fault, false).status,
            OracleStatus::Fail
        );

        let targets = vjp(family, &operands, &[0.5, -1.0], &attributes).unwrap();
        let evaluation =
            evaluate(family, &operands, (&attributes, Some(&[0.5, -1.0])), false).unwrap();
        let (_, gradients) = evaluation.midpoints();
        let bytes: Vec<_> = gradients[0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();

        assert_eq!(
            score_targets(&targets[0].targets, &bytes, false).status,
            OracleStatus::Pass
        );
        assert_eq!(
            score_targets(&targets[0].targets, &fault, false).status,
            OracleStatus::Fail
        );
    }
}
