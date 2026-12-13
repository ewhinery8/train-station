use crate::correctness::oracle::{
    OracleStatus, Target, WideOperand, forward_targets_with, score_targets, vjp_targets_with,
};

fn finite_bounds(targets: &[Target]) {
    for target in targets {
        if let Target::Bounded { abs_sum, .. } = target {
            assert!(
                abs_sum.is_finite(),
                "finite row target needs a finite error bound"
            );
        }
    }
}

#[test]
fn softmax_oracles_cover_every_seed_and_reject_forward_and_gradient_faults() {
    for family in ["softmax_f64", "log_softmax_f64"] {
        for scenario in super::scenarios(family) {
            let operands: Vec<_> = scenario
                .operands
                .iter()
                .map(|operand| operand.wide_operand())
                .collect();
            let expected = forward_targets_with(family, &operands, &scenario.attributes).unwrap();
            assert_eq!(expected.targets.len(), operands[0].values.len());
            finite_bounds(&expected.targets);

            if let Some(seed) = scenario.seed {
                assert_eq!(seed.len(), expected.targets.len());
                let gradients =
                    vjp_targets_with(family, &operands, &seed, &scenario.attributes).unwrap();
                for gradient in gradients {
                    finite_bounds(&gradient.targets);
                }
            }
        }

        let input = WideOperand {
            shape: vec![2, 2],
            values: vec![0.0; 4],
            wide: true,
        };
        let attributes = 1i64.to_le_bytes();

        let forward =
            forward_targets_with(family, std::slice::from_ref(&input), &attributes).unwrap();

        let expected = if family == "softmax_f64" {
            0.5
        } else {
            -2.0f64.ln()
        };
        let bytes: Vec<_> = [expected; 4]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect();
        assert_eq!(
            score_targets(&forward.targets, &bytes, false).status,
            OracleStatus::Pass
        );
        assert_eq!(
            score_targets(&forward.targets, &[0; 32], false).status,
            OracleStatus::Fail
        );

        let seed = [-0.5, 2.0, 0.0, 1.0];
        let gradient = vjp_targets_with(family, &[input], &seed, &attributes).unwrap();

        let expected = if family == "softmax_f64" {
            [-0.625, 0.625, -0.25, 0.25]
        } else {
            [-1.25, 1.25, -0.5, 0.5]
        };
        let bytes: Vec<_> = expected.into_iter().flat_map(f64::to_le_bytes).collect();
        assert_eq!(
            score_targets(&gradient[0].targets, &bytes, false).status,
            OracleStatus::Pass
        );
        assert_eq!(
            score_targets(&gradient[0].targets, &[0; 32], false).status,
            OracleStatus::Fail
        );
    }
}
