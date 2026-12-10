use super::{Target, WideOperand, forward, vjp};
use crate::correctness::oracle::f64_score::{gamma_f64, score_targets};
use crate::correctness::oracle::types::OracleStatus;
use train_station::VarOptions;

fn bytes(values: &[f64]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn verify_fault(targets: &[Target], expected: &[f64]) {
    assert_eq!(
        score_targets(targets, &bytes(expected), false).status,
        OracleStatus::Pass
    );

    let mut corrupted = expected.to_vec();
    let Target::Bounded {
        exact,
        abs_sum,
        depth,
        ..
    } = targets[0]
    else {
        panic!("finite moment uses a propagated bound");
    };
    let bound = gamma_f64(depth).unwrap() * abs_sum;
    corrupted[0] = (exact.value() + 4.0 * bound).next_up();

    assert_eq!(
        score_targets(targets, &bytes(&corrupted), false).status,
        OracleStatus::Fail
    );
}

#[test]
fn moment_bounds_score_forward_and_seeded_gradients_and_reject_faults() {
    let input = WideOperand {
        shape: vec![2, 2],
        values: vec![1.0, 5.0, -4.0, 0.0],
        wide: true,
    };
    let attributes = VarOptions::new(vec![1], false, 0).encode();

    for (family, expected, gradient) in [
        ("var_f64", [4.0, 4.0], [-3.0, 3.0, 4.0, -4.0]),
        ("std_f64", [2.0, 2.0], [-0.75, 0.75, 1.0, -1.0]),
    ] {
        let forward = forward(family, std::slice::from_ref(&input), &attributes).unwrap();
        verify_fault(&forward.targets, &expected);

        let slots = vjp(
            family,
            std::slice::from_ref(&input),
            &[1.5, -2.0],
            &attributes,
        )
        .unwrap();

        verify_fault(&slots[0].targets, &gradient);
    }
}

#[test]
fn correction_limit_distinguishes_axis_and_whole_tensor_gradients() {
    let input = WideOperand {
        shape: vec![2],
        values: vec![1.0, 3.0],
        wide: true,
    };

    for (dims, expected) in [
        (vec![0], [f64::NEG_INFINITY, f64::INFINITY]),
        (vec![], [f64::INFINITY, f64::INFINITY]),
    ] {
        let attributes = VarOptions::new(dims, false, 2).encode();
        let slots = vjp("var_f64", std::slice::from_ref(&input), &[1.0], &attributes).unwrap();

        assert_eq!(
            score_targets(&slots[0].targets, &bytes(&expected), false).status,
            OracleStatus::Pass
        );
    }
}

#[test]
fn subnormal_spread_with_zero_degrees_of_freedom_has_nan_forward_and_std_gradient() {
    let tiny = f64::from_bits(1);
    let input = WideOperand {
        shape: vec![2],
        values: vec![-tiny, tiny],
        wide: true,
    };

    for correction in [2, 3] {
        let attributes = VarOptions::new(vec![0], false, correction).encode();
        for family in ["var_f64", "std_f64"] {
            let target = forward(family, std::slice::from_ref(&input), &attributes).unwrap();

            assert_eq!(
                score_targets(&target.targets, &bytes(&[f64::NAN]), false).status,
                OracleStatus::Pass
            );
        }

        let slots = vjp("std_f64", std::slice::from_ref(&input), &[1.0], &attributes).unwrap();

        assert_eq!(
            score_targets(&slots[0].targets, &bytes(&[f64::NAN, f64::NAN]), false).status,
            OracleStatus::Pass
        );
    }
}
