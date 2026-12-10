use train_station::NormOptions;

use super::{Target, WideOperand, forward, gradient, norm, vjp};
use crate::correctness::oracle::f64_score::{gamma_f64, score_targets};
use crate::correctness::oracle::types::OracleStatus;

fn bytes(values: &[f64]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn fault(targets: &[Target], expected: &[f64]) {
    assert_eq!(
        score_targets(targets, &bytes(expected), false).status,
        OracleStatus::Pass
    );

    let Target::Bounded {
        exact,
        abs_sum,
        depth,
        ..
    } = targets[0]
    else {
        panic!("a nonzero Euclidean norm has a propagated bound");
    };

    let mut corrupted = expected.to_vec();
    corrupted[0] = (exact.value() + 4.0 * gamma_f64(depth).unwrap() * abs_sum).next_up();

    assert_eq!(
        score_targets(targets, &bytes(&corrupted), false).status,
        OracleStatus::Fail
    );
}

#[test]
fn dd_norm_bounds_forward_and_seeded_vjp_and_rejects_faults() {
    let operand = WideOperand {
        shape: vec![2, 2],
        values: vec![3.0, -4.0, 0.0, 2.0],
        wide: true,
    };
    let attributes = NormOptions::new(2.0, Some(vec![1].into_boxed_slice()), false).encode();

    let targets = forward(std::slice::from_ref(&operand), &attributes).unwrap();
    fault(&targets.targets, &[5.0, 2.0]);

    let slots = vjp(std::slice::from_ref(&operand), &[-0.5, 1.5], &attributes).unwrap();
    fault(&slots[0].targets, &[-0.3, 0.4, 0.0, 1.5]);
}

#[test]
fn independent_powers_cover_every_order_branch() {
    for (order, count, output, derivative) in [
        (0.0, 4, 4.0, 0.0),
        (1.0, 4, 4.0, -0.5),
        (0.5, 4, 16.0, -2.0),
        (1.5, 8, 4.0, -0.25),
        (3.0, 8, 2.0, -0.125),
        (-1.0, 4, 0.25, -0.03125),
        (-2.0, 4, 0.5, -0.0625),
        (f64::INFINITY, 4, 1.0, -0.125),
        (f64::NEG_INFINITY, 4, 1.0, -0.125),
    ] {
        let lane = vec![1.0; count];
        let targets = [norm(&lane, order).unwrap().target().unwrap()];

        assert_eq!(
            score_targets(&targets, &bytes(&[output]), false).status,
            OracleStatus::Pass
        );

        let targets = gradient(&lane, -0.5, order).unwrap();
        assert_eq!(
            score_targets(&targets, &bytes(&vec![derivative; count]), false).status,
            OracleStatus::Pass
        );
    }
}

#[test]
fn square_overflow_infinities_zeros_and_singletons_keep_ieee_classes() {
    for (lane, order, expected) in [
        (vec![1.0e200, -1.0e200], 2.0, f64::INFINITY),
        (vec![1.0, f64::INFINITY], 2.0, f64::INFINITY),
        (vec![0.0; 4], 2.0, 0.0),
        (vec![f64::from_bits(1)], 2.0, f64::from_bits(1)),
        (vec![f64::NAN, 1.0], 0.0, 2.0),
    ] {
        let target = norm(&lane, order).unwrap().target().unwrap();

        assert_eq!(
            score_targets(&[target], &bytes(&[expected]), false).status,
            OracleStatus::Pass
        );
    }

    let targets = gradient(&[1.0, f64::INFINITY], 1.5, 2.0).unwrap();
    assert_eq!(
        score_targets(&targets, &bytes(&[0.0, f64::NAN]), false).status,
        OracleStatus::Pass
    );

    let targets = gradient(&[0.0; 4], -0.5, 2.0).unwrap();
    assert_eq!(
        score_targets(&targets, &bytes(&[-0.0; 4]), false).status,
        OracleStatus::Pass
    );
    assert_eq!(
        score_targets(&targets, &bytes(&[0.0, -0.0, -0.0, -0.0]), false).status,
        OracleStatus::Fail
    );

    let targets = gradient(&[-0.0, 0.0, 3.0], -0.5, 2.0).unwrap();
    assert_eq!(
        score_targets(&targets, &bytes(&[0.0, -0.0, -0.5]), false).status,
        OracleStatus::Pass
    );
    assert_eq!(
        score_targets(&targets, &bytes(&[-0.0, -0.0, -0.5]), false).status,
        OracleStatus::Fail
    );
}
