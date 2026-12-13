use super::{Target, WideOperand, vjp_targets};
use crate::correctness::oracle::f64_score::score_targets;
use crate::correctness::oracle::types::OracleStatus;

fn wide(shape: &[usize], values: &[f64]) -> WideOperand {
    WideOperand {
        shape: shape.to_vec(),
        values: values.to_vec(),
        wide: true,
    }
}

fn bytes(values: &[f64]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

#[test]
fn projection_seeded_vjp_bounds_reject_a_wrong_gradient() {
    for (family, operands, seed, expected) in [
        (
            "bmm_f64",
            vec![
                wide(&[1, 1, 2], &[1.0, 2.0]),
                wide(&[1, 2, 2], &[3.0, 4.0, 5.0, 6.0]),
            ],
            vec![0.5, -2.0],
            vec![vec![-6.5, -9.5], vec![0.5, -2.0, 1.0, -4.0]],
        ),
        (
            "linear_f64",
            vec![
                wide(&[2, 2], &[1.0, 2.0, 3.0, 4.0]),
                wide(&[2, 2], &[3.0, 4.0, 5.0, 6.0]),
                wide(&[2], &[0.0, 1.0]),
            ],
            vec![0.5, -2.0, 1.0, 3.0],
            vec![
                vec![-8.5, -10.0, 18.0, 22.0],
                vec![3.5, 5.0, 7.0, 8.0],
                vec![1.5, 1.0],
            ],
        ),
    ] {
        let slots = vjp_targets(family, &operands, &seed).unwrap();
        assert_eq!(slots.len(), expected.len());

        for (slot, values) in slots.iter().zip(expected) {
            assert_eq!(
                score_targets(&slot.targets, &bytes(&values), false).status,
                OracleStatus::Pass,
                "{family}"
            );

            let mut mutant = values;
            mutant[0] += 1e-8;
            assert_eq!(
                score_targets(&slot.targets, &bytes(&mutant), false).status,
                OracleStatus::Fail,
                "{family}"
            );
        }
    }
}

#[test]
fn mul_gradient_reduces_over_the_broadcast_axis() {
    // left: [2,1], right: [1,3]; d/dleft = sum over columns of seed * right.
    let left = wide(&[2, 1], &[1.0, 2.0]);
    let right = wide(&[1, 3], &[0.5, 1.5, -1.0]);
    let seed = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let slots = vjp_targets("mul_f64", &[left, right], &seed).expect("targets");
    let ga = [0.5 + 2.0 * 1.5 - 3.0, 4.0 * 0.5 + 5.0 * 1.5 - 6.0];

    assert_eq!(
        score_targets(&slots[0].targets, &bytes(&ga), false).status,
        OracleStatus::Pass
    );

    let wrong = [ga[0] + 1e-9, ga[1]];
    assert_eq!(
        score_targets(&slots[0].targets, &bytes(&wrong), false).status,
        OracleStatus::Fail
    );
}

#[test]
fn add_gradient_is_the_exact_seed_and_narrows_for_f32_slots() {
    let left = WideOperand {
        shape: vec![2],
        values: vec![1.0, 2.0],
        wide: false,
    };
    let right = wide(&[2], &[1.0, 2.0]);
    let seed = [1.0 + 2.0f64.powi(-40), 3.0];
    let slots = vjp_targets("add_f64", &[left, right], &seed).expect("targets");

    // The F64 slot keeps the seed bits; the F32 slot is its narrowing.
    assert_eq!(slots[1].targets[0], Target::Bits(seed[0].to_bits()));
    assert_eq!(slots[0].targets[0], Target::Narrow(seed[0]));
}

#[test]
fn add_and_sub_pass_a_nonfinite_seed_through_bit_for_bit() {
    let seed = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0];
    let operands = || {
        [
            wide(&[4], &[f64::NAN, 1.0, f64::INFINITY, -2.0]),
            wide(&[4], &[0.5, f64::NEG_INFINITY, 1.0, 3.0]),
        ]
    };
    let add = vjp_targets("add_f64", &operands(), &seed).expect("add targets");
    let right_add = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0];

    for slot in &add {
        assert_eq!(
            score_targets(&slot.targets, &bytes(&right_add), false).status,
            OracleStatus::Pass
        );

        for plant in [
            [f64::NAN, f64::INFINITY, f64::INFINITY, -0.0],
            [f64::NAN, f64::MAX, f64::NEG_INFINITY, -0.0],
            [0.0, f64::INFINITY, f64::NEG_INFINITY, -0.0],
            [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0],
        ] {
            assert_eq!(
                score_targets(&slot.targets, &bytes(&plant), false).status,
                OracleStatus::Fail,
                "{plant:?}"
            );
        }
    }

    // Sub negates the right slot: the infinities flip sign and the zero flips to +0.
    let sub = vjp_targets("sub_f64", &operands(), &seed).expect("sub targets");
    let negated = [f64::NAN, f64::NEG_INFINITY, f64::INFINITY, 0.0];

    assert_eq!(
        score_targets(&sub[1].targets, &bytes(&negated), false).status,
        OracleStatus::Pass
    );
    assert_eq!(
        score_targets(&sub[1].targets, &bytes(&right_add), false).status,
        OracleStatus::Fail
    );
}

#[test]
fn nonfinite_inputs_stay_unscored_where_a_reduction_or_a_product_is_involved() {
    let seed = [f64::INFINITY, 1.0, 1.0, 1.0, 1.0, 1.0];
    let reduced = [wide(&[2, 1], &[1.0, 2.0]), wide(&[1, 3], &[0.5, 1.5, -1.0])];

    assert!(vjp_targets("add_f64", &reduced, &seed).is_none());

    let same = [wide(&[2], &[1.0, 2.0]), wide(&[2], &[0.5, 1.5])];
    assert!(vjp_targets("mul_f64", &same, &[f64::INFINITY, 1.0]).is_none());
    assert!(vjp_targets("add_f64", &same, &[f64::INFINITY, 1.0]).is_some());
}

#[test]
fn matmul_gradient_is_a_double_double_dot() {
    let left = wide(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let right = wide(&[2, 2], &[5.0, 6.0, 7.0, 8.0]);
    let seed = [1.0, 0.0, 0.0, 1.0];
    let slots = vjp_targets("matmul_f64", &[left, right], &seed).expect("targets");

    // d/dleft = seed @ right^T = [[5, 7], [6, 8]]; d/dright = left^T @ seed = [[1, 3], [2, 4]].
    assert_eq!(
        score_targets(&slots[0].targets, &bytes(&[5.0, 7.0, 6.0, 8.0]), false).status,
        OracleStatus::Pass
    );
    assert_eq!(
        score_targets(&slots[1].targets, &bytes(&[1.0, 3.0, 2.0, 4.0]), false).status,
        OracleStatus::Pass
    );
}
