use super::root_trig_inverse::{inverse_hyper_value, root_trig_value};
use super::{
    BinaryKind, NonFinite, Target, WideOperand, binary_targets, exp_family_value, exp_targets,
    inverse_hyper_targets, log_family_value, log_targets, matmul_targets, root_trig_targets,
    sum_target,
};

fn operand(shape: &[usize], values: &[f64]) -> WideOperand {
    WideOperand {
        shape: shape.to_vec(),
        values: values.to_vec(),
        wide: true,
    }
}

#[test]
fn projection_contraction_bounds_reject_a_wrong_result() {
    use crate::correctness::oracle::f64_score::score_targets;
    use crate::correctness::oracle::types::OracleStatus;

    for (family, operands, value) in [
        (
            "bmm_f64",
            vec![
                operand(&[1, 1, 2], &[1.0, 2.0]),
                operand(&[1, 2, 1], &[3.0, 4.0]),
            ],
            11.0f64,
        ),
        (
            "linear_f64",
            vec![
                operand(&[1, 2], &[1.0, 2.0]),
                operand(&[1, 2], &[3.0, 4.0]),
                operand(&[1], &[0.5]),
            ],
            11.5f64,
        ),
    ] {
        let expected = super::forward_targets(family, &operands).unwrap();

        assert_eq!(
            score_targets(&expected.targets, &value.to_le_bytes(), false).status,
            OracleStatus::Pass
        );
        assert_eq!(
            score_targets(&expected.targets, &(value + 1e-8).to_le_bytes(), false).status,
            OracleStatus::Fail
        );
    }
}

#[test]
fn add_targets_are_the_f64_rounding_not_the_f32_one() {
    // 1 + 2^-40 is representable in F64 but collapses to 1 in F32.
    let tiny = 2.0f64.powi(-40);
    let targets = binary_targets(
        BinaryKind::Add,
        &[operand(&[1], &[1.0]), operand(&[1], &[tiny])],
    );

    assert_eq!(targets, [Target::Bits((1.0 + tiny).to_bits())]);
    assert_ne!(
        ((1.0f32 + tiny as f32) as f64).to_bits(),
        (1.0 + tiny).to_bits()
    );
}

#[test]
fn div_targets_round_correctly_and_follow_infinity_rules() {
    let targets = binary_targets(
        BinaryKind::Div,
        &[
            operand(&[3], &[1.0, 10.0, 1.0]),
            operand(&[3], &[3.0, 3.0, f64::INFINITY]),
        ],
    );

    assert_eq!(targets[0], Target::Bits((1.0f64 / 3.0).to_bits()));
    assert_eq!(targets[1], Target::Bits((10.0f64 / 3.0).to_bits()));
    assert_eq!(targets[2], Target::Bits(0.0f64.to_bits()));
}

#[test]
fn sum_and_dot_use_exact_accumulation() {
    // 1e16 + 1 - 1e16: a left-to-right F64 sum loses the 1; the exact sum is 1.
    let sum = sum_target(&operand(&[3], &[1.0e16, 1.0, -1.0e16]));
    let Target::Bounded { exact, .. } = sum else {
        panic!("sum is bounded");
    };
    assert_eq!(exact.value(), 1.0);

    let targets = matmul_targets(&[operand(&[1, 2], &[1.0, 2.0]), operand(&[2, 1], &[3.0, 4.0])])
        .expect("matmul geometry");
    let Target::Bounded { exact, depth, .. } = targets[0] else {
        panic!("dot is bounded");
    };
    assert_eq!((exact.value(), depth), (11.0, 2));
}

#[test]
fn exp_targets_accept_libm_and_reject_a_wrong_ulp_count() {
    use crate::correctness::oracle::f64_score::score_targets;
    use crate::correctness::oracle::types::OracleStatus;

    let xs = [
        0.75,
        -3.5,
        0.0,
        -0.0,
        710.0,
        f64::NEG_INFINITY,
        f64::NAN,
        -745.0,
    ];

    for family in ["exp_f64", "exp2_f64", "expm1_f64"] {
        let targets = exp_targets(family, &operand(&[xs.len()], &xs));
        let values: Vec<f64> = xs
            .iter()
            .map(|&x| exp_family_value(family, x).unwrap())
            .collect();
        let bytes = |values: &[f64]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };

        assert_eq!(
            score_targets(&targets, &bytes(&values), false).status,
            OracleStatus::Pass,
            "{family}"
        );

        // 64 ulp off on a finite non-zero element fails; so does a wrong overflow class.
        let mut off = values.clone();
        off[0] = f64::from_bits(off[0].to_bits() + 64);
        assert_eq!(
            score_targets(&targets, &bytes(&off), false).status,
            OracleStatus::Fail,
            "{family} ulp"
        );

        let mut finite = values;
        finite[4] = f64::MAX;
        assert_eq!(
            score_targets(&targets, &bytes(&finite), false).status,
            OracleStatus::Fail,
            "{family} overflow"
        );
    }
}

#[test]
fn log_targets_accept_libm_and_reject_a_wrong_ulp_count() {
    use crate::correctness::oracle::f64_score::score_targets;
    use crate::correctness::oracle::types::OracleStatus;

    let xs = [
        0.75,
        3.5e10,
        1.0,
        0.0,
        -0.0,
        -2.0,
        f64::INFINITY,
        f64::NAN,
        5e-324,
    ];

    for family in ["log_f64", "log2_f64", "log10_f64", "log1p_f64"] {
        let targets = log_targets(family, &operand(&[xs.len()], &xs));
        let values: Vec<f64> = xs
            .iter()
            .map(|&x| log_family_value(family, x).unwrap())
            .collect();
        let bytes = |values: &[f64]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };

        assert_eq!(
            score_targets(&targets, &bytes(&values), false).status,
            OracleStatus::Pass,
            "{family}"
        );

        // 64 ulp off on a finite non-zero element fails; so does a finite value at a pole
        // and a wrong sign of an exact zero.
        let mut off = values.clone();
        off[0] = f64::from_bits(off[0].to_bits() + 64);
        assert_eq!(
            score_targets(&targets, &bytes(&off), false).status,
            OracleStatus::Fail,
            "{family} ulp"
        );

        let mut pole = values.clone();
        pole[3] = f64::MIN;
        assert_eq!(
            score_targets(&targets, &bytes(&pole), false).status,
            OracleStatus::Fail,
            "{family} pole"
        );

        let mut zero = values;
        zero[2] = -0.0;
        if family != "log1p_f64" {
            assert_eq!(
                score_targets(&targets, &bytes(&zero), false).status,
                OracleStatus::Fail,
                "{family} zero"
            );
        }
    }
}

#[test]
fn root_trig_targets_accept_the_host_and_reject_a_wrong_ulp_count() {
    use crate::correctness::oracle::f64_score::score_targets;
    use crate::correctness::oracle::types::OracleStatus;

    let xs = [
        0.75,
        3.5e10,
        1.0,
        0.0,
        -0.0,
        -2.0,
        f64::INFINITY,
        f64::NAN,
        5e-324,
    ];
    let bytes = |values: &[f64]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    };

    for family in [
        "sqrt_f64",
        "rsqrt_f64",
        "reciprocal_f64",
        "sin_f64",
        "cos_f64",
        "tan_f64",
    ] {
        let targets = root_trig_targets(family, &operand(&[xs.len()], &xs));
        let values: Vec<f64> = xs
            .iter()
            .map(|&x| root_trig_value(family, x).unwrap())
            .collect();

        assert_eq!(
            score_targets(&targets, &bytes(&values), false).status,
            OracleStatus::Pass,
            "{family}"
        );

        // 64 ulp off on a finite non-zero element fails, so does a finite value where the
        // host has a class.
        let mut off = values.clone();
        off[0] = f64::from_bits(off[0].to_bits() + 64);
        assert_eq!(
            score_targets(&targets, &bytes(&off), false).status,
            OracleStatus::Fail,
            "{family} ulp"
        );

        let mut class = values;
        class[6] = 1.0;
        assert_eq!(
            score_targets(&targets, &bytes(&class), false).status,
            OracleStatus::Fail,
            "{family} class"
        );
    }
}

#[test]
fn inverse_hyper_targets_accept_the_host_and_reject_a_wrong_ulp_count() {
    use crate::correctness::oracle::f64_score::score_targets;
    use crate::correctness::oracle::types::OracleStatus;

    let xs = [
        0.75,
        1.5,
        1.0,
        0.0,
        -0.0,
        -2.0,
        f64::INFINITY,
        f64::NAN,
        5e-324,
    ];
    let bytes = |values: &[f64]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    };

    for family in [
        "asin_f64",
        "acos_f64",
        "atan_f64",
        "sinh_f64",
        "cosh_f64",
        "tanh_f64",
        "asinh_f64",
        "acosh_f64",
        "atanh_f64",
    ] {
        let targets = inverse_hyper_targets(family, &operand(&[xs.len()], &xs));
        let values: Vec<f64> = xs
            .iter()
            .map(|&x| inverse_hyper_value(family, x).unwrap())
            .collect();

        assert_eq!(
            score_targets(&targets, &bytes(&values), false).status,
            OracleStatus::Pass,
            "{family}"
        );

        // 64 ulp off the first finite non-zero value fails.
        let at = values
            .iter()
            .position(|value| value.is_finite() && *value != 0.0)
            .unwrap();

        let mut off = values.clone();
        off[at] = f64::from_bits(off[at].to_bits() + 64);
        assert_eq!(
            score_targets(&targets, &bytes(&off), false).status,
            OracleStatus::Fail,
            "{family} ulp"
        );

        // A finite value where the host has a class (NaN input) fails.
        let mut class = values;
        class[7] = 1.0;
        assert_eq!(
            score_targets(&targets, &bytes(&class), false).status,
            OracleStatus::Fail,
            "{family} class"
        );
    }
}

#[test]
fn non_finite_classes_follow_ieee() {
    let targets = binary_targets(
        BinaryKind::Add,
        &[
            operand(&[3], &[f64::INFINITY, f64::INFINITY, f64::NAN]),
            operand(&[3], &[f64::NEG_INFINITY, 1.0, 1.0]),
        ],
    );

    assert_eq!(
        targets,
        [
            Target::Class(NonFinite::Nan),
            Target::Class(NonFinite::PosInf),
            Target::Class(NonFinite::Nan)
        ]
    );
    assert_eq!(
        sum_target(&operand(&[2], &[f64::INFINITY, f64::NEG_INFINITY])),
        Target::Class(NonFinite::Nan)
    );
}
