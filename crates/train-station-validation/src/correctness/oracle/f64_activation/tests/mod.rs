use super::*;
use crate::correctness::oracle::f64_score::score_targets;
use crate::correctness::oracle::types::OracleStatus;

const FAMILIES: [&str; 5] = ["erf_f64", "erfc_f64", "sigmoid_f64", "silu_f64", "relu_f64"];

fn operand(values: &[f64]) -> WideOperand {
    WideOperand {
        shape: vec![values.len()],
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
fn targets_accept_the_host_and_reject_a_wrong_ulp_count_or_class() {
    let xs = [0.75, 1.5, -2.0, 0.0, -0.0, f64::INFINITY, f64::NAN, 5e-324];
    for family in FAMILIES {
        let targets = activation_targets(family, &operand(&xs));
        let values: Vec<f64> = xs
            .iter()
            .map(|&x| activation_value(family, x).unwrap())
            .collect();
        let status = |values: &[f64]| score_targets(&targets, &bytes(values), false).status;
        assert_eq!(status(&values), OracleStatus::Pass, "{family}");

        let at = values
            .iter()
            .position(|value| value.is_finite() && *value != 0.0)
            .unwrap();

        let mut off = values.clone();
        off[at] = f64::from_bits(off[at].to_bits() + 64);
        assert_eq!(status(&off), OracleStatus::Fail, "{family} ulp");

        let mut class = values;
        class[6] = 1.0;
        assert_eq!(status(&class), OracleStatus::Fail, "{family} class");
    }
}

#[test]
fn gradients_follow_the_slopes_and_relu_is_bit_exact() {
    let xs = [0.5, -1.25, 3.0, 0.0, -2.0];
    let seed = [1.5, -2.0, 0.5, 3.0, -1.0];
    let slopes = |family: &str| -> Vec<f64> {
        xs.iter()
            .zip(&seed)
            .map(|(&x, &seed_value)| {
                if family == "relu_f64" {
                    if x <= 0.0 { 0.0 } else { seed_value }
                } else {
                    seed_value * slope_and_scale(family, x).0
                }
            })
            .collect()
    };

    for family in FAMILIES {
        let targets = &activation_vjp(family, &operand(&xs), &seed)[0].targets;
        let want = slopes(family);
        assert_eq!(
            score_targets(targets, &bytes(&want), false).status,
            OracleStatus::Pass,
            "{family}"
        );

        let mut off = want;
        off[0] = f64::from_bits(off[0].to_bits() + 64);
        assert_eq!(
            score_targets(targets, &bytes(&off), false).status,
            OracleStatus::Fail,
            "{family} fault"
        );
    }

    // The `erf` slope is `2/sqrt(pi)` at zero and `relu` passes the seed at NaN.
    let at_zero = activation_vjp("erf_f64", &operand(&[0.0]), &[1.0]);
    assert_eq!(
        score_targets(
            &at_zero[0].targets,
            &bytes(&[std::f64::consts::FRAC_2_SQRT_PI]),
            false
        )
        .status,
        OracleStatus::Pass
    );

    let nan = activation_vjp("relu_f64", &operand(&[f64::NAN]), &[2.0]);
    assert_eq!(nan[0].targets, [Target::Bits(2.0f64.to_bits())]);
}
