use super::*;
use crate::correctness::oracle::f64_score::score_targets;
use crate::correctness::oracle::types::OracleStatus;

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

fn status(targets: &[Target], values: &[f64]) -> OracleStatus {
    score_targets(targets, &bytes(values), false).status
}

#[test]
fn gelu_targets_accept_the_host_and_reject_a_wrong_ulp_count_or_class() {
    let xs = [0.75, 1.5, -1.0, 0.0, f64::INFINITY, f64::NAN, 5e-324];
    for tanh in [false, true] {
        let attributes = [u8::from(tanh)];
        let targets = attribute_targets("gelu_f64", &operand(&xs), &attributes);
        let host: Vec<f64> = xs
            .iter()
            .map(|&x| {
                if tanh {
                    gelu_tanh_f64(x)
                } else {
                    gelu_erf_f64(x)
                }
            })
            .collect();
        assert_eq!(status(&targets, &host), OracleStatus::Pass, "tanh {tanh}");

        let mut off = host.clone();
        off[0] = f64::from_bits(off[0].to_bits() + 4096);
        assert_eq!(status(&targets, &off), OracleStatus::Fail, "ulp {tanh}");

        let mut class = host;
        class[5] = 1.0;
        assert_eq!(status(&targets, &class), OracleStatus::Fail, "class {tanh}");
    }
}

#[test]
fn leaky_and_clamp_targets_are_bit_exact_selections_and_products() {
    let xs = [-2.0, -0.0, 0.0, 0.5, f64::NAN];
    let slope = (-0.5f32).to_le_bytes();
    let leaky = attribute_targets("leaky_relu_f64", &operand(&xs), &slope);
    let want = [1.0, 0.0, -0.0, 0.5, f64::NAN];

    assert_eq!(status(&leaky, &want), OracleStatus::Pass);
    let mut off = want;
    off[0] = f64::from_bits(1.0f64.to_bits() + 1);
    assert_eq!(status(&leaky, &off), OracleStatus::Fail);

    let bounds = [(-1.0f32).to_le_bytes(), 1.0f32.to_le_bytes()].concat();
    let ys = [-2.0, -1.0, 0.25, 3.0, f64::NAN];
    let clamp = attribute_targets("clamp_f64", &operand(&ys), &bounds);
    assert_eq!(
        status(&clamp, &[-1.0, -1.0, 0.25, 1.0, f64::NAN]),
        OracleStatus::Pass
    );

    let grads = attribute_vjp("clamp_f64", &operand(&ys), &[2.0; 5], &bounds);
    assert_eq!(
        status(&grads[0].targets, &[0.0, 0.0, 2.0, 0.0, 0.0]),
        OracleStatus::Pass
    );
    assert_eq!(
        status(&grads[0].targets, &[0.0, 2.0, 2.0, 0.0, 0.0]),
        OracleStatus::Fail
    );
}

#[test]
fn one_sided_clamp_targets_keep_the_open_side_and_pass_the_kept_side_infinity() {
    let xs = [f64::NEG_INFINITY, -2.0, 0.5, 2.0, f64::INFINITY, f64::NAN];
    // `clamp_min(0.5)`: side byte 1, the maximum slot open.
    let mut at_least = [0.5f32.to_le_bytes(), f32::INFINITY.to_le_bytes()].concat();
    at_least.push(1);
    let values = attribute_targets("clamp_f64", &operand(&xs), &at_least);
    let want = [0.5, 0.5, 0.5, 2.0, f64::INFINITY, f64::NAN];

    assert_eq!(status(&values, &want), OracleStatus::Pass);
    let grads = attribute_vjp("clamp_f64", &operand(&xs), &[2.0; 6], &at_least);

    // Strictly above the bound: the infinity passes, the bound itself does not.
    assert_eq!(
        status(&grads[0].targets, &[0.0, 0.0, 0.0, 2.0, 2.0, 0.0]),
        OracleStatus::Pass
    );

    // `clamp_max(0.5)` mirrors it; the two-sided clamp with an infinite bound passes nothing
    // at the infinity.
    let mut at_most = [f32::NEG_INFINITY.to_le_bytes(), 0.5f32.to_le_bytes()].concat();
    at_most.push(2);

    let grads = attribute_vjp("clamp_f64", &operand(&xs), &[2.0; 6], &at_most);
    assert_eq!(
        status(&grads[0].targets, &[2.0, 2.0, 0.0, 0.0, 0.0, 0.0]),
        OracleStatus::Pass
    );

    let both = [f32::NEG_INFINITY.to_le_bytes(), 0.5f32.to_le_bytes()].concat();
    let grads = attribute_vjp("clamp_f64", &operand(&xs), &[2.0; 6], &both);
    assert_eq!(
        status(&grads[0].targets, &[0.0, 2.0, 0.0, 0.0, 0.0, 0.0]),
        OracleStatus::Pass
    );
}
