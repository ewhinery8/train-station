use super::{DirectionalProbe, richardson_central, smooth_directional_check};
use crate::correctness::oracle::types::OracleStatus;

#[test]
fn richardson_recovers_quadratic_slope() {
    // f(x)=x^2 at x=3, f'=6. Central diffs at step and step/2.
    let x = 3.0f64;
    let step = 1e-4;
    let fh = ((x + step) * (x + step), (x - step) * (x - step));
    let fh2 = (
        (x + step / 2.0) * (x + step / 2.0),
        (x - step / 2.0) * (x - step / 2.0),
    );

    let (status, rich, _) = richardson_central(6.0, fh, fh2, step);

    assert_eq!(status, OracleStatus::Pass);
    assert!((rich - 6.0).abs() < 1e-8);
}

/// F32 re-rounding of perturbed points once made every broadcast binary FD miss by ~1e-2.
#[test]
fn f64_perturbation_certifies_and_rejects_binary_slopes() {
    let inputs = [vec![1.0f32, -2.0], vec![0.5f32, 3.0]];
    let shapes = [vec![2], vec![2]];
    let probe = DirectionalProbe {
        family: "div",
        inputs: &inputs,
        shapes: &shapes,
        attributes: &[],
    };
    let seed = [0.25f32, -1.5];

    // d/da0 of 0.25 * a0 / b0 = 0.25 / 0.5.
    let pass = smooth_directional_check(&probe, 0, &[1.0, 0.0], &seed, 0.5);
    assert_eq!(pass, OracleStatus::Pass);

    let fail = smooth_directional_check(&probe, 0, &[1.0, 0.0], &seed, 0.6);
    assert_eq!(fail, OracleStatus::Fail);
}
