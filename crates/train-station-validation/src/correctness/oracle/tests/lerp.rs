use crate::correctness::oracle::{OracleStatus, evaluate_vjp, score_forward, score_vjp};

#[test]
fn half_weight_lerp_oracle_covers_broadcast_nonfinite_and_seeded_faults() {
    let inputs = vec![vec![1.0, 2.0, 3.0, 4.0], vec![2.0, -3.0]];
    let shapes = vec![vec![2, 2], vec![2]];
    let output = [1.5, -0.5, 2.5, 0.5];

    assert_eq!(
        score_forward("lerp", &inputs, &shapes, &[], &output, None).status(),
        OracleStatus::Pass
    );

    let mut fault = output;
    fault[0] += 0.125;
    assert_eq!(
        score_forward("lerp", &inputs, &shapes, &[], &fault, None).status(),
        OracleStatus::Fail
    );

    let seed = [1.0, -0.5, 2.0, 0.25];
    let gradients = vec![Some(vec![0.5, -0.25, 1.0, 0.125]), Some(vec![1.5, -0.125])];

    assert_eq!(
        evaluate_vjp("lerp", &inputs, &shapes, &seed, &[]).unwrap(),
        vec![vec![0.5, -0.25, 1.0, 0.125], vec![1.5, -0.125]]
    );
    assert_eq!(
        score_vjp(
            "lerp",
            &inputs,
            &shapes,
            &[],
            &seed,
            &gradients,
            &[true, true]
        )
        .status(),
        OracleStatus::Pass
    );

    let mut faulty_gradients = gradients;
    faulty_gradients[1].as_mut().unwrap()[0] += 0.125;

    assert_eq!(
        score_vjp(
            "lerp",
            &inputs,
            &shapes,
            &[],
            &seed,
            &faulty_gradients,
            &[true, true]
        )
        .status(),
        OracleStatus::Fail
    );

    let inputs = vec![vec![f32::INFINITY, f32::NAN, 0.0], vec![2.0, 1.0, -0.0]];
    let shapes = vec![vec![3], vec![3]];

    assert_eq!(
        score_forward(
            "lerp",
            &inputs,
            &shapes,
            &[],
            &[f32::INFINITY, f32::NAN, 0.0],
            None
        )
        .status(),
        OracleStatus::Pass
    );
}
