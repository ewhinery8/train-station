use super::{ConvWords, OracleStatus, score_gradients};
#[test]
fn real_forward_and_gradient_gates_reject_planted_convolution_faults() {
    let inputs = vec![vec![1f32, 2., 3.], vec![2f32, 3.], vec![1f32]];
    let shapes = vec![vec![1, 1, 3], vec![1, 1, 2], vec![1]];
    let attributes = ConvWords::default().encode();
    let actual = vec![9f32, 14.];
    let score = |values: &[f32]| {
        crate::correctness::oracle::score::score_forward(
            "conv1d",
            &inputs,
            &shapes,
            &attributes,
            values,
            None,
        )
    };

    assert_eq!(score(&actual).status(), OracleStatus::Pass);
    assert_eq!(score(&[10., 14.]).status(), OracleStatus::Fail);

    let seed = [1f32, -2.];
    let mut grads = vec![
        Some(vec![2f32, -1., -6.]),
        Some(vec![-3f32, -4.]),
        Some(vec![-1f32]),
    ];

    assert_eq!(
        score_gradients(
            ("conv1d", &inputs, &shapes, &attributes),
            (&seed, &grads, &[true; 3])
        )
        .status(),
        OracleStatus::Pass
    );

    for slot in 0..3 {
        grads[slot].as_mut().unwrap()[0] += 1.;
        assert_eq!(
            score_gradients(
                ("conv1d", &inputs, &shapes, &attributes),
                (&seed, &grads, &[true; 3])
            )
            .status(),
            OracleStatus::Fail
        );
        grads[slot].as_mut().unwrap()[0] -= 1.;
    }
}
