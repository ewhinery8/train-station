use crate::correctness::oracle::{
    OracleStatus, evaluate_forward, evaluate_vjp, score_forward, score_vjp,
};

#[test]
fn ternary_oracles_broadcast_and_unbroadcast_each_slot_and_reject_faults() {
    let inputs = vec![vec![10.0], vec![2.0, 4.0], vec![1.0, 2.0, 4.0]];
    let shapes = vec![vec![], vec![2, 1], vec![1, 3]];
    let seed = [1.0, -2.0, 0.5, -1.0, 3.0, 2.0];

    for (family, outputs, gradients) in [
        (
            "addcmul",
            vec![12.0, 14.0, 18.0, 14.0, 18.0, 26.0],
            vec![vec![3.5], vec![-1.0, 13.0], vec![-2.0, 8.0, 9.0]],
        ),
        (
            "addcdiv",
            vec![12.0, 11.0, 10.5, 14.0, 12.0, 11.0],
            vec![vec![3.5], vec![0.125, 1.0], vec![2.0, -2.0, -0.5625]],
        ),
    ] {
        let expected = evaluate_vjp(family, &inputs, &shapes, &seed, &[]).unwrap();
        let observed: Vec<Option<Vec<f32>>> = gradients.iter().cloned().map(Some).collect();

        for (actual, expected) in gradients.iter().zip(expected) {
            assert_eq!(
                actual
                    .iter()
                    .map(|value| f64::from(*value))
                    .collect::<Vec<_>>(),
                expected
            );
        }

        assert_eq!(
            score_forward(family, &inputs, &shapes, &[], &outputs, None).status(),
            OracleStatus::Pass
        );
        assert_eq!(
            score_vjp(family, &inputs, &shapes, &[], &seed, &observed, &[true; 3]).status(),
            OracleStatus::Pass
        );

        let mut faulty_output = outputs;
        faulty_output[0] += 0.125;
        assert_eq!(
            score_forward(family, &inputs, &shapes, &[], &faulty_output, None).status(),
            OracleStatus::Fail
        );

        for slot in 0..3 {
            let mut faulty = observed.clone();
            faulty[slot].as_mut().unwrap()[0] += 0.125;
            assert_eq!(
                score_vjp(family, &inputs, &shapes, &[], &seed, &faulty, &[true; 3]).status(),
                OracleStatus::Fail
            );
        }
    }
}

#[test]
fn ternary_oracles_preserve_empty_gradient_shapes_scalar_rank_and_ieee_values() {
    let empty = vec![vec![1.0, 2.0, 3.0], vec![], vec![1.0, 2.0, 3.0]];
    let shapes = vec![vec![1, 3], vec![0, 3], vec![3]];

    for family in ["addcmul", "addcdiv"] {
        assert!(
            evaluate_forward(family, &empty, &shapes, &[])
                .unwrap()
                .values
                .is_empty()
        );
        assert_eq!(
            evaluate_vjp(family, &empty, &shapes, &[], &[]).unwrap(),
            vec![vec![0.0; 3], vec![], vec![0.0; 3]]
        );
        let scalar = vec![vec![1.0], vec![2.0], vec![4.0]];
        let shapes = vec![vec![], vec![], vec![]];
        assert_eq!(
            evaluate_forward(family, &scalar, &shapes, &[])
                .unwrap()
                .values,
            vec![if family == "addcmul" { 9.0 } else { 1.5 }]
        );
        assert!(evaluate_forward(family, &scalar[..2], &shapes, &[]).is_none());
        assert!(evaluate_vjp(family, &scalar, &shapes, &[], &[]).is_none());
    }

    let inputs = vec![
        vec![-0.0, 1.0, 0.0],
        vec![-0.0, 1.0, 0.0],
        vec![1.0, 0.0, 0.0],
    ];
    let shapes = vec![vec![3]; 3];
    let divided = evaluate_forward("addcdiv", &inputs, &shapes, &[]).unwrap();
    assert_eq!(divided.values[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(divided.values[1], f64::INFINITY);
    assert!(divided.values[2].is_nan());
    let multiplied = evaluate_forward("addcmul", &inputs, &shapes, &[]).unwrap();
    assert_eq!(multiplied.values[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(multiplied.values[1..], [1.0, 0.0]);
}
