use train_station::{BackwardOptions, Tensor};

use super::{OPCODE, apply};
use crate::contract::GraphWords;

fn words(values: &[u32]) -> GraphWords {
    GraphWords::decode(
        &values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

fn inputs() -> Vec<Tensor> {
    [
        (vec![1.0f32, -1.0, 2.0, 1.0], vec![2, 2]),
        (vec![0.0, 1.0], vec![2]),
        (vec![3.0, 4.0, -2.0, 1.0], vec![2, 2]),
        (vec![1.0, -1.0], vec![2]),
        (vec![1.0, 2.0], vec![1, 2]),
    ]
    .into_iter()
    .map(|(values, shape)| {
        Tensor::from_slice(&values)
            .unwrap()
            .reshape(&shape)
            .unwrap()
            .requires_grad(true)
            .unwrap()
    })
    .collect()
}

#[test]
fn two_layer_signed_seed_reaches_both_weights_biases_and_input() {
    let _record = train_station::enable_grad();
    let inputs = inputs();
    let original = inputs
        .iter()
        .map(|tensor| tensor.to_vec::<f32>().unwrap())
        .collect::<Vec<_>>();

    let output = apply(&inputs, &words(&[OPCODE, 1])).unwrap();
    assert_eq!(output.shape(), [1, 2]);
    assert_eq!(output.to_vec::<f32>().unwrap(), [21.0, 4.0]);

    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(
                    Tensor::from_slice(&[2.0f32, -3.0])
                        .unwrap()
                        .reshape(&[1, 2])
                        .unwrap(),
                )
                .with_retain(false),
        )
        .unwrap();

    let expected = [
        vec![0.0, 0.0, 5.0, 10.0],
        vec![0.0, 5.0],
        vec![0.0, 10.0, 0.0, -15.0],
        vec![2.0, -3.0],
        vec![10.0, 5.0],
    ];

    for ((input, expected), original) in inputs.iter().zip(expected).zip(original) {
        assert_eq!(input.grad().unwrap().to_vec::<f32>().unwrap(), expected);
        assert_eq!(input.to_vec::<f32>().unwrap(), original);
    }
}

#[test]
fn two_layer_rejects_changed_revision_arity_and_rank() {
    let inputs = inputs();

    for invalid in [vec![OPCODE], vec![OPCODE, 2], vec![OPCODE, 1, 0]] {
        assert!(apply(&inputs, &words(&invalid)).is_err());
    }
    assert!(apply(&inputs[..4], &words(&[OPCODE, 1])).is_err());

    let mut bad_rank = inputs.clone();
    bad_rank[0] = inputs[0].reshape(&[4]).unwrap();
    assert!(apply(&bad_rank, &words(&[OPCODE, 1])).is_err());
}
