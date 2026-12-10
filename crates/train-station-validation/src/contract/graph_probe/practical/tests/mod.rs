use train_station::Tensor;

use super::{PreparedPractical, apply};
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

fn tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_slice(values).unwrap().reshape(shape).unwrap()
}

#[test]
fn one_layer_biased_linear_relu_preserves_the_public_rounding_and_boundary() {
    let _record = train_station::enable_grad();
    let input: Vec<_> = (0..64).map(|index| index as f32 - 32.0).collect();
    let weights: Vec<_> = (0..4096)
        .map(|index| if index / 64 == index % 64 { 1.0 } else { 0.0 })
        .collect();

    let inputs = [
        tensor(&input, &[1, 64]),
        tensor(&weights, &[64, 64]),
        tensor(&[0.25; 64], &[64]),
    ]
    .map(|input| input.requires_grad(true).unwrap());

    let output = apply(&inputs, &words(&[31, 1])).unwrap();
    assert_eq!(output.shape(), [1, 64]);
    assert!(!output.tracks_grad());
    assert_eq!(
        output.to_vec::<f32>().unwrap(),
        input
            .iter()
            .map(|value| (value + 0.25).max(0.0))
            .collect::<Vec<_>>()
    );

    assert!(apply(&inputs, &words(&[31, 2])).is_err());
    assert!(apply(&inputs[..2], &words(&[31, 1])).is_err());
}

#[test]
fn three_distinct_slots_wrap_twice_and_complete_add_copy_and_sum_consumers() {
    let inputs: Vec<_> = (0..6)
        .map(|ordinal| {
            Tensor::from_iter(
                (0..16).map(|index| (index as f32 - 8.0) / 8.0 + ordinal as f32),
                &[16],
            )
            .unwrap()
        })
        .collect();
    for operation in 0..2 {
        for consumer in 0..2 {
            let recipe = words(&[32, 1, operation, consumer, 16, 6, 1 << 30]);
            let mut owner = PreparedPractical::new(&inputs, &recipe).unwrap();
            for _ in 0..2 {
                owner.reset().unwrap();
                owner.invoke(true).unwrap();

                let expected: Vec<_> = (0..3)
                    .flat_map(|slot| {
                        let left = inputs[2 * slot].to_vec::<f32>().unwrap();
                        let right = inputs[2 * slot + 1].to_vec::<f32>().unwrap();
                        let values: Vec<_> = left
                            .iter()
                            .zip(right)
                            .map(|(left, right)| if operation == 0 { left + right } else { *left })
                            .collect();
                        if consumer == 1 {
                            vec![values.iter().sum()]
                        } else {
                            values
                        }
                    })
                    .collect();

                assert_eq!(owner.observe().unwrap().to_vec::<f32>().unwrap(), expected);
                assert_eq!(owner.publications().len(), 1);
            }

            owner.reset().unwrap();
            owner.invoke(false).unwrap();
            assert!(owner.publications().is_empty());
            assert!(owner.observe().is_err());
        }
    }

    assert!(PreparedPractical::new(&inputs, &words(&[32, 1, 0, 0, 16, 5, 1 << 30])).is_err());
    assert!(PreparedPractical::new(&inputs, &words(&[32, 1, 0, 0, 16, 6, 1024])).is_err());
}

#[test]
fn destination_reset_preserves_shared_saved_and_offset_snapshots_with_signed_seed() {
    let values: Vec<_> = (0..16).map(|index| (index as f32 - 8.0) / 8.0).collect();
    let inputs = [tensor(&values, &[16]), tensor(&[0.25; 16], &[16])];
    for mode in 0..4 {
        let mut owner = PreparedPractical::new(&inputs, &words(&[33, 1, mode, 16])).unwrap();
        for _ in 0..2 {
            owner.reset().unwrap();
            owner.invoke(true).unwrap();

            let mut expected: Vec<_> = values.iter().map(|value| value + 0.25).collect();
            if mode == 3 {
                expected.push(0.0);
            }
            if mode != 0 {
                expected.extend_from_slice(&values);
            }
            if mode == 3 {
                expected.push(0.0);
            }
            if mode == 2 {
                expected.extend(
                    values
                        .iter()
                        .enumerate()
                        .map(|(index, value)| 2.0 * value * ((index % 7) as f32 - 3.0) / 8.0),
                );
            }

            assert_eq!(
                owner.observe().unwrap().to_vec::<f32>().unwrap(),
                expected,
                "mode {mode}"
            );
            assert_eq!(inputs[0].to_vec::<f32>().unwrap(), values);
        }
    }
}

#[test]
fn inline_attributes_capture_axis_scalar_mask_and_affine_layer_norm() {
    let values: Vec<_> = (0..28).map(|index| index as f32 / 8.0 - 1.0).collect();
    let input = tensor(&values, &[4, 7]);
    let output = apply(std::slice::from_ref(&input), &words(&[34, 1, 0])).unwrap();
    for row in output.to_vec::<f32>().unwrap().as_chunks::<7>().0 {
        assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    let normalized = apply(
        &[input, tensor(&[1.0; 7], &[7]), tensor(&[0.25; 7], &[7])],
        &words(&[34, 1, 1]),
    )
    .unwrap();
    for row in normalized.to_vec::<f32>().unwrap().as_chunks::<7>().0 {
        assert!((row.iter().sum::<f32>() / 7.0 - 0.25).abs() < 1e-6);
    }

    let input = tensor(&values[..16], &[16]);
    let scalar = apply(std::slice::from_ref(&input), &words(&[34, 1, 2])).unwrap();
    assert_eq!(
        scalar.to_vec::<f32>().unwrap(),
        values[..16]
            .iter()
            .map(|value| value + 0.25)
            .collect::<Vec<_>>()
    );

    let other = tensor(&[2.0; 16], &[16]);
    let selected = apply(&[input.clone(), other.clone()], &words(&[34, 1, 3])).unwrap();
    assert_eq!(
        selected.to_vec::<f32>().unwrap(),
        (0..16)
            .map(|index| if index % 3 == 0 { values[index] } else { 2.0 })
            .collect::<Vec<_>>()
    );

    let control = apply(&[input, other], &words(&[34, 1, 4])).unwrap();
    assert_eq!(
        control.to_vec::<f32>().unwrap(),
        values[..16]
            .iter()
            .map(|value| value + 2.0)
            .collect::<Vec<_>>()
    );

    assert!(apply(&[], &words(&[34, 2, 0])).is_err());
}
