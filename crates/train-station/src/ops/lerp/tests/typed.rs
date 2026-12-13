//! Scalar and tensor weight adjoints with nonuniform seeds and selective demand.

use crate::{BackwardOptions, Element, F16, Tensor};

#[test]
fn f64_seeded_vjp_covers_scalar_and_tensor_weights_and_requested_slots() {
    check_seeded_vjp(|value| value);
}

#[test]
fn f16_seeded_vjp_covers_scalar_and_tensor_weights_and_requested_slots() {
    check_seeded_vjp(|value| F16::from_f32(value as f32));
}

fn check_seeded_vjp<T: Element + PartialEq + std::fmt::Debug>(encode: impl Fn(f64) -> T) {
    let shapes: [&[usize]; 3] = [&[2, 2], &[1, 2], &[2, 1]];
    let values = [
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 8.0, 0.0, 0.0],
        [0.25, 0.75, 0.0, 0.0],
    ];
    let seed = [0.25, -0.5, 1.0, -2.0];

    for tensor_weight in [false, true] {
        let expected = if tensor_weight {
            [
                vec![0.1875, -0.375, 0.25, -0.5],
                vec![0.8125, -1.625],
                vec![-2.0, -6.0],
            ]
        } else {
            [
                vec![0.1875, -0.375, 0.75, -1.5],
                vec![0.3125, -0.625],
                vec![],
            ]
        };
        for requested in [1u8, 2, 4, 7] {
            if !tensor_weight && requested == 4 {
                continue;
            }

            let inputs: Vec<_> = values
                .iter()
                .zip(shapes)
                .enumerate()
                .map(|(slot, (values, shape))| {
                    Tensor::from_iter(
                        values[..shape.iter().product()]
                            .iter()
                            .copied()
                            .map(&encode),
                        shape,
                    )
                    .unwrap()
                    .requires_grad(requested & (1 << slot) != 0)
                    .unwrap()
                })
                .collect();

            let output = if tensor_weight {
                inputs[0].lerp_tensor(&inputs[1], &inputs[2]).unwrap()
            } else {
                inputs[0].lerp(&inputs[1], 0.25f64).unwrap()
            };
            let expected_output = if tensor_weight {
                [2.0, 3.5, 4.5, 7.0]
            } else {
                [2.0, 3.5, 3.5, 5.0]
            };

            assert_eq!(output.dtype(), T::descriptor());
            assert_eq!(output.to_vec::<T>().unwrap(), expected_output.map(&encode));

            output
                .backward_with(BackwardOptions {
                    seed: Some(Tensor::from_iter(seed.into_iter().map(&encode), &[2, 2]).unwrap()),
                    retain: false,
                })
                .unwrap();

            for (slot, input) in inputs.iter().enumerate() {
                if requested & (1 << slot) == 0 || (!tensor_weight && slot == 2) {
                    assert!(input.grad().is_none());
                    continue;
                }

                let gradient = input.grad().unwrap();
                assert_eq!(gradient.dtype(), T::descriptor());
                assert_eq!(gradient.device(), input.device());
                assert_eq!(gradient.shape(), shapes[slot]);
                assert_eq!(
                    gradient.to_vec::<T>().unwrap(),
                    expected[slot]
                        .iter()
                        .copied()
                        .map(&encode)
                        .collect::<Vec<_>>()
                );
            }
        }
    }
}
