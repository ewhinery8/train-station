//! Nonuniform quotient adjoints in the primal dtype and broadcast reductions.

use crate::{BackwardOptions, Element, F16, Tensor};

#[test]
fn f64_seeded_vjp_reduces_broadcast_factors_and_preserves_requested_slots() {
    check_seeded_vjp(|value| value, 1.0 + 2.0f64.powi(-30));
}

#[test]
fn f16_seeded_vjp_reduces_broadcast_factors_and_preserves_requested_slots() {
    check_seeded_vjp(|value| F16::from_f32(value as f32), 0.75);
}

fn check_seeded_vjp<T: Element + PartialEq + std::fmt::Debug>(
    encode: impl Fn(f64) -> T,
    value: f64,
) {
    let values = [
        [1.0, 2.0, 3.0, 4.0],
        [2.0, -1.0, 0.0, 0.0],
        [2.0, -4.0, 0.0, 0.0],
    ];
    let shapes: [&[usize]; 3] = [&[2, 2], &[2, 1], &[1, 2]];
    let seed = [0.25, -0.5, 1.0, -2.0];
    let expected = [
        seed.to_vec(),
        vec![value * 0.25, value],
        vec![value * 0.125, value * -0.0625],
    ];

    for requested in [1u8, 2, 4, 7] {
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

        let output = inputs[0]
            .addcdiv_scaled(&inputs[1], &inputs[2], value)
            .unwrap();
        let expected_output = [
            1.0 + value,
            2.0 - 0.5 * value,
            3.0 - 0.5 * value,
            4.0 + 0.25 * value,
        ];

        assert_eq!(output.dtype(), T::descriptor());
        assert_eq!(output.to_vec::<T>().unwrap(), expected_output.map(&encode));

        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_iter(seed.into_iter().map(&encode), &[2, 2]).unwrap()),
                retain: false,
            })
            .unwrap();

        for (slot, input) in inputs.iter().enumerate() {
            if requested & (1 << slot) == 0 {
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
