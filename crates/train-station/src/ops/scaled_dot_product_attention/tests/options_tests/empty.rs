use crate::ops::scaled_dot_product_attention::AttentionOptions;
use crate::ops::scaled_dot_product_attention::tests::dtyped_tests::{Sample, tensor};
use crate::{BackwardOptions, Bf16, ErrorKind, F16, Tensor};

fn grouped_empty<S: Sample>() {
    for (query_shape, key_shape, value_shape) in [
        (&[4, 0, 1][..], &[3, 3, 1][..], &[2, 3, 2][..]),
        (&[4, 0, 1], &[0, 3, 1], &[2, 3, 2]),
        (&[4, 2, 1], &[3, 3, 1], &[0, 3, 2]),
        (&[4, 2, 1], &[3, 3, 1], &[3, 0, 2]),
        (&[0, 2, 1], &[0, 3, 1], &[0, 3, 2]),
        (&[0, 1], &[3, 1], &[3, 2]),
        (&[1, 3, 0, 2], &[1, 2, 4, 2], &[1, 2, 4, 3]),
        (&[1, 3, 2, 2], &[1, 2, 4, 2], &[1, 2, 4, 0]),
        (&[1, 3, 2, 2], &[1, 0, 4, 2], &[1, 0, 4, 3]),
    ] {
        let operand = |shape: &[usize]| {
            Tensor::from_iter(
                (0..shape.iter().product::<usize>()).map(|index| S::encode(index as f64 * 0.125)),
                shape,
            )
            .unwrap()
            .requires_grad(true)
            .unwrap()
        };

        let query = operand(query_shape);
        let key = operand(key_shape);
        let value = operand(value_shape);
        let options = AttentionOptions::new().with_enable_gqa(true);

        let output = query
            .scaled_dot_product_attention_with(&key, &value, None, options)
            .unwrap();

        let mut expected_shape = query_shape.to_vec();
        *expected_shape.last_mut().unwrap() = *value_shape.last().unwrap();
        assert_eq!(output.shape(), expected_shape);
        assert_eq!(output.dtype(), query.dtype());
        assert!(
            output
                .to_vec::<S>()
                .unwrap()
                .into_iter()
                .all(|value| value.number() == 0.0)
        );

        let seed = tensor::<S>(&vec![0.75; output.numel()], output.shape());
        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        for input in [&query, &key, &value] {
            let gradient = input.grad().unwrap();
            assert_eq!(gradient.shape(), input.shape());
            assert_eq!(gradient.dtype(), input.dtype());
            assert!(
                gradient
                    .to_vec::<S>()
                    .unwrap()
                    .into_iter()
                    .all(|value| value.number() == 0.0)
            );
        }

        let invalid_mask = Tensor::from_slice(&[1i64]).unwrap();
        assert_eq!(
            query
                .scaled_dot_product_attention_with(&key, &value, Some(&invalid_mask), options)
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Dtype
        );
    }
}

#[test]
fn empty_attention_skips_grouped_head_validation_and_keeps_seeded_zero_gradients() {
    grouped_empty::<f32>();
    grouped_empty::<f64>();
    grouped_empty::<F16>();
    grouped_empty::<Bf16>();
}
