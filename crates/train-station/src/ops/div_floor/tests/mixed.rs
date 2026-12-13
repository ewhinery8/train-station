//! Mixed-pair promotion of `div_floor` with a half operand: result dtypes by the rank-zero rule,
//! the single-element divisor read at its original value, and present-zero gradients in each
//! operand's own dtype and shape.

use crate::dtype::{BF16_DTYPE, F16_DTYPE, F32_DTYPE, F64_DTYPE};
use crate::{BackwardOptions, Tensor};

fn dtype_of(left: &Tensor, right: &Tensor) -> crate::dtype::DtypeIdentity {
    left.div_floor(right).unwrap().dtype().identity()
}

#[test]
fn a_mixed_half_pair_promotes_by_the_rank_zero_result_type() {
    let values = [5.5f32, -7.0, 3.0];
    let vector = Tensor::from_slice(&values).unwrap();
    let scalar = Tensor::from_slice(&[0.3f32]).unwrap().reshape(&[]).unwrap();
    let f16 = vector.cast(&F16_DTYPE).unwrap();
    let bf16 = vector.cast(&BF16_DTYPE).unwrap();
    let double = vector.cast(&F64_DTYPE).unwrap();
    let integer = Tensor::from_slice(&[2i32, -3, 1]).unwrap();
    let wide_scalar = scalar.cast(&F64_DTYPE).unwrap();
    let (half, brain, single) = (
        F16_DTYPE.identity(),
        BF16_DTYPE.identity(),
        F32_DTYPE.identity(),
    );

    for (left, right, expected) in [
        (&f16, &bf16, single),
        (&bf16, &f16, single),
        (&f16, &vector, single),
        (&vector, &bf16, single),
        (&f16, &double, F64_DTYPE.identity()),
        (&double, &bf16, F64_DTYPE.identity()),
        (&f16, &integer, half),
        (&integer, &bf16, brain),
        (&f16, &scalar, half),
        (&scalar, &bf16, brain),
        (&f16, &wide_scalar, half),
        (&wide_scalar, &f16, half),
    ] {
        assert_eq!(dtype_of(left, right), expected);
    }
}

#[test]
fn a_single_element_divisor_of_another_dtype_is_read_at_its_original_value() {
    let dividend = Tensor::from_slice(&[3.0f32, 0.6, 7.0, -3.0, 30.0])
        .unwrap()
        .cast(&F16_DTYPE)
        .unwrap();
    for divisor in [0.1f32, 0.3, 0.7, -0.1] {
        let original = Tensor::from_slice(&[divisor])
            .unwrap()
            .reshape(&[])
            .unwrap();
        // The expected value is the F32 rule over the F32 values, narrowed once.
        let expected = dividend
            .cast(&F32_DTYPE)
            .unwrap()
            .div_floor(&original)
            .unwrap()
            .cast(&F16_DTYPE)
            .unwrap();
        let actual = dividend.div_floor(&original).unwrap();

        assert_eq!(actual.dtype().identity(), F16_DTYPE.identity());
        assert_eq!(
            actual.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap(),
            expected.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap(),
            "divisor {divisor}"
        );
    }
}

#[test]
fn an_original_scalar_divisor_changes_the_result_against_the_half_rounded_divisor() {
    // 3 / 0.1: the F32 rule on the original divisor differs from the half rule on its half
    // rounding for some dividend, so the original-scalar path is observable.
    let dividends: Vec<f32> = (1..=200).map(|value| value as f32 * 0.5).collect();
    let dividend = Tensor::from_slice(&dividends)
        .unwrap()
        .cast(&F16_DTYPE)
        .unwrap();
    let original = Tensor::from_slice(&[0.1f32]).unwrap().reshape(&[]).unwrap();
    let rounded = original.cast(&F16_DTYPE).unwrap();
    let from_original = dividend.div_floor(&original).unwrap();
    let from_rounded = dividend.div_floor(&rounded).unwrap();

    assert_ne!(
        from_original
            .cast(&F32_DTYPE)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        from_rounded
            .cast(&F32_DTYPE)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    );
}

#[test]
fn a_mixed_half_pair_gives_present_zero_gradients_in_each_operands_dtype_and_shape() {
    let seed = Tensor::from_slice(&[f32::NAN; 3]).unwrap();
    for (dividend, divisor) in [
        (F16_DTYPE.identity(), F32_DTYPE.identity()),
        (F16_DTYPE.identity(), BF16_DTYPE.identity()),
        (BF16_DTYPE.identity(), F64_DTYPE.identity()),
    ] {
        for scalar in [false, true] {
            let cast = |value: &Tensor, identity| {
                let dtype = [&F16_DTYPE, &BF16_DTYPE, &F32_DTYPE, &F64_DTYPE]
                    .into_iter()
                    .find(|dtype| dtype.identity() == identity)
                    .unwrap();
                value.cast(dtype).unwrap()
            };
            let left = cast(&Tensor::from_slice(&[5.5f32, -7.0, 3.0]).unwrap(), dividend)
                .requires_grad(true)
                .unwrap();
            let base = if scalar {
                Tensor::from_slice(&[0.3f32]).unwrap().reshape(&[]).unwrap()
            } else {
                Tensor::from_slice(&[0.3f32, 2.0, -3.0]).unwrap()
            };
            let right = cast(&base, divisor).requires_grad(true).unwrap();
            let output = left.div_floor(&right).unwrap();
            let seed = cast(&seed, output.dtype().identity());

            output
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    ..Default::default()
                })
                .unwrap();

            let (left_grad, right_grad) = (left.grad().unwrap(), right.grad().unwrap());
            assert_eq!(left_grad.dtype().identity(), dividend);
            assert_eq!(right_grad.dtype().identity(), divisor);
            assert_eq!(left_grad.shape(), left.shape());
            assert_eq!(right_grad.shape(), right.shape());

            for gradient in [&left_grad, &right_grad] {
                let widened = gradient.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap();
                assert!(
                    widened.iter().all(|value| value.to_bits() == 0),
                    "{widened:?}"
                );
            }
        }
    }
}
