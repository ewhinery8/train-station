//! Softmax special rows under the max-sum policy and strided-axis agreement with the contiguous values.

pub(super) mod dtyped_tests;

use crate::tensor::Tensor;

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn special_rows_follow_the_max_sum_policy() {
    let finite = Tensor::from_slice(&[0.0f32]).unwrap().softmax(0).unwrap();
    assert_eq!(
        finite.to_vec::<f32>().unwrap()[0].to_bits(),
        1.0f32.to_bits()
    );

    let negative = Tensor::from_slice(&[f32::NEG_INFINITY, f32::NEG_INFINITY])
        .unwrap()
        .softmax(0)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert!(negative.iter().all(|value| value.is_nan()));

    let positive = Tensor::from_slice(&[1.0f32, f32::INFINITY])
        .unwrap()
        .softmax(0)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert!(positive.iter().all(|value| value.is_nan()));

    let empty = Tensor::zeros(&[2, 0, 3]).unwrap().softmax(1).unwrap();
    assert_eq!(empty.shape(), &[2, 0, 3]);
    assert_eq!(empty.numel(), 0);
}

#[test]
fn strided_axis_matches_the_contiguous_logical_values() {
    let packed = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let view = packed.transpose(0, 1).unwrap();
    let logical = view.contiguous().unwrap();

    let strided = view.softmax(-1).unwrap().to_vec::<f32>().unwrap();
    let dense = logical.softmax(-1).unwrap().to_vec::<f32>().unwrap();

    assert_eq!(bits(&strided), bits(&dense));
}

#[test]
fn softmax_vjp_empty_axis_with_overflowing_rows() {
    fn check<S: crate::dtype::Element>() {
        let shape = [3_000_000_000, 7_000_000_000, 0];

        for logarithmic in [false, true] {
            let input = Tensor::from_slice::<S>(&[])
                .unwrap()
                .reshape(&shape)
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let output = if logarithmic {
                input.log_softmax(2)
            } else {
                input.softmax(2)
            }
            .unwrap();

            assert_eq!(output.shape(), &shape);
            assert!(output.to_vec::<S>().unwrap().is_empty());

            let seed = Tensor::from_slice::<S>(&[])
                .unwrap()
                .reshape(&shape)
                .unwrap();

            output
                .backward_with(crate::BackwardOptions {
                    seed: Some(seed),
                    ..Default::default()
                })
                .unwrap();

            let gradient = input.grad().unwrap();
            assert_eq!(gradient.shape(), &shape);
            assert_eq!(gradient.dtype(), input.dtype());
            assert!(gradient.to_vec::<S>().unwrap().is_empty());
        }
    }

    check::<f32>();
    check::<f64>();
    check::<crate::F16>();
    check::<crate::Bf16>();
}
