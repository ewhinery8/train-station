//! Argmin and argmax: first-tie, NaN and signed zero, empty domains, strided columns, native i64 indices and gradient rejection.

use crate::dtype::I64_DTYPE;
use crate::error::ErrorKind;
use crate::layout::SliceRange;
use crate::tensor::Tensor;

#[test]
fn first_tie_nan_and_signed_zero() {
    let tied = Tensor::from_slice(&[1.0f32, 4.0, 4.0, 2.0]).unwrap();
    assert_eq!(
        tied.argmax(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [1]
    );
    assert_eq!(
        tied.argmin(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [0]
    );

    let nans = Tensor::from_slice(&[1.0f32, f32::NAN, 0.0]).unwrap();
    assert_eq!(
        nans.argmax(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [1]
    );
    assert_eq!(
        nans.argmin(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [1]
    );

    let zeros = Tensor::from_slice(&[-0.0f32, 0.0]).unwrap();
    assert_eq!(
        zeros
            .argmin(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [0]
    );
    assert_eq!(
        zeros
            .argmax(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [0]
    );
}

#[test]
fn empty_domain_errors_and_empty_output_is_empty() {
    let error = match Tensor::zeros(&[0, 3]).unwrap().argmin(Some(0), false) {
        Ok(_) => panic!("empty argmin must fail"),
        Err(error) => error,
    };
    assert_eq!(error.kind(), ErrorKind::Execution);

    let empty = Tensor::zeros(&[2, 0])
        .unwrap()
        .argmin(Some(0), false)
        .unwrap();
    assert_eq!(empty.shape(), &[0]);
    assert!(empty.to_vec::<i64>().unwrap().is_empty());

    let outside = match Tensor::zeros(&[2]).unwrap().argmax(Some(3), false) {
        Ok(_) => panic!("out of range must fail"),
        Err(error) => error,
    };
    assert_eq!(outside.kind(), ErrorKind::Index);
}

#[test]
fn strided_column_keeps_the_first_tie() {
    let wide = Tensor::from_iter([3.0f32, 1.0, 4.0, 1.0], &[2, 2]).unwrap();
    let column = wide.slice(1, SliceRange::new(1, 2)).unwrap();
    assert_eq!(
        column
            .argmin(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [0]
    );
}

#[test]
fn tracked_input_publishes_no_grad_edge() {
    let input = Tensor::from_slice(&[2.0f32, 1.0, 1.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let index = input.argmin(Some(0), false).unwrap();
    assert!(index.track().is_none());
    assert!(index.retain_grad().is_err());
    assert_eq!(index.to_vec::<i64>().unwrap(), [1]);
}

#[test]
fn index_past_f32_exact_range_is_native_i64() {
    const INDEX: usize = (1 << 24) + 1;

    let mut values = vec![1.0f32; INDEX + 1];
    values[INDEX] = 0.0;

    let index = Tensor::from_slice(&values)
        .unwrap()
        .argmin(Some(0), false)
        .unwrap();

    let found = index.to_vec::<i64>().unwrap()[0];
    assert_eq!(found, INDEX as i64);
    assert_ne!(found, (INDEX as f32) as i64);
}

#[test]
fn i64_round_trip_and_grad_rejection() {
    let values = [0i64, 16_777_217, -3];
    let tensor = Tensor::from_slice(&values).unwrap();
    assert_eq!(tensor.dtype().identity(), I64_DTYPE.identity());
    assert_eq!(tensor.to_vec::<i64>().unwrap(), values);
    assert!(tensor.requires_grad(true).is_err());
}
