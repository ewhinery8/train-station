//! `linear` refusals by kind and late state: an invalid producer fails and a retry succeeds.
use train_station::{ErrorKind, Tensor, TensorError};

use super::{finite, float_tensor, runtimes};

#[test]
fn misuse_is_refused_by_kind() {
    let kind = |result: Result<Tensor, TensorError>| result.map(|_| ()).unwrap_err().kind();
    let input = float_tensor(&finite(8, 1), &[2, 4]);
    let weight = float_tensor(&finite(12, 2), &[3, 4]);
    let vector = float_tensor(&finite(4, 3), &[4]);
    let scalar = Tensor::scalar(1.0f32).unwrap();
    let bias = float_tensor(&finite(3, 4), &[3]);

    // Shape: rank-zero input, weight rank other than 1 or 2, feature mismatch, bias forms.
    assert_eq!(kind(scalar.linear(&vector, None)), ErrorKind::Shape);
    assert_eq!(kind(input.linear(&scalar, None)), ErrorKind::Shape);
    let batched = float_tensor(&finite(24, 5), &[2, 3, 4]);
    assert_eq!(kind(input.linear(&batched, None)), ErrorKind::Shape);
    let short = float_tensor(&finite(9, 6), &[3, 3]);
    assert_eq!(kind(input.linear(&short, None)), ErrorKind::Shape);
    let short_vector = float_tensor(&finite(3, 7), &[3]);
    assert_eq!(kind(input.linear(&short_vector, None)), ErrorKind::Shape);
    assert_eq!(kind(input.linear(&weight, Some(&vector))), ErrorKind::Shape);
    let long_bias = float_tensor(&finite(4, 8), &[4]);
    assert_eq!(
        kind(input.linear(&weight, Some(&long_bias))),
        ErrorKind::Shape
    );
    let matrix_bias = float_tensor(&finite(3, 9), &[1, 3]);
    assert_eq!(
        input.linear(&weight, Some(&matrix_bias)).unwrap().shape(),
        &[2, 3]
    );
    // A vector bias beside a vector weight has no output feature axis.
    assert_eq!(kind(input.linear(&vector, Some(&bias))), ErrorKind::Shape);
    let one_bias = float_tensor(&[1.0], &[1]);
    assert_eq!(
        kind(input.linear(&vector, Some(&one_bias))),
        ErrorKind::Shape
    );
    // A zero-size bias against a nonzero output feature axis.
    let empty_bias = Tensor::zeros(&[0]).unwrap();
    assert_eq!(
        kind(input.linear(&weight, Some(&empty_bias))),
        ErrorKind::Shape
    );

    // Dtype: any operand that is not F32.
    let integers = Tensor::from_slice(&[1i64, 2, 3, 4, 5, 6, 7, 8])
        .unwrap()
        .reshape(&[2, 4])
        .unwrap();
    let integer_weight = Tensor::from_slice(&[1i64, 2, 3, 4]).unwrap();
    let doubles = Tensor::from_slice(&[1.0f64, 2.0, 3.0]).unwrap();
    assert_eq!(kind(integers.linear(&weight, None)), ErrorKind::Dtype);
    assert_eq!(kind(input.linear(&integer_weight, None)), ErrorKind::Dtype);
    assert_eq!(
        kind(input.linear(&weight, Some(&doubles))),
        ErrorKind::Dtype
    );
    let double_input = Tensor::from_slice(&[1.0f64, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(kind(double_input.linear(&vector, None)), ErrorKind::Dtype);

    // The inputs are untouched by a refused call and a valid call still succeeds.
    assert_eq!(input.linear(&weight, Some(&bias)).unwrap().shape(), &[2, 3]);
}

#[test]
fn an_invalid_producer_fails_and_the_inputs_survive_for_a_retry() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let source = float_tensor(&[1.0, 2.0, 3.0, 4.0], &[4]);
            let weight = float_tensor(&[1.0, 1.0, 0.5, 0.0], &[1, 4])
                .expand(&[2, 4])
                .unwrap();
            let bad_index = Tensor::from_slice(&[0i64, 1, 2, 9]).unwrap();
            let good_index = Tensor::from_slice(&[3i64, 2, 1, 0]).unwrap();

            for operand in 0..2 {
                let bad = source.gather(0, &bad_index).unwrap();
                let outcome = if operand == 0 {
                    bad.unsqueeze(0).unwrap().linear(&weight, None)
                } else {
                    float_tensor(&[1.0, 1.0, 1.0, 1.0], &[1, 4])
                        .linear(&bad.unsqueeze(0).unwrap().expand(&[2, 4]).unwrap(), None)
                }
                .and_then(|output| output.to_vec::<f32>().map(|_| ()));
                assert_eq!(outcome.unwrap_err().kind(), ErrorKind::Index);
            }

            let good = source.gather(0, &good_index).unwrap().unsqueeze(0).unwrap();
            let output = good
                .linear(&weight, Some(&Tensor::scalar(0.25f32).unwrap()))
                .unwrap();
            assert_eq!(output.to_vec::<f32>().unwrap(), vec![8.25, 8.25]);
            assert_eq!(source.to_vec::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        });
    }
}
