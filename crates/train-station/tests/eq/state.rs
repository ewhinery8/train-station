//! `eq` refusals by kind, the detached Bool result and an invalid producer.
use train_station::{Bool, C64, ErrorKind, Tensor};

use super::{Lane, runtimes};

#[test]
fn misuse_is_refused_by_kind() {
    let values = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let integers = Tensor::from_slice(&[1i64, 2]).unwrap();
    let kind =
        |result: Result<Tensor, train_station::TensorError>| result.map(|_| ()).unwrap_err().kind();

    // A non-broadcastable pair is a Shape error in both operand orders and for every dtype.
    let wrong_length = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
    assert_eq!(kind(values.eq(&wrong_length)), ErrorKind::Shape);
    assert_eq!(kind(wrong_length.eq(&values)), ErrorKind::Shape);
    let zero_against_two = Tensor::zeros(&[0]).unwrap();
    assert_eq!(kind(zero_against_two.eq(&values)), ErrorKind::Shape);
    let wrong_integers = Tensor::from_slice(&[1i64, 2, 3]).unwrap();
    assert_eq!(kind(integers.eq(&wrong_integers)), ErrorKind::Shape);
    let matrix = Tensor::zeros(&[2, 3]).unwrap();
    let other_matrix = Tensor::zeros(&[3, 2]).unwrap();
    assert_eq!(kind(matrix.eq(&other_matrix)), ErrorKind::Shape);

    // Complex operands compare by both components; a real operand promotes to the complex dtype,
    // and a pair ATen cannot promote (an unsigned 16-bit integer with complex) is a Dtype error.
    let complex = Tensor::from_slice(&[C64::new(1.0, 0.0), C64::new(2.0, 0.0)]).unwrap();
    let values_of = |result: Result<Tensor, train_station::TensorError>| {
        result.unwrap().to_vec::<Bool>().unwrap()
    };
    assert_eq!(values_of(complex.eq(&complex)), [Bool(1), Bool(1)]);
    assert_eq!(values_of(complex.eq(&values)), [Bool(1), Bool(1)]);
    assert_eq!(values_of(values.eq(&complex)), [Bool(1), Bool(1)]);
    let shifted = Tensor::from_slice(&[C64::new(1.0, 0.0), C64::new(2.0, 1.0)]).unwrap();
    assert_eq!(values_of(complex.eq(&shifted)), [Bool(1), Bool(0)]);
    assert_eq!(kind(complex.eq(&wrong_length)), ErrorKind::Shape);
    let unsigned = Tensor::from_slice(&[1u16, 2]).unwrap();
    assert_eq!(kind(complex.eq(&unsigned)), ErrorKind::Dtype);
}

#[test]
fn the_result_is_a_detached_bool_and_the_inputs_keep_their_state() {
    for runtime in runtimes(Lane::Float) {
        runtime.enter(|| {
            let left = Tensor::from_slice(&[1.0f32, f32::NAN, 0.0])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let right = Tensor::from_slice(&[1.0f32, f32::NAN, -0.0])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let output = left.eq(&right).unwrap();
            assert_eq!(output.to_vec::<Bool>().unwrap(), [1, 0, 1].map(Bool));

            // A Bool result carries no gradient edge, so it is not a gradient participant.
            assert!(output.retain_grad().is_err());
            assert!(output.grad().is_none());
            assert!(left.grad().is_none());
            assert!(right.grad().is_none());

            // An operand of a tracked comparison is still an ordinary tracked leaf.
            let unchanged = left.eq(&right).unwrap();
            assert_eq!(unchanged.to_vec::<Bool>().unwrap(), [1, 0, 1].map(Bool));
        });
    }
}

#[test]
fn an_invalid_producer_fails_and_the_inputs_survive_for_a_retry() {
    for runtime in runtimes(Lane::Float) {
        runtime.enter(|| {
            let source = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
            let bad_index = Tensor::from_slice(&[0i64, 7]).unwrap();
            let other = Tensor::from_slice(&[2.0f32, 5.0]).unwrap();

            let outcome = source
                .gather(0, &bad_index)
                .unwrap()
                .eq(&other)
                .and_then(|equal| equal.to_vec::<Bool>());
            assert_eq!(outcome.unwrap_err().kind(), ErrorKind::Index);
            let outcome = other
                .eq(&source.gather(0, &bad_index).unwrap())
                .and_then(|equal| equal.to_vec::<Bool>());
            assert_eq!(outcome.unwrap_err().kind(), ErrorKind::Index);

            // The inputs are intact and a valid producer succeeds afterwards.
            let good_index = Tensor::from_slice(&[1i64, 0]).unwrap();
            let equal = source.gather(0, &good_index).unwrap().eq(&other).unwrap();
            assert_eq!(equal.to_vec::<Bool>().unwrap(), [Bool(1), Bool(0)]);
            assert_eq!(source.to_vec::<f32>().unwrap(), vec![1.0, 2.0]);
        });
    }
}
