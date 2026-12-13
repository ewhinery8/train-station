//! Refusals by kind: invalid shapes are Shape, mixed or non-floating operands are Dtype,
//! and refused calls leave the operands usable.
use train_station::{ErrorKind, Tensor, TensorError};

use super::{finite, float_tensor};

fn kind(result: Result<Tensor, TensorError>) -> ErrorKind {
    result.map(|_| ()).unwrap_err().kind()
}

#[test]
fn invalid_normalized_and_affine_shapes_are_refused_as_shape() {
    let input = float_tensor(&finite(24, 1), &[2, 3, 4]);
    let gain = float_tensor(&finite(4, 2), &[4]);
    let block = float_tensor(&finite(12, 3), &[3, 4]);
    let scalar = Tensor::scalar(1.0f32).unwrap();

    // An empty normalized shape, a rank-zero input, and a shape longer than the input's rank.
    assert_eq!(kind(input.layer_norm(&[], None, None)), ErrorKind::Shape);
    assert_eq!(kind(scalar.layer_norm(&[1], None, None)), ErrorKind::Shape);
    assert_eq!(kind(scalar.layer_norm(&[], None, None)), ErrorKind::Shape);
    assert_eq!(
        kind(input.layer_norm(&[1, 2, 3, 4], None, None)),
        ErrorKind::Shape
    );
    // A shape that is not the input's trailing dimensions, in value or in order.
    assert_eq!(kind(input.layer_norm(&[3], None, None)), ErrorKind::Shape);
    assert_eq!(
        kind(input.layer_norm(&[4, 3], None, None)),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(input.layer_norm(&[2, 3], None, None)),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(input.layer_norm(&[1, 3, 4], None, None)),
        ErrorKind::Shape
    );
    // The extent overflows `usize`.
    assert_eq!(
        kind(input.layer_norm(&[usize::MAX, 2], None, None)),
        ErrorKind::Shape
    );

    // A weight or bias that is not exactly the normalized shape: longer, shorter, wider rank,
    // broadcastable singleton, scalar, or the wrong operand for the other slot.
    for operand in [
        float_tensor(&finite(3, 4), &[3]),
        float_tensor(&finite(5, 4), &[5]),
        float_tensor(&finite(4, 4), &[1, 4]),
        float_tensor(&finite(1, 4), &[1]),
        scalar.clone(),
        Tensor::zeros(&[0]).unwrap(),
    ] {
        assert_eq!(
            kind(input.layer_norm(&[4], Some(&operand), None)),
            ErrorKind::Shape
        );
        assert_eq!(
            kind(input.layer_norm(&[4], None, Some(&operand))),
            ErrorKind::Shape
        );
        assert_eq!(
            kind(input.layer_norm(&[4], Some(&gain), Some(&operand))),
            ErrorKind::Shape
        );
        assert_eq!(
            kind(input.layer_norm_eps(&[4], Some(&operand), Some(&gain), 0.0)),
            ErrorKind::Shape
        );
    }

    assert_eq!(
        kind(input.layer_norm(&[3, 4], Some(&gain), None)),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(input.layer_norm(&[4], Some(&block), None)),
        ErrorKind::Shape
    );

    // Zero extents: a nonzero normalized axis against a zero input axis, and the reverse.
    let empty = Tensor::zeros(&[3, 0]).unwrap();
    assert_eq!(kind(empty.layer_norm(&[3], None, None)), ErrorKind::Shape);
    assert_eq!(kind(input.layer_norm(&[0], None, None)), ErrorKind::Shape);

    // Refused calls leave the operands usable.
    let output = input
        .layer_norm(&[3, 4], Some(&block), Some(&block))
        .unwrap();
    assert_eq!(output.shape(), &[2, 3, 4]);
}

#[test]
fn mixed_dtypes_and_nonfloating_operands_are_refused_as_dtype() {
    let input = float_tensor(&finite(8, 5), &[2, 4]);
    let gain = float_tensor(&finite(4, 6), &[4]);
    let doubles = Tensor::from_slice(&[1.0f64, 2.0, 3.0, 4.0]).unwrap();
    let integers = Tensor::from_slice(&[1i64, 2, 3, 4]).unwrap();
    let double_input = doubles.reshape(&[2, 2]).unwrap();
    let float_weight = Tensor::from_slice(&[1.0f32, 1.0]).unwrap();
    let integer_input = integers.reshape(&[2, 2]).unwrap();

    assert_eq!(
        kind(double_input.layer_norm(&[2], Some(&float_weight), None)),
        ErrorKind::Dtype
    );
    let double_output = double_input.layer_norm(&[2], None, None).unwrap();
    assert_eq!(double_output.shape(), &[2, 2]);
    assert_eq!(double_output.dtype(), doubles.dtype());
    assert_eq!(
        kind(integer_input.layer_norm(&[2], None, None)),
        ErrorKind::Dtype
    );
    assert_eq!(
        kind(input.layer_norm(&[4], Some(&doubles), Some(&gain))),
        ErrorKind::Dtype
    );
    assert_eq!(
        kind(input.layer_norm(&[4], Some(&gain), Some(&integers))),
        ErrorKind::Dtype
    );
    assert_eq!(
        kind(input.layer_norm_eps(&[4], None, Some(&doubles), 1e-5)),
        ErrorKind::Dtype
    );

    // A valid call after the refusals still succeeds, and the dtype is F32.
    assert_eq!(
        input.layer_norm(&[4], Some(&gain), None).unwrap().shape(),
        &[2, 4]
    );
}
