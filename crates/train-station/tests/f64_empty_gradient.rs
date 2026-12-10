//! R03.03b18 (carried from b01a): the F64 gradient of `add`, `sub` and `mul` when the result is
//! empty. A `[0, 3]` left operand against a `[1, 3]` right operand gives an empty result; the left
//! operand's gradient is a present empty tensor of its own shape and the right operand's is a
//! present zero of its shape, as in LibTorch. The validation wire cannot carry a zero-element F64
//! seed, so this core test is the evidence.

use train_station::{Tensor, TensorError};

fn double_tensor(values: &[f64], shape: &[usize]) -> Result<Tensor, TensorError> {
    Tensor::from_slice(values)?.reshape(shape)
}

fn assert_empty_result_gradients(
    name: &str,
    apply: fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>,
) -> Result<(), TensorError> {
    let left = double_tensor(&[], &[0, 3])?.requires_grad(true)?;
    let right = double_tensor(&[1.5, -2.0, 4.0], &[1, 3])?.requires_grad(true)?;

    let result = apply(&left, &right)?;
    assert_eq!(result.shape(), [0, 3], "{name} result shape");
    assert!(result.to_vec::<f64>()?.is_empty(), "{name} result values");

    result.sum()?.backward()?;

    let left_gradient = left
        .grad()
        .unwrap_or_else(|| panic!("{name}: no left gradient"));
    assert_eq!(left_gradient.shape(), [0, 3], "{name} left gradient shape");
    assert!(
        left_gradient.to_vec::<f64>()?.is_empty(),
        "{name} left gradient values"
    );

    let right_gradient = right
        .grad()
        .unwrap_or_else(|| panic!("{name}: no right gradient"));
    assert_eq!(
        right_gradient.shape(),
        [1, 3],
        "{name} right gradient shape"
    );
    let zeros = right_gradient.to_vec::<f64>()?;
    assert!(
        zeros
            .iter()
            .all(|value| value.to_bits() == 0.0f64.to_bits())
            && zeros.len() == 3,
        "{name} right gradient is a present positive zero, got {zeros:?}"
    );
    Ok(())
}

#[test]
fn f64_add_has_an_empty_left_gradient_and_a_zero_right_gradient() -> Result<(), TensorError> {
    assert_empty_result_gradients("add", Tensor::add)
}

#[test]
fn f64_sub_has_an_empty_left_gradient_and_a_zero_right_gradient() -> Result<(), TensorError> {
    assert_empty_result_gradients("sub", Tensor::sub)
}

#[test]
fn f64_mul_has_an_empty_left_gradient_and_a_zero_right_gradient() -> Result<(), TensorError> {
    assert_empty_result_gradients("mul", Tensor::mul)
}
