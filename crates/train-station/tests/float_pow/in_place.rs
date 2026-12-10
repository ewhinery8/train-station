//! `pow_`: values, a broadcast exponent, the refused update and the in-place gradient state
//! against LibTorch.
use train_station::{C128, ErrorKind, Tensor, TensorError, no_grad};

use super::{assert_agrees, backward, grad, tensor, tracked};

/// `pow_` is the rebound `pow`: values, a broadcast exponent, a rank-zero pair, empty shapes and
/// a rank-zero exponent match LibTorch's `pow_`.
#[test]
fn in_place_values_match_libtorch() {
    let mut left = Tensor::from_slice(&[2.0_f32, 3.0, 4.0]).unwrap();
    left.pow_(&Tensor::from_slice(&[2.0_f32, 0.5, -1.0]).unwrap())
        .unwrap();
    assert_agrees(
        "vector",
        &left.to_vec::<f32>().unwrap(),
        &[0x40800000, 0x3fddb3d7, 0x3e800000],
    );

    let mut matrix = tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    matrix
        .pow_(&Tensor::from_slice(&[2.0_f32, 1.0, 0.0]).unwrap())
        .unwrap();
    assert_eq!(matrix.shape(), [2, 3]);
    assert_eq!(
        matrix.to_vec::<f32>().unwrap(),
        [1.0, 2.0, 1.0, 16.0, 5.0, 1.0]
    );

    let mut pair = Tensor::scalar(2.0_f32).unwrap();
    pair.pow_(&Tensor::scalar(3.0_f32).unwrap()).unwrap();
    assert_eq!(
        (pair.shape().len(), pair.to_vec::<f32>().unwrap()),
        (0, vec![8.0])
    );

    let mut vector = Tensor::from_slice(&[2.0_f32, 3.0, 4.0]).unwrap();
    vector.pow_(&Tensor::scalar(2.0_f32).unwrap()).unwrap();
    assert_eq!(vector.to_vec::<f32>().unwrap(), [4.0, 9.0, 16.0]);

    for (target, exponent) in [(&[0_usize][..], &[0_usize][..]), (&[0], &[1])] {
        let mut empty = tensor(&[], target);
        empty
            .pow_(&tensor(&vec![1.0; exponent.iter().product()], exponent))
            .unwrap();
        assert_eq!(empty.shape(), target);
    }
}

/// A tracked leaf is refused (LibTorch: "a leaf Variable that requires grad is being used in an
/// in-place operation") and accepted under `no_grad`; a refused update on a tracked value keeps
/// its graph.
#[test]
fn in_place_leaf_and_failed_update_gradient_state() -> Result<(), TensorError> {
    let mut leaf = tracked(&[2.0, 3.0], &[2]);
    assert_eq!(
        leaf.pow_(&tensor(&[1.0, 1.0], &[2]))
            .expect_err("leaf")
            .kind(),
        ErrorKind::Gradient
    );
    assert_eq!(leaf.to_vec::<f32>()?, [2.0, 3.0]);
    {
        let _guard = no_grad();
        leaf.pow_(&tensor(&[1.0, 2.0], &[2]))?;
    }
    assert_eq!(leaf.to_vec::<f32>()?, [2.0, 9.0]);

    let source = tracked(&[2.0, 3.0], &[2]);
    let mut live = source.mul(&Tensor::scalar(1.0_f32)?)?;
    let wide = Tensor::from_slice(&[1.0_f64, 1.0])?;
    live.pow_(&wide)?;
    let complex = Tensor::from_slice(&[C128::new(1.0, 0.0); 2])?;
    assert_eq!(
        live.pow_(&complex).expect_err("dtype").kind(),
        ErrorKind::Dtype
    );
    assert_eq!(
        live.pow_(&tensor(&[1.0; 6], &[3, 2]))
            .expect_err("shape")
            .kind(),
        ErrorKind::Shape
    );

    live.sum()?.backward()?;
    assert_eq!(grad(&source), [1.0, 1.0]);
    Ok(())
}

/// The update differentiates as the functional `pow`: the LibTorch `x.pow_(k)` gradients for a
/// vector exponent and for a broadcast one that reduces, and a value another operation saved
/// before the update keeps its generation.
#[test]
fn in_place_gradients_match_libtorch() -> Result<(), TensorError> {
    let source = tracked(&[2.0, 3.0], &[2]);
    let exponent = tracked(&[3.0, -2.0], &[2]);
    let mut live = source.mul(&Tensor::scalar(1.0_f32)?)?;
    live.pow_(&exponent)?;
    assert_agrees("value", &live.to_vec::<f32>()?, &[0x41000000, 0x3de38e39]);
    backward(&live, &[1.5, -1.0]);
    assert_agrees("source", &grad(&source), &[0x41900000, 0x3d97b426]);
    assert_agrees("exponent", &grad(&exponent), &[0x41051592, 0xbdf9fece]);

    let source = tracked(&[2.0, 3.0], &[2]);
    let exponent = tracked(&[2.0], &[1]);
    let mut live = source.mul(&Tensor::scalar(1.0_f32)?)?;
    live.pow_(&exponent)?;
    backward(&live, &[1.0, 1.0]);
    assert_agrees("source", &grad(&source), &[0x40800000, 0x40c00000]);
    assert_agrees("exponent", &grad(&exponent), &[0x414a8fc4]);

    // The saved generation: `product` multiplies the value from before the update.
    let source = tracked(&[2.0, 5.0], &[2]);
    let mut live = source.mul(&Tensor::scalar(1.0_f32)?)?;
    let factor = tracked(&[7.0, 11.0], &[2]);
    let product = live.mul(&factor)?;
    live.pow_(&tensor(&[2.0, 2.0], &[2]))?;
    assert_eq!(live.to_vec::<f32>()?, [4.0, 25.0]);
    product.sum()?.backward()?;
    assert_eq!(grad(&factor), [2.0, 5.0]);
    assert_eq!(grad(&source), [7.0, 11.0]);
    Ok(())
}
