//! Basic acceptance: a gradient step on a weighted square loss, add, matmul, reshape+sum,
//! nested guards.

use std::panic::{AssertUnwindSafe, catch_unwind};

use train_station::{ErrorKind, Tensor, TensorError, enable_grad, no_grad};

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(expected) {
        assert!(
            (got - want).abs() < 1e-6,
            "value {got} differs from {want} by more than 1e-6"
        );
    }
}

#[test]
fn weighted_square_loss_gradient_and_manual_update() -> Result<(), TensorError> {
    let mut weights = Tensor::from_slice(&[0.2_f32, 0.5])?.requires_grad(true)?;
    let input = Tensor::from_slice(&[3.0_f32, 4.0])?;
    let loss = input.mul(&weights)?.square()?.sum()?;
    loss.backward()?;

    let gradient = weights.grad().expect("weights participated");
    close(&gradient.to_vec::<f32>()?, &[3.6, 16.0]);

    {
        let _guard = no_grad();
        weights.sub_(&gradient.mul(&Tensor::scalar(0.01_f32)?)?)?;
    }

    weights.zero_grad()?;
    Ok(())
}

#[test]
fn no_grad_sgd_step_keeps_leaf_and_preserves_grad() -> Result<(), TensorError> {
    let mut weights = Tensor::from_slice(&[0.2_f32, 0.5])?.requires_grad(true)?;
    let input = Tensor::from_slice(&[3.0_f32, 4.0])?;
    let loss = input.mul(&weights)?.square()?.sum()?;
    loss.backward()?;

    let gradient = weights.grad().expect("weights participated");

    {
        let _guard = no_grad();
        weights.sub_(&gradient.mul(&Tensor::scalar(0.01_f32)?)?)?;
    }

    close(&weights.to_vec::<f32>()?, &[0.164, 0.34]);
    close(
        &weights
            .grad()
            .expect("update preserves gradient")
            .to_vec::<f32>()?,
        &[3.6, 16.0],
    );

    assert!(weights.clone().requires_grad(false).is_ok());
    weights.zero_grad()?;
    assert!(weights.grad().is_none());
    Ok(())
}

#[test]
fn broadcast_add_trailing_vector() -> Result<(), TensorError> {
    let left = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
    let right = Tensor::from_slice(&[10.0f32, 20.0, 30.0])?;
    let out = left.add(&right)?;

    assert_eq!(out.shape(), &[2, 3]);
    assert_eq!(out.rank(), 2);
    assert_eq!(out.to_vec::<f32>()?, [11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);
    Ok(())
}

#[test]
fn matmul_matrix_and_vector_dot_shapes() -> Result<(), TensorError> {
    let left = Tensor::from_iter((0..6).map(|value| value as f32), &[2, 3])?;
    let right = Tensor::from_iter((0..12).map(|value| value as f32), &[3, 4])?;
    let matrix = left.matmul(&right)?;
    assert_eq!(matrix.shape(), &[2, 4]);
    assert_eq!(matrix.rank(), 2);

    let vector = Tensor::from_slice(&[1.0f32, 2.0, 3.0])?;
    let other = Tensor::from_slice(&[4.0f32, 5.0, 6.0])?;
    let scalar = vector.matmul(&other)?;
    assert_eq!(scalar.rank(), 0);
    assert_eq!(scalar.shape(), &[] as &[usize]);
    Ok(())
}

#[test]
fn reshape_then_sum_backward_fills_leaf_grad() -> Result<(), TensorError> {
    let leaf = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0])?.requires_grad(true)?;
    leaf.reshape(&[2, 2])?.sum()?.backward()?;

    let gradient = leaf.grad().expect("leaf participated").to_vec::<f32>()?;
    assert!(!gradient.is_empty());
    close(&gradient, &[1.0, 1.0, 1.0, 1.0]);
    Ok(())
}

#[test]
fn nested_guards_and_panic_restore_innermost_mode() -> Result<(), TensorError> {
    let leaf = Tensor::from_slice(&[1.0f32, 2.0])?.requires_grad(true)?;
    {
        let _on = enable_grad();
        {
            let _off = no_grad();
            let silent = leaf.add(&leaf)?.sum()?;
            assert_eq!(silent.backward().unwrap_err().kind(), ErrorKind::Gradient);
        }

        leaf.add(&leaf)?.sum()?.backward()?;
        close(
            &leaf
                .grad()
                .expect("recorded after restore")
                .to_vec::<f32>()?,
            &[2.0, 2.0],
        );
        leaf.zero_grad()?;
    }

    {
        let _off = no_grad();
        {
            let _on = enable_grad();
            leaf.add(&leaf)?.sum()?.backward()?;
            close(
                &leaf
                    .grad()
                    .expect("inner enable_grad records")
                    .to_vec::<f32>()?,
                &[2.0, 2.0],
            );
            leaf.zero_grad()?;
        }
        let silent = leaf.add(&leaf)?.sum()?;
        assert_eq!(silent.backward().unwrap_err().kind(), ErrorKind::Gradient);
    }

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _off = no_grad();
        panic!("restore recording after unwind");
    }));
    assert!(panicked.is_err());

    leaf.add(&leaf)?.sum()?.backward()?;
    close(
        &leaf
            .grad()
            .expect("recording restored after panic")
            .to_vec::<f32>()?,
        &[2.0, 2.0],
    );
    Ok(())
}
