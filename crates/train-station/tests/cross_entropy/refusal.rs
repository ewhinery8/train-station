//! Refusals by kind and timing: shape, dtype and option refusals are returned by the call, an
//! invalid class index surfaces when the loss is read, and refused calls leave operands usable.
use train_station::{CrossEntropyOptions, ErrorKind, LossReduction, Tensor, TensorError};

use super::{REDUCTIONS, finite, float_tensor, index_tensor, options};

fn kind(result: Result<Tensor, TensorError>) -> ErrorKind {
    result.map(|_| ()).unwrap_err().kind()
}

/// A call that is accepted and fails with `Index` only when the loss is read.
fn read_error(logits: &Tensor, target: &Tensor, options: CrossEntropyOptions) -> TensorError {
    let loss = logits
        .cross_entropy_with(target, options)
        .expect("an invalid class index is not a call-time refusal");
    loss.to_vec::<f32>().unwrap_err()
}

#[test]
fn a_target_that_does_not_remove_the_class_axis_is_refused_as_shape() {
    let matrix = float_tensor(&finite(21, 1), &[3, 7]);
    let spatial = float_tensor(&finite(42, 2), &[2, 7, 3]);
    let vector = float_tensor(&finite(7, 3), &[7]);
    let scalar = Tensor::scalar(1.0f32).unwrap();
    let ints = |count: usize, shape: &[usize]| index_tensor(&vec![0; count], shape);

    // A rank-zero input has no class axis.
    assert_eq!(kind(scalar.cross_entropy(&ints(1, &[]))), ErrorKind::Shape);

    // A rank-one input takes a scalar target only.
    assert_eq!(kind(vector.cross_entropy(&ints(1, &[1]))), ErrorKind::Shape);
    assert_eq!(kind(vector.cross_entropy(&ints(7, &[7]))), ErrorKind::Shape);

    // A matrix takes exactly one index per row.
    for (count, shape) in [
        (1, &[][..]),
        (3, &[3, 1]),
        (7, &[7]),
        (21, &[3, 7]),
        (2, &[2]),
    ] {
        assert_eq!(
            kind(matrix.cross_entropy(&ints(count, shape))),
            ErrorKind::Shape,
            "{shape:?}"
        );
    }

    // A spatial input takes the batch and spatial axes in order.
    for (count, shape) in [
        (2, &[2][..]),
        (8, &[2, 4]),
        (9, &[3, 3]),
        (6, &[2, 3, 1]),
        (3, &[3]),
    ] {
        assert_eq!(
            kind(spatial.cross_entropy(&ints(count, shape))),
            ErrorKind::Shape,
            "{shape:?}"
        );
    }

    let empty = Tensor::zeros(&[0, 7]).unwrap();
    assert_eq!(kind(empty.cross_entropy(&ints(1, &[1]))), ErrorKind::Shape);

    // Refused calls leave the operands usable and the matching target works.
    let loss = matrix.cross_entropy(&ints(3, &[3])).unwrap();
    assert_eq!(loss.shape(), &[] as &[usize]);
    let none = options(LossReduction::None, -100, 0.0);
    assert_eq!(
        matrix
            .cross_entropy_with(&ints(3, &[3]), none)
            .unwrap()
            .shape(),
        &[3]
    );
}

#[test]
fn label_smoothing_above_one_is_refused_as_shape_for_every_reduction() {
    let logits = float_tensor(&finite(12, 4), &[3, 4]);
    let target = index_tensor(&[0, 1, 2], &[3]);
    for reduction in REDUCTIONS {
        for smoothing in [1.0 + f64::EPSILON, 1.0000001, 2.0, 1e300, f64::INFINITY] {
            assert_eq!(
                kind(logits.cross_entropy_with(&target, options(reduction, -100, smoothing))),
                ErrorKind::Shape,
                "{smoothing:e}"
            );
        }

        // Exactly one, and every value that takes the unsmoothed branch, is accepted.
        for smoothing in [1.0, 0.5, 0.0, -0.0, -1.0, -f64::INFINITY, f64::NAN] {
            logits
                .cross_entropy_with(&target, options(reduction, -100, smoothing))
                .unwrap();
        }
    }
}

#[test]
fn an_operand_of_the_wrong_dtype_is_refused_as_dtype() {
    let logits = float_tensor(&finite(8, 5), &[2, 4]);
    let target = index_tensor(&[1, 3], &[2]);
    let doubles = Tensor::from_slice(&[1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        .unwrap()
        .reshape(&[2, 4])
        .unwrap();
    let integers = Tensor::from_slice(&[1i64, 2, 3, 4, 5, 6, 7, 8])
        .unwrap()
        .reshape(&[2, 4])
        .unwrap();
    let float_target = float_tensor(&[1.0, 3.0], &[2]);
    let double_target = Tensor::from_slice(&[1.0f64, 3.0]).unwrap();

    let double_loss = doubles.cross_entropy(&target).unwrap();
    assert_eq!(double_loss.dtype().name(), "f64");
    assert!(double_loss.to_vec::<f64>().unwrap()[0].is_finite());
    assert_eq!(kind(integers.cross_entropy(&target)), ErrorKind::Dtype);
    assert_eq!(kind(logits.cross_entropy(&float_target)), ErrorKind::Dtype);
    assert_eq!(kind(logits.cross_entropy(&double_target)), ErrorKind::Dtype);

    // A same-shape float is a probability target. A different float dtype stays a dtype refusal.
    assert_eq!(logits.cross_entropy(&logits).unwrap().dtype().name(), "f32");
    let foreign = Tensor::from_slice(&[1.0f64; 8])
        .unwrap()
        .reshape(&[2, 4])
        .unwrap();
    assert_eq!(kind(logits.cross_entropy(&foreign)), ErrorKind::Dtype);

    for reduction in REDUCTIONS {
        assert_eq!(
            kind(logits.cross_entropy_with(&float_target, options(reduction, -100, 0.1))),
            ErrorKind::Dtype
        );
    }

    // The dtype refusal precedes the option refusal, and a valid call still succeeds.
    assert_eq!(logits.cross_entropy(&target).unwrap().shape().len(), 0);
}

#[test]
fn an_invalid_class_index_fails_with_index_when_the_loss_is_read() {
    let logits = float_tensor(&finite(15, 6), &[5, 3]);
    for invalid in [3i64, 4, 1000, -1, -2, -99, -101, i64::MIN, i64::MAX] {
        for position in [0usize, 2, 4] {
            let mut targets = [0i64, 1, 2, -100, 1];
            targets[position] = invalid;
            let target = index_tensor(&targets, &[5]);
            for reduction in REDUCTIONS {
                for smoothing in [0.0, 0.3, 1.0] {
                    let error = read_error(&logits, &target, options(reduction, -100, smoothing));
                    assert_eq!(error.kind(), ErrorKind::Index, "{invalid} at {position}");
                    assert!(
                        error.to_string().contains(&format!("index {position}")),
                        "{error}"
                    );
                }
            }
        }
    }

    // The default ignored index is an invalid class under another ignored index, and the
    // ignored index itself is never invalid whatever its value.
    let target = index_tensor(&[0, -100, 2, 1, 0], &[5]);
    assert_eq!(
        read_error(&logits, &target, options(LossReduction::Sum, -1, 0.0)).kind(),
        ErrorKind::Index
    );
    for ignore in [3i64, -1, i64::MAX] {
        let target = index_tensor(&[0, ignore, 2, ignore, 1], &[5]);
        logits
            .cross_entropy_with(&target, options(LossReduction::Mean, ignore, 0.2))
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
    }

    // Zero classes: any non-ignored target is out of range, an ignored one is accepted.
    let none = Tensor::zeros(&[2, 0]).unwrap();
    assert_eq!(
        read_error(
            &none,
            &index_tensor(&[0, -100], &[2]),
            CrossEntropyOptions::new()
        )
        .kind(),
        ErrorKind::Index
    );

    none.cross_entropy_with(
        &index_tensor(&[-100, -100], &[2]),
        options(LossReduction::None, -100, 0.0),
    )
    .unwrap()
    .to_vec::<f32>()
    .unwrap();

    // A spatial target reports its row.
    let spatial = float_tensor(&finite(24, 7), &[2, 3, 4]);
    let target = index_tensor(&[0, 1, 2, 0, 1, 2, 3, 0], &[2, 4]);
    assert!(
        read_error(&spatial, &target, CrossEntropyOptions::new())
            .to_string()
            .contains("index 6")
    );

    // The operands are unchanged and a valid target afterwards succeeds.
    let target = index_tensor(&[0, 1, 2, 2, 1], &[5]);
    assert_eq!(
        logits
            .cross_entropy(&target)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(logits.to_vec::<f32>().unwrap(), finite(15, 6));
}

#[test]
fn the_class_index_operand_is_not_differentiable() {
    let target = index_tensor(&[0, 1], &[2]);
    assert_eq!(
        target.requires_grad(true).map(|_| ()).unwrap_err().kind(),
        ErrorKind::Dtype
    );
}
