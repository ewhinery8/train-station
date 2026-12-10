//! `atan2_` values, expansion rules and gradient state against LibTorch.
use train_station::{ErrorKind, Tensor, TensorError, no_grad};

use super::{Check, backward, grad, tensor, tracked};

/// `atan2_` values and shapes match LibTorch's `atan2_` for equal, broadcast, rank-zero and empty
/// operands; an expansion of the target is refused as a shape error and leaves it as it was.
#[test]
fn in_place_values_and_expansion_rules_match_libtorch() {
    let mut left = Tensor::from_slice(&[2.0_f32, 3.0, -4.0]).unwrap();
    left.atan2_(&Tensor::from_slice(&[2.0_f32, -0.5, -1.0]).unwrap())
        .unwrap();
    Check {
        label: "vector",
        ulps: 4,
    }
    .agrees(
        &left.to_vec::<f32>().unwrap(),
        &[0x3f490fdb, 0x3fde3372, 0xbfe86b50],
    );

    let mut matrix = tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    matrix
        .atan2_(&Tensor::from_slice(&[2.0_f32, 1.0, 0.0]).unwrap())
        .unwrap();
    assert_eq!(matrix.shape(), [2, 3]);
    Check {
        label: "matrix",
        ulps: 4,
    }
    .agrees(
        &matrix.to_vec::<f32>().unwrap(),
        &[
            0x3eed6338, 0x3f8db70d, 0x3fc90fdb, 0x3f8db70d, 0x3fafcb99, 0x3fc90fdb,
        ],
    );

    let mut pair = Tensor::scalar(2.0_f32).unwrap();
    pair.atan2_(&Tensor::scalar(3.0_f32).unwrap()).unwrap();
    assert_eq!(
        (pair.shape().len(), pair.to_vec::<f32>().unwrap().len()),
        (0, 1)
    );
    Check {
        label: "scalar",
        ulps: 4,
    }
    .agrees(&pair.to_vec::<f32>().unwrap(), &[0x3f168757]);

    let mut vector = Tensor::from_slice(&[2.0_f32, 3.0, 4.0]).unwrap();
    vector.atan2_(&Tensor::scalar(2.0_f32).unwrap()).unwrap();
    Check {
        label: "scalar other",
        ulps: 4,
    }
    .agrees(
        &vector.to_vec::<f32>().unwrap(),
        &[0x3f490fdb, 0x3f7b985f, 0x3f8db70d],
    );

    for (target, other) in [(&[0_usize][..], &[0_usize][..]), (&[0], &[1])] {
        let mut empty = tensor(&[], target);
        empty
            .atan2_(&tensor(&vec![1.0; other.iter().product()], other))
            .unwrap();
        assert_eq!(empty.shape(), target);
    }

    let expanding: [(&[usize], &[usize]); 6] = [
        (&[3], &[2, 3]),
        (&[1], &[3]),
        (&[3], &[2]),
        (&[], &[1]),
        (&[1], &[0]),
        (&[1], &[1, 1]),
    ];
    for (left, right) in expanding {
        let count = |shape: &[usize]| shape.iter().product::<usize>();
        let mut target = tensor(&vec![2.0; count(left)], left);
        let other = tensor(&vec![3.0; count(right)], right);
        assert_eq!(
            target.atan2_(&other).expect_err("expansion").kind(),
            ErrorKind::Shape,
            "{left:?} / {right:?}"
        );
        assert_eq!(target.shape(), left);
        assert!(
            target
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|&value| value == 2.0)
        );
    }
}

/// A tracked leaf is refused (LibTorch: "a leaf Variable that requires grad is being used in an
/// in-place operation") and accepted under `no_grad`; refused updates (dtype, shape) on a tracked
/// value keep its graph.
#[test]
fn in_place_leaf_and_failed_update_gradient_state() -> Result<(), TensorError> {
    let mut leaf = tracked(&[2.0, 3.0], &[2]);
    assert_eq!(
        leaf.atan2_(&tensor(&[1.0, 1.0], &[2]))
            .expect_err("leaf")
            .kind(),
        ErrorKind::Gradient
    );
    assert_eq!(leaf.to_vec::<f32>()?, [2.0, 3.0]);
    {
        let _guard = no_grad();
        leaf.atan2_(&tensor(&[1.0, 1.0], &[2]))?;
    }
    Check {
        label: "no_grad leaf",
        ulps: 4,
    }
    .agrees(&leaf.to_vec::<f32>()?, &[0x3f8db70d, 0x3f9fe0bb]);

    let source = tracked(&[2.0, 3.0], &[2]);
    let mut live = source.mul(&Tensor::scalar(1.0_f32)?)?;
    let wide = Tensor::from_slice(&[1.0_f64, 1.0])?;
    let error = live.atan2_(&wide).expect_err("dtype");
    assert_eq!(error.kind(), ErrorKind::Dtype);

    for text in ["atan2_", "f32", "f64", "[2]"] {
        assert!(error.message().contains(text), "{error}: missing {text}");
    }

    assert_eq!(
        live.atan2_(&tensor(&[1.0; 6], &[3, 2]))
            .expect_err("shape")
            .kind(),
        ErrorKind::Shape
    );

    live.sum()?.backward()?;
    assert_eq!(grad(&source), [1.0, 1.0]);
    Ok(())
}

/// The update differentiates as the functional `atan2`: the LibTorch `x.atan2_(k)` gradients for a
/// vector other and for a broadcast one that reduces, and a value another operation saved before
/// the update keeps its generation.
#[test]
fn in_place_gradients_match_libtorch() -> Result<(), TensorError> {
    let source = tracked(&[2.0, 3.0], &[2]);
    let other = tracked(&[3.0, -2.0], &[2]);
    let mut live = source.mul(&Tensor::scalar(1.0_f32)?)?;
    live.atan2_(&other)?;
    Check {
        label: "value",
        ulps: 4,
    }
    .agrees(&live.to_vec::<f32>()?, &[0x3f168757, 0x400a29c3]);
    backward(&live, &[1.5, -1.0]);
    Check {
        label: "source",
        ulps: 4,
    }
    .agrees(&grad(&source), &[0x3eb13b14, 0x3e1d89d9]);
    Check {
        label: "other",
        ulps: 4,
    }
    .agrees(&grad(&other), &[0xbe6c4ec6, 0x3e6c4ec6]);

    let source = tracked(&[2.0, 3.0], &[2]);
    let other = tracked(&[2.0], &[1]);
    let mut live = source.mul(&Tensor::scalar(1.0_f32)?)?;
    live.atan2_(&other)?;
    Check {
        label: "value",
        ulps: 4,
    }
    .agrees(&live.to_vec::<f32>()?, &[0x3f490fdb, 0x3f7b985f]);
    backward(&live, &[1.0, 1.0]);
    Check {
        label: "source",
        ulps: 4,
    }
    .agrees(&grad(&source), &[0x3e800000, 0x3e1d89d9]);
    Check {
        label: "other",
        ulps: 4,
    }
    .agrees(&grad(&other), &[0xbef62763]);

    // The saved generation: `product` multiplies the value from before the update.
    let source = tracked(&[2.0, 5.0], &[2]);
    let mut live = source.mul(&Tensor::scalar(1.0_f32)?)?;
    let factor = tracked(&[7.0, 11.0], &[2]);
    let product = live.mul(&factor)?;
    live.atan2_(&tensor(&[1.0, 1.0], &[2]))?;
    product.sum()?.backward()?;
    assert_eq!(grad(&factor), [2.0, 5.0]);
    assert_eq!(grad(&source), [7.0, 11.0]);
    Ok(())
}

#[test]
fn in_place_cast_refusals_name_operation_and_operand_dtypes() {
    let mut integer = Tensor::from_slice(&[2i32, 3]).unwrap();
    let float = Tensor::from_slice(&[1.0f32, 1.0]).unwrap();
    let mut narrow = float.clone();
    let wide = Tensor::from_slice(&[1.0f64, 1.0]).unwrap();
    let weight = Tensor::scalar(train_station::C64::new(0.5, 0.25)).unwrap();

    let errors = [
        ("add_", integer.add_(&float).unwrap_err(), "i32", "f32"),
        ("div_", integer.div_(&float).unwrap_err(), "i32", "f32"),
        (
            "add_scalar_",
            integer.add_scalar_(0.5f64).unwrap_err(),
            "i32",
            "f32",
        ),
        (
            "pow_scalar_",
            integer.pow_scalar_(0.5f64).unwrap_err(),
            "i32",
            "f32",
        ),
        (
            "addcmul_",
            narrow.addcmul_(&float, &wide).unwrap_err(),
            "f32",
            "f64",
        ),
        (
            "addcdiv_",
            narrow.addcdiv_(&float, &wide).unwrap_err(),
            "f32",
            "f64",
        ),
        (
            "lerp_",
            narrow
                .lerp_(&float, train_station::C64::new(0.5, 0.25))
                .unwrap_err(),
            "f32",
            "c64",
        ),
        (
            "lerp_tensor_",
            narrow.lerp_tensor_(&float, &weight).unwrap_err(),
            "f32",
            "c64",
        ),
    ];

    for (operation, error, target, computed) in errors {
        assert_eq!(error.kind(), ErrorKind::Dtype);
        for text in [operation, target, computed, "[2]", "cannot change dtype"] {
            assert!(error.message().contains(text), "{error}: missing {text}");
        }
    }

    assert_eq!(integer.to_vec::<i32>().unwrap(), [2, 3]);
    assert_eq!(narrow.to_vec::<f32>().unwrap(), [1.0, 1.0]);
}
