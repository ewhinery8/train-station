//! In-place shifts: the handle keeps its dtype and a failed call changes nothing.
use train_station::{ErrorKind, I8_DTYPE, I32_DTYPE, Tensor};

#[test]
fn shift_left_in_place_keeps_its_dtype_and_a_failed_call_changes_nothing() {
    // The handle keeps its dtype (ATen's `canCast`): a wider integer count computes in the wider
    // dtype and the result wraps into the target (R03.03b13), as does a rank-zero count of any
    // integer dtype; a float count is refused with the handle unchanged.
    let mut target = Tensor::from_slice(&[1i8, 2, 3]).unwrap();
    let wide = Tensor::from_slice(&[1i32, 2, 3]).unwrap();
    target.shift_left_(&wide).unwrap();
    assert_eq!(target.to_vec::<i8>().unwrap(), [2, 8, 24]);
    assert_eq!(target.dtype().identity(), I8_DTYPE.identity());

    let error = target
        .shift_left_(&Tensor::from_slice(&[1.0f32; 3]).unwrap())
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Dtype);
    assert_eq!(target.to_vec::<i8>().unwrap(), [2, 8, 24]);

    let scalar = Tensor::scalar((1i64 << 32) + 2).unwrap();
    target.shift_left_(&scalar).unwrap();
    assert_eq!(target.to_vec::<i8>().unwrap(), [8, 32, 96]);

    let mut wide_target = Tensor::from_slice(&[1i32, 2, 3]).unwrap();
    wide_target
        .shift_left_(&Tensor::from_slice(&[1i8, 2, 40]).unwrap())
        .unwrap();
    assert_eq!(wide_target.dtype().identity(), I32_DTYPE.identity());
    assert_eq!(wide_target.to_vec::<i32>().unwrap(), [2, 8, 0]);

    // The operator form follows the method.
    wide_target <<= &Tensor::from_slice(&[1u8, 1, 1]).unwrap();
    assert_eq!(wide_target.to_vec::<i32>().unwrap(), [4, 16, 0]);
}

#[test]
fn shift_right_in_place_keeps_its_dtype_and_a_failed_call_changes_nothing() {
    // As the left shift: a wider integer count updates in place (R03.03b13), a float count is
    // refused with the handle unchanged, and a rank-zero count of any integer dtype updates.
    let mut target = Tensor::from_slice(&[4i8, 8, -12]).unwrap();
    let wide = Tensor::from_slice(&[1i32, 2, 3]).unwrap();
    target.shift_right_(&wide).unwrap();
    assert_eq!(target.to_vec::<i8>().unwrap(), [2, 2, -2]);
    assert_eq!(target.dtype().identity(), I8_DTYPE.identity());

    let error = target
        .shift_right_(&Tensor::from_slice(&[1.0f32; 3]).unwrap())
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Dtype);
    assert_eq!(target.to_vec::<i8>().unwrap(), [2, 2, -2]);

    let scalar = Tensor::scalar((1i64 << 32) + 2).unwrap();
    target.shift_right_(&scalar).unwrap();
    assert_eq!(target.to_vec::<i8>().unwrap(), [0, 0, -1]);

    let mut wide_target = Tensor::from_slice(&[8i32, 64, -3]).unwrap();
    wide_target
        .shift_right_(&Tensor::from_slice(&[1i8, 2, 40]).unwrap())
        .unwrap();
    assert_eq!(wide_target.dtype().identity(), I32_DTYPE.identity());
    assert_eq!(wide_target.to_vec::<i32>().unwrap(), [4, 16, -1]);

    // The operator form follows the method.
    wide_target >>= &Tensor::from_slice(&[1u8, 1, 1]).unwrap();
    assert_eq!(wide_target.to_vec::<i32>().unwrap(), [2, 8, -1]);
}
