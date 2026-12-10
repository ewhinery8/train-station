//! Bool and integer bitwise semantics, in-place failure atomicity and the absence of a
//! gradient edge.

use train_station::{Bool, ErrorKind, Tensor};

#[test]
fn bool_bitwise_semantics_and_integer_not() {
    let truth = Tensor::from_slice(&[Bool(1), Bool(1), Bool(0), Bool(0)]).unwrap();
    let other = Tensor::from_slice(&[Bool(1), Bool(0), Bool(1), Bool(0)]).unwrap();
    for (result, expected) in [
        (truth.bitwise_and(&other).unwrap(), [1u8, 0, 0, 0]),
        (truth.bitwise_or(&other).unwrap(), [1, 1, 1, 0]),
        (truth.bitwise_xor(&other).unwrap(), [0, 1, 1, 0]),
        (truth.bitwise_not().unwrap(), [0, 0, 1, 1]),
    ] {
        assert_eq!(
            result.dtype().identity(),
            train_station::BOOL_DTYPE.identity()
        );
        let bytes: Vec<u8> = result
            .to_vec::<Bool>()
            .unwrap()
            .into_iter()
            .map(|flag| flag.0)
            .collect();
        assert_eq!(bytes, expected);
    }
    assert_eq!(
        (&truth & &other)
            .to_vec::<Bool>()
            .unwrap()
            .iter()
            .map(|flag| flag.0)
            .collect::<Vec<_>>(),
        [1, 0, 0, 0]
    );
    assert_eq!(
        (!&truth)
            .to_vec::<Bool>()
            .unwrap()
            .iter()
            .map(|flag| flag.0)
            .collect::<Vec<_>>(),
        [0, 0, 1, 1]
    );
    // Not of an integer flips every bit; U8 is not a Bool.
    assert_eq!(
        Tensor::from_slice(&[0u8, 255, 5])
            .unwrap()
            .bitwise_not()
            .unwrap()
            .to_vec::<u8>()
            .unwrap(),
        [255, 0, 250]
    );
    assert_eq!(
        Tensor::from_slice(&[0i32, -1])
            .unwrap()
            .bitwise_not()
            .unwrap()
            .to_vec::<i32>()
            .unwrap(),
        [-1, 0]
    );
    // Mixed integer widths promote; a float is a Dtype error.
    let narrow = Tensor::from_slice(&[0xF0u8]).unwrap();
    let wide = Tensor::from_slice(&[-1i16]).unwrap();
    assert_eq!(
        narrow.bitwise_and(&wide).unwrap().to_vec::<i16>().unwrap(),
        [0xF0]
    );
    let float = Tensor::from_slice(&[1.0f32]).unwrap();
    assert_eq!(float.bitwise_not().err().unwrap().kind(), ErrorKind::Dtype);
    assert_eq!(
        narrow.bitwise_xor(&float).err().unwrap().kind(),
        ErrorKind::Dtype
    );
}

#[test]
fn a_failed_in_place_update_leaves_the_target_unchanged_and_a_shift_never_fails() {
    let original = vec![9i16, 8, 7];
    let mut target = Tensor::from_slice(&original).unwrap();
    let zero = Tensor::from_slice(&[1i16, 0, 1]).unwrap();
    for failure in [
        target.div_trunc_(&zero),
        target.fmod_(&zero),
        target.remainder_(&zero),
        target.div_floor_(&zero),
    ] {
        assert_eq!(
            failure.expect_err("rejected pair").kind(),
            ErrorKind::Execution
        );
        assert_eq!(target.to_vec::<i16>().unwrap(), original);
    }
    // A shift rejects no count: an out-of-range one updates in place with the defined result.
    let mut shifted = Tensor::from_slice(&[-4i16, 4, 7]).unwrap();
    shifted
        .shift_left_(&Tensor::from_slice(&[1i16, 16, -1]).unwrap())
        .unwrap();
    assert_eq!(shifted.to_vec::<i16>().unwrap(), [-8, 0, 0]);
    shifted
        .shift_right_(&Tensor::from_slice(&[-1i16, 40, 1]).unwrap())
        .unwrap();
    assert_eq!(shifted.to_vec::<i16>().unwrap(), [-1, 0, 0]);
    // The in-place result may not change the dtype to a float or expand the target; a wider
    // integer divisor is accepted and its quotient wraps into the target (ATen's `canCast`,
    // R03.03b03d, `integer_div_trunc_destination`).
    assert_eq!(
        target
            .div_trunc_(&Tensor::from_slice(&[1.0f32; 3]).unwrap())
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );
    target
        .div_trunc_(&Tensor::from_slice(&[1i32; 3]).unwrap())
        .unwrap();
    assert_eq!(target.to_vec::<i16>().unwrap(), original);
    assert_eq!(target.div_(&zero).unwrap_err().kind(), ErrorKind::Dtype);
    assert_eq!(
        target
            .bitwise_and_(
                &Tensor::from_slice(&[1i16; 6])
                    .unwrap()
                    .reshape(&[2, 3])
                    .unwrap()
            )
            .unwrap_err()
            .kind(),
        ErrorKind::Shape
    );
    target
        .shift_right_(&Tensor::from_slice(&[1i16, 2, 3]).unwrap())
        .unwrap();
    assert_eq!(target.to_vec::<i16>().unwrap(), [4, 2, 0]);
    target ^= Tensor::from_slice(&[1i16, 1, 1]).unwrap();
    target <<= Tensor::from_slice(&[1i16, 1, 1]).unwrap();
    assert_eq!(target.to_vec::<i16>().unwrap(), [10, 6, 2]);
}

#[test]
fn integer_results_of_these_operations_carry_no_gradient_edge() {
    let left = Tensor::from_slice(&[6i32, 7]).unwrap();
    let right = Tensor::from_slice(&[3i32, 2]).unwrap();
    for result in [
        left.div_trunc(&right).unwrap(),
        left.div_floor(&right).unwrap(),
        left.fmod(&right).unwrap(),
        left.bitwise_and(&right).unwrap(),
        left.shift_left(&right).unwrap(),
        left.bitwise_not().unwrap(),
    ] {
        assert!(result.grad().is_none());
        assert_eq!(
            result.backward().expect_err("no graph").kind(),
            ErrorKind::Gradient
        );
    }
    // True division of integers is F32 and untracked; a tracked float with an integer still
    // gets its gradient, and the integer fmod pair does not disturb the F32 fmod.
    let quotient = left.div(&right).unwrap();
    assert_eq!(quotient.to_vec::<f32>().unwrap(), [2.0, 3.5]);
    let tracked = Tensor::from_slice(&[6.0f32, 7.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    tracked
        .div(&right)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(
        tracked.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0 / 3.0, 0.5]
    );
    let float_fmod = tracked
        .fmod(&Tensor::from_slice(&[4.0f32, 4.0]).unwrap())
        .unwrap();
    assert_eq!(float_fmod.to_vec::<f32>().unwrap(), [2.0, 3.0]);
    // An integer beside a float promotes to the float (PyTorch's `result_type`): the integer
    // pair stays an integer fmod, and the tracked operand still gets its gradient.
    let fresh = Tensor::from_slice(&[6.0f32, 7.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let promoted = fresh.fmod(&right).unwrap();
    assert_eq!(promoted.to_vec::<f32>().unwrap(), [0.0, 1.0]);
    promoted.sum().unwrap().backward().unwrap();
    assert_eq!(fresh.grad().unwrap().to_vec::<f32>().unwrap(), [1.0, 1.0]);
    assert_eq!(
        tracked.bitwise_and(&tracked).err().unwrap().kind(),
        ErrorKind::Dtype
    );
}
