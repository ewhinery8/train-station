//! Critical contracts of `div_trunc` and `fmod` between a float and an integer and between
//! `F32` and `F64` (PyTorch's `result_type`: both operands convert to the common float dtype,
//! the integer rounded to it first, and the operation runs there): the values at the float
//! rounding limits, truncation toward zero and the sign of the dividend, NaN, infinities and
//! signed zeros, the rank-zero rule, the zero divisor, and the gradient through a promoted
//! operand. The bitwise operations keep refusing a float.

use train_station::{BackwardOptions, ErrorKind, F32_DTYPE, F64_DTYPE, Tensor, TensorError};

fn bits32(tensor: &Tensor) -> Result<Vec<u32>, TensorError> {
    Ok(tensor
        .to_vec::<f32>()?
        .into_iter()
        .map(f32::to_bits)
        .collect())
}

fn bits64(tensor: &Tensor) -> Result<Vec<u64>, TensorError> {
    Ok(tensor
        .to_vec::<f64>()?
        .into_iter()
        .map(f64::to_bits)
        .collect())
}

#[test]
fn an_integer_and_a_float_promote_to_the_float_dtype() -> Result<(), TensorError> {
    let integers = Tensor::from_slice(&[7i32, -7, 2])?;
    let floats = Tensor::from_slice(&[2.0f32, 2.0, 3.0])?;
    let trunc = integers.div_trunc(&floats)?;
    assert_eq!(trunc.dtype().identity(), F32_DTYPE.identity());

    // Truncation toward zero, not floor: -7 / 2 is -3 and 2 / 3 is 0.
    assert_eq!(trunc.to_vec::<f32>()?, [3.0, -3.0, 0.0]);

    let fmod = integers.fmod(&floats)?;
    assert_eq!(fmod.dtype().identity(), F32_DTYPE.identity());
    // The sign of the dividend (fmod), not of the divisor.
    assert_eq!(fmod.to_vec::<f32>()?, [1.0, -1.0, 2.0]);

    // The float first gives the same dtype.
    assert_eq!(floats.fmod(&integers)?.to_vec::<f32>()?, [2.0, 2.0, 1.0]);

    // F32 with F64 computes in F64 (the F32 operand widens exactly).
    let wide = Tensor::from_slice(&[1.5f64, 1.5, 1.5])?;
    let mixed = floats.div_trunc(&wide)?;
    assert_eq!(mixed.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(mixed.to_vec::<f64>()?, [1.0, 1.0, 2.0]);
    assert_eq!(floats.fmod(&wide)?.to_vec::<f64>()?, [0.5, 0.5, 0.0]);

    // An F64 with an integer stays F64.
    let big = Tensor::from_slice(&[10i64, -10, 9])?;
    assert_eq!(big.div_trunc(&wide)?.to_vec::<f64>()?, [6.0, -6.0, 6.0]);
    assert_eq!(big.fmod(&wide)?.to_vec::<f64>()?, [1.0, -1.0, 0.0]);

    // Two integers still divide as integers, and Bool with a float promotes like an integer.
    let pair = Tensor::from_slice(&[7i32, -7])?.div_trunc(&Tensor::from_slice(&[2i32, 2])?)?;
    assert_eq!(pair.to_vec::<i32>()?, [3, -3]);
    let flags = Tensor::from_slice(&[train_station::Bool(1), train_station::Bool(0)])?;
    let halves = Tensor::from_slice(&[0.75f32, 0.75])?;
    assert_eq!(flags.fmod(&halves)?.to_vec::<f32>()?, [0.25, 0.0]);
    Ok(())
}

#[test]
fn the_integer_rounds_to_the_float_dtype_before_the_operation() -> Result<(), TensorError> {
    // 2^24 + 1 is 2^24 in F32, and 2^53 + 1 is 2^53 in F64, as in `result_type`.
    let odd = Tensor::from_slice(&[16_777_217i64])?;
    let three = Tensor::from_slice(&[3.0f32])?;
    assert_eq!(odd.fmod(&three)?.to_vec::<f32>()?, [1.0]);
    assert_eq!(odd.div_trunc(&three)?.to_vec::<f32>()?, [5_592_405.0]);

    // Two integers keep the exact value: 16777217 % 3 is 2.
    let exact = odd.fmod(&Tensor::from_slice(&[3i64])?)?;
    assert_eq!(exact.to_vec::<i64>()?, [2]);

    let huge = Tensor::from_slice(&[9_007_199_254_740_993i64])?;
    let divisor = Tensor::from_slice(&[10.0f64])?;
    // 2^53 % 10 is 2, the exact 2^53 + 1 would give 3.
    assert_eq!(huge.fmod(&divisor)?.to_vec::<f64>()?, [2.0]);
    assert_eq!(
        huge.div_trunc(&divisor)?.to_vec::<f64>()?,
        [900_719_925_474_099.0]
    );
    Ok(())
}

#[test]
fn nan_infinities_and_signed_zeros_follow_ieee() -> Result<(), TensorError> {
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    let left = Tensor::from_slice(&[nan, inf, -inf, 5.0, -5.0, -0.0, 0.0, -0.4, 0.4, 1e30])?;
    let right = Tensor::from_slice(&[2.0f32, 2.0, 2.0, inf, inf, 3.0, -3.0, 1.0, -1.0, 7.0])?;

    let quotient = left.div_trunc(&right)?.to_vec::<f32>()?;
    assert!(quotient[0].is_nan());
    assert_eq!(quotient[1], inf);
    assert_eq!(quotient[2], -inf);

    // 5 / inf is +0 and -5 / inf is -0: the sign of the true quotient survives the truncation.
    assert_eq!(quotient[3].to_bits(), 0.0f32.to_bits());
    assert_eq!(quotient[4].to_bits(), (-0.0f32).to_bits());
    assert_eq!(quotient[5].to_bits(), (-0.0f32).to_bits());
    assert_eq!(quotient[6].to_bits(), (-0.0f32).to_bits());
    assert_eq!(quotient[7].to_bits(), (-0.0f32).to_bits());
    assert_eq!(quotient[8].to_bits(), (-0.0f32).to_bits());
    assert_eq!(quotient[9], (1e30f32 / 7.0).trunc());

    let fmod = left.fmod(&right)?.to_vec::<f32>()?;
    assert!(fmod[0].is_nan());
    assert!(fmod[1].is_nan(), "fmod(inf, y) is NaN");
    assert!(fmod[2].is_nan());
    assert_eq!(fmod[3], 5.0);
    assert_eq!(fmod[4], -5.0);
    assert_eq!(fmod[5].to_bits(), (-0.0f32).to_bits());
    assert_eq!(fmod[6].to_bits(), 0.0f32.to_bits());
    assert_eq!(fmod[7].to_bits(), (-0.4f32).to_bits());
    assert_eq!(fmod[8].to_bits(), 0.4f32.to_bits());
    assert_eq!(fmod[9].to_bits(), (1e30f32 % 7.0).to_bits());

    // The same rows in F64.
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    let left = Tensor::from_slice(&[
        nan,
        inf,
        5.0,
        -5.0,
        -0.0,
        -0.4,
        0.4,
        1e300,
        2f64.powi(51) + 0.5,
    ])?;
    let right = Tensor::from_slice(&[2.0f64, 2.0, inf, inf, 3.0, 1.0, -1.0, 7.0, 1.0])?;

    let quotient = left.div_trunc(&right)?.to_vec::<f64>()?;
    assert!(quotient[0].is_nan());
    assert_eq!(quotient[1], inf);
    assert_eq!(quotient[2].to_bits(), 0.0f64.to_bits());
    assert_eq!(quotient[3].to_bits(), (-0.0f64).to_bits());
    assert_eq!(quotient[4].to_bits(), (-0.0f64).to_bits());
    assert_eq!(quotient[5].to_bits(), (-0.0f64).to_bits());
    assert_eq!(quotient[6].to_bits(), (-0.0f64).to_bits());
    assert_eq!(quotient[7], (1e300f64 / 7.0).trunc());
    assert_eq!(quotient[8], 2f64.powi(51));

    let fmod = left.fmod(&right)?.to_vec::<f64>()?;
    assert!(fmod[0].is_nan());
    assert!(fmod[1].is_nan());
    assert_eq!(fmod[2], 5.0);
    assert_eq!(fmod[3], -5.0);
    assert_eq!(fmod[4].to_bits(), (-0.0f64).to_bits());
    assert_eq!(fmod[7].to_bits(), (1e300f64 % 7.0).to_bits());
    assert_eq!(fmod[8], 0.5);

    Ok(())
}

#[test]
fn a_rank_zero_operand_does_not_outrank_a_dimensioned_one() -> Result<(), TensorError> {
    // An F32 vector with an F64 scalar computes in F32 (the scalar rounds to F32): 0.1 stays an
    // F32 `0.1`, so the fmod of 0.35 is that of the rounded divisor.
    let vector = Tensor::from_slice(&[0.35f32, 1.0])?;
    let scalar = Tensor::scalar(0.1f64)?;
    let out = vector.fmod(&scalar)?;
    assert_eq!(out.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(
        bits32(&out)?,
        [(0.35f32 % 0.1f32).to_bits(), (1.0f32 % 0.1f32).to_bits()]
    );

    // An integer vector with a float scalar is a float result.
    let ints = Tensor::from_slice(&[7i32, -7])?;
    let half = Tensor::scalar(2.5f32)?;
    let out = ints.div_trunc(&half)?;
    assert_eq!(out.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(out.to_vec::<f32>()?, [2.0, -2.0]);

    // The scalar first.
    let out = half.fmod(&ints)?;
    assert_eq!(out.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(out.to_vec::<f32>()?, [2.5, 2.5]);

    // An F64 vector with an F32 scalar stays F64 (the vector's category and dtype win).
    let wide = Tensor::from_slice(&[10.0f64, -10.0])?;
    let narrow = Tensor::scalar(3.0f32)?;
    let out = wide.div_trunc(&narrow)?;
    assert_eq!(out.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(out.to_vec::<f64>()?, [3.0, -3.0]);

    Ok(())
}

#[test]
fn a_float_zero_divisor_is_the_ieee_result_and_an_integer_one_is_an_error()
-> Result<(), TensorError> {
    // PyTorch divides a float by zero to `+-inf` (`0 / 0` is NaN) and `fmod(x, 0)` is NaN.
    // A divisor that is zero after the promotion counts.
    for divisor in [0.0f32, -0.0] {
        let zero = Tensor::from_slice(&[1.0f32, divisor])?;
        let left = Tensor::from_slice(&[7i32, 7])?;
        let truncated = left.div_trunc(&zero)?.to_vec::<f32>()?;

        let infinity = if divisor.is_sign_negative() {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };

        assert_eq!(truncated, [7.0, infinity]);
        let fmod = left.fmod(&zero)?.to_vec::<f32>()?;
        assert_eq!(fmod[0], 0.0);
        assert!(fmod[1].is_nan());
    }

    let zero = Tensor::from_slice(&[1.0f64, 0.0])?;
    let left = Tensor::from_slice(&[7.0f32, 7.0])?;

    assert_eq!(
        left.div_trunc(&zero)?.to_vec::<f64>()?,
        [7.0, f64::INFINITY]
    );

    let fmod = left.fmod(&zero)?.to_vec::<f64>()?;
    assert_eq!(fmod[0], 0.0);
    assert!(fmod[1].is_nan());

    let origin = Tensor::from_slice(&[0.0f32, 0.0])?;
    let quotient = origin.div_trunc(&zero)?.to_vec::<f64>()?;
    assert_eq!(quotient[0], 0.0);
    assert!(quotient[1].is_nan());

    // The integer error is unchanged (PyTorch raises `ZeroDivisionError`).
    let integers = Tensor::from_slice(&[1i32, 2])?;
    let zeros = Tensor::from_slice(&[1i32, 0])?;
    assert_eq!(
        integers
            .div_trunc(&zeros)?
            .to_vec::<i32>()
            .unwrap_err()
            .kind(),
        ErrorKind::Execution
    );

    Ok(())
}

#[test]
fn in_place_keeps_the_target_dtype_and_refuses_a_wider_result() -> Result<(), TensorError> {
    let mut floats = Tensor::from_slice(&[7.0f32, -7.0])?;
    floats.fmod_(&Tensor::from_slice(&[2i32, 2])?)?;
    assert_eq!(floats.to_vec::<f32>()?, [1.0, -1.0]);

    floats.div_trunc_(&Tensor::from_slice(&[0.75f32, 0.75])?)?;
    assert_eq!(floats.to_vec::<f32>()?, [1.0, -1.0]);

    // The result would be F32 or F64, not the integer target.
    let mut integers = Tensor::from_slice(&[7i32, 8])?;
    for refused in [
        integers.fmod_(&Tensor::from_slice(&[2.0f32, 2.0])?),
        integers.div_trunc_(&Tensor::from_slice(&[2.0f32, 2.0])?),
    ] {
        assert_eq!(refused.unwrap_err().kind(), ErrorKind::Dtype);
    }

    assert_eq!(integers.to_vec::<i32>()?, [7, 8]);
    // An F32 target takes an F64 operand: ATen's `canCast` computes in F64 and rounds once into
    // the target (R03.03b04f01b02a).
    let mut single = Tensor::from_slice(&[7.0f32])?;
    single.fmod_(&Tensor::from_slice(&[2.0f64])?.reshape(&[1])?)?;
    assert_eq!(single.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(single.to_vec::<f32>()?, [1.0]);

    Ok(())
}

#[test]
fn the_bitwise_operations_still_refuse_a_float() -> Result<(), TensorError> {
    let integers = Tensor::from_slice(&[1i32, 2])?;
    let floats = Tensor::from_slice(&[1.0f32, 3.0])?;
    let wide = Tensor::from_slice(&[1.0f64, 3.0])?;

    for refused in [
        integers.bitwise_and(&floats),
        integers.bitwise_or(&floats),
        integers.bitwise_xor(&wide),
        floats.bitwise_and(&wide),
    ] {
        assert_eq!(
            refused.expect_err("a float operand").kind(),
            ErrorKind::Dtype
        );
    }

    Ok(())
}

#[test]
fn the_gradient_of_a_float_operand_returns_in_its_dtype_and_an_integer_has_none()
-> Result<(), TensorError> {
    // F32 tracked dividend with an integer divisor: d/da = 1, and the integer takes no edge.
    let tracked = Tensor::from_slice(&[7.5f32, -7.5])?.requires_grad(true)?;
    let divisor = Tensor::from_slice(&[2i32, 2])?;
    let seed = Tensor::from_slice(&[1.0f32, 3.0])?;

    tracked
        .fmod(&divisor)?
        .backward_with(BackwardOptions::new().with_seed(seed))?;
    assert_eq!(
        tracked.grad().expect("gradient").to_vec::<f32>()?,
        [1.0, 3.0]
    );

    // F32 tracked divisor with an integer dividend: d/db = -g * trunc(a / b).
    let dividend = Tensor::from_slice(&[7i32, -7])?;
    let divisor = Tensor::from_slice(&[2.0f32, 2.0])?.requires_grad(true)?;
    divisor.fmod(&dividend)?.sum()?.backward()?;

    // fmod(b, a) = b % a: d/db = 1, d/da has no edge.
    assert_eq!(
        divisor.grad().expect("gradient").to_vec::<f32>()?,
        [1.0, 1.0]
    );

    let divisor = Tensor::from_slice(&[2.0f32, 2.0])?.requires_grad(true)?;
    dividend.fmod(&divisor)?.sum()?.backward()?;

    // 7 % 2 and -7 % 2: trunc(7 / 2) = 3 and trunc(-7 / 2) = -3, so d/db = -3 and 3.
    assert_eq!(
        divisor.grad().expect("gradient").to_vec::<f32>()?,
        [-3.0, 3.0]
    );

    // F64 on both sides: the cotangent is computed in F64.
    let left = Tensor::from_slice(&[7.5f64, -7.5, 0.25])?.requires_grad(true)?;
    let right = Tensor::from_slice(&[2.0f64, 2.0, -0.5])?.requires_grad(true)?;
    let seed = Tensor::from_slice(&[1.0f64, 2.0, -4.0])?;
    left.fmod(&right)?
        .backward_with(BackwardOptions::new().with_seed(seed))?;

    let left_grad = left.grad().expect("left gradient");
    let right_grad = right.grad().expect("right gradient");
    assert_eq!(left_grad.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(right_grad.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(left_grad.to_vec::<f64>()?, [1.0, 2.0, -4.0]);

    // (-g) * trunc(a / b): -1 * 3, -2 * -3, and 4 * trunc(-0.5) = 4 * -0 is a negative zero.
    assert_eq!(
        bits64(&right_grad)?,
        [(-3.0f64).to_bits(), 6.0f64.to_bits(), (-0.0f64).to_bits()]
    );

    // An F32 operand cast to F64 gets its gradient back in F32.
    let single = Tensor::from_slice(&[7.5f32, -7.5])?.requires_grad(true)?;
    let wide = Tensor::from_slice(&[2.0f64, 2.0])?;
    single.fmod(&wide)?.sum()?.backward()?;

    let grad = single.grad().expect("gradient");
    assert_eq!(grad.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(grad.to_vec::<f32>()?, [1.0, 1.0]);
    Ok(())
}

#[test]
fn div_trunc_gradients_are_present_positive_zeros_of_each_operand() -> Result<(), TensorError> {
    // The truncated quotient has a zero derivative almost everywhere: each tracked float operand
    // receives a positive zero of its own shape and dtype, whatever the seed.
    let seed = |values: [f32; 2]| -> Result<BackwardOptions, TensorError> {
        Ok(BackwardOptions::new()
            .with_seed(Tensor::from_slice(&values)?)
            .with_retain(false))
    };

    let tracked = Tensor::from_slice(&[7.5f32, -7.5])?.requires_grad(true)?;
    let out = tracked.div_trunc(&Tensor::from_slice(&[2i32, 2])?)?;
    out.backward_with(seed([f32::NAN, f32::INFINITY])?)?;
    let grad = tracked.grad().expect("gradient");
    assert_eq!(grad.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(bits32(&grad)?, [0, 0]);

    // Both operands tracked, the divisor broadcast: gradients take each operand's shape; a second
    // pass accumulates onto the first.
    let dividend = Tensor::from_slice(&[7.5f64, -7.5])?.requires_grad(true)?;
    let divisor = Tensor::from_slice(&[0.0f64])?.requires_grad(true)?;
    for _ in 0..2 {
        dividend.div_trunc(&divisor)?.sum()?.backward()?;
    }
    assert_eq!(bits64(&dividend.grad().expect("gradient"))?, [0, 0]);

    let divisor_grad = divisor.grad().expect("gradient");
    assert_eq!(divisor_grad.shape(), &[1]);
    assert_eq!(bits64(&divisor_grad)?, [0]);

    // A promoted F32 operand receives its gradient back in F32.
    let narrow = Tensor::from_slice(&[7.5f32, -7.5])?.requires_grad(true)?;
    let wide = Tensor::from_slice(&[2.0f64, 2.0])?;
    narrow.div_trunc(&wide)?.sum()?.backward()?;
    let grad = narrow.grad().expect("gradient");
    assert_eq!(grad.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(bits32(&grad)?, [0, 0]);

    // Integers have no gradient.
    let integers = Tensor::from_slice(&[7i32, -7])?.div_trunc(&Tensor::from_slice(&[2i32, 2])?)?;
    assert_eq!(
        integers.sum()?.backward().unwrap_err().kind(),
        ErrorKind::Gradient
    );
    Ok(())
}
