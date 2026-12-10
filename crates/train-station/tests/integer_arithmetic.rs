//! Critical contracts of integer `add`/`sub`/`mul`, the six comparisons and the
//! classifications: modular wrap independent of the build profile, exact compare beyond float
//! precision, Bool arithmetic as in PyTorch, no gradient edges, and the mask path.

use train_station::{Bool, ErrorKind, F64_DTYPE, Tensor, TensorError};

fn bools(values: &[bool]) -> Result<Tensor, TensorError> {
    Tensor::from_slice(
        &values
            .iter()
            .map(|flag| Bool::from_bool(*flag))
            .collect::<Vec<_>>(),
    )
}

fn flags(tensor: &Tensor) -> Result<Vec<bool>, TensorError> {
    Ok(tensor
        .to_vec::<Bool>()?
        .into_iter()
        .map(Bool::to_bool)
        .collect())
}

/// Runs in debug (overflow checks on) and release alike: the wrap is the contract.
#[test]
fn integer_add_sub_mul_wrap_at_the_result_width() -> Result<(), TensorError> {
    let left = Tensor::from_slice(&[255u8, 0, 128])?;
    let right = Tensor::from_slice(&[1u8, 1, 2])?;
    assert_eq!(left.add(&right)?.to_vec::<u8>()?, [0, 1, 130]);
    assert_eq!(right.sub(&left)?.to_vec::<u8>()?, [2, 1, 130]);
    assert_eq!(left.mul(&right)?.to_vec::<u8>()?, [255, 0, 0]);

    let low = Tensor::from_slice(&[i8::MIN])?;
    let one = Tensor::from_slice(&[1i8])?;
    assert_eq!(low.sub(&one)?.to_vec::<i8>()?, [i8::MAX]);

    let high = Tensor::from_slice(&[i64::MAX])?;
    let one = Tensor::from_slice(&[1i64])?;
    assert_eq!(high.add(&one)?.to_vec::<i64>()?, [i64::MIN]);

    let big = Tensor::from_slice(&[u64::MAX])?;
    assert_eq!(big.mul(&big)?.to_vec::<u64>()?, [1]);

    let wide = Tensor::from_slice(&[u128::MAX, i128::MAX as u128])?;
    let two = Tensor::from_slice(&[2u128, 2])?;
    assert_eq!(
        wide.add(&two)?.to_vec::<u128>()?,
        [1, i128::MIN as u128 + 1]
    );

    let signed = Tensor::from_slice(&[i128::MIN])?;
    let minus_one = Tensor::from_slice(&[-1i128])?;
    assert_eq!(signed.mul(&minus_one)?.to_vec::<i128>()?, [i128::MIN]);
    Ok(())
}

/// PyTorch 2.14: `Bool + Bool` and `Bool * Bool` are Bool (the logical or and and), `Bool - Bool`
/// is refused (`sub_check`). Against another integer dtype a Bool is the unsigned byte it stores.
#[test]
fn bool_arithmetic_is_bool_and_a_difference_with_any_bool_operand_is_refused()
-> Result<(), TensorError> {
    let truth = bools(&[true, false, true, false])?;
    let other = bools(&[true, true, false, false])?;
    let sum = truth.add(&other)?;
    assert_eq!(sum.dtype().identity(), train_station::BOOL_DTYPE.identity());
    assert_eq!(flags(&sum)?, [true, true, true, false]);

    let product = truth.mul(&other)?;
    assert_eq!(
        product.dtype().identity(),
        train_station::BOOL_DTYPE.identity()
    );
    assert_eq!(flags(&product)?, [true, false, false, false]);

    // The stored byte stays 0 or 1: `true + true` is not 2.
    assert_eq!(
        sum.cast(&train_station::U8_DTYPE)?.to_vec::<u8>()?,
        [1, 1, 1, 0]
    );

    // Broadcast, a strided view and a long row take the same path.
    let long = bools(&[true; 70])?;
    let single = bools(&[true])?;
    assert_eq!(flags(&long.add(&single)?)?, [true; 70]);
    let mixed: Vec<bool> = (0..70).map(|i| i % 3 == 0).collect();
    let row = bools(&mixed)?;
    assert_eq!(flags(&row.add(&row)?)?, mixed);

    let error = truth.sub(&other).expect_err("Bool - Bool is refused");
    assert_eq!(error.kind(), ErrorKind::Dtype);

    // Against another integer dtype the Bool is a byte: the result is that dtype and wraps.
    let bytes = Tensor::from_slice(&[255u8, 1, 2, 0])?;
    assert_eq!(truth.add(&bytes)?.to_vec::<u8>()?, [0, 1, 3, 0]);
    assert_eq!(truth.mul(&bytes)?.to_vec::<u8>()?, [255, 0, 2, 0]);
    let wide = Tensor::from_slice(&[10i32, 20, 30, 40])?;
    assert_eq!(truth.add(&wide)?.to_vec::<i32>()?, [11, 20, 31, 40]);

    // A difference refuses a Bool operand of either side, whatever the other dtype is (ATen's
    // `sub_check`): another integer, a float, a rank-zero Bool or integer, and in place.
    let float = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0])?;
    let scalar_bool = Tensor::scalar(train_station::Bool::from_bool(true))?;
    let scalar_int = Tensor::scalar(3i32)?;
    for (name, result) in [
        ("bool - u8", truth.sub(&bytes)),
        ("u8 - bool", bytes.sub(&truth)),
        ("bool - i32", truth.sub(&wide)),
        ("i32 - bool", wide.sub(&truth)),
        ("bool - f32", truth.sub(&float)),
        ("f32 - bool", float.sub(&truth)),
        ("i32 - bool scalar", wide.sub(&scalar_bool)),
        ("bool scalar - i32", scalar_bool.sub(&wide)),
        ("bool - i32 scalar", truth.sub(&scalar_int)),
        ("bool scalar - bool", scalar_bool.sub(&truth)),
        ("bool scalar - bool scalar", scalar_bool.sub(&scalar_bool)),
    ] {
        assert_eq!(result.expect_err(name).kind(), ErrorKind::Dtype, "{name}");
    }

    let mut target = wide.clone();
    assert_eq!(
        target.sub_(&truth).expect_err("i32 -= bool").kind(),
        ErrorKind::Dtype
    );
    assert_eq!(target.to_vec::<i32>()?, [10, 20, 30, 40]);

    // The operations that have a Bool result keep it: the other differences are unaffected.
    assert_eq!(
        bytes
            .sub(&Tensor::from_slice(&[1u8, 1, 1, 1])?)?
            .to_vec::<u8>()?,
        [254, 0, 1, 255]
    );
    Ok(())
}

#[test]
fn integer_compare_is_exact_beyond_float_precision() -> Result<(), TensorError> {
    let base = 1i64 << 53;
    let left = Tensor::from_slice(&[base + 1, base + 1, i64::MAX, i64::MIN])?;
    let right = Tensor::from_slice(&[base, base + 1, i64::MAX - 1, i64::MIN + 1])?;
    assert_eq!(flags(&left.eq(&right)?)?, [false, true, false, false]);
    assert_eq!(flags(&left.gt(&right)?)?, [true, false, true, false]);
    assert_eq!(flags(&left.le(&right)?)?, [false, true, false, true]);
    Ok(())
}

/// ATen's `promoteTypes` has no `i64` with `u64` (nor `u16`, `u32`), so no comparison forms the
/// pair (R03.03b09; `tests/compare_ops`). Two `u64` operands still compare exactly.
#[test]
fn signed_against_wide_unsigned_is_refused_as_aten_does() -> Result<(), TensorError> {
    let signed = Tensor::from_slice(&[-1i64, i64::MAX, i64::MAX, 0])?;
    let unsigned = Tensor::from_slice(&[u64::MAX, 1 << 63, i64::MAX as u64, 0])?;

    for result in [
        signed.lt(&unsigned),
        signed.eq(&unsigned),
        signed.gt(&unsigned),
        unsigned.ge(&signed),
    ] {
        assert_eq!(result.map(|_| ()).unwrap_err().kind(), ErrorKind::Dtype);
    }

    let other = Tensor::from_slice(&[0u64, u64::MAX, i64::MAX as u64, 1])?;
    assert_eq!(flags(&unsigned.gt(&other)?)?, [true, false, false, false]);
    Ok(())
}

#[test]
fn an_integer_against_a_float_compares_in_the_float_dtype() -> Result<(), TensorError> {
    let integers = Tensor::from_slice(&[1i32, 2])?;
    let floats = Tensor::from_slice(&[1.0f32, 3.0])?;
    let less = integers.lt(&floats)?;
    assert_eq!(
        less.dtype().identity(),
        train_station::BOOL_DTYPE.identity()
    );
    assert_eq!(less.to_vec::<Bool>()?, [Bool(0), Bool(1)]);
    assert_eq!(floats.ge(&integers)?.to_vec::<Bool>()?, [Bool(1), Bool(1)]);

    // The integer is rounded to the float dtype first, as in PyTorch's `result_type`:
    // `2^24 + 1` is `2^24` in F32 and `2^53 + 1` is `2^53` in F64.
    let big = Tensor::from_slice(&[16_777_217i64])?;
    let single = Tensor::from_slice(&[16_777_216.0f32])?;
    assert_eq!(big.eq(&single)?.to_vec::<Bool>()?, [Bool(1)]);
    let huge = Tensor::from_slice(&[9_007_199_254_740_993i64])?;
    let double = Tensor::from_slice(&[9_007_199_254_740_992.0f64])?;
    assert_eq!(huge.eq(&double)?.to_vec::<Bool>()?, [Bool(1)]);
    assert_eq!(huge.ne(&double)?.to_vec::<Bool>()?, [Bool(0)]);

    // Two integers of one dtype still compare exactly.
    let exact = Tensor::from_slice(&[9_007_199_254_740_992i64])?;
    assert_eq!(huge.gt(&exact)?.to_vec::<Bool>()?, [Bool(1)]);

    // F32 against F64 compares in F64: the F32 value is widened exactly.
    let tenth = Tensor::from_slice(&[0.1f32])?;
    let tenth64 = Tensor::from_slice(&[0.1f64])?;
    assert_eq!(tenth.eq(&tenth64)?.to_vec::<Bool>()?, [Bool(0)]);
    assert_eq!(tenth.gt(&tenth64)?.to_vec::<Bool>()?, [Bool(1)]);

    // `fmod` and `div_trunc` promote the same way and compute in the float dtype
    // (`tests/float_quotient.rs`); only the bitwise operations still ask for an explicit cast.
    assert_eq!(integers.fmod(&floats)?.to_vec::<f32>()?, [0.0, 2.0]);
    assert_eq!(integers.div_trunc(&floats)?.to_vec::<f32>()?, [1.0, 0.0]);
    let wide = Tensor::from_slice(&[1.5f64, 1.5])?;
    let fmod = floats.fmod(&wide)?;
    assert_eq!(fmod.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(fmod.to_vec::<f64>()?, [1.0, 0.0]);

    for refused in [integers.bitwise_and(&floats), floats.bitwise_and(&tenth64)] {
        let error = refused.expect_err("no implicit float operation");
        assert_eq!(error.kind(), ErrorKind::Dtype);
        assert!(error.to_string().contains("explicit cast"));
    }

    let mixed = Tensor::from_slice(&[1i32, 2])?.add(&Tensor::from_slice(&[10i64, 20])?)?;
    assert_eq!(mixed.to_vec::<i64>()?, [11, 22]);

    let wide = Tensor::from_slice(&[1u128])?;
    let narrow = Tensor::from_slice(&[1i8])?;
    assert_eq!(
        wide.add(&narrow).expect_err("no rule").kind(),
        ErrorKind::Dtype
    );
    Ok(())
}

#[test]
fn integer_results_carry_no_gradient_edge() -> Result<(), TensorError> {
    let integers = Tensor::from_slice(&[1i64, 2])?;
    assert_eq!(
        integers
            .clone()
            .requires_grad(true)
            .expect_err("not differentiable")
            .kind(),
        ErrorKind::Dtype
    );

    let sum = integers.add(&integers)?;
    assert_eq!(
        sum.backward().expect_err("nothing to differentiate").kind(),
        ErrorKind::Gradient
    );
    assert!(sum.grad().is_none());
    Ok(())
}

#[test]
fn a_tracked_f32_with_an_integer_keeps_an_f32_gradient() -> Result<(), TensorError> {
    let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0])?.requires_grad(true)?;
    let n = Tensor::from_slice(&[10i64, 20, 30])?;
    let y = x.mul(&n)?;
    assert_eq!(y.to_vec::<f32>()?, [10.0, 40.0, 90.0]);

    y.sum()?.backward()?;
    let gradient = x.grad().expect("gradient");
    assert_eq!(
        gradient.dtype().identity(),
        train_station::F32_DTYPE.identity()
    );
    assert_eq!(gradient.to_vec::<f32>()?, [10.0, 20.0, 30.0]);
    Ok(())
}

#[test]
fn a_tracked_f64_with_an_integer_keeps_an_f64_gradient() -> Result<(), TensorError> {
    let x = Tensor::from_slice(&[1.0f64, 2.0])?.requires_grad(true)?;
    let n = Tensor::from_slice(&[3i32, 4])?;
    let y = x.add(&n)?;
    assert_eq!(y.dtype().identity(), F64_DTYPE.identity());

    y.sum()?.backward()?;
    let gradient = x.grad().expect("gradient");
    assert_eq!(gradient.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(gradient.to_vec::<f64>()?, [1.0, 1.0]);
    Ok(())
}

#[test]
fn in_place_integer_updates_keep_their_dtype() -> Result<(), TensorError> {
    let mut wide = Tensor::from_slice(&[1i64, 2])?;
    wide.add_(&Tensor::from_slice(&[10i32, 20])?)?;
    assert_eq!(wide.to_vec::<i64>()?, [11, 22]);

    let mut narrow = Tensor::from_slice(&[1i32, 2])?;
    // R03.03b01e: `canCast` admits a wider integer, which wraps into the target.
    narrow.add_(&Tensor::from_slice(&[10i64, 20])?)?;
    assert_eq!(
        narrow.dtype().identity(),
        train_station::I32_DTYPE.identity()
    );
    assert_eq!(narrow.to_vec::<i32>()?, [11, 22]);

    let error = narrow
        .add_(&Tensor::from_slice(&[1.0f32, 2.0])?)
        .expect_err("a float cannot be cast into an integer");
    assert_eq!(error.kind(), ErrorKind::Dtype);

    // Bool arithmetic gives Bool, so the update keeps the dtype: the logical or.
    let mut mask = bools(&[true, false])?;
    mask.add_(&bools(&[true, true])?)?;
    assert_eq!(flags(&mask)?, [true, true]);

    let mut mask = bools(&[true, false])?;
    mask.mul_(&bools(&[false, true])?)?;
    assert_eq!(flags(&mask)?, [false, false]);

    let mut mask = bools(&[true, false])?;
    let error = mask
        .sub_(&bools(&[true, true])?)
        .expect_err("Bool - Bool is refused");
    assert_eq!(error.kind(), ErrorKind::Dtype);
    assert_eq!(flags(&mask)?, [true, false]);
    Ok(())
}

/// ATen `result_type`: a rank-zero operand does not outrank a dimensioned one inside a category,
/// and a rank-zero operand of a higher category promotes up. Two dimensioned operands keep the
/// table (`F32` with `F64` is `F64`).
#[test]
fn a_rank_zero_operand_does_not_outrank_a_dimensioned_one_inside_a_category()
-> Result<(), TensorError> {
    let vector = Tensor::from_slice(&[1.0f32, 2.0])?;
    let scalar = Tensor::scalar(0.1f64)?;
    let sum = vector.add(&scalar)?;
    assert_eq!(sum.dtype().identity(), train_station::F32_DTYPE.identity());
    // The scalar is rounded to F32 before the addition.
    assert_eq!(sum.to_vec::<f32>()?, [1.0f32 + 0.1f32, 2.0f32 + 0.1f32]);

    let swapped = scalar.add(&vector)?;
    assert_eq!(
        swapped.dtype().identity(),
        train_station::F32_DTYPE.identity()
    );

    let wide = Tensor::from_slice(&[1.0f64, 2.0])?;
    assert_eq!(
        vector.add(&wide)?.dtype().identity(),
        F64_DTYPE.identity(),
        "two dimensioned operands keep F64 over F32"
    );

    // Two rank-zero operands keep the table.
    let narrow_scalar = Tensor::scalar(1.0f32)?;
    assert_eq!(
        narrow_scalar.add(&scalar)?.dtype().identity(),
        F64_DTYPE.identity()
    );

    // Integers: the narrowing cast wraps (ATen), it never raises.
    let ints = Tensor::from_slice(&[1i32, 2])?;
    let big = Tensor::scalar((1i64 << 32) + 5)?;
    let total = ints.add(&big)?;
    assert_eq!(
        total.dtype().identity(),
        train_station::I32_DTYPE.identity()
    );
    assert_eq!(total.to_vec::<i32>()?, [6, 7]);

    // A true division converts both integers straight to F32, so the scalar is not wrapped into
    // the vector's dtype first (it would be 0 in I32).
    let quotient = Tensor::from_slice(&[1i32 << 20])?.div(&Tensor::scalar(1i64 << 33)?)?;
    assert_eq!(
        quotient.dtype().identity(),
        train_station::F32_DTYPE.identity()
    );
    assert_eq!(
        quotient.to_vec::<f32>()?,
        [(1u32 << 20) as f32 / (1u64 << 33) as f32]
    );

    // A higher category promotes up: an F32 scalar with an integer vector is F32, and an
    // integer scalar with a Bool vector is that integer.
    let float_scalar = Tensor::scalar(0.5f32)?;
    assert_eq!(
        ints.add(&float_scalar)?.dtype().identity(),
        train_station::F32_DTYPE.identity()
    );
    let flags = bools(&[true, false])?;
    assert_eq!(
        flags.add(&Tensor::scalar(3i16)?)?.dtype().identity(),
        train_station::I16_DTYPE.identity()
    );

    // In place: the vector keeps its dtype against a wider scalar, a scalar target cannot expand.
    let mut target = Tensor::from_slice(&[1.0f32, 2.0])?;
    target.add_(&scalar)?;
    assert_eq!(
        target.dtype().identity(),
        train_station::F32_DTYPE.identity()
    );

    let mut ints = Tensor::from_slice(&[1i32, 2])?;
    ints.add_(&big)?;
    assert_eq!(ints.to_vec::<i32>()?, [6, 7]);

    let mut scalar_target = Tensor::scalar(1.0f32)?;
    // R03.03b01b: the dtype is no longer the refusal (`canCast` permits F64 into F32), the
    // dimensioned operand would expand the rank-zero target, which is the shape error.
    let error = scalar_target
        .add_(&wide)
        .expect_err("a dimensioned F64 operand would expand the scalar target");
    assert_eq!(error.kind(), ErrorKind::Shape);
    assert_eq!(scalar_target.to_vec::<f32>()?, [1.0]);
    Ok(())
}

/// The gradient of the wider scalar arrives in the scalar's dtype (the cast's VJP).
#[test]
fn a_wider_rank_zero_operand_gets_its_gradient_in_its_own_dtype() -> Result<(), TensorError> {
    let vector = Tensor::from_slice(&[1.0f32, 2.0, 3.0])?.requires_grad(true)?;
    let scalar = Tensor::scalar(0.5f64)?.requires_grad(true)?;
    let product = vector.mul(&scalar)?;
    assert_eq!(
        product.dtype().identity(),
        train_station::F32_DTYPE.identity()
    );

    product.sum()?.backward()?;
    let scalar_gradient = scalar.grad().expect("scalar gradient");
    assert_eq!(scalar_gradient.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(scalar_gradient.to_vec::<f64>()?, [6.0]);

    let vector_gradient = vector.grad().expect("vector gradient");
    assert_eq!(
        vector_gradient.dtype().identity(),
        train_station::F32_DTYPE.identity()
    );
    assert_eq!(vector_gradient.to_vec::<f32>()?, [0.5, 0.5, 0.5]);
    Ok(())
}

#[test]
fn classification_of_integers_is_constant_and_never_a_float_cast() -> Result<(), TensorError> {
    let wide = Tensor::from_slice(&[0u128, u128::MAX])?;
    assert_eq!(flags(&wide.isnan()?)?, [false, false]);
    assert_eq!(flags(&wide.isinf()?)?, [false, false]);
    assert_eq!(flags(&wide.isfinite()?)?, [true, true]);

    let small = Tensor::from_slice(&[i8::MIN, 7])?.transpose(0, 0)?;
    assert_eq!(flags(&small.isfinite()?)?, [true, true]);

    let doubles = Tensor::zeros_with(&[2], train_station::TensorOptions::new(&F64_DTYPE))?;
    assert_eq!(flags(&doubles.isnan()?)?, [false, false]);
    assert_eq!(flags(&doubles.isfinite()?)?, [true, true]);
    Ok(())
}

/// Causal mask from position vectors: `rows <= cols` broadcast, no host loop over `n * n`.
#[test]
fn position_vectors_build_a_causal_mask_for_masked_fill() -> Result<(), TensorError> {
    let n = 5usize;
    let positions: Vec<i64> = (0..n as i64).collect();
    let rows = Tensor::from_slice(&positions)?.reshape(&[n, 1])?;
    let cols = Tensor::from_slice(&positions)?.reshape(&[1, n])?;
    let allowed = rows.le(&cols)?;
    assert_eq!(allowed.shape(), &[n, n]);
    let expect: Vec<bool> = (0..n * n).map(|i| i / n <= i % n).collect();
    assert_eq!(flags(&allowed)?, expect);
    Ok(())
}

#[test]
fn wrapped_integer_scalar_arithmetic_keeps_every_integer_width() -> Result<(), TensorError> {
    macro_rules! check {
        ($($element:ty),+) => {$(
            let tensor = Tensor::from_slice(&[<$element>::MAX])?;
            assert_eq!(tensor.add_scalar(1i64)?.to_vec::<$element>()?, [<$element>::MIN]);
            assert_eq!(tensor.sub_scalar(1i32)?.to_vec::<$element>()?, [<$element>::MAX - 1]);
            assert_eq!(tensor.mul_scalar(2i64)?.to_vec::<$element>()?, [<$element>::MAX.wrapping_mul(2)]);
        )+};
    }

    check!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);

    let exact = Tensor::from_slice(&[(1i64 << 53) + 1])?;
    assert_eq!(exact.add_scalar(2i64)?.to_vec::<i64>()?, [(1i64 << 53) + 3]);
    Ok(())
}

#[test]
fn integer_scalar_assignment_operators_preserve_dtype_and_snapshot() -> Result<(), TensorError> {
    macro_rules! check {
        ($element:ty, $scalar:ty) => {{
            let source = Tensor::from_slice(&[3 as $element, 5])?;
            let mut tensor = source.clone();
            tensor += 2 as $scalar;
            tensor -= 1 as $scalar;
            tensor *= 3 as $scalar;
            tensor %= 5 as $scalar;
            assert_eq!(tensor.to_vec::<$element>()?, [2, 3]);
            assert_eq!(source.to_vec::<$element>()?, [3, 5]);
        }};
    }

    check!(i32, i32);
    check!(i32, i64);
    check!(i64, i32);
    check!(i64, i64);
    Ok(())
}
