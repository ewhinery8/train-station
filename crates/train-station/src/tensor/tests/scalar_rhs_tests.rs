//! Wrapped-number categories, conversion precision and seeded gradients.

use crate::dtype::{
    BF16_DTYPE, BOOL_DTYPE, Bf16, Bool, C64, C64_DTYPE, C128, C128_DTYPE, F16, F16_DTYPE,
    F32_DTYPE, F64_DTYPE, I64_DTYPE,
};
use crate::error::ErrorKind;
use crate::tensor::Tensor;
use crate::tensor::scalar_rhs::{ScalarRhs, bind_scalar};

#[test]
fn integer_and_bool_scalars_keep_float_and_complex_tensor_dtypes() {
    macro_rules! check {
        ($dtype:ident, $element:ty) => {{
            let tensor = Tensor::from_slice(&[1.0f32, -2.0])
                .unwrap()
                .cast(&$dtype)
                .unwrap();

            for scalar in [ScalarRhs::Int(2), ScalarRhs::Bool(true)] {
                let output = tensor.add_scalar(scalar).unwrap();
                assert_eq!(output.dtype(), &$dtype);

                let amount = if matches!(scalar, ScalarRhs::Int(_)) {
                    2.0
                } else {
                    1.0
                };
                let expected = Tensor::from_slice(&[1.0f32 + amount, -2.0 + amount])
                    .unwrap()
                    .cast(&$dtype)
                    .unwrap();

                assert_eq!(
                    output.to_vec::<$element>().unwrap(),
                    expected.to_vec::<$element>().unwrap()
                );
            }
        }};
    }
    check!(F32_DTYPE, f32);
    check!(F64_DTYPE, f64);
    check!(F16_DTYPE, F16);
    check!(BF16_DTYPE, Bf16);
    check!(C64_DTYPE, C64);
    check!(C128_DTYPE, C128);
}

#[test]
fn bool_scalars_preserve_canonical_flags_and_subtraction_refuses_either_bool() {
    let flags = Tensor::from_slice(&[Bool(1), Bool(0)]).unwrap();
    let sum = flags.add_scalar(true).unwrap();
    assert_eq!(sum.dtype(), &BOOL_DTYPE);
    assert_eq!(sum.to_vec::<Bool>().unwrap(), [Bool(1), Bool(1)]);
    assert_eq!(
        flags.mul_scalar(false).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(0), Bool(0)]
    );

    let integers = flags.add_scalar(2i64).unwrap();
    assert_eq!(integers.dtype(), &I64_DTYPE);
    assert_eq!(integers.to_vec::<i64>().unwrap(), [3, 2]);

    let floats = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    for result in [
        flags.sub_scalar(1i64),
        flags.sub_scalar(1.0),
        floats.sub_scalar(true),
    ] {
        assert_eq!(result.err().unwrap().kind(), ErrorKind::Dtype);
    }

    let mut unchanged = flags.clone();
    assert_eq!(
        unchanged.add_scalar_(1i64).unwrap_err().kind(),
        ErrorKind::Dtype
    );
    assert_eq!(unchanged.to_vec::<Bool>().unwrap(), [Bool(1), Bool(0)]);

    assert_eq!(
        flags.remainder_scalar(true).err().unwrap().kind(),
        ErrorKind::Dtype
    );
}

#[test]
fn integral_true_division_converts_the_scalar_directly_to_f32() {
    let mut tensor = Tensor::from_slice(&[1i32 << 20]).unwrap();
    let quotient = tensor.div_scalar(1i64 << 33).unwrap();
    assert_eq!(quotient.dtype(), &F32_DTYPE);
    assert_eq!(
        quotient.to_vec::<f32>().unwrap(),
        [(1u32 << 20) as f32 / (1u64 << 33) as f32]
    );

    assert_eq!(
        tensor.div_scalar_(2i64).unwrap_err().kind(),
        ErrorKind::Dtype
    );
    assert_eq!(tensor.to_vec::<i32>().unwrap(), [1 << 20]);
}

#[test]
fn integer_scalar_f32_conversion_does_not_round_through_f64() {
    let scalar = (1i64 << 62) + (1 << 38) + 1;
    let bound = bind_scalar(&F32_DTYPE, ScalarRhs::Int(scalar)).unwrap();
    assert_eq!(bound.real, u64::from((scalar as f32).to_bits()));
    assert_ne!(
        (scalar as f32).to_bits(),
        ((scalar as f64) as f32).to_bits()
    );
}

#[test]
fn wrapped_integer_scalar_keeps_the_seeded_float_gradient() {
    let input = Tensor::from_slice(&[1.0f64, -2.0, 3.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let seed = Tensor::from_slice(&[0.25f64, -0.5, 2.0]).unwrap();

    input
        .mul_scalar(3i64)
        .unwrap()
        .mul(&seed)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let gradient = input.grad().unwrap();
    assert_eq!(gradient.dtype(), &F64_DTYPE);
    assert_eq!(gradient.to_vec::<f64>().unwrap(), [0.75, -1.5, 6.0]);
}
