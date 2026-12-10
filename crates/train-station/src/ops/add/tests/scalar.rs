//! Scalar-rhs operators and the wrapped-number dtype class.

use std::panic::AssertUnwindSafe;

use crate::dtype::{
    BF16_DTYPE, Bf16, Bool, C64, C64_DTYPE, C128, C128_DTYPE, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE,
};
use crate::error::ErrorKind;
use crate::operation::Operation;
use crate::ops::add::scalar_rhs::{Rhs, ScalarBits};
use crate::tensor::Tensor;

#[test]
fn assignment_operators_delegate_and_keep_the_tensor_rhs() {
    let mut value = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
    let other = Tensor::from_slice(&[10.0f32, 20.0, 30.0]).unwrap();
    value += &other;
    assert_eq!(value.to_vec::<f32>().unwrap(), vec![11.0, 22.0, 33.0]);
    value += 1.0f32;
    value -= 2.0;
    value *= 3.0f32;
    value /= 2.0;
    assert_eq!(value.to_vec::<f32>().unwrap(), vec![15.0, 31.5, 48.0]);
    value %= 4.0;
    assert_eq!(value.to_vec::<f32>().unwrap(), vec![3.0, 3.5, 0.0]);
}

#[test]
fn float_scalar_keeps_float_dtypes_including_half_and_tails() {
    let wide = Tensor::from_slice(&[1.0f64, -2.0]).unwrap();
    let sum = wide.add_scalar(1.0).unwrap();
    assert_eq!(sum.dtype(), &F64_DTYPE);
    assert_eq!(sum.to_vec::<f64>().unwrap(), vec![2.0, -1.0]);

    let half = Tensor::from_slice(&[1.0f32, 3.0])
        .unwrap()
        .cast(&F16_DTYPE)
        .unwrap();
    let half = half.add_scalar(1.0).unwrap();
    assert_eq!(half.dtype(), &F16_DTYPE);
    let half_values = half.to_vec::<F16>().unwrap();
    assert_eq!(half_values[0].to_f32(), 2.0);
    assert_eq!(half_values[1].to_f32(), 4.0);

    let brain = Tensor::from_slice(&[4.0f32])
        .unwrap()
        .cast(&BF16_DTYPE)
        .unwrap()
        .sub_scalar(1.0)
        .unwrap();
    assert_eq!(brain.dtype(), &BF16_DTYPE);
    assert_eq!(brain.to_vec::<Bf16>().unwrap()[0].to_f32(), 3.0);

    let mut tail: Vec<f32> = (0..17).map(|index| index as f32).collect();
    let mut tensor = Tensor::from_slice(&tail).unwrap();
    tensor += 1.0;
    tail.iter_mut().for_each(|value| *value += 1.0);
    assert_eq!(tensor.to_vec::<f32>().unwrap(), tail);

    let tiny = Tensor::from_slice(&[f32::from_bits(1)]).unwrap();
    assert_eq!(
        tiny.add_scalar(0.0).unwrap().to_vec::<f32>().unwrap()[0].to_bits(),
        1
    );

    let mut non_finite = Tensor::from_slice(&[1.0f32]).unwrap();
    non_finite += f32::INFINITY;
    assert!(non_finite.to_vec::<f32>().unwrap()[0].is_infinite());
    non_finite = Tensor::from_slice(&[1.0f32]).unwrap();
    non_finite += f32::NAN;
    assert!(non_finite.to_vec::<f32>().unwrap()[0].is_nan());
}

#[test]
fn empty_and_strided_inplace_leave_the_base() {
    let empty = Tensor::zeros(&[0, 3]).unwrap().add_scalar(1.0).unwrap();
    assert_eq!(empty.shape(), &[0, 3]);
    assert_eq!(empty.numel(), 0);

    let base = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let mut view = base.transpose(0, 1).unwrap();
    view += 1.0;
    assert_eq!(base.to_vec::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(view.to_vec::<f32>().unwrap(), vec![2.0, 4.0, 3.0, 5.0]);

    let mut strided = base.transpose(0, 1).unwrap();
    strided.remainder_scalar_(3.0).unwrap();
    assert_eq!(base.to_vec::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn integer_and_bool_float_scalar_yields_f32_and_inplace_refuses() {
    let mut ints = Tensor::from_slice(&[1i32, 2]).unwrap();
    let widened = ints.add_scalar(1.5).unwrap();
    assert_eq!(widened.dtype(), &F32_DTYPE);
    assert_eq!(widened.to_vec::<f32>().unwrap(), vec![2.5, 3.5]);
    assert_eq!(ints.add_scalar_(1.0).unwrap_err().kind(), ErrorKind::Dtype);
    assert_eq!(ints.to_vec::<i32>().unwrap(), vec![1, 2]);

    let panicked = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let mut owned = Tensor::from_slice(&[1i32, 2]).unwrap();
        owned += 1.0;
    }));
    assert!(panicked.is_err());

    let mut flags = Tensor::from_slice(&[Bool(1), Bool(0)]).unwrap();
    let as_float = flags.mul_scalar(3.0).unwrap();
    assert_eq!(as_float.dtype(), &F32_DTYPE);
    assert_eq!(as_float.to_vec::<f32>().unwrap(), vec![3.0, 0.0]);
    assert_eq!(flags.mul_scalar_(3.0).unwrap_err().kind(), ErrorKind::Dtype);
}

#[test]
fn div_zero_remainder_and_fmod_follow_their_signs() {
    let dividend = Tensor::from_slice(&[1.0f32, 0.0, -2.0]).unwrap();
    let quotient = dividend.div_scalar(0.0).unwrap().to_vec::<f32>().unwrap();
    assert!(quotient[0].is_infinite() && quotient[0].is_sign_positive());
    assert!(quotient[1].is_nan());
    assert!(quotient[2].is_infinite() && quotient[2].is_sign_negative());

    let values = Tensor::from_slice(&[-5.0f32, 5.0, 1.0]).unwrap();
    assert_eq!(
        values
            .remainder_scalar(3.0)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        vec![1.0, 2.0, 1.0]
    );
    assert_eq!(
        values.fmod_scalar(3.0).unwrap().to_vec::<f32>().unwrap(),
        vec![-2.0, 2.0, 1.0]
    );
    let mut inplace = Tensor::from_slice(&[-5.0f64]).unwrap();
    inplace %= 3.0;
    assert_eq!(inplace.to_vec::<f64>().unwrap(), vec![1.0]);
}

#[test]
fn complex_scalar_matches_width_and_real_scalar_stays_complex() {
    let mut real = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let narrow = real.add_scalar_complex(C64::new(0.0, 1.0)).unwrap();
    assert_eq!(narrow.dtype(), &C64_DTYPE);
    assert_eq!(
        narrow.to_vec::<C64>().unwrap(),
        vec![C64::new(1.0, 1.0), C64::new(2.0, 1.0)]
    );
    assert_eq!(
        real.add_scalar_complex_(C64::new(0.0, 1.0))
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );

    let wide = Tensor::from_slice(&[1.0f64]).unwrap();
    let promoted = wide.add_scalar_complex(C64::new(0.0, 1.0)).unwrap();
    assert_eq!(promoted.dtype(), &C128_DTYPE);
    assert_eq!(
        promoted.to_vec::<C128>().unwrap(),
        vec![C128::new(1.0, 1.0)]
    );
    let direct = wide.add_scalar_complex128(C128::new(0.0, 2.0)).unwrap();
    assert_eq!(direct.to_vec::<C128>().unwrap(), vec![C128::new(1.0, 2.0)]);

    let mut complex = Tensor::from_slice(&[C64::new(1.0, 2.0)]).unwrap();
    complex += 1.0;
    assert_eq!(complex.dtype(), &C64_DTYPE);
    assert_eq!(complex.to_vec::<C64>().unwrap(), vec![C64::new(2.0, 2.0)]);
    complex.sub_scalar_complex_(C64::new(0.0, 2.0)).unwrap();
    assert_eq!(complex.to_vec::<C64>().unwrap(), vec![C64::new(2.0, 0.0)]);

    let complex_base = Tensor::from_slice(&[C64::new(1.0, 2.0)]).unwrap();
    assert_eq!(
        match complex_base.fmod_scalar(1.0) {
            Err(error) => error.kind(),
            Ok(_) => panic!("complex fmod_scalar should be refused"),
        },
        ErrorKind::Dtype
    );
    assert_eq!(
        match complex_base.remainder_scalar(1.0) {
            Err(error) => error.kind(),
            Ok(_) => panic!("complex remainder_scalar should be refused"),
        },
        ErrorKind::Dtype
    );
}

#[test]
fn scalar_is_a_constant_in_the_gradient() {
    let source = Tensor::from_slice(&[2.0f32, 4.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let product = source.mul_scalar(3.0).unwrap();
    product.sum().unwrap().backward().unwrap();
    assert_eq!(
        source.grad().unwrap().to_vec::<f32>().unwrap(),
        vec![3.0, 3.0]
    );

    let dividend = Tensor::from_slice(&[2.0f32, 4.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    dividend
        .div_scalar(4.0)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(
        dividend.grad().unwrap().to_vec::<f32>().unwrap(),
        vec![0.25, 0.25]
    );

    let term = Tensor::from_slice(&[2.0f64, 5.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    term.add_scalar(-1.0)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(
        term.grad().unwrap().to_vec::<f64>().unwrap(),
        vec![1.0, 1.0]
    );

    let complex = Tensor::from_slice(&[C64::new(1.0, -2.0)])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    complex
        .mul_scalar_complex(C64::new(0.0, 1.0))
        .unwrap()
        .backward_with(crate::BackwardOptions {
            seed: Some(Tensor::from_slice(&[C64::new(1.0, 0.0)]).unwrap()),
            retain: false,
        })
        .unwrap();
    let gradient = complex.grad().unwrap().to_vec::<C64>().unwrap();
    assert_eq!(gradient, vec![C64::new(0.0, -1.0)]);
}

#[test]
fn pow_scalar_keeps_float_dtypes_and_promotes_integers_out_of_place() {
    let mut value = Tensor::from_slice(&[2.0f32, 3.0]).unwrap();
    value.pow_scalar_(3.0).unwrap();
    assert_eq!(value.to_vec::<f32>().unwrap(), vec![8.0, 27.0]);

    let half = Tensor::from_slice(&[3.0f32])
        .unwrap()
        .cast(&F16_DTYPE)
        .unwrap();
    let squared = half.pow_scalar_class(2.0).unwrap();
    assert_eq!(squared.dtype(), &F16_DTYPE);
    assert_eq!(squared.to_vec::<F16>().unwrap()[0].to_f32(), 9.0);

    let mut ints = Tensor::from_slice(&[2i32, 3]).unwrap();
    assert_eq!(ints.pow_scalar_(2.0).unwrap_err().kind(), ErrorKind::Dtype);
    assert_eq!(ints.to_vec::<i32>().unwrap(), vec![2, 3]);
    let promoted = ints.pow_scalar_class(2.0).unwrap();
    assert_eq!(promoted.dtype(), &F32_DTYPE);
    assert_eq!(promoted.to_vec::<f32>().unwrap(), vec![4.0, 9.0]);
    assert_eq!(
        ints.pow_scalar(2).unwrap().to_vec::<i32>().unwrap(),
        vec![4, 9]
    );
}

#[test]
fn complex_scalar_division_zero_components_and_scalar_classes_match_native_literals() {
    macro_rules! check {
        ($complex:ty, $real:ty, $complex_method:ident) => {{
            let infinity = <$real>::INFINITY;
            let nan = <$real>::NAN;
            let input = [
                (-0.0, 0.0),
                (-0.0, -0.0),
                (0.0, -0.0),
                (-0.0, 1.0),
                (1.0, -0.0),
                (-1.0, -0.0),
                (infinity, 0.0),
                (0.0, infinity),
                (nan, 0.0),
                (0.0, nan),
            ]
            .map(|(real, imaginary)| <$complex>::new(real, imaginary));
            let positive = [
                (0.0, 0.0),
                (-0.0, 0.0),
                (0.0, -0.0),
                (0.0, 0.5),
                (0.5, -0.0),
                (-0.5, 0.0),
                (infinity, nan),
                (nan, infinity),
                (nan, nan),
                (nan, nan),
            ];
            let negative = [
                (0.0, -0.0),
                (-0.0, 0.0),
                (-0.0, -0.0),
                (0.0, -0.5),
                (-0.5, -0.0),
                (0.5, 0.0),
                (-infinity, nan),
                (nan, -infinity),
                (nan, nan),
                (nan, nan),
            ];
            let complex_positive = [
                (-0.0, 0.0),
                (0.0, -0.0),
                (0.0, 0.0),
                (-0.0, 0.5),
                (0.5, 0.0),
                (-0.5, -0.0),
                (infinity, nan),
                (nan, infinity),
                (nan, nan),
                (nan, nan),
            ];
            let complex_negative = [
                (-0.0, -0.0),
                (0.0, -0.0),
                (-0.0, 0.0),
                (-0.0, -0.5),
                (-0.5, 0.0),
                (0.5, -0.0),
                (-infinity, nan),
                (nan, -infinity),
                (nan, nan),
                (nan, nan),
            ];

            let compare = |actual: &[$complex], expected: &[($real, $real)]| {
                assert_eq!(actual.len(), expected.len());
                for (actual, &(real, imaginary)) in actual.iter().zip(expected) {
                    for (actual, expected) in [(actual.re, real), (actual.im, imaginary)] {
                        if expected.is_nan() {
                            assert!(actual.is_nan());
                        } else {
                            assert_eq!(actual.to_bits(), expected.to_bits());
                        }
                    }
                }
            };

            for (divisor, expected, complex_expected) in [
                (2.0, positive, complex_positive),
                (-2.0, negative, complex_negative),
            ] {
                let leaf = Tensor::from_slice(&input)
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let output = leaf.div_scalar(divisor).unwrap();
                compare(&output.to_vec::<$complex>().unwrap(), &expected);
                output
                    .backward_with(crate::BackwardOptions {
                        seed: Some(Tensor::from_slice(&input).unwrap()),
                        retain: false,
                    })
                    .unwrap();
                compare(
                    &leaf.grad().unwrap().to_vec::<$complex>().unwrap(),
                    &expected,
                );

                let leaf = Tensor::from_slice(&input)
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let output = leaf
                    .$complex_method(<$complex>::new(divisor as $real, 0.0))
                    .unwrap();
                compare(&output.to_vec::<$complex>().unwrap(), &expected);
                output
                    .backward_with(crate::BackwardOptions {
                        seed: Some(Tensor::from_slice(&input).unwrap()),
                        retain: false,
                    })
                    .unwrap();
                compare(
                    &leaf.grad().unwrap().to_vec::<$complex>().unwrap(),
                    &complex_expected,
                );
            }
        }};
    }
    check!(C64, f32, div_scalar_complex);
    check!(C128, f64, div_scalar_complex128);
}

#[test]
fn scalar_classes_with_different_conjugates_have_distinct_semantic_keys() {
    let real = ScalarBits {
        real: 2.0f64.to_bits(),
        imag: 0,
        complex_scalar: false,
        scalar_class: 0,
    };
    let complex = ScalarBits {
        complex_scalar: true,
        scalar_class: 1,
        ..real
    };

    assert_ne!(Rhs::<2>::key(&real), Rhs::<2>::key(&complex));
    assert_ne!(Rhs::<3>::key(&real), Rhs::<3>::key(&complex));
    assert_eq!(Rhs::<0>::key(&real), Rhs::<0>::key(&complex));
    let integer = ScalarBits {
        scalar_class: 2,
        ..real
    };
    let boolean = ScalarBits {
        scalar_class: 3,
        ..real
    };

    for key in [Rhs::<2>::key, Rhs::<3>::key] {
        assert_ne!(key(&real), key(&integer));
        assert_ne!(key(&integer), key(&boolean));
    }
}
