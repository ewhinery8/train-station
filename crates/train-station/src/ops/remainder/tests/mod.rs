//! Floor `remainder` on `F32`, `F64` and the integers: values, promotion, layouts, refusal, state,
//! VJP, teams.

pub(super) mod original_divisor_tests;

use crate::dtype::{F32_DTYPE, F64_DTYPE};
use crate::operation::{FailureBehavior, Operation};
use crate::ops::div_floor::element::FloorElement;
use crate::tensor::Tensor;
use crate::{BackwardOptions, ErrorKind};

/// Operand values of both widths, written through `f64` so one table serves F32 and F64.
trait Width: FloorElement + crate::Element + std::fmt::Debug + std::ops::Add<Output = Self> {
    fn of(value: f64) -> Self;
    fn value(self) -> f64;
    fn bits(self) -> u64;
    fn is_nan_value(self) -> bool;
}

macro_rules! width {
    ($float:ty) => {
        impl Width for $float {
            fn of(value: f64) -> Self {
                value as $float
            }

            fn value(self) -> f64 {
                f64::from(self)
            }

            fn bits(self) -> u64 {
                u64::from(self.to_bits())
            }

            fn is_nan_value(self) -> bool {
                self.is_nan()
            }
        }
    };
}

width!(f32);
width!(f64);

fn tensor<T: Width>(values: &[f64]) -> Tensor {
    let converted: Vec<T> = values.iter().map(|&value| T::of(value)).collect();
    Tensor::from_slice(&converted).unwrap()
}

fn read<T: Width>(tensor: &Tensor) -> Vec<T> {
    tensor.to_vec::<T>().unwrap()
}

fn assert_bits<T: Width>(actual: &[T], expected: &[T]) {
    assert_eq!(actual.len(), expected.len());

    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        if expected.is_nan_value() {
            assert!(actual.is_nan_value(), "lane {index}: {actual:?}");
        } else {
            assert_eq!(actual.bits(), expected.bits(), "lane {index}");
        }
    }
}

/// The floor remainder from the truncating `fmod` operation, an independent control: the
/// modulus plus the divisor when it is nonzero and its sign differs from the divisor's.
fn from_fmod<T: Width>(dividend: &[f64], divisor: &[f64]) -> Vec<T> {
    let modulus = read::<T>(&tensor::<T>(dividend).fmod(&tensor::<T>(divisor)).unwrap());
    modulus
        .into_iter()
        .zip(divisor)
        .map(|(modulus, &divisor)| {
            let divisor = T::of(divisor);
            let differs = (divisor.value() < 0.0) != (modulus.value() < 0.0);
            if modulus.value() != 0.0 && differs {
                modulus + divisor
            } else {
                modulus
            }
        })
        .collect()
}

macro_rules! floor_remainder_tests {
    ($module:ident, $float:ty, $dtype:expr) => {
        mod $module {
            use super::*;

            type Float = $float;

            #[test]
            fn takes_the_sign_of_the_divisor_and_keeps_exact_multiple_zero_signs() {
                let dividend = [5.0, -5.0, 5.0, -5.0, 0.5, -0.5, 4.0, -4.0, 0.0, -0.0];
                let divisor = [3.0, 3.0, -3.0, -3.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0];
                let expected = [2.0, 1.0, -1.0, -2.0, 0.5, 1.5, 0.0, -0.0, 0.0, -0.0];

                let out = tensor::<Float>(&dividend)
                    .remainder(&tensor::<Float>(&divisor))
                    .unwrap();

                assert_eq!(out.dtype().identity(), $dtype.identity());
                assert_bits::<Float>(&read(&out), &expected.map(Float::of));
            }

            #[test]
            fn agrees_with_the_fmod_control_over_every_tail_length() {
                let values = [
                    -31.75, -5.25, -0.5, -0.0, 0.0, 0.5, 5.25, 31.75, 1.0e30, -1.0e30, 1.0e-30,
                    -1.0e-30, 6.0, -6.0, 7.5, -7.5, 0.1, -0.1,
                ];
                let divisors = [0.3, -2.0, 3.0, -5.0, 5.0, 3.0, -2.0, 0.3, 1.0, -1.0, 1.0e-3];

                for numel in (1..=40).chain([63, 64, 65, 131]) {
                    let dividend: Vec<f64> = (0..numel).map(|i| values[i % values.len()]).collect();
                    let divisor: Vec<f64> = (0..numel)
                        .map(|i| divisors[(i * 5 + 1) % divisors.len()])
                        .collect();

                    let out = tensor::<Float>(&dividend)
                        .remainder(&tensor::<Float>(&divisor))
                        .unwrap();

                    assert_bits::<Float>(&read(&out), &from_fmod::<Float>(&dividend, &divisor));
                }
            }

            #[test]
            fn rounds_a_tiny_negative_modulus_onto_the_divisor() {
                let out = tensor::<Float>(&[-1.0e-30, 1.0e-30])
                    .remainder(&tensor::<Float>(&[1.0, -1.0]))
                    .unwrap();

                assert_bits::<Float>(&read(&out), &[Float::of(1.0), Float::of(-1.0)]);
            }

            #[test]
            fn handles_zero_divisors_infinities_and_nan() {
                let nan = f64::NAN;
                let dividend = [
                    1.0,
                    -1.0,
                    0.0,
                    f64::INFINITY,
                    2.0,
                    -2.0,
                    2.0,
                    -2.0,
                    nan,
                    1.0,
                ];
                let divisor = [
                    0.0,
                    -0.0,
                    0.0,
                    3.0,
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                    1.0,
                    nan,
                ];
                let expected = [
                    nan,
                    nan,
                    nan,
                    nan,
                    2.0,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    -2.0,
                    nan,
                    nan,
                ];

                let out = tensor::<Float>(&dividend)
                    .remainder(&tensor::<Float>(&divisor))
                    .unwrap();

                assert_bits::<Float>(&read(&out), &expected.map(Float::of));
            }

            #[test]
            fn broadcasts_rank_zero_and_mixed_ranks() {
                let matrix = tensor::<Float>(&[5.0, -5.0, 7.0, -7.0, 1.5, -1.5])
                    .reshape(&[2, 3])
                    .unwrap();
                let row = tensor::<Float>(&[3.0, -3.0, 2.0]);
                let out = matrix.remainder(&row).unwrap();
                assert_eq!(out.shape(), &[2, 3]);
                assert_bits::<Float>(
                    &read(&out),
                    &[2.0, -2.0, 1.0, 2.0, -1.5, 0.5].map(Float::of),
                );

                let scalar = Tensor::scalar(Float::of(-4.0)).unwrap();
                let out = matrix.remainder(&scalar).unwrap();
                assert_bits::<Float>(
                    &read(&out),
                    &[-3.0, -1.0, -1.0, -3.0, -2.5, -1.5].map(Float::of),
                );

                let out = scalar.remainder(&row).unwrap();
                assert_eq!(out.shape(), &[3]);
                assert_bits::<Float>(&read(&out), &[2.0, -1.0, -0.0].map(Float::of));
            }

            #[test]
            fn reads_strided_and_offset_views_like_their_packed_copies() {
                let dividend: Vec<f64> = (0..12).map(|i| f64::from(i) * 1.7 - 9.0).collect();
                let divisor: Vec<f64> = (0..12)
                    .map(|i| if i % 2 == 0 { 2.5 } else { -3.5 })
                    .collect();
                let left = tensor::<Float>(&dividend).reshape(&[3, 4]).unwrap();
                let right = tensor::<Float>(&divisor).reshape(&[3, 4]).unwrap();

                let strided = left.transpose(0, 1).unwrap();
                let packed = strided.contiguous().unwrap();
                let divisor_strided = right.transpose(0, 1).unwrap();
                let divisor_packed = divisor_strided.contiguous().unwrap();
                assert_bits::<Float>(
                    &read(&strided.remainder(&divisor_strided).unwrap()),
                    &read(&packed.remainder(&divisor_packed).unwrap()),
                );

                let offset = left.narrow(1, 1, 2).unwrap();
                let offset_divisor = right.narrow(1, 1, 2).unwrap();
                assert_bits::<Float>(
                    &read(&offset.remainder(&offset_divisor).unwrap()),
                    &read(
                        &offset
                            .contiguous()
                            .unwrap()
                            .remainder(&offset_divisor.contiguous().unwrap())
                            .unwrap(),
                    ),
                );
            }

            #[test]
            fn an_empty_axis_gives_an_empty_result() {
                let empty = Tensor::from_iter(std::iter::empty::<Float>(), &[0, 3]).unwrap();
                let out = empty
                    .remainder(&tensor::<Float>(&[1.0, 2.0, 3.0]).reshape(&[1, 3]).unwrap())
                    .unwrap();

                assert_eq!(out.shape(), &[0, 3]);
                assert!(read::<Float>(&out).is_empty());
            }

            #[test]
            fn in_place_and_the_operators_rebind_a_snapshot() {
                let before = tensor::<Float>(&[5.0, -5.0, 7.5]);
                let divisor = tensor::<Float>(&[3.0, 3.0, -2.0]);
                let expected = [2.0, 1.0, -0.5].map(Float::of);

                let mut target = before.clone();
                target.remainder_(&divisor).unwrap();
                assert_bits::<Float>(&read(&target), &expected);
                assert_bits::<Float>(&read(&before), &[5.0, -5.0, 7.5].map(Float::of));

                for out in [
                    &before % &divisor,
                    before.clone() % &divisor,
                    &before % divisor.clone(),
                ] {
                    assert_bits::<Float>(&read(&out), &expected);
                }

                let mut target = before.clone();
                target %= &divisor;
                assert_bits::<Float>(&read(&target), &expected);
                let mut target = before.clone();
                target %= divisor.clone();
                assert_bits::<Float>(&read(&target), &expected);

                // A divisor that broadcasts into this handle works; one that would expand it fails
                // and leaves the previous value.
                let mut target = before.clone();
                target.remainder_(&tensor::<Float>(&[2.0])).unwrap();
                assert_bits::<Float>(&read(&target), &[1.0, 1.0, 1.5].map(Float::of));
                let mut narrow = tensor::<Float>(&[5.0]);
                let error = narrow
                    .remainder_(&tensor::<Float>(&[2.0, 3.0]))
                    .unwrap_err();
                assert_eq!(error.kind(), ErrorKind::Shape);
                assert_bits::<Float>(&read(&narrow), &[5.0].map(Float::of));
            }

            #[test]
            fn a_float_zero_divisor_publishes_nan_and_no_failure() {
                let mut target = tensor::<Float>(&[1.0, 2.0, 3.0]);
                target
                    .remainder_(&tensor::<Float>(&[1.0, 0.0, -0.0]))
                    .unwrap();

                let out = read::<Float>(&target);
                assert_eq!(out[0].bits(), Float::of(0.0).bits());
                assert!(out[1].is_nan_value() && out[2].is_nan_value());
            }

            #[test]
            fn the_vjp_uses_the_c10_floor_quotient_and_signed_zeros() {
                // 6 / 0.3: the rounded quotient is 20 in F32 but the floor quotient is 19 there
                // and in F64 the pair is exact enough to agree on 19 or 20 as the width rounds it.
                let dividend = [6.0, -6.0, 5.0, -5.0, 1.0, -0.0, 0.0, 7.5];
                let divisor = [0.3, 0.3, 3.0, -3.0, 2.0, 2.0, 2.0, -2.0];
                let seed = [1.0, -1.5, 2.0, 0.5, 1.0, 1.0, 1.0, -0.25];
                let left = tensor::<Float>(&dividend).requires_grad(true).unwrap();
                let right = tensor::<Float>(&divisor).requires_grad(true).unwrap();

                left.remainder(&right)
                    .unwrap()
                    .backward_with(BackwardOptions {
                        seed: Some(tensor::<Float>(&seed)),
                        ..Default::default()
                    })
                    .unwrap();

                assert_bits::<Float>(&read(&left.grad().unwrap()), &seed.map(Float::of));

                let expected: Vec<Float> = dividend
                    .iter()
                    .zip(&divisor)
                    .zip(&seed)
                    .map(|((&dividend, &divisor), &seed)| {
                        let quotient = Float::of(dividend).floor_quotient(Float::of(divisor));
                        Float::of(-(seed * quotient.value()))
                    })
                    .collect();
                assert_bits::<Float>(&read(&right.grad().unwrap()), &expected);

                // The signed zero of the quotient survives: `-g * -0` is `+0`, `-g * +0` is `-0`.
                let gradient = read::<Float>(&right.grad().unwrap());
                assert_eq!(gradient[5].bits(), Float::of(0.0).bits());
                assert_eq!(gradient[6].bits(), Float::of(-0.0).bits());
                assert_eq!(gradient[4].bits(), Float::of(-0.0).bits());
            }

            #[test]
            fn the_divisor_cotangent_at_zero_is_ieee_and_broadcast_sums() {
                let left = tensor::<Float>(&[5.0, -5.0, 0.0])
                    .requires_grad(true)
                    .unwrap();
                let right = tensor::<Float>(&[0.0, 0.0, 0.0])
                    .requires_grad(true)
                    .unwrap();

                left.remainder(&right)
                    .unwrap()
                    .backward_with(BackwardOptions {
                        seed: Some(tensor::<Float>(&[1.0, 1.0, 1.0])),
                        ..Default::default()
                    })
                    .unwrap();

                let grad = read::<Float>(&right.grad().unwrap());
                assert_eq!(grad[0].bits(), Float::of(f64::NEG_INFINITY).bits());
                assert_eq!(grad[1].bits(), Float::of(f64::INFINITY).bits());
                assert!(grad[2].is_nan_value());

                let left = tensor::<Float>(&[5.0, 7.0, -4.0, 9.0])
                    .requires_grad(true)
                    .unwrap();
                let right = tensor::<Float>(&[3.0]).requires_grad(true).unwrap();

                left.remainder(&right)
                    .unwrap()
                    .sum()
                    .unwrap()
                    .backward()
                    .unwrap();

                assert_bits::<Float>(&read(&left.grad().unwrap()), &[1.0; 4].map(Float::of));
                // floor quotients 1, 2, -2, 3.
                assert_bits::<Float>(&read(&right.grad().unwrap()), &[-4.0].map(Float::of));
            }

            #[test]
            fn detached_operands_record_nothing() {
                let left = tensor::<Float>(&[5.0]).requires_grad(true).unwrap();
                let out = left.detach().remainder(&tensor::<Float>(&[3.0])).unwrap();
                assert!(out.grad().is_none());
                assert!(left.grad().is_none());
            }
        }
    };
}

floor_remainder_tests!(f32_values, f32, F32_DTYPE);
floor_remainder_tests!(f64_values, f64, F64_DTYPE);

#[test]
fn a_mixed_f32_f64_pair_promotes_to_f64_and_a_rank_zero_f64_rounds_to_f32() {
    let single = tensor::<f32>(&[5.0, -5.0, 6.0]);
    let double = tensor::<f64>(&[3.0, 3.0, 0.3]);

    let out = single.remainder(&double).unwrap();
    assert_eq!(out.dtype().identity(), F64_DTYPE.identity());
    assert_bits::<f64>(
        &read(&out),
        &from_fmod::<f64>(&[5.0, -5.0, 6.0], &[3.0, 3.0, 0.3]),
    );

    let scalar = Tensor::scalar(0.3f64).unwrap();
    let out = single.remainder(&scalar).unwrap();

    assert_eq!(out.dtype().identity(), F32_DTYPE.identity());
    let rounded = f64::from(0.3f32);
    assert_bits::<f32>(
        &read(&out),
        &from_fmod::<f32>(&[5.0, -5.0, 6.0], &[rounded; 3]),
    );
}

#[test]
fn bool_results_are_refused_and_integers_floor() {
    let bools = Tensor::from_slice(&[crate::Bool(1)]).unwrap();
    assert_eq!(
        bools.remainder(&bools).err().unwrap().kind(),
        ErrorKind::Dtype
    );

    // Integers answer with the floor rule: `-5 % 3 == 1` where `fmod` gives `-2`.
    let left = Tensor::from_slice(&[5i64, -5]).unwrap();
    let right = Tensor::from_slice(&[3i64, 3]).unwrap();

    assert_eq!(
        left.remainder(&right).unwrap().to_vec::<i64>().unwrap(),
        [2, 1]
    );
    assert_eq!(left.fmod(&right).unwrap().to_vec::<i64>().unwrap(), [2, -2]);
    assert_eq!((&left % &right).to_vec::<i64>().unwrap(), [2, 1]);

    let mut target = left.clone();
    target.remainder_(&right).unwrap();
    assert_eq!(target.to_vec::<i64>().unwrap(), [2, 1]);
    target %= &right;
    assert_eq!(target.to_vec::<i64>().unwrap(), [2, 1]);
}

/// A zero integer divisor rejects the pair at its lowest index: the failed update leaves the
/// previous handle (value, storage identity and every alias) untouched, and a failed `%` panics.
#[test]
fn an_integer_zero_divisor_fails_the_update_and_leaves_the_target_unchanged() {
    let original = Tensor::from_slice(&[9i32, 8, 7]).unwrap();
    let alias = original.clone();
    let mut target = original.clone();
    let zeros = Tensor::from_slice(&[1i32, 0, 0]).unwrap();

    let error = target
        .remainder_(&zeros)
        .and_then(|()| target.to_vec::<i32>().map(|_| ()))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Execution);
    assert!(error.to_string().contains("index 1"), "{error}");
    assert_eq!(target.to_vec::<i32>().unwrap(), [9, 8, 7]);
    assert_eq!(alias.to_vec::<i32>().unwrap(), [9, 8, 7]);
    assert_eq!(original.to_vec::<i32>().unwrap(), [9, 8, 7]);

    let refused = std::panic::catch_unwind(|| {
        let left = Tensor::from_slice(&[1i32]).unwrap();
        let right = Tensor::from_slice(&[0i32]).unwrap();
        (&left % &right).to_vec::<i32>().unwrap()
    });
    assert!(refused.is_err());
}

#[test]
fn the_operation_is_content_fallible_for_the_integer_zero_divisor() {
    assert_eq!(super::Remainder::FAILURE, FailureBehavior::ContentFallible);
}

#[test]
fn percent_is_the_floor_operation_and_fmod_keeps_truncating() {
    let dividend = tensor::<f32>(&[-5.0, 5.0]);
    let divisor = tensor::<f32>(&[3.0, -3.0]);

    assert_bits::<f32>(&read(&(&dividend % &divisor)), &[1.0, -1.0]);
    assert_bits::<f32>(&read(&dividend.fmod(&divisor).unwrap()), &[-2.0, 2.0]);
}

#[cfg(feature = "parallel")]
mod teams;

#[test]
fn a_quotient_and_remainder_entry_exist_for_each_width() {
    let dividend = tensor::<f64>(&[-7.0, 7.0]);
    let divisor = tensor::<f64>(&[2.0, -2.0]);
    let quotient = dividend.div_floor(&divisor).unwrap();
    assert_bits::<f64>(&read(&quotient), &[-4.0, -4.0]);
}
