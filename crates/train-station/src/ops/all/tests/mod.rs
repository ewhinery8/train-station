//! Exact truth expectations independent of the reduction planner and storage masks.

pub(super) mod configuration;

use crate::dtype::{Bf16, Bool, C64, C128, Element, F16};
use crate::error::ErrorKind;
use crate::ops::shared::reduction::ReduceOptions;
use crate::ops::{All, Any};
use crate::tensor::Tensor;

pub(super) fn bytes(output: &Tensor) -> Vec<u8> {
    if output.dtype().name() == "u8" {
        output.to_vec::<u8>().unwrap()
    } else {
        assert_eq!(output.dtype().name(), "bool");
        output
            .to_vec::<Bool>()
            .unwrap()
            .iter()
            .map(|value| value.0)
            .collect()
    }
}

fn check_dtype<ElementType: Element>(samples: [ElementType; 4]) {
    // The first sample is zero, the others nonzero, without consulting the implementation.
    let values: Vec<_> = (0..102).map(|index| samples[index % 4]).collect();
    let input = Tensor::from_iter(values, &[2, 3, 17]).unwrap();
    let expected_dtype = if ElementType::descriptor().name() == "u8" {
        "u8"
    } else {
        "bool"
    };

    for every in [false, true] {
        for keepdim in [false, true] {
            let output = if every {
                input
                    .all_dims(&crate::ReduceOptions::new([-1, 0], keepdim))
                    .unwrap()
            } else {
                input
                    .any_dims(&crate::ReduceOptions::new([2, 0], keepdim))
                    .unwrap()
            };

            assert_eq!(output.dtype().name(), expected_dtype);
            assert_eq!(
                output.shape(),
                if keepdim { &[1, 3, 1][..] } else { &[3][..] }
            );

            let expected: Vec<_> = (0..3)
                .map(|middle| {
                    let mut flags = (0..2).flat_map(|outer| {
                        (0..17).map(move |inner| ((outer * 3 + middle) * 17 + inner) % 4 != 0)
                    });
                    u8::from(if every {
                        flags.all(|flag| flag)
                    } else {
                        flags.any(|flag| flag)
                    })
                })
                .collect();

            assert_eq!(bytes(&output), expected);

            let empty = Tensor::from_iter(std::iter::empty::<ElementType>(), &[0, 3, 17]).unwrap();
            let empty_output = if every {
                empty.all_dims(&crate::ReduceOptions::new([0, 2], keepdim))
            } else {
                empty.any_dims(&crate::ReduceOptions::new([0, 2], keepdim))
            }
            .unwrap();
            assert_eq!(bytes(&empty_output), vec![u8::from(every); 3]);

            let vacant = if every {
                empty.all_dims(&crate::ReduceOptions::new([1, 2], keepdim))
            } else {
                empty.any_dims(&crate::ReduceOptions::new([1, 2], keepdim))
            }
            .unwrap();
            assert!(bytes(&vacant).is_empty());
        }

        for (index, &sample) in samples.iter().enumerate() {
            let scalar = Tensor::from_iter([sample], &[]).unwrap();
            let output = if every {
                scalar.all_dim(-1, true)
            } else {
                scalar.any_dim(0, true)
            }
            .unwrap();
            assert!(output.shape().is_empty());
            assert_eq!(bytes(&output), [u8::from(index != 0)]);
        }

        let truth = if every {
            input.all_dims(&crate::ReduceOptions::new([], false))
        } else {
            input.any_dims(&crate::ReduceOptions::new([], true))
        }
        .unwrap();

        assert_eq!(truth.shape(), input.shape());
        assert_eq!(
            bytes(&truth),
            (0..102)
                .map(|index| u8::from(index % 4 != 0))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn every_builtin_dtype_has_exact_multi_axis_truth_and_empty_identities() {
    macro_rules! integers {
        ($($element:ty),* $(,)?) => {$(
            check_dtype::<$element>([0, 1, <$element>::MIN, <$element>::MAX]);
        )*};
    }

    integers!(i8, i16, i32, i64, i128);
    check_dtype([0u8, 1, 128, u8::MAX]);
    check_dtype([0u16, 1, 1 << 15, u16::MAX]);
    check_dtype([0u32, 1, 1 << 31, u32::MAX]);
    check_dtype([0u64, 1, 1 << 63, u64::MAX]);
    check_dtype([0u128, 1, 1 << 127, u128::MAX]);
    check_dtype([Bool(0), Bool(1), Bool(1), Bool(1)]);
    check_dtype([-0.0f32, f32::from_bits(1), f32::NAN, f32::INFINITY]);
    check_dtype([-0.0f64, f64::from_bits(1), f64::NAN, f64::NEG_INFINITY]);
    check_dtype([
        F16::from_bits(0x8000),
        F16::from_bits(1),
        F16::from_bits(0x7e00),
        F16::from_bits(0x7c00),
    ]);
    check_dtype([
        Bf16::from_bits(0x8000),
        Bf16::from_bits(1),
        Bf16::from_bits(0x7fc0),
        Bf16::from_bits(0x7f80),
    ]);
    check_dtype([
        C64::new(-0.0, 0.0),
        C64::new(0.0, f32::from_bits(1)),
        C64::new(f32::NAN, 0.0),
        C64::new(0.0, f32::INFINITY),
    ]);
    check_dtype([
        C128::new(-0.0, 0.0),
        C128::new(0.0, f64::from_bits(1)),
        C128::new(f64::NAN, 0.0),
        C128::new(0.0, f64::INFINITY),
    ]);
}

#[test]
fn all_axis_shapes_errors_and_detachment_are_preserved() {
    let input = Tensor::from_iter([1.0f64; 24], &[2, 3, 4])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    for every in [false, true] {
        let reduced = if every {
            input.all_dims(&crate::ReduceOptions::new([0, 1, 2], true))
        } else {
            input.any_dims(&crate::ReduceOptions::new([0, 1, 2], true))
        }
        .unwrap();

        assert_eq!(reduced.shape(), &[1, 1, 1]);
        assert_eq!(bytes(&reduced), [1]);
        assert!(reduced.track().is_none());
        assert!(reduced.retain_grad().is_err());

        let duplicate = if every {
            input.all_dims(&crate::ReduceOptions::new([0, -3], false))
        } else {
            input.any_dims(&crate::ReduceOptions::new([0, -3], false))
        };
        assert_eq!(
            duplicate.expect_err("duplicate axes are refused").kind(),
            ErrorKind::Shape
        );

        let outside = if every {
            input.all_dims(&crate::ReduceOptions::new([0, 3], false))
        } else {
            input.any_dims(&crate::ReduceOptions::new([0, 3], false))
        };
        assert_eq!(
            outside.expect_err("outside axes are refused").kind(),
            ErrorKind::Index
        );
    }

    let all = input
        .apply(All::new(ReduceOptions::new([0, 2], false)))
        .unwrap();
    let any = input
        .apply(Any::new(ReduceOptions::new([0, 2], false)))
        .unwrap();

    assert_eq!(bytes(&all), [1, 1, 1]);
    assert_eq!(bytes(&any), [1, 1, 1]);
}

#[test]
fn half_no_axis_truth_matches_numeric_zero_for_every_encoding() {
    let halves: Vec<_> = (0..=u16::MAX).map(F16::from_bits).collect();
    let brains: Vec<_> = (0..=u16::MAX).map(Bf16::from_bits).collect();
    let half_expected: Vec<_> = halves
        .iter()
        .map(|value| u8::from(value.to_f32() != 0.0))
        .collect();
    let brain_expected: Vec<_> = brains
        .iter()
        .map(|value| u8::from(value.to_f32() != 0.0))
        .collect();

    for (input, expected) in [
        (Tensor::from_slice(&halves).unwrap(), half_expected),
        (Tensor::from_slice(&brains).unwrap(), brain_expected),
    ] {
        assert_eq!(
            bytes(
                &input
                    .all_dims(&crate::ReduceOptions::new([], false))
                    .unwrap()
            ),
            expected
        );
        assert_eq!(
            bytes(
                &input
                    .any_dims(&crate::ReduceOptions::new([], true))
                    .unwrap()
            ),
            expected
        );
    }
}
