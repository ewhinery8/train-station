//! Public dtype, promotion, layout and seeded-gradient contracts shared by both extrema.

use crate::dtype::{BF16_DTYPE, F16_DTYPE, F32_DTYPE, F64_DTYPE};
use crate::gradtrack::BackwardOptions;
use crate::tensor::Tensor;

fn apply<const MAXIMUM: bool>(left: &Tensor, right: &Tensor) -> Tensor {
    if MAXIMUM {
        left.maximum(right).unwrap()
    } else {
        left.minimum(right).unwrap()
    }
}

pub(in crate::ops) fn real_edges<const MAXIMUM: bool>() {
    let tiny = 2.0f64.powi(-24);

    // (left, right, maximum, minimum), with explicit tie and unordered expectations.
    let cases = [
        (-0.0, 0.0, -0.0, -0.0),
        (0.0, -0.0, 0.0, 0.0),
        (1.0, 2.0, 2.0, 1.0),
        (-1.0, -2.0, -1.0, -2.0),
        (f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::INFINITY),
        (
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ),
        (f64::NAN, 1.0, f64::NAN, f64::NAN),
        (2.0, f64::NAN, f64::NAN, f64::NAN),
        (-3.0, -3.0, -3.0, -3.0),
        (5.0, 4.0, 5.0, 4.0),
        (tiny, -tiny, tiny, -tiny),
        (-tiny, tiny, tiny, -tiny),
        (0.25, 0.5, 0.5, 0.25),
        (-0.25, -0.5, -0.25, -0.5),
        (3.0, -3.0, 3.0, -3.0),
        (-2.0, 2.0, 2.0, -2.0),
        (1.0, 1.0, 1.0, 1.0),
    ];

    let left = cases.map(|row| row.0);
    let right = cases.map(|row| row.1);
    let expected = cases.map(|row| if MAXIMUM { row.2 } else { row.3 });

    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        let left = Tensor::from_slice(&left).unwrap().cast(dtype).unwrap();
        let right = Tensor::from_slice(&right).unwrap().cast(dtype).unwrap();

        let result = apply::<MAXIMUM>(&left, &right);
        assert_eq!(result.dtype().identity(), dtype.identity());
        let actual = result.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap();
        let expected = Tensor::from_slice(&expected)
            .unwrap()
            .cast(dtype)
            .unwrap()
            .cast(&F64_DTYPE)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();

        for (actual, expected) in actual.into_iter().zip(expected) {
            if expected.is_nan() {
                assert_eq!(actual.to_bits(), f64::NAN.to_bits());
            } else {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{}",
                    dtype.identity().name
                );
            }
        }

        let empty = Tensor::zeros_for(&[0, 17], dtype).unwrap();
        assert_eq!(apply::<MAXIMUM>(&empty, &right).shape(), &[0, 17]);
        let singleton = Tensor::from_slice(&[1.0f64])
            .unwrap()
            .cast(dtype)
            .unwrap()
            .reshape(&[])
            .unwrap();
        assert_eq!(apply::<MAXIMUM>(&singleton, &singleton).shape(), &[]);
    }
}

pub(in crate::ops) fn integers_and_bool<const MAXIMUM: bool>() {
    macro_rules! check {
        ($($kind:ty),+) => { $(
            let values = [<$kind>::MIN, <$kind>::MIN + 1, 0, 1, <$kind>::MAX - 1, <$kind>::MAX];
            let left = Tensor::from_slice(&values).unwrap();
            let right = Tensor::from_slice(&[1 as $kind]).unwrap();
            let expected = if MAXIMUM {
                [1, 1, 1, 1, <$kind>::MAX - 1, <$kind>::MAX]
            } else {
                [<$kind>::MIN, <$kind>::MIN + 1, 0, 1, 1, 1]
            };

            let actual = apply::<MAXIMUM>(&left, &right);
            assert_eq!(actual.dtype().identity(), left.dtype().identity());
            assert_eq!(actual.to_vec::<$kind>().unwrap(), expected);

            let empty = Tensor::from_slice::<$kind>(&[]).unwrap();
            assert_eq!(apply::<MAXIMUM>(&empty, &right).numel(), 0);
            assert!(left.requires_grad(true).is_err());
        )+ };
    }

    check!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);

    let left = Tensor::from_bool_slice(&[false, false, true, true]).unwrap();
    let right = Tensor::from_bool_slice(&[false, true, false, true]).unwrap();

    let actual = apply::<MAXIMUM>(&left, &right);
    let expected = if MAXIMUM {
        [0u8, 1, 1, 1]
    } else {
        [0u8, 0, 0, 1]
    };

    assert_eq!(
        actual.dtype().identity(),
        crate::dtype::BOOL_DTYPE.identity()
    );
    assert_eq!(
        actual
            .to_vec::<crate::dtype::Bool>()
            .unwrap()
            .into_iter()
            .map(|value| value.0)
            .collect::<Vec<_>>(),
        expected
    );
    assert!(left.requires_grad(true).is_err());
}

pub(in crate::ops) fn subnormals<const MAXIMUM: bool>() {
    macro_rules! check {
        ($kind:ty, $sign:expr) => {
            let left = Tensor::from_slice(&[
                <$kind>::from_bits(1),
                <$kind>::from_bits($sign | 1),
                <$kind>::from_bits(3),
                <$kind>::from_bits($sign | 3),
            ])
            .unwrap();
            let right = Tensor::from_slice(&[<$kind>::from_bits(0)]).unwrap();
            let actual = apply::<MAXIMUM>(&left, &right).to_vec::<$kind>().unwrap();
            let expected = if MAXIMUM {
                [1, 0, 3, 0]
            } else {
                [0, $sign | 1, 0, $sign | 3]
            };

            assert_eq!(
                actual.into_iter().map(<$kind>::to_bits).collect::<Vec<_>>(),
                expected
            );
        };
    }

    check!(f32, 0x8000_0000);
    check!(f64, 0x8000_0000_0000_0000);
    check!(crate::dtype::F16, 0x8000);
    check!(crate::dtype::Bf16, 0x8000);
}

pub(in crate::ops) fn half_tie_rounding<const MAXIMUM: bool>() {
    macro_rules! check {
        ($kind:ty) => {
            let left = Tensor::from_slice(&[<$kind>::from_f32(1.0); 3])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let right = Tensor::from_slice(&[<$kind>::from_f32(1.0); 3]).unwrap();
            let seed = Tensor::from_slice(&[
                <$kind>::from_bits(1),
                <$kind>::from_bits(3),
                <$kind>::from_bits(0x8001),
            ])
            .unwrap();

            apply::<MAXIMUM>(&left, &right)
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap();

            let actual = left.grad().unwrap().to_vec::<$kind>().unwrap();
            assert_eq!(
                actual.into_iter().map(<$kind>::to_bits).collect::<Vec<_>>(),
                [0, 2, 0x8000]
            );
        };
    }

    check!(crate::dtype::F16);
    check!(crate::dtype::Bf16);
}

pub(in crate::ops) fn seeded_gradients<const MAXIMUM: bool>() {
    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        let left = Tensor::from_slice(&[1.0f64, 2.0, 0.0])
            .unwrap()
            .cast(dtype)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let right = Tensor::from_slice(&[1.0f64])
            .unwrap()
            .cast(dtype)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let seed = Tensor::from_slice(&[3.0f64, -2.0, 4.0])
            .unwrap()
            .cast(dtype)
            .unwrap();

        apply::<MAXIMUM>(&left, &right)
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        let expected_left = if MAXIMUM {
            vec![1.5, -2.0, 0.0]
        } else {
            vec![1.5, 0.0, 4.0]
        };
        let expected_right = if MAXIMUM { vec![5.5] } else { vec![-0.5] };

        for (tensor, expected) in [(&left, expected_left), (&right, expected_right)] {
            let gradient = tensor.grad().unwrap();
            assert_eq!(gradient.dtype().identity(), dtype.identity());
            assert_eq!(
                gradient.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap(),
                expected
            );
        }
    }
}

pub(in crate::ops) fn special_gradients_and_requested_input<const MAXIMUM: bool>() {
    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        for track_left in [true, false] {
            let left = Tensor::from_slice(&[0.0f64, f64::NAN, 1.0, 2.0, f64::INFINITY])
                .unwrap()
                .cast(dtype)
                .unwrap()
                .requires_grad(track_left)
                .unwrap();
            let right = Tensor::from_slice(&[-0.0f64, 1.0, f64::NAN, 1.0, f64::INFINITY])
                .unwrap()
                .cast(dtype)
                .unwrap()
                .requires_grad(!track_left)
                .unwrap();
            let seed = Tensor::from_slice(&[3.0f64, -2.0, 4.0, f64::INFINITY, 5.0])
                .unwrap()
                .cast(dtype)
                .unwrap();

            apply::<MAXIMUM>(&left, &right)
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap();

            let (tracked, untracked) = if track_left {
                (&left, &right)
            } else {
                (&right, &left)
            };

            let gradient = tracked
                .grad()
                .unwrap()
                .cast(&F64_DTYPE)
                .unwrap()
                .to_vec::<f64>()
                .unwrap();

            let expected = if MAXIMUM == track_left {
                [1.5, -2.0, 4.0, f64::INFINITY, 2.5]
            } else {
                [1.5, -2.0, 4.0, 0.0, 2.5]
            };

            assert_eq!(gradient, expected);
            assert_eq!(gradient[3].to_bits(), expected[3].to_bits());
            assert!(untracked.grad().is_none());
        }
    }
}

pub(in crate::ops) fn promotion_and_complex_refusal<const MAXIMUM: bool>() {
    let left = Tensor::from_slice(&[1i8, 3]).unwrap();
    let right = Tensor::from_slice(&[256i64]).unwrap();
    let actual = apply::<MAXIMUM>(&left, &right);

    assert_eq!(
        actual.dtype().identity(),
        crate::dtype::I64_DTYPE.identity()
    );
    assert_eq!(
        actual.to_vec::<i64>().unwrap(),
        if MAXIMUM { [256, 256] } else { [1, 3] }
    );

    let right = Tensor::from_slice(&[2.0f64]).unwrap();
    let actual = apply::<MAXIMUM>(&left, &right);
    assert_eq!(actual.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(
        actual.to_vec::<f64>().unwrap(),
        if MAXIMUM { [2.0, 3.0] } else { [1.0, 2.0] }
    );

    for dtype in [&crate::dtype::C64_DTYPE, &crate::dtype::C128_DTYPE] {
        let complex = Tensor::zeros_for(&[1], dtype).unwrap();
        let result = if MAXIMUM {
            complex.maximum(&complex)
        } else {
            complex.minimum(&complex)
        };
        assert_eq!(
            result.expect_err("complex extrema must be refused").kind(),
            crate::error::ErrorKind::Dtype
        );
    }
}

#[test]
fn real_specials_empty_singleton_and_tail() {
    real_edges::<true>();
}

#[test]
fn integer_extremes_and_bool_are_exact() {
    integers_and_bool::<true>();
}

#[test]
fn subnormal_selection_preserves_the_chosen_bits() {
    subnormals::<true>();
}

#[test]
fn half_tie_partials_round_once_at_the_output() {
    half_tie_rounding::<true>();
}

#[test]
fn nonuniform_seed_unbroadcasts_in_primal_dtype() {
    seeded_gradients::<true>();
}

#[test]
fn unordered_ties_and_requested_gradient_match_the_contract() {
    special_gradients_and_requested_input::<true>();
}

#[test]
fn mixed_pairs_promote_and_complex_is_refused() {
    promotion_and_complex_refusal::<true>();
}
