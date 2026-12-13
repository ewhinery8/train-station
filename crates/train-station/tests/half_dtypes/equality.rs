//! Half equality and inequality: IEEE values, rank-zero cells and detached Bool results.

use train_station::{BF16_DTYPE, ErrorKind, F16_DTYPE, F32_DTYPE, F64_DTYPE, Tensor, TensorError};

use crate::support::{bools, half_bits, round, tensor, values};

/// The comparison under test, called as `Tensor::eq` or `Tensor::ne`.
type Comparison = fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>;

/// The Bool cells one comparison gives on the shared IEEE operand sets.
struct IeeeCells {
    values: [u8; 8],
    subnormals: [u8; 4],
    ties: [u8; 3],
}

/// The Bool cells one comparison gives on the shared rank-zero operand sets: the first four
/// hold in both operand orders, `integers` only with the dimensioned half on the left, and
/// `other_half` for the F16 pair against the BF16 pair.
struct RankZeroCells {
    integer: [u8; 3],
    float_scalar: [u8; 3],
    integers: [u8; 3],
    half_scalar: [u8; 2],
    other_half: [u8; 2],
}

/// Asserts the IEEE value, subnormal and rounding-tie cells of one half comparison.
fn ieee_values_subnormals_and_rounding_ties(compare: Comparison, cells: &IeeeCells) {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let left = tensor(
            &[
                0.0,
                -0.0,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::INFINITY,
                1.0,
                f32::NAN,
            ],
            &[8],
            dtype,
        );

        let right = tensor(
            &[
                -0.0,
                0.0,
                f32::NAN,
                f32::INFINITY,
                f32::INFINITY,
                f32::NEG_INFINITY,
                1.0,
                1.0,
            ],
            &[8],
            dtype,
        );

        assert_eq!(bools(&compare(&left, &right).unwrap()), cells.values);

        let smallest = half_bits(&[1, 1, 0, 2], dtype);
        let other = half_bits(&[1, 0, 1, 2], dtype);
        assert_eq!(
            bools(&compare(&smallest, &other).unwrap()),
            cells.subnormals
        );
    }

    let ties = [
        (
            &F16_DTYPE,
            [2049.0, 2051.0, 2050.0],
            [2048.0, 2052.0, 2052.0],
        ),
        (&BF16_DTYPE, [257.0, 259.0, 258.0], [256.0, 260.0, 260.0]),
    ];

    for (dtype, left, right) in ties {
        let (left, right) = (tensor(&left, &[3], dtype), tensor(&right, &[3], dtype));
        assert_eq!(bools(&compare(&left, &right).unwrap()), cells.ties);
        assert_eq!(bools(&compare(&right, &left).unwrap()), cells.ties);
    }
}

/// Asserts the rank-zero and F32-promoted control cells of one half comparison.
fn common_half_rank_zero_cells_and_f32_promoted_controls(
    compare: Comparison,
    cells: &RankZeroCells,
) {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let vector = tensor(&[1.0, 2.0, round(0.1, dtype)], &[3], dtype);
        let integer = Tensor::scalar(2i32).unwrap();
        let tenth = tensor(&[0.1], &[], &F32_DTYPE);
        let double_tenth = tensor(&[0.1], &[], &F64_DTYPE);

        for (left, right) in [(&vector, &integer), (&integer, &vector)] {
            assert_eq!(bools(&compare(left, right).unwrap()), cells.integer);
        }

        for scalar in [&tenth, &double_tenth] {
            for (left, right) in [(&vector, scalar), (scalar, &vector)] {
                assert_eq!(bools(&compare(left, right).unwrap()), cells.float_scalar);
            }
        }

        let integers = Tensor::from_slice(&[1i64, 3, 0]).unwrap();
        assert_eq!(bools(&compare(&vector, &integers).unwrap()), cells.integers);
    }

    let brain = tensor(&[0.5, 1.0], &[2], &BF16_DTYPE);
    let half_scalar = tensor(&[0.5], &[], &F16_DTYPE);

    assert_eq!(
        bools(&compare(&brain, &half_scalar).unwrap()),
        cells.half_scalar
    );
    assert_eq!(
        bools(&compare(&half_scalar, &brain).unwrap()),
        cells.half_scalar
    );

    let half = tensor(&[0.5, 1.0], &[2], &F16_DTYPE);
    assert_eq!(bools(&compare(&half, &brain).unwrap()), cells.other_half);
}

/// Half equality is the IEEE comparison of the stored halves: `-0 == +0`, NaN (even one NaN
/// against itself) and opposite infinities are unequal, subnormals compare exactly, and an
/// operand rounds to its half before it compares (F16 2049 and BF16 257 are rounding ties).
#[test]
fn half_equality_ieee_values_subnormals_and_rounding_ties() {
    ieee_values_subnormals_and_rounding_ties(
        Tensor::eq,
        &IeeeCells {
            values: [1, 1, 0, 1, 0, 0, 1, 0],
            subnormals: [1, 0, 0, 1],
            ties: [1, 1, 0],
        },
    );
}

/// A rank-zero integer or float against a dimensioned half compares in that half (the scalar
/// rounds to the half), the other half format's dimensioned operand wins over a half scalar, and
/// the same-rank mixed pairs keep their F32 comparison.
#[test]
fn half_equality_common_half_rank_zero_cells_and_f32_promoted_controls() {
    common_half_rank_zero_cells_and_f32_promoted_controls(
        Tensor::eq,
        &RankZeroCells {
            integer: [0, 1, 0],
            float_scalar: [0, 0, 1],
            integers: [1, 0, 0],
            half_scalar: [1, 0],
            other_half: [1, 1],
        },
    );
}

/// Half equality is detached: tracked operands keep their bits, grads and saved generations,
/// the Bool output is not differentiable, a failed call leaves no state, and the sibling
/// comparisons still refuse a common-half pair.
#[test]
fn half_equality_is_detached_recoverable_and_leaves_siblings_unchanged() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let left = tensor(&[1.0, 2.0, 3.0], &[3], dtype)
            .requires_grad(true)
            .unwrap();
        let right = tensor(&[1.0, 0.0, 3.0], &[3], dtype);
        let alias = left.clone();
        let loss = left.square().unwrap().sum().unwrap();

        let output = left.eq(&right).unwrap();
        assert_eq!(
            output.dtype().identity(),
            train_station::BOOL_DTYPE.identity()
        );
        assert_eq!(bools(&output), [1, 0, 1]);
        assert!(output.retain_grad().is_err());
        assert!(alias.grad().is_none());

        loss.backward().unwrap();
        assert_eq!(values(&alias.grad().unwrap()), [2.0, 4.0, 6.0]);
        assert_eq!(values(&left), [1.0, 2.0, 3.0]);

        let wrong = tensor(&[1.0, 2.0, 3.0, 4.0], &[4], dtype);
        assert_eq!(left.eq(&wrong).err().unwrap().kind(), ErrorKind::Shape);
        assert_eq!(bools(&left.eq(&right).unwrap()), [1, 0, 1]);
    }
}

/// Half inequality is the exact logical inverse of half equality: `-0 != +0` is false, NaN (even
/// one NaN against itself) is unequal to everything, opposite infinities differ, subnormals compare
/// exactly, and an operand rounds to its half before it compares.
#[test]
fn half_inequality_ieee_values_subnormals_and_rounding_ties() {
    ieee_values_subnormals_and_rounding_ties(
        Tensor::ne,
        &IeeeCells {
            values: [0, 0, 1, 0, 1, 1, 0, 1],
            subnormals: [0, 1, 1, 0],
            ties: [0, 0, 1],
        },
    );
}

/// A rank-zero integer or float against a dimensioned half compares in that half (the scalar
/// rounds to the half), the other half format's dimensioned operand wins over a half scalar, and
/// the same-rank mixed pairs keep their F32 comparison.
#[test]
fn half_inequality_common_half_rank_zero_cells_and_f32_promoted_controls() {
    common_half_rank_zero_cells_and_f32_promoted_controls(
        Tensor::ne,
        &RankZeroCells {
            integer: [1, 0, 1],
            float_scalar: [1, 1, 0],
            integers: [0, 1, 1],
            half_scalar: [0, 1],
            other_half: [0, 0],
        },
    );
}

/// Half inequality is detached: tracked operands keep their bits, grads and saved generations,
/// the Bool output is not differentiable, a failed call leaves no state, and the remaining
/// ordering comparisons still refuse a common-half pair.
#[test]
fn half_inequality_is_detached_recoverable_and_leaves_siblings_unchanged() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let left = tensor(&[1.0, 2.0, 3.0], &[3], dtype)
            .requires_grad(true)
            .unwrap();
        let right = tensor(&[1.0, 0.0, 3.0], &[3], dtype);
        let alias = left.clone();
        let loss = left.square().unwrap().sum().unwrap();

        let output = left.ne(&right).unwrap();
        assert_eq!(
            output.dtype().identity(),
            train_station::BOOL_DTYPE.identity()
        );
        assert_eq!(bools(&output), [0, 1, 0]);
        assert!(output.retain_grad().is_err());
        assert!(alias.grad().is_none());

        loss.backward().unwrap();
        assert_eq!(values(&alias.grad().unwrap()), [2.0, 4.0, 6.0]);
        assert_eq!(values(&left), [1.0, 2.0, 3.0]);

        let wrong = tensor(&[1.0, 2.0, 3.0, 4.0], &[4], dtype);
        assert_eq!(left.ne(&wrong).err().unwrap().kind(), ErrorKind::Shape);
        assert_eq!(bools(&left.ne(&right).unwrap()), [0, 1, 0]);
        assert_eq!(bools(&left.eq(&right).unwrap()), [1, 0, 1]);
    }
}
