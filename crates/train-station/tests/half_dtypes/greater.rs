//! Half greater-than and greater-or-equal: IEEE values, rank-zero cells and detached Bool results.

use train_station::{BF16_DTYPE, ErrorKind, F16_DTYPE, F32_DTYPE, F64_DTYPE, Tensor, TensorError};

use crate::support::{bools, half_bits, round, tensor, values};

/// The ordering comparison under test, called as `Tensor::gt` or `Tensor::ge`.
type Comparison = fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>;

/// The Bool cells of one comparison with the operands in the given order and swapped.
struct Orders<const CELLS: usize> {
    forward: [u8; CELLS],
    reverse: [u8; CELLS],
}

impl<const CELLS: usize> Orders<CELLS> {
    const fn new(forward: [u8; CELLS], reverse: [u8; CELLS]) -> Self {
        Self { forward, reverse }
    }
}

/// The Bool cells one comparison gives on the shared IEEE operand sets.
struct IeeeCells {
    values: Orders<8>,
    subnormals: Orders<4>,
    ties: Orders<3>,
}

/// The Bool cells one comparison gives on the shared rank-zero operand sets; `other_half` is the
/// F16 pair on the left against the BF16 pair.
struct RankZeroCells {
    integer: Orders<3>,
    float_scalar: Orders<3>,
    integers: Orders<3>,
    half_scalar: Orders<2>,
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
                f32::NEG_INFINITY,
                f32::INFINITY,
                1.0,
                f32::NAN,
                -1.0,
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
                f32::NEG_INFINITY,
                f32::NAN,
                1.0,
                -0.5,
            ],
            &[8],
            dtype,
        );

        assert_eq!(
            bools(&compare(&left, &right).unwrap()),
            cells.values.forward
        );
        assert_eq!(
            bools(&compare(&right, &left).unwrap()),
            cells.values.reverse
        );

        let smallest = half_bits(&[1, 0, 1, 2], dtype);
        let other = half_bits(&[2, 1, 1, 1], dtype);
        assert_eq!(
            bools(&compare(&smallest, &other).unwrap()),
            cells.subnormals.forward
        );
        assert_eq!(
            bools(&compare(&other, &smallest).unwrap()),
            cells.subnormals.reverse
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
        assert_eq!(bools(&compare(&left, &right).unwrap()), cells.ties.forward);
        assert_eq!(bools(&compare(&right, &left).unwrap()), cells.ties.reverse);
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

        assert_eq!(
            bools(&compare(&vector, &integer).unwrap()),
            cells.integer.forward
        );
        assert_eq!(
            bools(&compare(&integer, &vector).unwrap()),
            cells.integer.reverse
        );

        for scalar in [&tenth, &double_tenth] {
            assert_eq!(
                bools(&compare(&vector, scalar).unwrap()),
                cells.float_scalar.forward
            );
            assert_eq!(
                bools(&compare(scalar, &vector).unwrap()),
                cells.float_scalar.reverse
            );
        }

        let integers = Tensor::from_slice(&[1i64, 3, 0]).unwrap();
        assert_eq!(
            bools(&compare(&vector, &integers).unwrap()),
            cells.integers.forward
        );
        assert_eq!(
            bools(&compare(&integers, &vector).unwrap()),
            cells.integers.reverse
        );
    }

    let brain = tensor(&[0.5, 1.0], &[2], &BF16_DTYPE);
    let half_scalar = tensor(&[0.5], &[], &F16_DTYPE);

    assert_eq!(
        bools(&compare(&brain, &half_scalar).unwrap()),
        cells.half_scalar.forward
    );
    assert_eq!(
        bools(&compare(&half_scalar, &brain).unwrap()),
        cells.half_scalar.reverse
    );

    let half = tensor(&[0.25, 2.0], &[2], &F16_DTYPE);
    assert_eq!(bools(&compare(&half, &brain).unwrap()), cells.other_half);
}

/// Half greater-than is ordered on the exact IEEE values: `+0 > -0` is false in both orders, any
/// NaN operand gives false in both operand orders, opposite infinities order, subnormals order by
/// their bits, and an operand rounds to its half before it compares.
#[test]
fn half_greater_than_ieee_values_subnormals_and_rounding_ties() {
    ieee_values_subnormals_and_rounding_ties(
        Tensor::gt,
        &IeeeCells {
            values: Orders::new([0, 0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0, 1]),
            subnormals: Orders::new([0, 0, 0, 1], [1, 1, 0, 0]),
            // 2049 and 2051 (257 and 259) round onto the right operand, so they are equal and not
            // `>`; 2050 (258) is exact and below, so only the reverse order holds there.
            ties: Orders::new([0, 0, 0], [0, 0, 1]),
        },
    );
}

/// A rank-zero integer or float against a dimensioned half compares in that half (the scalar
/// rounds to the half) with the operand order kept, the other half format's dimensioned operand
/// wins over a half scalar, and the same-rank mixed pairs keep their F32 comparison.
#[test]
fn half_greater_than_common_half_rank_zero_cells_and_f32_promoted_controls() {
    common_half_rank_zero_cells_and_f32_promoted_controls(
        Tensor::gt,
        &RankZeroCells {
            integer: Orders::new([0, 0, 0], [1, 0, 1]),
            float_scalar: Orders::new([1, 1, 0], [0, 0, 0]),
            integers: Orders::new([0, 0, 1], [0, 1, 0]),
            half_scalar: Orders::new([0, 1], [0, 0]),
            other_half: [0, 1],
        },
    );
}

/// Half greater-than is detached: tracked operands keep their bits, grads and saved generations,
/// the Bool output is not differentiable, a failed call leaves no state.
#[test]
fn half_greater_than_is_detached_recoverable_and_leaves_siblings_unchanged() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let left = tensor(&[1.0, 2.0, 3.0], &[3], dtype)
            .requires_grad(true)
            .unwrap();
        let right = tensor(&[2.0, 2.0, 1.0], &[3], dtype);
        let alias = left.clone();
        let loss = left.square().unwrap().sum().unwrap();

        let output = left.gt(&right).unwrap();
        assert_eq!(
            output.dtype().identity(),
            train_station::BOOL_DTYPE.identity()
        );
        assert_eq!(bools(&output), [0, 0, 1]);
        assert!(output.retain_grad().is_err());
        assert!(alias.grad().is_none());

        loss.backward().unwrap();
        assert_eq!(values(&alias.grad().unwrap()), [2.0, 4.0, 6.0]);
        assert_eq!(values(&left), [1.0, 2.0, 3.0]);

        let wrong = tensor(&[1.0, 2.0, 3.0, 4.0], &[4], dtype);
        assert_eq!(left.gt(&wrong).err().unwrap().kind(), ErrorKind::Shape);
        assert_eq!(bools(&left.gt(&right).unwrap()), [0, 0, 1]);
        assert_eq!(bools(&right.gt(&left).unwrap()), [1, 0, 0]);
        assert_eq!(bools(&left.eq(&right).unwrap()), [0, 1, 0]);
        assert_eq!(bools(&left.ne(&right).unwrap()), [1, 0, 1]);
        assert_eq!(bools(&left.lt(&right).unwrap()), [1, 0, 0]);
        assert_eq!(bools(&left.le(&right).unwrap()), [1, 1, 0]);
    }
}

/// Half greater-or-equal is ordered on the exact IEEE values: `+0 >= -0` is true in both orders,
/// any NaN operand gives false in both operand orders, opposite infinities order, subnormals order
/// by their bits, and an operand rounds to its half before it compares.
#[test]
fn half_greater_equal_ieee_values_subnormals_and_rounding_ties() {
    ieee_values_subnormals_and_rounding_ties(
        Tensor::ge,
        &IeeeCells {
            values: Orders::new([1, 1, 0, 0, 1, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0, 1]),
            subnormals: Orders::new([0, 0, 1, 1], [1, 1, 1, 0]),
            // 2049 and 2051 (257 and 259) round onto the right operand, so they are equal and `>=`
            // holds in both orders; 2050 (258) is exact and below, so only the reverse order holds.
            ties: Orders::new([1, 1, 0], [1, 1, 1]),
        },
    );
}

/// A rank-zero integer or float against a dimensioned half compares in that half (the scalar
/// rounds to the half) with the operand order kept, the other half format's dimensioned operand
/// wins over a half scalar, and the same-rank mixed pairs keep their F32 comparison.
#[test]
fn half_greater_equal_common_half_rank_zero_cells_and_f32_promoted_controls() {
    common_half_rank_zero_cells_and_f32_promoted_controls(
        Tensor::ge,
        &RankZeroCells {
            integer: Orders::new([0, 1, 0], [1, 1, 1]),
            // The scalar rounds to the half, so the third element is equal and `>=` holds.
            float_scalar: Orders::new([1, 1, 1], [0, 0, 1]),
            integers: Orders::new([1, 0, 1], [1, 1, 0]),
            half_scalar: Orders::new([1, 1], [1, 0]),
            other_half: [0, 1],
        },
    );
}

/// Half greater-or-equal is detached: tracked operands keep their bits, grads and saved
/// generations, the Bool output is not differentiable, and a failed call leaves no state.
#[test]
fn half_greater_equal_is_detached_recoverable_and_leaves_siblings_unchanged() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let left = tensor(&[1.0, 2.0, 3.0], &[3], dtype)
            .requires_grad(true)
            .unwrap();
        let right = tensor(&[2.0, 2.0, 1.0], &[3], dtype);
        let alias = left.clone();
        let loss = left.square().unwrap().sum().unwrap();

        let output = left.ge(&right).unwrap();
        assert_eq!(
            output.dtype().identity(),
            train_station::BOOL_DTYPE.identity()
        );
        assert_eq!(bools(&output), [0, 1, 1]);
        assert!(output.retain_grad().is_err());
        assert!(alias.grad().is_none());

        loss.backward().unwrap();
        assert_eq!(values(&alias.grad().unwrap()), [2.0, 4.0, 6.0]);
        assert_eq!(values(&left), [1.0, 2.0, 3.0]);

        let wrong = tensor(&[1.0, 2.0, 3.0, 4.0], &[4], dtype);
        assert_eq!(left.ge(&wrong).err().unwrap().kind(), ErrorKind::Shape);
        assert_eq!(bools(&left.ge(&right).unwrap()), [0, 1, 1]);
        assert_eq!(bools(&right.ge(&left).unwrap()), [1, 1, 0]);
        assert_eq!(bools(&left.eq(&right).unwrap()), [0, 1, 0]);
        assert_eq!(bools(&left.ne(&right).unwrap()), [1, 0, 1]);
        assert_eq!(bools(&left.lt(&right).unwrap()), [1, 0, 0]);
        assert_eq!(bools(&left.le(&right).unwrap()), [1, 1, 0]);
        assert_eq!(bools(&left.gt(&right).unwrap()), [0, 0, 1]);
    }
}
