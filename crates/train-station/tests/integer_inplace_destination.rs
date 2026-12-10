//! R03.03b01e: in-place `add_`, `sub_` and `mul_` on an integer or Bool target against LibTorch
//! 2.14's `canCast` rule (native probe `r03-03b01e-probe.cpp`, 396 cells): an integer target
//! accepts every integer and Bool source, narrowing wraps (two's complement) into the target, a
//! Bool target accepts only a Bool source (the logical or and and), `sub_` refuses a Bool source,
//! and a float or complex source is refused. The handle never expands, never changes dtype, and
//! keeps its value when the call fails, whether the refusal is by dtype (before any evaluation)
//! or by an invalid or expanding shape (inferred before any element is computed).
#![allow(clippy::min_ident_chars)]
use train_station::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE,
    I16_DTYPE, I32_DTYPE, I64_DTYPE, Tensor, U8_DTYPE,
};

const TARGETS: [&Dtype; 6] = [
    &I64_DTYPE,
    &I32_DTYPE,
    &I16_DTYPE,
    &I8_DTYPE,
    &U8_DTYPE,
    &BOOL_DTYPE,
];
const SOURCES: [&Dtype; 11] = [
    &I64_DTYPE,
    &I32_DTYPE,
    &I16_DTYPE,
    &I8_DTYPE,
    &U8_DTYPE,
    &BOOL_DTYPE,
    &F32_DTYPE,
    &F64_DTYPE,
    &F16_DTYPE,
    &BF16_DTYPE,
    &C64_DTYPE,
];

#[derive(Clone, Copy, Debug)]
enum Update {
    Add,
    Sub,
    Mul,
}

impl Update {
    const ALL: [Update; 3] = [Update::Add, Update::Sub, Update::Mul];

    fn apply(self, target: &mut Tensor, source: &Tensor) -> Result<(), train_station::TensorError> {
        match self {
            Update::Add => target.add_(source),
            Update::Sub => target.sub_(source),
            Update::Mul => target.mul_(source),
        }
    }

    fn expected(self, target: i128, source: i128) -> i128 {
        match self {
            Update::Add => target + source,
            Update::Sub => target - source,
            Update::Mul => target * source,
        }
    }
}

fn is_bool(dtype: &Dtype) -> bool {
    dtype.identity() == BOOL_DTYPE.identity()
}

fn is_integer(dtype: &Dtype) -> bool {
    dtype.caps().integer
}

/// Builds a tensor of `dtype` from small non-negative values the dtype holds exactly.
fn converted(values: &[i64], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

fn read(tensor: &Tensor) -> Vec<i64> {
    tensor.cast(&I64_DTYPE).unwrap().to_vec::<i64>().unwrap()
}

/// The value `wide` takes in `dtype` (a signed or unsigned two's-complement wrap).
fn wrapped(wide: i128, dtype: &Dtype) -> i64 {
    let bits = 8 * dtype.width() as u32;
    let modulus = 1_i128 << bits;
    let low = wide.rem_euclid(modulus);
    let signed = dtype.identity() != U8_DTYPE.identity();

    i64::try_from(if signed && low >= modulus / 2 {
        low - modulus
    } else {
        low
    })
    .unwrap()
}

/// 6 targets by 11 sources by 3 updates by dimensioned and rank-zero: 396 cells of the probe.
#[test]
fn the_permission_matrix_matches_libtorch_can_cast() {
    for target_dtype in TARGETS {
        for source_dtype in SOURCES {
            for is_rank_zero in [false, true] {
                for update in Update::ALL {
                    let target_values = [1, 0, 3, 4, 5, 6];
                    let target_values: Vec<i64> = if is_bool(target_dtype) {
                        vec![1, 0, 1, 1, 0, 1]
                    } else {
                        target_values.to_vec()
                    };

                    let mut target = converted(&target_values, &[2, 3], target_dtype);
                    let source_values: Vec<i64> = match (is_rank_zero, is_bool(source_dtype)) {
                        (true, true) => vec![1],
                        (true, false) => vec![2],
                        (false, true) => vec![1, 0, 1],
                        (false, false) => vec![2, 1, 3],
                    };
                    let shape: &[usize] = if is_rank_zero { &[] } else { &[3] };
                    let source = converted(&source_values, shape, source_dtype);

                    let label = format!(
                        "{update:?} target {} source {} rank zero {is_rank_zero}",
                        target_dtype.name(),
                        source_dtype.name()
                    );

                    let accepted = if is_bool(target_dtype) {
                        is_bool(source_dtype) && !matches!(update, Update::Sub)
                    } else {
                        is_integer(source_dtype)
                            || (is_bool(source_dtype) && !matches!(update, Update::Sub))
                    };

                    let outcome = update.apply(&mut target, &source);
                    assert_eq!(
                        target.dtype().identity(),
                        target_dtype.identity(),
                        "{label}"
                    );
                    assert_eq!(target.shape(), [2, 3], "{label}");

                    if !accepted {
                        assert_eq!(
                            outcome.expect_err(&label).kind(),
                            ErrorKind::Dtype,
                            "{label}"
                        );
                        assert_eq!(read(&target), target_values, "{label}: target unchanged");
                        continue;
                    }

                    outcome.expect(&label);
                    let wanted: Vec<i64> = target_values
                        .iter()
                        .enumerate()
                        .map(|(index, &value)| {
                            let other = source_values[index % source_values.len()];
                            let exact = update.expected(i128::from(value), i128::from(other));
                            if is_bool(target_dtype) {
                                i64::from(match update {
                                    Update::Add => value != 0 || other != 0,
                                    _ => value != 0 && other != 0,
                                })
                            } else {
                                wrapped(exact, target_dtype)
                            }
                        })
                        .collect();
                    assert_eq!(read(&target), wanted, "{label}");
                }
            }
        }
    }
}

/// A wider source computes in the promoted dtype and wraps once into the target, as the probe's
/// `i32 += i64`, `i8 += i16`, `u8 *= i32` and `i32 -= u8` lines.
#[test]
fn a_wider_integer_source_wraps_into_the_target() {
    let mut narrow = Tensor::from_slice(&[i32::MAX, i32::MIN]).unwrap();
    narrow
        .add_(&Tensor::from_slice(&[1_i64, -1]).unwrap())
        .unwrap();
    assert_eq!(narrow.to_vec::<i32>().unwrap(), [i32::MIN, i32::MAX]);

    let mut small = Tensor::from_slice(&[127_i8]).unwrap();
    small
        .add_(&Tensor::from_slice(&[300_i16]).unwrap())
        .unwrap();
    assert_eq!(small.to_vec::<i8>().unwrap(), [-85]);

    let mut byte = Tensor::from_slice(&[250_u8]).unwrap();
    byte.mul_(&Tensor::from_slice(&[-3_i32]).unwrap()).unwrap();
    assert_eq!(byte.to_vec::<u8>().unwrap(), [18]);

    let mut signed = Tensor::from_slice(&[-5_i32]).unwrap();
    signed
        .sub_(&Tensor::from_slice(&[250_u8]).unwrap())
        .unwrap();
    assert_eq!(signed.to_vec::<i32>().unwrap(), [-255]);

    // A rank-zero wider source: the dimensioned target keeps its dtype (ATen's result type) and
    // the sum of the two wrapped values is exact.
    let mut keep = Tensor::from_slice(&[i16::MAX, 1]).unwrap();
    keep.add_(&Tensor::scalar(i64::from(i16::MAX) * 4 + 3).unwrap())
        .unwrap();
    assert_eq!(keep.dtype().identity(), I16_DTYPE.identity());
    assert_eq!(
        keep.to_vec::<i16>().unwrap(),
        [
            wrapped(i128::from(i16::MAX) * 5 + 3, &I16_DTYPE) as i16,
            wrapped(i128::from(i16::MAX) * 4 + 4, &I16_DTYPE) as i16
        ]
    );
}

/// An invalid broadcast, an expanding source, a float source and a Bool target refusal each fail
/// before any element is computed and leave the handle, its dtype and its values unchanged.
#[test]
fn a_failed_call_leaves_the_target_unchanged() {
    let mut row = converted(&[1, 2, 3], &[1, 3], &I32_DTYPE);
    for update in Update::ALL {
        let invalid = converted(&[1, 1, 1, 1], &[4], &I32_DTYPE);
        let error = update
            .apply(&mut row, &invalid)
            .expect_err("a bad broadcast");
        assert_eq!(error.kind(), ErrorKind::Shape, "{update:?}");

        let expanding = converted(&[1, 1, 1, 1, 1, 1], &[2, 3], &I32_DTYPE);
        let error = update
            .apply(&mut row, &expanding)
            .expect_err("the target never expands");
        assert_eq!(error.kind(), ErrorKind::Shape, "{update:?}");

        let float = converted(&[1, 1, 1], &[3], &F32_DTYPE);
        let error = update
            .apply(&mut row, &float)
            .expect_err("a float into an integer");
        assert_eq!(error.kind(), ErrorKind::Dtype, "{update:?}");

        assert_eq!(row.shape(), [1, 3], "{update:?}");
        assert_eq!(row.dtype().identity(), I32_DTYPE.identity(), "{update:?}");
        assert_eq!(read(&row), [1, 2, 3], "{update:?}");
    }

    // Both refusals at once report the dtype, the first check of the call (as ATen's TensorIterator
    // computes types after shapes, the probe's `i32 += f32` and `bool += u8` refuse either way):
    // the state stays the same.
    let mut mask = converted(&[1, 0, 1], &[3], &BOOL_DTYPE);
    let wide = converted(&[1, 1, 1, 1], &[4], &U8_DTYPE);
    assert!(mask.add_(&wide).is_err());
    assert_eq!(read(&mask), [1, 0, 1]);
    assert_eq!(mask.dtype().identity(), BOOL_DTYPE.identity());
}

/// The in-place result after a successful narrowing call is a new value of the handle: a clone
/// taken before keeps the old values (snapshot), and the second call sees the first one's wrap.
#[test]
fn a_narrowing_update_is_a_snapshot_and_repeats() {
    let mut value = Tensor::from_slice(&[100_i8, -100]).unwrap();
    let before = value.clone();
    let wide = Tensor::from_slice(&[100_i64, -100]).unwrap();

    value.add_(&wide).unwrap();
    assert_eq!(value.to_vec::<i8>().unwrap(), [-56, 56]);
    assert_eq!(before.to_vec::<i8>().unwrap(), [100, -100]);

    value.add_(&wide).unwrap();
    assert_eq!(value.to_vec::<i8>().unwrap(), [44, -44]);
}

/// Error timing of a call with two refusals (probe lines `timing`): LibTorch reports the Bool
/// difference first (functional and in place), and the shape of a broadcast before the dtype rule
/// of an in-place cast and before the expansion of the target.
#[test]
fn a_call_with_two_refusals_reports_the_one_libtorch_reports() {
    let bool_pair = converted(&[1, 0], &[2], &BOOL_DTYPE);
    let bool_triple = converted(&[1, 0, 1], &[3], &BOOL_DTYPE);
    let error = bool_pair.sub(&bool_triple).expect_err("two refusals");
    assert_eq!(error.kind(), ErrorKind::Dtype, "functional Bool difference");
    let mut target = bool_pair.clone();
    let error = target.sub_(&bool_triple).expect_err("two refusals");
    assert_eq!(error.kind(), ErrorKind::Dtype, "in-place Bool difference");

    let ints = converted(&[1, 0], &[2], &I32_DTYPE);
    let other = converted(&[1, 0, 1], &[3], &I32_DTYPE);
    let error = ints.add(&other).expect_err("an invalid broadcast");
    assert_eq!(
        error.kind(),
        ErrorKind::Shape,
        "functional invalid broadcast"
    );

    // Dtype refusal beside an invalid broadcast: the shape error comes first.
    let mut target = ints.clone();
    let float = converted(&[1, 0, 1], &[3], &F32_DTYPE);
    let error = target.add_(&float).expect_err("two refusals");
    assert_eq!(
        error.kind(),
        ErrorKind::Shape,
        "float source with an invalid broadcast"
    );

    // The expansion of the target is a shape refusal too.
    let wide = converted(&[1, 0, 1, 0], &[2, 2], &I32_DTYPE);
    let error = target.add_(&wide).expect_err("the target never expands");
    assert_eq!(error.kind(), ErrorKind::Shape);
    assert_eq!(read(&target), [1, 0]);
}
