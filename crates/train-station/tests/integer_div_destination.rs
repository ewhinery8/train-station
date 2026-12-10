//! R03.03b02d: in-place `div_` on an integer or Bool target against LibTorch 2.14 (native probe
//! `r03-03b02d-probe.cpp`, 132 cells). True division always yields a float, which `canCast`
//! refuses to write into an integer or Bool tensor, so every source is refused before any
//! quotient is evaluated, and a source that does not broadcast to the target's shape reports the
//! shape first (`Int[2].div_(Float[3])` is a size mismatch, `Int[2].div_(Int[2])` the cast). The
//! target keeps its handle, dtype, shape and values. Out of place, an integer or Bool pair gives
//! `f32`, converting each operand to it (ties to even), and a zero divisor is the IEEE quotient.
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

fn ones(shape: &[usize], dtype: &Dtype) -> Tensor {
    let count: usize = shape.iter().product();
    Tensor::from_iter(std::iter::repeat_n(1_i64, count), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

fn read(tensor: &Tensor) -> Vec<i64> {
    tensor.cast(&I64_DTYPE).unwrap().to_vec::<i64>().unwrap()
}

/// 6 targets by 11 sources by dimensioned and rank zero: the 132 cells of the probe are all errors
/// of kind Dtype, and each leaves the target as it was.
#[test]
fn every_source_is_refused_and_the_target_is_unchanged() {
    for target_dtype in TARGETS {
        for source_dtype in SOURCES {
            for shape in [&[3][..], &[][..]] {
                let label = format!(
                    "target {} source {} shape {shape:?}",
                    target_dtype.name(),
                    source_dtype.name()
                );
                let mut target = ones(&[2, 3], target_dtype);
                let error = target.div_(&ones(shape, source_dtype)).expect_err(&label);

                assert_eq!(error.kind(), ErrorKind::Dtype, "{label}");
                assert_eq!(
                    target.dtype().identity(),
                    target_dtype.identity(),
                    "{label}"
                );
                assert_eq!(target.shape(), [2, 3], "{label}");
                assert_eq!(read(&target), [1; 6], "{label}");
            }
        }
    }
}

/// The probe's `timing` lines: the broadcast is inferred before the cast, so a shape that does not
/// broadcast, or that would expand the target, reports the shape whatever the source dtype, and a
/// fitting shape reports the cast.
#[test]
fn the_shape_is_reported_before_the_cast() {
    for target_dtype in [&I32_DTYPE, &BOOL_DTYPE, &U8_DTYPE] {
        for source_dtype in [target_dtype, &F32_DTYPE, &I64_DTYPE, &C64_DTYPE] {
            let label = format!("{} / {}", target_dtype.name(), source_dtype.name());
            let mut target = ones(&[2], target_dtype);
            let mismatch = target.div_(&ones(&[3], source_dtype)).expect_err(&label);
            assert_eq!(mismatch.kind(), ErrorKind::Shape, "{label} [3]");
            let expanding = target.div_(&ones(&[2, 2], source_dtype)).expect_err(&label);
            assert_eq!(expanding.kind(), ErrorKind::Shape, "{label} [2,2]");
            let fitting = target.div_(&ones(&[2], source_dtype)).expect_err(&label);
            assert_eq!(fitting.kind(), ErrorKind::Dtype, "{label} [2]");
            let single = target.div_(&ones(&[1], source_dtype)).expect_err(&label);
            assert_eq!(single.kind(), ErrorKind::Dtype, "{label} [1]");

            assert_eq!(target.shape(), [2], "{label}");
            assert_eq!(read(&target), [1, 1], "{label}");
        }
    }

    // The out-of-place call of the same invalid pair reports the shape too (probe `div(Int[2],Int[3])`).
    let error = ones(&[2], &I32_DTYPE)
        .div(&ones(&[3], &I32_DTYPE))
        .expect_err("an invalid broadcast");
    assert_eq!(error.kind(), ErrorKind::Shape);
    let error = ones(&[2], &BOOL_DTYPE)
        .div(&ones(&[3], &BOOL_DTYPE))
        .expect_err("an invalid broadcast");
    assert_eq!(error.kind(), ErrorKind::Shape);
}

/// A refused call has no effect: a clone taken before keeps its value, a later successful
/// out-of-place quotient of the same handle still works, and the refusal repeats.
#[test]
fn a_refusal_repeats_and_leaves_the_handle_usable() {
    let mut value = Tensor::from_slice(&[6_i32, 8, 10]).unwrap();
    let alias = value.clone();
    let two = Tensor::from_slice(&[2_i32, 2, 2]).unwrap();

    for _ in 0..2 {
        assert_eq!(value.div_(&two).unwrap_err().kind(), ErrorKind::Dtype);
    }

    assert_eq!(value.to_vec::<i32>().unwrap(), [6, 8, 10]);
    assert_eq!(alias.to_vec::<i32>().unwrap(), [6, 8, 10]);

    let quotient = value.div(&two).unwrap();
    assert_eq!(quotient.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(quotient.to_vec::<f32>().unwrap(), [3.0, 4.0, 5.0]);
}

/// The probe's result dtypes: every integer and Bool pair divides to `f32` (dimensioned or rank
/// zero), an integer over a float gives the float's dtype in either order.
#[test]
fn the_quotient_dtype_follows_the_default_float() {
    for left in TARGETS {
        for right in TARGETS {
            for shape in [&[3][..], &[][..]] {
                let quotient = ones(&[3], left).div(&ones(shape, right)).unwrap();
                assert_eq!(
                    quotient.dtype().identity(),
                    F32_DTYPE.identity(),
                    "{} / {} {shape:?}",
                    left.name(),
                    right.name()
                );
            }
        }

        for float in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
            let over = ones(&[3], left).div(&ones(&[3], float)).unwrap();
            let under = ones(&[3], float).div(&ones(&[3], left)).unwrap();
            assert_eq!(over.dtype().identity(), float.identity());
            assert_eq!(under.dtype().identity(), float.identity());
        }
    }
}

/// Probe lines `int zero divisor`, `long conversion`, `long min / -1, max / 1` and `bool / bool`:
/// IEEE zero divisors (no error), each operand converts to `f32` with ties to even before the
/// quotient, and `i64::MIN / -1` is an ordinary float.
#[test]
fn values_follow_the_probe() {
    let quotient = Tensor::from_slice(&[1_i32, -1, 0, 5])
        .unwrap()
        .div(&Tensor::from_slice(&[0_i32, 0, 0, 2]).unwrap())
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!(quotient[0], f32::INFINITY);
    assert_eq!(quotient[1], f32::NEG_INFINITY);
    assert!(quotient[2].is_nan());
    assert_eq!(quotient[3], 2.5);

    let wide = Tensor::from_slice(&[
        16_777_217_i64,
        9_007_199_254_740_993,
        -9_007_199_254_740_993,
    ])
    .unwrap()
    .div(&Tensor::from_slice(&[1_i64, 1, 1]).unwrap())
    .unwrap()
    .to_vec::<f32>()
    .unwrap();
    assert_eq!(wide, [16_777_216.0, 2_f32.powi(53), -(2_f32.powi(53))]);

    let extremes = Tensor::from_slice(&[i64::MIN, i64::MAX])
        .unwrap()
        .div(&Tensor::from_slice(&[-1_i64, 1]).unwrap())
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!(extremes, [9.223_372e18, 9.223_372e18]);

    let flags = Tensor::from_slice(&[1_i64, 1, 0])
        .unwrap()
        .cast(&BOOL_DTYPE)
        .unwrap()
        .div(
            &Tensor::from_slice(&[1_i64, 0, 0])
                .unwrap()
                .cast(&BOOL_DTYPE)
                .unwrap(),
        )
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!(flags[0], 1.0);
    assert_eq!(flags[1], f32::INFINITY);
    assert!(flags[2].is_nan());
}

/// Probe lines `rank9` and `empty`: a rank-nine broadcast of 72 elements and four empty shapes
/// divide to `f32` of the broadcast rank.
#[test]
fn rank_nine_and_empty_shapes_divide() {
    let quotient = ones(&[2, 1, 3, 1, 2, 1, 1, 1, 1], &I32_DTYPE)
        .div(&ones(&[1, 2, 1, 1, 2, 1, 1, 1, 3], &I32_DTYPE))
        .unwrap();
    assert_eq!(quotient.shape().len(), 9);
    assert_eq!(quotient.to_vec::<f32>().unwrap(), [1.0; 72]);

    let cases: [(&[usize], &[usize], &[usize]); 4] = [
        (&[0], &[1], &[0]),
        (&[2, 0], &[2, 1], &[2, 0]),
        (&[0, 3], &[1, 3], &[0, 3]),
        (&[], &[0, 2], &[0, 2]),
    ];

    for (left, right, expected) in cases {
        let empty = ones(left, &I32_DTYPE)
            .div(&ones(right, &I32_DTYPE))
            .unwrap();
        assert_eq!(empty.shape(), expected);
        assert_eq!(empty.dtype().identity(), F32_DTYPE.identity());
        assert!(empty.to_vec::<f32>().unwrap().is_empty());
    }
}
