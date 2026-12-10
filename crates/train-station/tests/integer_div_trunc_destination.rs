//! R03.03b03d: integer and Bool `div_trunc` and in-place `div_trunc_` against LibTorch 2.14
//! (native probe `r03-03b03d-probe.cpp`, 252 in-place cells). An integer target follows
//! `canCast`: the quotient is computed and truncated in the promoted dtype and wraps into the
//! target, so every integer and Bool source is accepted (`i32.div_trunc_(i64)`) and a float or
//! complex source is refused; a Bool target is refused for every source (ATen has no Bool
//! truncating quotient). The shape is reported before the cast and before a zero divisor, an
//! integer zero divisor or `MIN / -1` fails at evaluation and leaves the target as it was.
#![allow(clippy::min_ident_chars)]
use train_station::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE,
    I16_DTYPE, I32_DTYPE, I64_DTYPE, Tensor, TensorError, U8_DTYPE,
};

const INTEGER_TARGETS: [&Dtype; 5] = [&I64_DTYPE, &I32_DTYPE, &I16_DTYPE, &I8_DTYPE, &U8_DTYPE];
const BOOL_AND_INTEGERS: [&Dtype; 6] = [
    &I64_DTYPE,
    &I32_DTYPE,
    &I16_DTYPE,
    &I8_DTYPE,
    &U8_DTYPE,
    &BOOL_DTYPE,
];
const FLOAT_AND_COMPLEX: [&Dtype; 5] =
    [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE, &C64_DTYPE];

fn of(values: &[i64], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

fn ones(shape: &[usize], dtype: &Dtype) -> Tensor {
    let count: usize = shape.iter().product();
    of(&vec![1; count], shape, dtype)
}

fn read(tensor: &Tensor) -> Vec<i64> {
    tensor.cast(&I64_DTYPE).unwrap().to_vec::<i64>().unwrap()
}

fn index_of(error: &TensorError) -> usize {
    assert_eq!(error.kind(), ErrorKind::Execution, "{error}");
    let text = error.to_string();
    text.rsplit("index ")
        .next()
        .and_then(|tail| tail.trim().parse().ok())
        .unwrap_or_else(|| panic!("no index in `{text}`"))
}

/// The 132 cells of the probe for the six host dtypes (the unsigned wide dtypes have no LibTorch
/// kernel): an integer target accepts every integer and Bool source and keeps its dtype, refuses
/// every float and complex source, and a Bool target refuses every source; a refusal keeps the
/// target's dtype and values.
#[test]
fn an_integer_target_follows_can_cast_and_a_bool_target_refuses_every_source() {
    for target_dtype in BOOL_AND_INTEGERS {
        let target_is_bool = target_dtype.identity() == BOOL_DTYPE.identity();
        for (source_dtype, source_is_integer) in BOOL_AND_INTEGERS
            .iter()
            .map(|dtype| (*dtype, true))
            .chain(FLOAT_AND_COMPLEX.iter().map(|dtype| (*dtype, false)))
        {
            for shape in [&[3][..], &[][..]] {
                let label = format!(
                    "target {} source {} shape {shape:?}",
                    target_dtype.name(),
                    source_dtype.name()
                );
                let mut target = ones(&[2, 3], target_dtype);
                let outcome = target.div_trunc_(&ones(shape, source_dtype));

                if source_is_integer && !target_is_bool {
                    outcome.expect(&label);
                } else {
                    assert_eq!(
                        outcome.expect_err(&label).kind(),
                        ErrorKind::Dtype,
                        "{label}"
                    );
                }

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

/// The probe's value lines: a negative quotient truncates toward zero, a wider source divides in
/// its dtype and the result wraps into the target (`i8 -128 / -1` is `-128`, `u8 200 / i8 -3` is
/// `-66` as `i16`, which wraps to 190), a Bool source divides as 0 or 1 and a rank-zero source
/// broadcasts.
#[test]
fn the_quotient_is_computed_in_the_promoted_dtype_and_wraps_into_the_target() {
    let mut wide_source = of(&[6, 8, 10], &[3], &I32_DTYPE);
    wide_source
        .div_trunc_(&of(&[2, 3, 4], &[3], &I64_DTYPE))
        .unwrap();
    assert_eq!(read(&wide_source), [3, 2, 2]);
    assert_eq!(wide_source.dtype().identity(), I32_DTYPE.identity());

    let mut negatives = of(&[7, -7, 7, -7, 0, -1, 1], &[7], &I32_DTYPE);
    negatives
        .div_trunc_(&of(&[2, 2, -2, -2, 5, 2, -2], &[7], &I64_DTYPE))
        .unwrap();
    assert_eq!(read(&negatives), [3, -3, -3, 3, 0, 0, 0]);

    let mut narrow = of(&[-128, 127], &[2], &I8_DTYPE);
    narrow.div_trunc_(&of(&[-1, -1], &[2], &I64_DTYPE)).unwrap();
    assert_eq!(read(&narrow), [-128, -127]);

    let mut unsigned = of(&[200, 7], &[2], &U8_DTYPE);
    unsigned
        .div_trunc_(&of(&[-3, -2], &[2], &I8_DTYPE))
        .unwrap();
    assert_eq!(read(&unsigned), [190, 253]);

    let mut from_bool = of(&[5, 9], &[2], &I32_DTYPE);
    from_bool
        .div_trunc_(&of(&[1, 1], &[2], &BOOL_DTYPE))
        .unwrap();
    assert_eq!(read(&from_bool), [5, 9]);

    let mut broadcast = of(&[9, -9, 10, -10], &[2, 2], &I16_DTYPE);
    broadcast.div_trunc_(&of(&[4], &[], &I64_DTYPE)).unwrap();
    assert_eq!(read(&broadcast), [2, -2, 2, -2]);
    assert_eq!(broadcast.shape(), [2, 2]);
}

/// The probe's `timing` lines: the broadcast is inferred before the cast and before the zero
/// divisor, so a source that does not broadcast or would expand the target reports the shape
/// whatever its dtype or values; a fitting shape reports the cast or the zero divisor.
#[test]
fn the_shape_is_reported_before_the_cast_and_the_zero_divisor() {
    for target_dtype in [&I32_DTYPE, &U8_DTYPE, &BOOL_DTYPE] {
        for source_dtype in [&I32_DTYPE, &I64_DTYPE, &BOOL_DTYPE, &F32_DTYPE, &C64_DTYPE] {
            let label = format!("{} / {}", target_dtype.name(), source_dtype.name());
            let mut target = ones(&[2], target_dtype);
            let mismatch = target
                .div_trunc_(&ones(&[3], source_dtype))
                .expect_err(&label);
            assert_eq!(mismatch.kind(), ErrorKind::Shape, "{label} [3]");

            let expanding = target
                .div_trunc_(&ones(&[2, 2], source_dtype))
                .expect_err(&label);
            assert_eq!(expanding.kind(), ErrorKind::Shape, "{label} [2,2]");

            assert_eq!(read(&target), [1, 1], "{label}");
        }
    }

    let mut zero_expanding = ones(&[2], &I32_DTYPE);
    let zeros = of(&[0; 4], &[2, 2], &I32_DTYPE);
    assert_eq!(
        zero_expanding.div_trunc_(&zeros).unwrap_err().kind(),
        ErrorKind::Shape
    );

    let wide_zeros = of(&[0; 4], &[2, 2], &I64_DTYPE);
    assert_eq!(
        zero_expanding.div_trunc_(&wide_zeros).unwrap_err().kind(),
        ErrorKind::Shape
    );

    let mut fitting = ones(&[2], &I32_DTYPE);
    let refused = fitting.div_trunc_(&ones(&[2], &F32_DTYPE)).unwrap_err();
    assert_eq!(refused.kind(), ErrorKind::Dtype);

    let mut matrix = ones(&[2, 2], &I32_DTYPE);
    let by_zero = matrix
        .div_trunc_(&of(&[0, 0], &[2], &I32_DTYPE))
        .unwrap_err();
    assert_eq!(index_of(&by_zero), 0);

    // Out of place, an invalid pair reports the shape, also for two Bools (which have no
    // quotient at all) and for a Bool beside an integer.
    for dtype in [&I32_DTYPE, &BOOL_DTYPE] {
        let error = ones(&[2], dtype)
            .div_trunc(&ones(&[3], dtype))
            .expect_err("a mismatch");
        assert_eq!(error.kind(), ErrorKind::Shape, "{}", dtype.name());
    }

    let error = ones(&[2], &BOOL_DTYPE)
        .div_trunc(&ones(&[2], &BOOL_DTYPE))
        .err();
    assert_eq!(error.expect("no Bool quotient").kind(), ErrorKind::Dtype);
}

/// An integer zero divisor and `MIN / -1` fail at evaluation with the lowest logical index; the
/// in-place target keeps its handle, dtype and values (LibTorch has already written the earlier
/// elements, `[6, 8, 10] / [2, 0, 2]` leaves `[3, 8, 10]`: the snapshot guarantee is kept), the
/// error repeats and the handle stays usable.
#[test]
fn a_failed_in_place_quotient_leaves_the_target_unchanged() {
    for divisor_dtype in [&I32_DTYPE, &I64_DTYPE, &I8_DTYPE] {
        let mut target = of(&[6, 8, 10, 12], &[4], &I32_DTYPE);
        let alias = target.clone();
        let divisor = of(&[2, 0, 2, 0], &[4], divisor_dtype);

        for _ in 0..2 {
            let error = target.div_trunc_(&divisor).unwrap_err();
            assert_eq!(index_of(&error), 1, "{}", divisor_dtype.name());
            assert_eq!(read(&target), [6, 8, 10, 12]);
            assert_eq!(read(&alias), [6, 8, 10, 12]);
        }

        target
            .div_trunc_(&of(&[2, 2, 2, 2], &[4], divisor_dtype))
            .unwrap();
        assert_eq!(read(&target), [3, 4, 5, 6]);
        assert_eq!(read(&alias), [6, 8, 10, 12]);
    }

    let mut minimum = of(&[i64::from(i32::MIN), 5], &[2], &I32_DTYPE);
    let error = minimum
        .div_trunc_(&of(&[-1, 1], &[2], &I32_DTYPE))
        .unwrap_err();
    assert_eq!(index_of(&error), 0);
    assert_eq!(read(&minimum), [i64::from(i32::MIN), 5]);

    // The same quotient in a wider source dtype fits and wraps back to the minimum.
    minimum.div_trunc_(&of(&[-1, 1], &[2], &I64_DTYPE)).unwrap();
    assert_eq!(read(&minimum), [i64::from(i32::MIN), 5]);
}

/// The probe's out-of-place result dtypes: a pair of integers promotes by the catalog (`u8` with
/// `i8` is `i16`), a Bool beside an integer takes the integer, two Bools have no quotient, and an
/// integer or Bool beside a float gives the float's dtype in either order.
#[test]
fn the_result_dtype_follows_the_promotion_table() {
    for left in INTEGER_TARGETS {
        for right in INTEGER_TARGETS {
            let quotient = ones(&[3], left).div_trunc(&ones(&[3], right)).unwrap();

            // The wider dtype wins; an unsigned byte beside a signed byte needs 16 bits.
            let position = |dtype: &Dtype| {
                INTEGER_TARGETS
                    .iter()
                    .position(|candidate| candidate.identity() == dtype.identity())
                    .unwrap()
            };

            let mixed_bytes = [position(left), position(right)] == [3, 4]
                || [position(left), position(right)] == [4, 3];
            let expected = if mixed_bytes {
                I16_DTYPE.identity()
            } else {
                INTEGER_TARGETS[position(left).min(position(right))].identity()
            };
            assert_eq!(
                quotient.dtype().identity(),
                expected,
                "{} / {}",
                left.name(),
                right.name()
            );
        }

        // D7 (workspace divergence, unchanged): a Bool beside an `i8` promotes to `i16` here and
        // stays `i8` in LibTorch.
        let expected = if left.identity() == I8_DTYPE.identity() {
            I16_DTYPE.identity()
        } else {
            left.identity()
        };

        let with_bool = ones(&[3], left)
            .div_trunc(&ones(&[3], &BOOL_DTYPE))
            .unwrap();
        assert_eq!(
            with_bool.dtype().identity(),
            expected,
            "{} / bool",
            left.name()
        );

        let bool_over = ones(&[3], &BOOL_DTYPE)
            .div_trunc(&ones(&[3], left))
            .unwrap();
        assert_eq!(
            bool_over.dtype().identity(),
            expected,
            "bool / {}",
            left.name()
        );
    }

    for integer in BOOL_AND_INTEGERS {
        for float in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
            let over = ones(&[3], integer).div_trunc(&ones(&[3], float)).unwrap();
            let under = ones(&[3], float).div_trunc(&ones(&[3], integer)).unwrap();
            assert_eq!(over.dtype().identity(), float.identity());
            assert_eq!(under.dtype().identity(), float.identity());
        }
    }
}

/// The probe's value lines: truncation toward zero for every sign pair, an exact 64-bit quotient
/// (no float intermediate), an integer over a float truncating in the float, rank nine and the
/// four empty shapes (an empty divisor needs no nonzero element).
#[test]
fn values_shapes_and_empty_results_match_the_probe() {
    let negatives = of(&[7, -7, 7, -7, 0, -1, 1], &[7], &I32_DTYPE)
        .div_trunc(&of(&[2, 2, -2, -2, 5, 2, -2], &[7], &I32_DTYPE))
        .unwrap();
    assert_eq!(read(&negatives), [3, -3, -3, 3, 0, 0, 0]);

    let minimum = of(&[-128, 127, -127, 100], &[4], &I8_DTYPE)
        .div_trunc(&of(&[3, -3, -1, 7], &[4], &I8_DTYPE))
        .unwrap();
    assert_eq!(read(&minimum), [-42, -42, 127, 14]);

    let exact = of(
        &[9_007_199_254_740_993, -9_007_199_254_740_993, 16_777_217],
        &[3],
        &I64_DTYPE,
    )
    .div_trunc(&of(&[2, 2, 1], &[3], &I64_DTYPE))
    .unwrap();
    assert_eq!(
        read(&exact),
        [4_503_599_627_370_496, -4_503_599_627_370_496, 16_777_217]
    );

    let float = of(&[7, -7], &[2], &I32_DTYPE)
        .div_trunc(&Tensor::from_slice(&[2.0_f32, 2.0]).unwrap())
        .unwrap();
    assert_eq!(float.to_vec::<f32>().unwrap(), [3.0, -3.0]);

    let infinite = of(&[1, -1, 0], &[3], &I32_DTYPE)
        .div_trunc(&Tensor::from_slice(&[0.0_f32; 3]).unwrap())
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!(
        (infinite[0], infinite[1]),
        (f32::INFINITY, f32::NEG_INFINITY)
    );
    assert!(infinite[2].is_nan());

    let rank9 = ones(&[2, 1, 3, 1, 2, 1, 1, 1, 1], &I32_DTYPE)
        .div_trunc(&ones(&[1, 2, 1, 1, 2, 1, 1, 1, 3], &I32_DTYPE))
        .unwrap();
    assert_eq!((rank9.rank(), rank9.numel()), (9, 72));
    assert_eq!(rank9.dtype().identity(), I32_DTYPE.identity());

    let empty_shapes: [(&[usize], &[usize], usize); 4] = [
        (&[0], &[1], 1),
        (&[2, 0], &[2, 1], 2),
        (&[0, 3], &[1, 3], 2),
        (&[], &[0, 2], 2),
    ];
    for (left, right, rank) in empty_shapes {
        let quotient = ones(left, &I32_DTYPE)
            .div_trunc(&ones(right, &I32_DTYPE))
            .unwrap();
        assert_eq!(
            (quotient.rank(), quotient.numel()),
            (rank, 0),
            "{left:?} / {right:?}"
        );
        assert!(quotient.to_vec::<i32>().unwrap().is_empty());
    }

    let mut empty = ones(&[0], &I32_DTYPE);
    empty.div_trunc_(&of(&[], &[0], &I64_DTYPE)).unwrap();
    assert_eq!(empty.numel(), 0);
}
