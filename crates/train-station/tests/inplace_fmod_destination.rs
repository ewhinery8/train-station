//! R03.03b04f01b02a: in-place `fmod_` on a real float target (F32, F64, F16 and BF16) against
//! LibTorch 2.14's `canCast` rule (native probe `r03-03b04b-probe.cpp`, the rule b04b recorded
//! for `remainder_`): the truncating remainder is computed in the promoted dtype and rounds once
//! into the target, so a wider real float, another half or any integer or Bool source is accepted
//! and a complex source is refused. The handle never expands, never changes dtype, keeps its
//! value when the call fails and rebinds to a snapshot. Integer, Bool and complex targets are
//! asserted in `integer_fmod_destination` (R03.03b04f02b).
#![allow(clippy::min_ident_chars)]
use train_station::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, C128_DTYPE, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, Tensor, U8_DTYPE, no_grad,
};

const TARGETS: [&Dtype; 4] = [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE];
const SOURCES: [&Dtype; 12] = [
    &F32_DTYPE,
    &F64_DTYPE,
    &F16_DTYPE,
    &BF16_DTYPE,
    &C64_DTYPE,
    &C128_DTYPE,
    &I64_DTYPE,
    &I32_DTYPE,
    &I16_DTYPE,
    &I8_DTYPE,
    &U8_DTYPE,
    &BOOL_DTYPE,
];

fn converted(values: &[f64], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

fn read(tensor: &Tensor) -> Vec<f64> {
    tensor.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap()
}

/// `value` rounded to `dtype` (ties to even), read back as an `f64`.
fn rounded(value: f64, dtype: &Dtype) -> f64 {
    read(&converted(&[value], &[1], dtype))[0]
}

fn same(actual: &[f64], wanted: &[f64]) -> bool {
    actual.len() == wanted.len()
        && actual.iter().zip(wanted).all(|(left, right)| {
            left.to_bits() == right.to_bits() || (left.is_nan() && right.is_nan())
        })
}

/// The 12 sources by 4 targets by dimensioned and rank-zero matrix of the probe (96 cells):
/// complex is refused, every other source is accepted and gives the truncating remainder, which
/// rounds into the target. The operands are exact in every dtype and the remainder is exact in
/// the promoted dtype, so the host `%` is the oracle; the negative targets check the sign of the
/// dividend.
#[test]
fn the_permission_matrix_matches_libtorch_can_cast() {
    for target_dtype in TARGETS {
        for source_dtype in SOURCES {
            for is_rank_zero in [false, true] {
                let target_values = [7.0, -7.0, 9.0, -10.0, 11.0, -13.0];
                let mut target = converted(&target_values, &[2, 3], target_dtype);
                // Bool holds only 0 and 1 under the exact cast; 1 keeps the divisor nonzero.
                let is_bool = source_dtype.identity() == BOOL_DTYPE.identity();
                let source = match (is_rank_zero, is_bool) {
                    (true, false) => converted(&[2.0], &[], source_dtype),
                    (true, true) => converted(&[1.0], &[], source_dtype),
                    (false, false) => converted(&[2.0, 3.0, 4.0], &[3], source_dtype),
                    (false, true) => converted(&[1.0, 1.0, 1.0], &[3], source_dtype),
                };
                let label = format!(
                    "target {} source {} rank zero {is_rank_zero}",
                    target_dtype.name(),
                    source_dtype.name()
                );
                let source_values = read(&source);
                let outcome = target.fmod_(&source);

                assert_eq!(
                    target.dtype().identity(),
                    target_dtype.identity(),
                    "{label}"
                );

                if source_dtype.caps().complex {
                    assert_eq!(
                        outcome.expect_err(&label).kind(),
                        ErrorKind::Dtype,
                        "{label}"
                    );
                    assert_eq!(read(&target), target_values, "{label}: target unchanged");
                    continue;
                }

                outcome.expect(&label);

                let wanted: Vec<f64> = target_values
                    .iter()
                    .enumerate()
                    .map(|(index, &value)| {
                        rounded(
                            value % source_values[index % source_values.len()],
                            target_dtype,
                        )
                    })
                    .collect();
                assert_eq!(read(&target), wanted, "{label}");
            }
        }
    }
}

/// The remainder takes the sign of the dividend, whatever the sign of the divisor, in every real
/// float target and with a wider divisor (the probe's 7, -7 over 3, -3).
#[test]
fn the_result_takes_the_sign_of_the_dividend() {
    for target_dtype in TARGETS {
        for source_dtype in [target_dtype, &F64_DTYPE, &F32_DTYPE] {
            let mut target = converted(&[7.0, -7.0, 7.0, -7.0], &[4], target_dtype);

            target
                .fmod_(&converted(&[3.0, 3.0, -3.0, -3.0], &[4], source_dtype))
                .unwrap();

            assert_eq!(
                read(&target),
                [1.0, -1.0, 1.0, -1.0],
                "{} by {}",
                target_dtype.name(),
                source_dtype.name()
            );
        }
    }
}

/// The remainder is computed in F64 before the one rounding into the F32 target:
/// `3 fmod (1 + 2^-30)` is `1 - 2^-29`, which rounds to `1`, and the negative dividend gives `-1`;
/// an F64 divisor narrowed to F32 first (`1 + 2^-30` rounds to `1`) would give `0` for both.
#[test]
fn an_f64_divisor_computes_in_f64_before_it_rounds_into_an_f32_target() {
    let divisor = 1.0_f64 + 2.0_f64.powi(-30);
    let mut target = Tensor::from_slice(&[3.0_f32, -3.0]).unwrap();

    target
        .fmod_(&Tensor::from_slice(&[divisor, divisor]).unwrap())
        .unwrap();

    assert_eq!(target.to_vec::<f32>().unwrap(), [1.0, -1.0]);
}

/// The IEEE classes of the truncating remainder through a widening update, against the host
/// `%` of the promoted dtype rounded once into the target: zero divisors and infinite dividends
/// give NaN, an infinite divisor returns the dividend, an exact multiple keeps the dividend's
/// zero sign, a NaN operand propagates, subnormal and near-overflow dividends survive the F64
/// computation and a rounding tie goes to even.
#[test]
fn the_ieee_classes_agree_with_the_promoted_remainder() {
    let tiny = f64::from(f32::MIN_POSITIVE) / 4.0; // an F32 subnormal
    let dividends = [
        1.0,
        -1.0,
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        5.0,
        -6.0,
        tiny,
        -tiny,
        f64::from(f32::MAX),
        -f64::from(f32::MAX),
        100.0,
        16_777_217.0,
    ];
    let divisors = [
        0.0,
        -0.0,
        0.0,
        1.0,
        3.0,
        3.0,
        2.0,
        f64::INFINITY,
        3.0,
        tiny / 2.0,
        0.3,
        0.5,
        0.7,
        0.3,
        2.0,
    ];

    for target_dtype in TARGETS {
        let target_values: Vec<f64> = dividends
            .iter()
            .map(|&value| rounded(value, target_dtype))
            .collect();
        for source_dtype in [&F32_DTYPE, &F64_DTYPE] {
            let mut target = converted(&target_values, &[dividends.len()], target_dtype);
            let source = converted(&divisors, &[divisors.len()], source_dtype);
            let source_values = read(&source);

            target.fmod_(&source).unwrap();
            let wanted: Vec<f64> = target_values
                .iter()
                .zip(&source_values)
                .map(|(&left, &right)| rounded(left % right, target_dtype))
                .collect();
            let label = format!("{} by {}", target_dtype.name(), source_dtype.name());

            assert!(
                same(&read(&target), &wanted),
                "{label}: {:?}",
                read(&target)
            );

            // The classes the oracle is not allowed to skip.
            let actual = read(&target);
            assert!(
                actual[0].is_nan() && actual[1].is_nan() && actual[2].is_nan(),
                "{label}"
            );
            assert!(
                actual[4].is_nan() && actual[5].is_nan() && actual[6].is_nan(),
                "{label}"
            );
            assert_eq!(
                actual[3].to_bits(),
                (-0.0_f64).to_bits(),
                "{label}: -0 by 1"
            );
            assert_eq!(actual[7], 5.0, "{label}: an infinite divisor");
        }
    }
}

/// A rounding tie of the F64 remainder goes to even in the F32 target: `4 fmod (3 - 2^-24)` is
/// `1 + 2^-24`, halfway between `1` and `1 + 2^-23` (rounds to `1`), and `4 fmod (3 - 3 * 2^-24)`
/// is `1 + 3 * 2^-24`, halfway between `1 + 2^-23` and `1 + 2^-22` (rounds to `1 + 2^-22`).
#[test]
fn a_rounding_tie_of_the_wide_remainder_goes_to_even() {
    let mut target = Tensor::from_slice(&[4.0_f32, 4.0]).unwrap();
    let divisors = [3.0_f64 - 2.0_f64.powi(-24), 3.0 - 3.0 * 2.0_f64.powi(-24)];

    target
        .fmod_(&Tensor::from_slice(&divisors).unwrap())
        .unwrap();

    assert_eq!(
        target.to_vec::<f32>().unwrap(),
        [1.0, 1.0 + 2.0_f32.powi(-22)]
    );
}

/// A near-overflow quotient: the largest finite value of each target by a tiny F64 divisor stays
/// finite (the remainder is smaller than the divisor) and an F16 or BF16 dividend above the
/// divisor's range reduces exactly.
#[test]
fn overflow_class_dividends_reduce_exactly() {
    let mut single = Tensor::from_slice(&[f32::MAX, -f32::MAX]).unwrap();

    single
        .fmod_(&Tensor::from_slice(&[0.5_f64, 0.5]).unwrap())
        .unwrap();

    let bits: Vec<u32> = single
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(bits, [0.0_f32.to_bits(), (-0.0_f32).to_bits()]);

    for (dtype, extreme) in [(&F16_DTYPE, 65_504.0), (&BF16_DTYPE, 3.0e38)] {
        let mut half = converted(&[extreme, -extreme], &[2], dtype);
        let largest = read(&half)[0];
        assert!(largest.is_finite());
        let divisor = converted(&[1000.0, 1000.0], &[2], &F32_DTYPE);

        half.fmod_(&divisor).unwrap();

        assert!(same(
            &read(&half),
            &[
                rounded(largest % 1000.0, dtype),
                rounded(-largest % 1000.0, dtype)
            ]
        ));
    }
}

/// An alias made before the update keeps the previous snapshot; the divisor is untouched.
#[test]
fn an_alias_keeps_the_previous_snapshot() {
    for target_dtype in TARGETS {
        let mut target = converted(&[7.5, -7.5], &[2], target_dtype);
        let alias = target.clone();
        let divisor = converted(&[2.0, 2.0], &[2], &F64_DTYPE);

        target.fmod_(&divisor).unwrap();

        assert_eq!(read(&target), [1.5, -1.5], "{}", target_dtype.name());
        assert_eq!(read(&alias), [7.5, -7.5], "{}", target_dtype.name());
        assert_eq!(read(&divisor), [2.0, 2.0]);
    }
}

/// The handle never expands: a larger broadcast shape or a higher rank is a shape error and the
/// target keeps its value, for every real float target and a same-dtype or wider divisor.
#[test]
fn the_destination_never_expands() {
    for target_dtype in TARGETS {
        for source_dtype in [target_dtype, &F64_DTYPE] {
            let cases: [(&[usize], &[usize]); 3] =
                [(&[1, 3], &[2, 3]), (&[3], &[2, 3]), (&[], &[1])];
            for (target_shape, source_shape) in cases {
                let count: usize = target_shape.iter().product();
                let target_values = vec![5.0; count];
                let mut target = converted(&target_values, target_shape, target_dtype);
                let source_count: usize = source_shape.iter().product();
                let source = converted(&vec![2.0; source_count], source_shape, source_dtype);

                let error = target
                    .fmod_(&source)
                    .expect_err("an expanding in-place update");

                assert_eq!(error.kind(), ErrorKind::Shape, "{target_shape:?}");
                assert_eq!(target.shape(), target_shape);
                assert_eq!(read(&target), target_values);
            }
        }
    }
}

/// A divisor that broadcasts into the handle is accepted (scalar, row, heap rank nine), an empty
/// target stays empty, and a shape that does not broadcast reports the shape before a refused
/// complex dtype; every failure leaves the value as it was.
#[test]
fn broadcast_empty_and_invalid_shapes_follow_the_probe() {
    for target_dtype in TARGETS {
        let mut row = converted(&[7.0, -7.0, 9.0, -9.0, 5.0, -5.0], &[2, 3], target_dtype);
        row.fmod_(&converted(&[2.0, 4.0, 3.0], &[3], &F64_DTYPE))
            .unwrap();
        assert_eq!(read(&row), [1.0, -3.0, 0.0, -1.0, 1.0, -2.0]);

        let shape = [2, 1, 3, 1, 2, 1, 1, 1, 1];
        let count: usize = shape.iter().product();
        let values: Vec<f64> = (0..count).map(|index| index as f64 - 5.5).collect();
        let mut deep = converted(&values, &shape, target_dtype);
        let divisor_shape = [1, 1, 1, 1, 2, 1, 1, 1, 1];
        deep.fmod_(&converted(&[2.0, -4.0], &divisor_shape, &F32_DTYPE))
            .unwrap();

        let wanted: Vec<f64> = values
            .iter()
            .enumerate()
            .map(|(index, &value)| rounded(value % [2.0, -4.0][index % 2], target_dtype))
            .collect();
        assert_eq!(deep.shape(), shape);
        assert!(same(&read(&deep), &wanted), "{}", target_dtype.name());

        let mut empty = converted(&[], &[0, 3], target_dtype);
        empty
            .fmod_(&converted(&[2.0, 3.0, 4.0], &[3], &F64_DTYPE))
            .unwrap();
        assert_eq!(empty.shape(), [0, 3]);

        let mut target = converted(&[1.0, 2.0], &[2], target_dtype);
        let invalid = converted(&[1.0, 1.0, 1.0], &[3], &C64_DTYPE);
        assert_eq!(
            target.fmod_(&invalid).expect_err("invalid shape").kind(),
            ErrorKind::Shape
        );
        let complex = converted(&[1.0, 1.0], &[2], &C64_DTYPE);
        assert_eq!(
            target.fmod_(&complex).expect_err("complex").kind(),
            ErrorKind::Dtype
        );
        assert_eq!(read(&target), [1.0, 2.0]);

        // Recovery: the same handle takes a valid update after the failures.
        target
            .fmod_(&converted(&[1.0, 2.0], &[2], &F64_DTYPE))
            .unwrap();
        assert_eq!(read(&target), [0.0, 0.0]);
    }
}

/// A view handle rebinds to the new value and the base keeps its old one (LibTorch writes
/// through; the snapshot ownership guarantee is preserved and recorded as a difference).
#[test]
fn a_view_rebinds_and_the_base_keeps_its_value() {
    for target_dtype in TARGETS {
        let base = converted(&[10.0, 20.0, 30.0, 40.0], &[2, 2], target_dtype);
        let mut view = base.transpose(0, 1).unwrap();
        let source = converted(&[3.0, 3.0, 3.0, 3.0], &[2, 2], &F64_DTYPE);

        view.fmod_(&source).unwrap();

        assert_eq!(
            read(&base),
            [10.0, 20.0, 30.0, 40.0],
            "{}",
            target_dtype.name()
        );
        assert_eq!(
            read(&view.contiguous().unwrap()),
            [1.0, 0.0, 2.0, 1.0],
            "{}",
            target_dtype.name()
        );
    }
}

/// A tracked leaf refuses the update while gradients record and accepts it under `no_grad`, as
/// LibTorch does; the refused call changes nothing and an existing gradient survives the update.
#[test]
fn a_tracked_leaf_is_refused_unless_gradients_are_off() {
    let mut leaf = Tensor::from_slice(&[9.0_f32, 20.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let source = Tensor::from_slice(&[4.0_f64, 8.0]).unwrap();

    leaf.mul(&Tensor::scalar(2.0_f32).unwrap())
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let error = leaf.fmod_(&source).expect_err("a tracked leaf");
    assert_eq!(error.kind(), ErrorKind::Gradient);
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [9.0, 20.0]);

    {
        let _guard = no_grad();
        leaf.fmod_(&source).unwrap();
    }

    assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 4.0]);
    assert_eq!(
        leaf.grad()
            .expect("existing gradient")
            .to_vec::<f32>()
            .unwrap(),
        [2.0, 2.0]
    );
}
