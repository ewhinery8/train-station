use super::*;
use crate::correctness::dtype_int::Expect;

fn value_bytes(row: &Scenario) -> &[u8] {
    match &row.expect {
        Expect::Value { bytes, .. } => bytes,
        other => panic!("{other:?}"),
    }
}

fn named<'a>(rows: &'a [Scenario], dtype: &str, name: &str) -> &'a Scenario {
    let wanted = format!("{dtype}_float_extent_{name}");
    rows.iter()
        .find(|row| row.name == wanted)
        .unwrap_or_else(|| panic!("{wanted}"))
}

fn f32s(row: &Scenario) -> Vec<f32> {
    value_bytes(row)
        .chunks(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn f64s(row: &Scenario) -> Vec<f64> {
    value_bytes(row)
        .chunks(8)
        .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

/// The expectation of each class row, written out as literals independent of the code that
/// builds it; a wrong class (an overflow clamped to the largest finite value, a flushed or
/// unsigned zero, a NaN where an infinity belongs) differs from them.
#[test]
fn the_expected_quotients_are_the_truncated_ieee_classes() {
    let rows = rows(Op::DivTrunc);
    let inf = f32::INFINITY;
    let overflow = f32s(named(&rows, "f32", "quotient_overflow"));
    assert_eq!(
        overflow,
        [
            inf,
            -inf,
            inf,
            inf,
            -inf,
            2.0,
            -inf,
            inf,
            f32::MAX,
            3_333_333_248.0
        ]
    );

    // Subnormal quotients and underflow truncate to a zero that keeps the sign; a quotient
    // above the mantissa range is its own truncation (`0.5 / MIN_POSITIVE = 2^125`).
    let negative = 0x8000_0000_u32;
    let underflow = f32s(named(&rows, "f32", "quotient_underflow"));
    let bits: Vec<u32> = underflow.iter().map(|value| value.to_bits()).collect();
    assert_eq!(
        bits[..9],
        [
            0,
            negative,
            0,
            negative,
            0,
            negative,
            negative,
            1.0f32.to_bits(),
            (-1.0f32).to_bits(),
        ]
    );
    assert_eq!(underflow[9], 2.0f32.powi(125));

    let classes = f32s(named(&rows, "f32", "quotient_classes"));
    for nan in [0, 1, 4, 5, 6, 10, 11] {
        assert!(classes[nan].is_nan(), "lane {nan}");
    }

    assert_eq!((classes[2], classes[3]), (inf, inf));
    assert_eq!(classes[7].to_bits(), 0);

    for negative_zero in [8, 9, 12, 13] {
        assert_eq!(
            classes[negative_zero].to_bits(),
            negative,
            "lane {negative_zero}"
        );
    }
    assert_eq!(classes[14].to_bits(), 0);

    let wide = f64s(named(&rows, "f64", "quotient_overflow"));
    assert_eq!(wide[0], f64::INFINITY);
    assert_eq!(wide[8], f64::MAX);
    assert_eq!(wide[9], 3_333_333_333.0);

    let wide = f64s(named(&rows, "f64", "quotient_underflow"));
    assert_eq!(wide[0].to_bits(), 0);
    assert_eq!(wide[3].to_bits(), 1 << 63);
    assert_eq!(wide[9], 2.0f64.powi(1021));
}

/// The `remainder` expectations as literals independent of the builder: the sign of the
/// divisor for a nonzero remainder, the sign of the dividend for an exact multiple, NaN for
/// the zero divisor and the infinite dividend, and the infinite divisor for a finite
/// dividend of the other sign.
#[test]
fn the_expected_remainders_follow_the_divisor_and_the_ieee_classes() {
    let rows = rows(Op::FloorRem);
    let inf = f32::INFINITY;
    let negative = 0x8000_0000_u32;
    let classes = f32s(named(&rows, "f32", "quotient_classes"));

    // 0 % 0, -0 % -0, 1 % 0, -1 % -0, inf % inf, -inf % inf, inf % -inf are NaN.
    for nan in [0, 1, 2, 3, 4, 5, 6, 10, 11] {
        assert!(classes[nan].is_nan(), "lane {nan}");
    }

    // 1 % inf = 1, -1 % inf = inf, 0 % -inf = -0 (an exact multiple keeps the dividend's
    // sign: 0 is +0), 5.5 % -inf = -inf, -5.5 % inf = inf, 0.5 % 1 = 0.5.
    assert_eq!(classes[7], 1.0);
    assert_eq!(classes[8], inf);
    assert_eq!(classes[9].to_bits(), 0);
    assert_eq!((classes[12], classes[13]), (-inf, inf));
    assert_eq!(classes[14], 0.5);

    let underflow = f32s(named(&rows, "f32", "quotient_underflow"));
    // A negative dividend over a positive divisor moves up by the divisor: -normal % 2 = 2
    // (rounded), tiny % 2 = tiny, -tiny % 2 = 2, 1 % MAX = 1, -1 % MAX = MAX.
    assert_eq!(underflow[0], f32::MIN_POSITIVE);
    assert_eq!(underflow[1], 2.0);
    assert_eq!(underflow[2], f32::from_bits(1));
    assert_eq!(underflow[3], 2.0);
    assert_eq!(underflow[4], 1.0);
    assert_eq!(underflow[5], f32::MAX);
    assert_eq!(
        underflow[6].to_bits(),
        (-3.0f32 + f32::MIN_POSITIVE).to_bits()
    );
    assert_eq!(underflow[7].to_bits(), 0);
    assert_eq!(underflow[8].to_bits(), negative);

    let in_range = f32s(named(&rows, "f32", "quotient_in_range"));
    assert_eq!(in_range[..8], [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0]);
    assert_eq!(in_range[8], 0.5);

    let wide = f64s(named(&rows, "f64", "quotient_in_range"));
    assert_eq!(wide[4], 1.0);
    assert_eq!(wide[5], 2.0);

    // The overflow row holds finite pairs whose quotient overflows, which have no native answer.
    assert!(!named(&rows, "f32", "quotient_overflow").reference);
    assert!(named(&rows, "f32", "quotient_in_range").reference);
}

#[test]
fn fmod_literals_keep_the_dividend_sign_even_when_the_quotient_overflows() {
    let rows = rows(Op::Rem);
    for dtype in ["f32", "f64"] {
        let values: Vec<f64> = if dtype == "f32" {
            f32s(named(&rows, dtype, "quotient_classes"))
                .into_iter()
                .map(f64::from)
                .collect()
        } else {
            f64s(named(&rows, dtype, "quotient_classes"))
        };

        for index in [0, 1, 2, 3, 4, 5, 6, 10, 11] {
            assert!(values[index].is_nan(), "{dtype} lane {index}");
        }

        assert_eq!(&values[7..10], &[1.0, -1.0, 0.0]);
        assert_eq!(&values[12..], &[5.5, -5.5, 0.5]);
        assert!(!named(&rows, dtype, "quotient_overflow").reference);
        assert!(named(&rows, dtype, "quotient_in_range").reference);
    }

    let underflow = f32s(named(&rows, "f32", "quotient_underflow"));
    assert_eq!(underflow[2].to_bits(), 1);
    assert_eq!(underflow[3].to_bits(), 0x8000_0001);

    let overflow = f64s(named(&rows, "f64", "quotient_overflow"));
    assert_eq!(overflow[0].to_bits(), 0);
    assert_eq!(overflow[1].to_bits(), 1 << 63);
}

#[test]
fn the_rank_nine_row_broadcasts_to_seventy_two_elements_and_the_empty_rows_to_none() {
    let rows = rows(Op::DivTrunc);
    for dtype in ["f32", "f64"] {
        match &named(&rows, dtype, "rank9").expect {
            Expect::Value { shape, bytes } => {
                assert_eq!(shape, &[2, 2, 3, 1, 2, 1, 1, 1, 3]);
                assert_eq!(bytes.len(), 72 * if dtype == "f32" { 4 } else { 8 });
            }
            other => panic!("{other:?}"),
        }

        for name in [
            "empty_vector_one",
            "empty_inner_one",
            "empty_outer_one",
            "empty_scalar_left",
        ] {
            assert!(value_bytes(named(&rows, dtype, name)).is_empty());
        }

        assert!(matches!(
            named(&rows, dtype, "invalid_broadcast").expect,
            Expect::Error { .. }
        ));
    }
}
