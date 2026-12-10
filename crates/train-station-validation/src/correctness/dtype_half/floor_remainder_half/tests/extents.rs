//! The extent rows of half `remainder` against lanes worked by hand.

use super::super::{Scenario, decode, encode, scenarios};

fn words(name: &str, rows: &[Scenario]) -> Vec<u16> {
    let row = rows
        .iter()
        .find(|row| row.name == name)
        .unwrap_or_else(|| panic!("fixture {name}"));
    let (pairs, _) = row.expected.bytes().as_chunks::<2>();

    pairs.iter().map(|pair| u16::from_le_bytes(*pair)).collect()
}

/// The F16 extent rows against lanes worked by hand, not against the oracle's own
/// model: an exact multiple keeps the dividend's zero sign and is never corrected, a modulus of the
/// other sign across zero adds the divisor and rounds once, a zero divisor, an infinite dividend
/// and NaN are NaN, and a finite value over an infinity is itself or the infinity of the divisor's
/// sign. A NaN lane is `None`.
#[test]
fn half_remainder_extent_rows_match_hand_worked_f16_literals() {
    let rows = scenarios();
    let lanes = |name: &str| -> Vec<Option<u16>> {
        words(&format!("half_remainder_f16_extent_{name}"), &rows)
            .into_iter()
            .map(|word| (!decode(word, false).is_nan()).then_some(word))
            .collect()
    };
    let value = |number: f64| Some(encode(number, false));
    let (infinity, negative_infinity) = (value(f64::INFINITY), value(f64::NEG_INFINITY));
    let (zero, negative_zero, nan) = (value(0.0), value(-0.0), None);
    let (tiny, normal) = (2.0f64.powi(-24), 2.0f64.powi(-14));

    // 65504 is the largest finite F16; every dividend is a multiple of its divisor except 1000 % 3.
    assert_eq!(
        lanes("quotient_overflow"),
        [
            zero,
            negative_zero,
            zero,
            zero,
            negative_zero,
            zero,
            zero,
            negative_zero,
            zero,
            value(1.0),
        ]
    );
    // `-normal + 2` and `-tiny + 2` round to 2, `-1 + 65504` to 65504, `normal - 3` to -3.
    assert_eq!(
        lanes("quotient_underflow"),
        [
            value(normal),
            value(2.0),
            value(tiny),
            value(2.0),
            value(1.0),
            value(65504.0),
            value(-3.0),
            zero,
            negative_zero,
            zero,
        ]
    );
    assert_eq!(
        lanes("quotient_classes"),
        [
            nan,
            nan,
            nan,
            nan,
            nan,
            nan,
            nan,
            value(1.0),
            infinity,
            zero,
            nan,
            nan,
            negative_infinity,
            infinity,
            value(0.5),
        ]
    );
    // A rank-zero divisor has no class of its own: the same lanes as a vector of that divisor.
    assert!(
        lanes("quotient_classes_single_zero")
            .iter()
            .all(Option::is_none)
    );
    assert_eq!(
        lanes("quotient_classes_single_infinity"),
        [
            zero,
            negative_zero,
            value(1.0),
            infinity,
            nan,
            nan,
            nan,
            value(1.0),
            infinity,
            zero,
            nan,
            value(2.0),
            value(5.5),
            infinity,
            value(0.5),
        ]
    );
}
