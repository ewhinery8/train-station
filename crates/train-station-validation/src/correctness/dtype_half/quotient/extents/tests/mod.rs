//! The extent rows' independent expectations against lanes worked by hand.

use super::super::{decode, encode, scenarios};

fn words(bytes: &[u8]) -> Vec<u16> {
    let (pairs, _) = bytes.as_chunks::<2>();

    pairs.iter().map(|pair| u16::from_le_bytes(*pair)).collect()
}

/// The F16 results of the extent rows against lanes worked by hand, not against the oracle's own
/// division: overflow to a signed infinity, underflow to a signed zero, and the zero, infinite and
/// NaN classes under both rounding classes. A NaN lane is `None`.
#[test]
fn half_quotient_extent_rows_match_hand_worked_f16_literals() {
    let rows = scenarios();
    let lanes = |name: &str| -> Vec<Option<u16>> {
        let name = format!("half_quotient_f16_extent_{name}");
        let row = rows
            .iter()
            .find(|row| row.name == name)
            .unwrap_or_else(|| panic!("fixture {name}"));

        words(row.expected.bytes())
            .into_iter()
            .map(|word| (!decode(word, false).is_nan()).then_some(word))
            .collect()
    };
    let value = |number: f64| Some(encode(number, false));
    let (infinity, negative_infinity) = (value(f64::INFINITY), value(f64::NEG_INFINITY));
    let (zero, negative_zero) = (value(0.0), value(-0.0));

    assert_eq!(
        lanes("quotient_overflow"),
        [
            infinity,
            negative_infinity,
            infinity,
            infinity,
            negative_infinity,
            value(2.0),
            negative_infinity,
            infinity,
            value(65504.0),
            value(333.0),
        ]
    );
    assert_eq!(
        lanes("quotient_overflow_single_half"),
        [
            infinity,
            negative_infinity,
            value(65504.0),
            value(2.0),
            value(-2.0),
            value(12.0),
            infinity,
            negative_infinity,
            infinity,
            value(2000.0),
        ]
    );
    // A quotient below the smallest subnormal half is a zero of the quotient's sign.
    assert_eq!(
        lanes("quotient_underflow"),
        [
            zero,
            negative_zero,
            zero,
            negative_zero,
            zero,
            negative_zero,
            negative_zero,
            value(1.0),
            value(-1.0),
            value(8192.0),
        ]
    );
    let nan = None;
    assert_eq!(
        lanes("quotient_classes"),
        [
            nan,
            nan,
            infinity,
            infinity,
            nan,
            nan,
            nan,
            zero,
            negative_zero,
            negative_zero,
            nan,
            nan,
            negative_zero,
            negative_zero,
            zero,
        ]
    );
    assert_eq!(
        lanes("quotient_classes_single_zero"),
        [
            nan,
            nan,
            infinity,
            negative_infinity,
            infinity,
            negative_infinity,
            infinity,
            infinity,
            negative_infinity,
            nan,
            nan,
            infinity,
            infinity,
            negative_infinity,
            infinity,
        ]
    );
}
