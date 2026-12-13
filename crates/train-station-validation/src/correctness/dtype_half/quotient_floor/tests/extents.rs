//! The extent rows of half `div_floor` against lanes worked by hand.

use super::super::{Scenario, decode, encode, scenarios};

/// The lanes of a fixture's expected F16 result; a NaN lane is `None`.
fn lanes(name: &str, rows: &[Scenario]) -> Vec<Option<u16>> {
    let row = rows
        .iter()
        .find(|row| row.name == format!("half_div_floor_f16_extent_{name}"))
        .unwrap_or_else(|| panic!("fixture {name}"));
    let (pairs, _) = row.expected.bytes().as_chunks::<2>();

    pairs
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .map(|word| (!decode(word, false).is_nan()).then_some(word))
        .collect()
}

/// The F16 extent rows against floors worked by hand, not against the oracle's own
/// model. A quotient beyond 65504 is a signed infinity under both classes. In the general class a
/// tiny negative quotient rebuilds to zero and the sign correction lowers it to -1, a tiny
/// positive one stays +0; in the single-element class the divisor is read once and 2000 survives
/// where the general class floors 1000 / 3 to 333.
#[test]
fn half_div_floor_extent_rows_match_hand_worked_f16_literals() {
    let rows = scenarios();
    let value = |number: f64| Some(encode(number, false));
    let (infinity, negative_infinity) = (value(f64::INFINITY), value(f64::NEG_INFINITY));
    let (zero, largest) = (value(0.0), value(65504.0));

    assert_eq!(
        lanes("quotient_overflow", &rows),
        [
            infinity,
            negative_infinity,
            infinity,
            infinity,
            negative_infinity,
            value(2.0),
            negative_infinity,
            infinity,
            largest,
            value(333.0),
        ]
    );
    assert_eq!(
        lanes("quotient_overflow_single_half", &rows),
        [
            infinity,
            negative_infinity,
            largest,
            value(2.0),
            value(-2.0),
            value(12.0),
            infinity,
            negative_infinity,
            infinity,
            value(2000.0),
        ]
    );
    assert_eq!(
        lanes("quotient_underflow", &rows),
        [
            zero,
            value(-1.0),
            zero,
            value(-1.0),
            zero,
            value(-1.0),
            value(-1.0),
            value(1.0),
            value(-1.0),
            value(8192.0),
        ]
    );
}
