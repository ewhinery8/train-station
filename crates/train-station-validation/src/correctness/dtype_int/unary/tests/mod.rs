use super::*;
use crate::correctness::dtype_int::family_cases;

const FAMILIES: [&str; 6] = [
    "abs_int",
    "neg_int",
    "sign_int",
    "square_int",
    "relu_int",
    "reciprocal_int",
];

fn bytes_of(family: &str, scenario: &str) -> Vec<u8> {
    let row = crate::correctness::dtype_int::scenarios(family)
        .into_iter()
        .find(|row| row.name == scenario)
        .unwrap_or_else(|| panic!("{family} {scenario}"));
    match row.expect {
        Expect::Value { bytes, .. } => bytes,
        Expect::Error { .. } => panic!("{scenario} expects an error"),
    }
}

/// Every row the library answers is the exact oracle value, byte for byte.
#[test]
fn the_library_satisfies_the_exact_oracle_on_every_unary_row() {
    for family in FAMILIES {
        let cases = family_cases(family).unwrap();
        let scenarios = crate::correctness::dtype_int::scenarios(family);
        assert_eq!(cases.len(), scenarios.len());
        for (case, scenario) in cases.into_iter().zip(scenarios) {
            let Expect::Value { bytes: want, .. } = scenario.expect else {
                panic!("{} has no value expectation", case.case_id);
            };
            let bytes = crate::correctness::dtype_int::tests::run(&case).unwrap();

            assert_eq!(bytes, want, "{}", case.case_id);
        }
    }
}

/// Hand-worked wraps: the signed minimum is its own absolute value and negation, an
/// unsigned value negates modulo 2^8, a square wraps, and Bool `sign` keeps its bit.
#[test]
fn the_boundary_rows_wrap_as_hand_worked() {
    let minimum = i8::MIN.to_le_bytes()[0];
    let abs = bytes_of("abs_int", "i8_boundary");
    let neg = bytes_of("neg_int", "i8_boundary");
    let square = bytes_of("square_int", "i8_boundary");
    let sign = bytes_of("sign_int", "i8_boundary");
    let inputs = &boundary("i8");
    let at = |value: i8| {
        inputs
            .iter()
            .position(|element| element[0] == value.to_le_bytes()[0])
            .unwrap()
    };

    assert_eq!(abs[at(i8::MIN)], minimum);
    assert_eq!(neg[at(i8::MIN)], minimum);
    assert_eq!(neg[at(1)], 0xFF);
    assert_eq!(square[at(i8::MIN)], 0);
    assert_eq!(square[at(i8::MAX)], 1);
    assert_eq!(sign[at(-2)], 0xFF);
    assert_eq!(sign[at(0)], 0);

    let unsigned = boundary("u8");
    let neg_u8 = bytes_of("neg_int", "u8_boundary");
    let one = unsigned.iter().position(|element| element[0] == 1).unwrap();
    assert_eq!(neg_u8[one], 0xFF);
    assert_eq!(bytes_of("sign_int", "bool_boundary"), [0, 1]);
    assert_eq!(
        bytes_of("square_int", "bool_boundary"),
        [0i64, 1]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect::<Vec<_>>()
    );
}

#[test]
fn reciprocal_keeps_wide_reference_gaps_beside_supported_native_cells() {
    for row in crate::correctness::dtype_int::scenarios("reciprocal_int") {
        let wide = matches!(row.dtype, "i128" | "u128");
        assert_eq!(row.reference, !wide);
        assert_eq!(
            row.kind,
            if wide {
                super::super::ObligationKind::ReferenceGap
            } else {
                super::super::ObligationKind::SupportedDomain
            }
        );
    }
}

/// A planted wrong table (the signed minimum saturating instead of wrapping) is caught.
#[test]
fn a_saturating_absolute_value_disagrees_with_the_oracle() {
    let abs = bytes_of("abs_int", "i8_boundary");
    let mut saturated = abs.clone();

    let at = boundary("i8")
        .iter()
        .position(|element| element[0] == i8::MIN.to_le_bytes()[0])
        .unwrap();
    saturated[at] = i8::MAX.to_le_bytes()[0];

    assert_ne!(saturated, abs);
}
