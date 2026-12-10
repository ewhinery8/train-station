use super::*;

#[test]
fn full_width_open_bounds_and_bool_promotion_match_hand_worked_bytes() {
    assert_eq!(
        element(
            numeric("u128"),
            Wide::from_u128(u128::MAX),
            Bounds::AtLeast(0)
        ),
        u128::MAX.to_le_bytes()
    );
    assert_eq!(
        element(
            numeric("i128"),
            Wide::from_i128(i128::MIN),
            Bounds::AtMost(0)
        ),
        i128::MIN.to_le_bytes()
    );
    assert_eq!(
        element(
            numeric("u64"),
            Wide::from_u128((1 << 53) + 1),
            Bounds::AtLeast(0)
        ),
        ((1_u64 << 53) + 1).to_le_bytes()
    );
    assert_eq!(
        element(numeric("bool"), Wide::from_i128(1), Bounds::Both(-10, 10)),
        1_i64.to_le_bytes()
    );
}

#[test]
fn reference_gaps_do_not_claim_native_value_comparisons() {
    for row in family() {
        let gap = matches!(row.dtype, "u16" | "u32" | "u64" | "i128" | "u128");

        if gap {
            assert!(!row.reference, "{}", row.name);
            assert_eq!(row.kind, super::super::ObligationKind::ReferenceGap);
        } else if matches!(row.expect, Expect::Value { .. }) {
            assert!(row.reference, "{}", row.name);
        }
    }
}

/// Hand-worked rows: the inverted pair gives the high bound, a bound clamps an extreme.
#[test]
fn the_boundary_rows_clamp_as_hand_worked() {
    let entry = numeric("i8");
    let value = |number: i8| Wide::from_i128(i128::from(number));

    assert_eq!(
        element(entry, value(i8::MIN), Bounds::Both(-100, 100)),
        [156]
    );
    assert_eq!(
        element(entry, value(i8::MAX), Bounds::Both(-100, 100)),
        [100]
    );
    assert_eq!(element(entry, value(7), Bounds::Both(50, 5)), [5]);
    assert_eq!(element(entry, value(-3), Bounds::Both(10, 10)), [10]);
    assert_eq!(element(entry, value(-3), Bounds::AtLeast(10)), [10]);
    assert_eq!(element(entry, value(-3), Bounds::AtMost(10)), [253]);
    assert_eq!(element(entry, value(99), Bounds::AtMost(10)), [10]);
}
