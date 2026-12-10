//! The mixed half/wider-float rows: pair accounting by promoted dtype, literal cells, operand
//! order, and sensitivity to computing in the wrong dtype.

use std::collections::HashSet;

use super::super::super::equality::{Operand, common};
use super::super::super::floor_remainder::matches;
use super::{FIRST, SECOND, Scenario, elements, scenarios};

fn named<'a>(rows: &'a [Scenario], name: &str) -> &'a Scenario {
    rows.iter()
        .find(|row| row.name == name)
        .unwrap_or_else(|| panic!("row {name}"))
}

fn f32s(row: &Scenario) -> Vec<f32> {
    let (values, _) = row.expected.bytes().as_chunks::<4>();

    values
        .iter()
        .map(|value| f32::from_le_bytes(*value))
        .collect()
}

#[test]
#[allow(clippy::print_stdout)]
fn half_div_floor_mixed_rows_promote_by_result_type_and_never_stay_half() {
    let rows = scenarios();
    let names: HashSet<_> = rows.iter().map(|row| row.name.as_str()).collect();
    assert_eq!(names.len(), rows.len(), "names repeat");
    let (mut f32_rows, mut f64_rows) = (0, 0);
    for row in &rows {
        let tensors = row.fixture.tensors();
        let dtypes: Vec<_> = row
            .fixture
            .bases()
            .iter()
            .map(|base| base.dtype())
            .collect();
        assert!(
            dtypes.contains(&row.half) || dtypes.contains(&row.other),
            "{}",
            row.name
        );
        assert!(!matches!(row.result, "f16" | "bf16"), "{}", row.name);
        // The result is the wider operand dtype, or F32 for two different halves.
        let wider = if dtypes.contains(&"f64") {
            "f64"
        } else {
            "f32"
        };
        assert_eq!(row.result, wider, "{}", row.name);
        let width = if row.result == "f32" { 4 } else { 8 };
        let count: usize = tensors
            .iter()
            .map(|tensor| tensor.shape().iter().product::<usize>())
            .max()
            .unwrap();
        let broadcast = row.name.ends_with("_broadcast");
        assert_eq!(
            row.expected.bytes().len(),
            width * if broadcast { 6 } else { count },
            "{}",
            row.name
        );
        match row.result {
            "f32" => f32_rows += 1,
            _ => f64_rows += 1,
        }
    }
    println!(
        "half div_floor mixed rows total={} f32={f32_rows} f64={f64_rows}",
        rows.len()
    );
    assert_eq!((rows.len(), f32_rows, f64_rows), (38, 24, 14));
    // Every dtype pair appears in both operand orders on a dimensioned layout.
    for (first, second) in [
        ("f16", "bf16"),
        ("f16", "f32"),
        ("bf16", "f64"),
        ("f16", "f64"),
    ] {
        for reverse in [false, true] {
            let name =
                format!("half_div_floor_mixed_{first}_{second}_zfalse_zfalse_reverse{reverse}");
            assert!(names.contains(name.as_str()), "{name}");
        }
    }
}

#[test]
fn half_div_floor_mixed_literal_cells_follow_the_promoted_floor_quotient() {
    let rows = scenarios();
    let both = f32s(named(
        &rows,
        "half_div_floor_mixed_f16_bf16_zfalse_zfalse_reversefalse",
    ));
    // 5.5 / 0.3 (BF16 0.3 widened exactly), -7 / 2, 0 / -0, inf / -3, NaN / 1 and -0 / 0.7.
    assert_eq!(both.len(), 6);
    assert_eq!(both[1], -4.0);
    assert!(both[2].is_nan() && both[3].is_nan() && both[4].is_nan());
    assert_eq!(both[5].to_bits(), (-0.0f32).to_bits());
    assert_eq!(both[0], 18.0);
    // Two rank-zero operands give a rank-zero F32 result.
    let scalar = named(
        &rows,
        "half_div_floor_mixed_f16_bf16_ztrue_ztrue_reversefalse",
    );
    assert!(scalar.expected.shape().is_empty());
    assert_eq!(f32s(scalar), [18.0]);
    // Broadcast [2,1] / [3] gives [2,3].
    let broadcast = named(&rows, "half_div_floor_mixed_f16_f32_broadcast");
    assert_eq!(broadcast.expected.shape(), [2, 3]);
}

#[test]
fn half_div_floor_mixed_checks_reject_the_wrong_dtype_and_operand_order() {
    let rows = scenarios();
    // The matcher accepts the promoted dtype and rejects a half or the other float width.
    for row in &rows {
        let wrong = if row.result == "f32" { "f64" } else { "f32" };
        assert!(matches(
            &row.expected,
            (row.result, row.result),
            &row.expected
        ));
        for dtype in [wrong, row.half, row.other] {
            if dtype != row.result {
                assert!(!matches(&row.expected, (row.result, dtype), &row.expected));
            }
        }
    }
    // F64 rows computed in F32 are twice narrower: the element width is part of the result.
    let first = Operand::new("f16", &[6], &FIRST);
    let second = Operand::new("f64", &[6], &SECOND);
    let wide = elements("f64", [&first, &second]);
    let narrow = elements("f32", [&first, &second]);
    assert_eq!(wide.bytes().len(), 2 * narrow.bytes().len());
    assert_eq!(common(&first, &second, false), "f64");
    // Swapping the operands of a vector pair changes the quotient.
    let forward = named(
        &rows,
        "half_div_floor_mixed_f16_f32_zfalse_zfalse_reversefalse",
    );
    let swapped = named(
        &rows,
        "half_div_floor_mixed_f16_f32_zfalse_zfalse_reversetrue",
    );
    assert_ne!(forward.expected, swapped.expected);
}
