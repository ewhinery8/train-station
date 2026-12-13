//! The `le` fixtures carry an independent `left <= right` expectation on the converted values.
//! Unlike `lt` it is true on equal values (signed zeros, equal infinities, rounding ties), and
//! unlike `!gt` or a swapped `!lt` it is false for a NaN operand. These tests check operand
//! order, NaN, signed-zero and equal-value cells directly, keep `eq`/`ne`/`lt` unchanged, pin the
//! current candidate and show that the checker rejects plants including swapped operands.

#![allow(clippy::print_stdout)]

use std::collections::HashSet;

use train_station::{Bool, Tensor};

use super::super::{Comparison, matches, order_scenarios, scenarios, scenarios_for};
use crate::correctness::dtype_half::equality::tests::support::{self as support, encoded_shape};
use crate::worker::EncodedTensor;
use crate::worker::process::encode_tensor_bytes;

fn le_rows() -> Vec<super::super::Scenario> {
    scenarios_for(Comparison::Le)
}

#[test]
fn half_le_fixtures_share_equality_operands_with_unique_prefixed_names() {
    let (eq_rows, le) = (scenarios(), le_rows());
    assert_eq!((eq_rows.len(), le.len()), (280, 280));

    let mut names = HashSet::new();
    let (mut pair_cells, mut common_half) = (0, 0);
    for (eq, row) in eq_rows.iter().zip(&le) {
        assert_eq!(
            (eq.comparison, row.comparison),
            (Comparison::Eq, Comparison::Le)
        );
        assert_eq!(
            eq.name.strip_prefix("half_equality_"),
            row.name.strip_prefix("half_le_"),
            "{}",
            row.name
        );
        assert!(names.insert(row.name.clone()), "{} repeats", row.name);
        assert_eq!(eq.common, row.common, "{}", row.name);
        assert_eq!(
            eq.fixture.encode().unwrap(),
            row.fixture.encode().unwrap(),
            "{} operands",
            row.name
        );
        assert_eq!(eq.mathematical.shape(), row.mathematical.shape());
        assert_eq!(eq.incumbent.is_some(), row.incumbent.is_some());
        assert_eq!(eq.native.is_some(), row.native.is_some());
        pair_cells += usize::from(row.incumbent.is_some());
        common_half += usize::from(row.incumbent.is_none());
    }
    assert_eq!((pair_cells, common_half), (172, 108));

    // `le` is independent of the other comparisons: it differs from `eq`, `ne` and `lt`, and it
    // contains every equal cell, so `eq` implies `le` element by element.
    for other in [Comparison::Ne, Comparison::Lt] {
        let rows = scenarios_for(other);
        assert!(
            rows.iter()
                .zip(&le)
                .any(|(other, row)| other.mathematical != row.mathematical)
        );
    }

    let lt = scenarios_for(Comparison::Lt);
    for ((eq, row), lt) in eq_rows.iter().zip(&le).zip(&lt) {
        for (equal, ordered) in eq.mathematical.bytes().iter().zip(row.mathematical.bytes()) {
            assert!(equal <= ordered, "{} eq implies le", row.name);
        }

        // `le` is `lt` or `eq`, element by element, on the same converted values.
        let union: Vec<u8> = lt
            .mathematical
            .bytes()
            .iter()
            .zip(eq.mathematical.bytes())
            .map(|(less, equal)| less | equal)
            .collect();
        assert_eq!(union, row.mathematical.bytes(), "{} lt|eq", row.name);
    }

    println!(
        "half_le fixtures: total=280 incumbent_pair_cells={pair_cells} common_half={common_half}"
    );
}

/// Equality, inequality and ordering results are unchanged by adding `le`.
#[test]
fn half_le_leaves_equality_inequality_and_less_fixtures_unchanged() {
    let eq = scenarios();
    let eq_again = scenarios_for(Comparison::Eq);
    let ne = scenarios_for(Comparison::Ne);
    let lt = scenarios_for(Comparison::Lt);
    assert_eq!(eq.len(), 280);

    for (((first, second), ne), lt) in eq.iter().zip(&eq_again).zip(&ne).zip(&lt) {
        assert_eq!(first.name, second.name);
        assert_eq!(first.mathematical, second.mathematical);
        assert_eq!(first.native, second.native);
        assert_eq!(first.incumbent, second.incumbent);
        assert!(first.name.starts_with("half_equality_") && ne.name.starts_with("half_ne_"));
        assert!(lt.name.starts_with("half_lt_"));
    }

    let first = eq
        .iter()
        .find(|row| row.name == "half_equality_bool_f16_zfalse_zfalse_reversefalse");
    assert_eq!(first.unwrap().mathematical.bytes(), [0, 1, 0]);
    let lt_first = lt
        .iter()
        .find(|row| row.name == "half_lt_i32_f16_zfalse_zfalse_reversefalse");
    assert_eq!(
        lt_first.unwrap().native.as_ref().unwrap().bytes(),
        [0, 0, 1]
    );

    // The `lt` operand-order cells keep their names and bytes.
    let cells = order_scenarios(Comparison::Lt);
    assert_eq!(cells.len(), 36);
    assert!(
        cells
            .iter()
            .all(|cell| cell.name.starts_with("half_lt_order_"))
    );
    assert_eq!(cells[0].mathematical.bytes(), [1]);
    assert_eq!(cells[1].mathematical.bytes(), [0]);
}

/// Rank-zero pair groups whose 280-fixture cells give the same result in both operand orders.
/// The separate operand-order cells cover exactly these groups with distinct values.
fn order_insensitive_groups(rows: &[super::super::Scenario]) -> (usize, Vec<String>) {
    let eq = support::equality_by_name("le");
    support::order_insensitive_groups(rows, |row, reversed, stem| {
        support::assert_both_orders_are_eq(&eq, "le", row, reversed, stem);
    })
}

/// Each of the 120 pair/rank/order groups either distinguishes swapped operands in the 280
/// fixtures or is covered by a distinguishing operand-order cell.
#[test]
fn half_le_operand_order_cells_distinguish_swapped_operands() {
    let rows = le_rows();
    let (total, insensitive) = order_insensitive_groups(&rows);
    let cells = order_scenarios(Comparison::Le);
    assert_eq!((total, insensitive.len(), cells.len()), (120, 18, 36));

    // The insensitive groups are the rank-zero pairs whose operands convert to the same value
    // (true in both orders) or whose only cells are NaN or refused (false in both orders).
    assert!(
        insensitive
            .iter()
            .all(|stem| stem.ends_with("_ztrue_ztrue")),
        "{insensitive:?}"
    );

    let mut covered = HashSet::new();
    for (forward, reverse) in cells.iter().step_by(2).zip(cells.iter().skip(1).step_by(2)) {
        assert!(forward.name.ends_with("_reversefalse") && reverse.name.ends_with("_reversetrue"));
        assert_eq!(forward.comparison, Comparison::Le);
        let stem = forward.name.strip_suffix("_reversefalse").unwrap();
        let group = stem.replace("half_le_order_", "half_le_");
        assert!(insensitive.contains(&group), "{group}");
        assert!(covered.insert(group));

        // Distinct exact values: the forward cell is true, the reversed cell false.
        assert_eq!(forward.mathematical.bytes(), [1], "{stem}");
        assert_eq!(reverse.mathematical.bytes(), [0], "{stem}");
        assert!(!matches(
            &forward.mathematical,
            "bool",
            &reverse.mathematical
        ));

        for (a, b) in [
            (&forward.native, &reverse.native),
            (&forward.incumbent, &reverse.incumbent),
        ] {
            if let (Some(a), Some(b)) = (a, b) {
                assert_eq!(
                    (a.bytes(), b.bytes()),
                    ([1].as_slice(), [0].as_slice()),
                    "{stem}"
                );
            }
        }
        assert_eq!(forward.incumbent.is_some(), reverse.incumbent.is_some());
    }
    assert_eq!(covered.len(), 18);

    // The `le` cells are the `lt` cells with the same values under their own names.
    for (le, lt) in cells.iter().zip(order_scenarios(Comparison::Lt)) {
        assert_eq!(le.name.replace("half_le_", "half_lt_"), lt.name);
        assert_eq!(le.mathematical, lt.mathematical);
        assert_eq!(le.fixture.encode().unwrap(), lt.fixture.encode().unwrap());
    }

    println!(
        "half_le operand order: groups=120 distinguished_in_280={} order_cells={} covered_groups={}",
        120 - insensitive.len(),
        cells.len(),
        covered.len()
    );
}

/// The candidate accepts every order cell, the four common-half cells included, and each result
/// equals the independent bytes.
#[test]
fn half_le_operand_order_cells_pin_the_current_candidate() {
    let (mut accepted, mut common_half) = (0, 0);
    for row in order_scenarios(Comparison::Le) {
        let inputs = row.fixture.import().unwrap();
        let result = inputs[0]
            .le(&inputs[1])
            .unwrap_or_else(|error| panic!("{}: {error}", row.name));
        let actual = EncodedTensor::new(
            encoded_shape(&result),
            encode_tensor_bytes(&result).unwrap(),
        );

        assert!(
            matches(row.accepted(), result.dtype().name(), &actual),
            "{}",
            row.name
        );
        assert_eq!(actual.bytes(), row.mathematical.bytes(), "{}", row.name);

        accepted += 1;
        common_half += usize::from(row.incumbent.is_none());
    }

    assert_eq!((accepted, common_half), (36, 4));
}

#[test]
fn half_le_ieee_rounding_and_empty_expectations_are_independent() {
    let rows = le_rows();
    let find = |name: String| rows.iter().find(|row| row.name == name).unwrap();

    for half in ["f16", "bf16"] {
        // The integer one above the half's contiguous range rounds onto the threshold natively
        // (equal values, so `le` is true) and stays distinct in the F32-promoted incumbent, where
        // 2049 <= 2048 is false: the same cell is [1, 1, 1] natively and [0, 1, 1] promoted.
        let forward = find(format!("half_le_i32_{half}_zfalse_zfalse_reversefalse"));
        assert_eq!(forward.native.as_ref().unwrap().bytes(), [1, 1, 1]);
        assert_eq!(forward.mathematical.bytes(), [1, 1, 1]);
        assert_eq!(forward.incumbent.as_ref().unwrap().bytes(), [0, 1, 1]);

        let reverse = find(format!("half_le_i32_{half}_zfalse_zfalse_reversetrue"));
        assert_eq!(reverse.incumbent.as_ref().unwrap().bytes(), [1, 1, 0]);
        assert_eq!(reverse.native.as_ref().unwrap().bytes(), [1, 1, 0]);
        assert_eq!(reverse.mathematical.bytes(), [1, 1, 0]);

        let row = find(format!("half_le_{half}_broadcast_[0, 3]"));
        assert_eq!(row.mathematical.shape(), [0, 3]);
        assert!(row.mathematical.bytes().is_empty());

        // NaN is not ordered against anything including itself; infinities and signed zeros
        // compare equal. Cells: NaN, +Inf, -Inf, +0, -0, subnormal, one.
        let row = find(format!("half_le_{half}_ieee_tail7"));
        assert_eq!(row.mathematical.bytes(), [0, 1, 1, 1, 1, 1, 1]);
        let row = find(format!("half_le_{half}_broadcast_[2, 3]"));
        // Left [0, 1, 2] against right [-0, 2, 2]: equal zeros and equal twos are `le`.
        assert_eq!(row.mathematical.bytes(), [1, 1, 1, 1, 1, 1]);
        let row = find(format!(
            "half_le_{half}_layout_Transpose {{ dim0: 0, dim1: 1 }}"
        ));
        assert_eq!(row.mathematical.shape(), [2, 3]);
    }
}

/// Cells where only a distinct NaN, infinity or signed-zero rule can produce the expected bytes.
#[test]
fn half_le_nan_infinity_and_signed_zero_cells_are_checked() {
    let rows = le_rows();

    for half in ["f16", "bf16"] {
        let name = format!("half_le_{half}_{half}_zfalse_zfalse_reversefalse");
        let row = rows.iter().find(|row| row.name == name).unwrap();

        // Left [0.1, 0, 1] against right [0.1, -0, 2]: equal value, equal zeros, then 1 <= 2.
        assert_eq!(row.mathematical.bytes(), [1, 1, 1], "{name}");

        // A strict `<` oracle would report the equal cells false.
        assert!(!matches(
            &row.mathematical,
            "bool",
            &EncodedTensor::new(vec![3], vec![0, 0, 1])
        ));

        // An inverted ordering reports the opposite comparison and is rejected.
        let reversed = rows
            .iter()
            .find(|row| row.name == format!("half_le_{half}_{half}_zfalse_zfalse_reversetrue"))
            .unwrap();
        assert_eq!(reversed.mathematical.bytes(), [1, 1, 0]);
        assert!(!matches(&row.mathematical, "bool", &reversed.mathematical));

        // `!(left > right)` or `!(right < left)` would report the NaN cells true.
        let ieee = rows
            .iter()
            .find(|row| row.name == format!("half_le_{half}_ieee_tail7"))
            .unwrap();
        assert_eq!(ieee.mathematical.bytes()[0], 0);
        assert!(!matches(
            &ieee.mathematical,
            "bool",
            &EncodedTensor::new(vec![7], vec![1; 7])
        ));
    }
}

#[test]
fn half_le_wide_integer_midpoints_distinguish_native_rounding() {
    for row in le_rows()
        .into_iter()
        .filter(|row| row.name.ends_with("exact_integer_midpoint"))
    {
        // bf16 rounds the wide integers onto the representable value and f16 saturates them to
        // infinity, which is `le` itself: every cell is true, where `lt` has [1, 1, 0] and [0; 3].
        assert_eq!(row.mathematical.bytes(), [1, 1, 1], "{}", row.name);
        if let Some(native) = &row.native {
            assert_eq!(native.shape(), row.mathematical.shape(), "{}", row.name);
        }
    }
}

/// Production accepts every fixture: an F32-promoted call equals the incumbent and a common-half
/// call equals the independent single-round mathematical result.
#[test]
fn half_le_incumbent_matrix_and_faults() {
    let (mut accepted, mut common_half, mut faults) = (0, 0, 0);
    for row in le_rows() {
        let inputs = row.fixture.import().unwrap();
        let before: Vec<_> = inputs
            .iter()
            .map(|input| encode_tensor_bytes(input).unwrap())
            .collect();

        let result = inputs[0]
            .le(&inputs[1])
            .unwrap_or_else(|error| panic!("{}: {error}", row.name));
        let actual = EncodedTensor::new(
            encoded_shape(&result),
            encode_tensor_bytes(&result).unwrap(),
        );

        assert!(
            matches(row.accepted(), result.dtype().name(), &actual),
            "{}",
            row.name
        );
        assert!(result.retain_grad().is_err(), "{} detached", row.name);

        accepted += 1;
        common_half += usize::from(row.incumbent.is_none());

        for (input, bytes) in inputs.iter().zip(before) {
            assert_eq!(
                encode_tensor_bytes(input).unwrap(),
                bytes,
                "{} input changed",
                row.name
            );
        }

        let independent = &row.mathematical;
        assert!(matches(independent, "bool", independent));
        assert!(!matches(independent, "u8", independent));
        let mut shape = independent.shape().to_vec();
        shape.push(1);
        assert!(!matches(
            independent,
            "bool",
            &EncodedTensor::new(shape, independent.bytes().to_vec())
        ));
        faults += 2;

        if !independent.bytes().is_empty() {
            let mut bytes = independent.bytes().to_vec();
            bytes[0] ^= 1;
            assert!(!matches(
                independent,
                "bool",
                &EncodedTensor::new(independent.shape().to_vec(), bytes)
            ));
            faults += 1;
        }
    }

    assert_eq!((accepted, common_half), (280, 108));
    println!(
        "half_le accepted: accepted={accepted} common_half={common_half} rejected_faults={faults}"
    );
}

#[test]
fn half_le_unchanged_controls_and_tracked_state() {
    let controls = [
        (
            Tensor::from_slice(&[1.0f32, -1.0, f32::NAN, 2.0, 0.0, f32::NAN]).unwrap(),
            Tensor::from_slice(&[2.0f32, -2.0, 1.0, f32::NAN, -0.0, f32::NAN]).unwrap(),
            [1, 0, 0, 0, 1, 0],
        ),
        (
            Tensor::from_slice(&[1.0f64, -1.0, f64::NAN, 2.0, 0.0, f64::NAN]).unwrap(),
            Tensor::from_slice(&[2.0f64, -2.0, 1.0, f64::NAN, -0.0, f64::NAN]).unwrap(),
            [1, 0, 0, 0, 1, 0],
        ),
        (
            Tensor::from_slice(&[1i64, 2, i64::MAX, i64::MIN, 0, 5]).unwrap(),
            Tensor::from_slice(&[2i64, 2, 0, 0, 0, 4]).unwrap(),
            [1, 1, 0, 1, 1, 0],
        ),
    ];

    for (left, right, expected) in controls {
        let forward = left.le(&right).unwrap().to_vec::<Bool>().unwrap();
        assert_eq!(forward, expected.map(Bool), "{}", left.dtype().name());

        // Ordering is not symmetric: both orders agree on a true cell only where values are equal.
        let backward = right.le(&left).unwrap().to_vec::<Bool>().unwrap();
        let equal = left.eq(&right).unwrap().to_vec::<Bool>().unwrap();
        assert!(
            forward
                .iter()
                .zip(&backward)
                .zip(&equal)
                .all(|((a, b), eq)| a.0 & b.0 == eq.0)
        );
    }

    for row in le_rows() {
        let mut inputs = row.fixture.import().unwrap();
        for input in &mut inputs {
            if matches!(input.dtype().name(), "f16" | "bf16" | "f32" | "f64") {
                *input = input.clone().requires_grad(true).unwrap();
            }
        }

        let aliases = inputs.clone();
        let before: Vec<_> = inputs
            .iter()
            .map(|input| encode_tensor_bytes(input).unwrap())
            .collect();

        let output = inputs[0].le(&inputs[1]).unwrap();
        assert_eq!(
            encode_tensor_bytes(&output).unwrap(),
            row.accepted().bytes(),
            "{}",
            row.name
        );
        assert!(output.retain_grad().is_err());

        for (alias, bytes) in aliases.iter().zip(before) {
            assert_eq!(encode_tensor_bytes(alias).unwrap(), bytes, "{}", row.name);
            assert!(alias.grad().is_none());
        }
    }
}
