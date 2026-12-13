//! The `gt` fixtures carry an independent `left > right` expectation on the converted values.
//! It is false on equal values and for a NaN operand, equals `lt` with swapped operands, and is
//! neither `!le` nor `!lt` (both report a NaN pair true). These tests check operand order, NaN
//! and signed-zero cells directly, keep `eq`/`ne`/`lt`/`le` unchanged, pin the current candidate
//! and show that the checker rejects plants including swapped operands.

#![allow(clippy::print_stdout)]

use std::collections::{HashMap, HashSet};

use train_station::{Bool, Tensor};

use super::super::{Comparison, matches, order_scenarios, scenarios, scenarios_for};
use crate::correctness::dtype_half::equality::tests::support::{self as support, encoded_shape};
use crate::worker::EncodedTensor;
use crate::worker::process::encode_tensor_bytes;

fn gt_rows() -> Vec<super::super::Scenario> {
    scenarios_for(Comparison::Gt)
}

#[test]
fn half_gt_fixtures_share_equality_operands_with_unique_prefixed_names() {
    let (eq_rows, gt) = (scenarios(), gt_rows());
    assert_eq!((eq_rows.len(), gt.len()), (280, 280));
    let mut names = HashSet::new();
    let (mut pair_cells, mut common_half) = (0, 0);
    for (eq, row) in eq_rows.iter().zip(&gt) {
        assert_eq!(
            (eq.comparison, row.comparison),
            (Comparison::Eq, Comparison::Gt)
        );
        assert_eq!(
            eq.name.strip_prefix("half_equality_"),
            row.name.strip_prefix("half_gt_"),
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

    // `gt` is independent of the other comparisons: it differs from `ne`, `lt` and `le`, and it
    // never overlaps `eq` or `lt` on any element.
    for other in [Comparison::Ne, Comparison::Lt, Comparison::Le] {
        let rows = scenarios_for(other);
        assert!(
            rows.iter()
                .zip(&gt)
                .any(|(other, row)| other.mathematical != row.mathematical)
        );
    }

    let lt = scenarios_for(Comparison::Lt);
    for ((eq, row), lt) in eq_rows.iter().zip(&gt).zip(&lt) {
        for ((equal, less), greater) in eq
            .mathematical
            .bytes()
            .iter()
            .zip(lt.mathematical.bytes())
            .zip(row.mathematical.bytes())
        {
            assert_eq!(
                greater & (equal | less),
                0,
                "{} gt excludes eq|lt",
                row.name
            );
        }
    }

    println!(
        "half_gt fixtures: total=280 incumbent_pair_cells={pair_cells} common_half={common_half}"
    );
}

/// Equality, inequality and the other orderings are unchanged by adding `gt`.
#[test]
fn half_gt_leaves_equality_inequality_and_other_ordering_fixtures_unchanged() {
    let eq = scenarios();
    let eq_again = scenarios_for(Comparison::Eq);
    let ne = scenarios_for(Comparison::Ne);
    let lt = scenarios_for(Comparison::Lt);
    let le = scenarios_for(Comparison::Le);

    assert_eq!(eq.len(), 280);
    for ((((first, second), ne), lt), le) in eq.iter().zip(&eq_again).zip(&ne).zip(&lt).zip(&le) {
        assert_eq!(first.name, second.name);
        assert_eq!(first.mathematical, second.mathematical);
        assert_eq!(first.native, second.native);
        assert_eq!(first.incumbent, second.incumbent);
        assert!(first.name.starts_with("half_equality_") && ne.name.starts_with("half_ne_"));
        assert!(lt.name.starts_with("half_lt_") && le.name.starts_with("half_le_"));
    }

    // The `lt` and `le` operand-order cells keep their names and bytes.
    let lt_cells = order_scenarios(Comparison::Lt);
    let le_cells = order_scenarios(Comparison::Le);
    assert_eq!((lt_cells.len(), le_cells.len()), (36, 36));
    assert_eq!(lt_cells[0].mathematical.bytes(), [1]);
    assert_eq!(le_cells[0].mathematical.bytes(), [1]);
    assert_eq!(le_cells[1].mathematical.bytes(), [0]);

    // First `eq` fixture bytes pinned: threshold, signed zero and a three-way mismatch.
    let first = eq
        .iter()
        .find(|row| row.name == "half_equality_bool_f16_zfalse_zfalse_reversefalse");
    assert_eq!(first.unwrap().mathematical.bytes(), [0, 1, 0]);
}

/// Rank-zero pair groups whose 280-fixture cells compare equal values in both operand orders.
/// The separate operand-order cells cover exactly these groups with distinct values.
fn order_insensitive_groups(rows: &[super::super::Scenario]) -> (usize, Vec<String>) {
    let lt: HashMap<_, _> = scenarios_for(Comparison::Lt)
        .into_iter()
        .map(|row| (row.name.replace("half_lt_", "half_gt_"), row))
        .collect();

    support::order_insensitive_groups(rows, |row, reversed, stem| {
        // `gt` is `lt` with swapped operands: each order equals the other order's `lt` cell.
        let swapped = &lt[&reversed.name];
        assert_eq!(row.mathematical, swapped.mathematical, "{stem} swapped lt");
        assert_eq!(row.native, swapped.native, "{stem} swapped lt native");
        assert_eq!(
            row.incumbent, swapped.incumbent,
            "{stem} swapped lt incumbent"
        );

        // Asymmetry: no element is greater in both orders, mathematically or natively.
        support::assert_asymmetric(row, reversed, stem);
    })
}

/// Each of the 120 pair/rank/order groups either distinguishes swapped operands in the 280
/// fixtures or is covered by a distinguishing operand-order cell.
#[test]
fn half_gt_operand_order_cells_distinguish_swapped_operands() {
    let rows = gt_rows();
    let (total, insensitive) = order_insensitive_groups(&rows);
    let cells = order_scenarios(Comparison::Gt);
    assert_eq!((total, insensitive.len(), cells.len()), (120, 18, 36));

    // The insensitive groups are the rank-zero pairs whose operands convert to the same value.
    assert!(
        insensitive
            .iter()
            .all(|stem| stem.ends_with("_ztrue_ztrue")),
        "{insensitive:?}"
    );
    let mut covered = HashSet::new();
    for (forward, reverse) in cells.iter().step_by(2).zip(cells.iter().skip(1).step_by(2)) {
        assert!(forward.name.ends_with("_reversefalse") && reverse.name.ends_with("_reversetrue"));
        assert_eq!(forward.comparison, Comparison::Gt);

        let stem = forward.name.strip_suffix("_reversefalse").unwrap();
        let group = stem.replace("half_gt_order_", "half_gt_");
        assert!(insensitive.contains(&group), "{group}");
        assert!(covered.insert(group));

        // Distinct exact values: the forward cell (3 > 5) is false, the reversed cell true.
        assert_eq!(forward.mathematical.bytes(), [0], "{stem}");
        assert_eq!(reverse.mathematical.bytes(), [1], "{stem}");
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
                    ([0].as_slice(), [1].as_slice()),
                    "{stem}"
                );
            }
        }

        assert_eq!(forward.incumbent.is_some(), reverse.incumbent.is_some());
    }

    assert_eq!(covered.len(), 18);

    // The `gt` cells are the `lt` cells with the results of the two orders exchanged.
    for ((gt, lt_forward), lt_reverse) in cells
        .iter()
        .step_by(2)
        .zip(order_scenarios(Comparison::Lt).iter().step_by(2))
        .zip(order_scenarios(Comparison::Lt).iter().skip(1).step_by(2))
    {
        assert_eq!(gt.mathematical, lt_reverse.mathematical);
        assert_eq!(
            gt.fixture.encode().unwrap(),
            lt_forward.fixture.encode().unwrap()
        );
    }

    println!(
        "half_gt operand order: groups=120 distinguished_in_280={} order_cells={} covered_groups={}",
        120 - insensitive.len(),
        cells.len(),
        covered.len()
    );
}

/// The candidate accepts every order cell, the four common-half cells included, and each result
/// equals the independent bytes.
#[test]
fn half_gt_operand_order_cells_pin_the_current_candidate() {
    let (mut accepted, mut common_half) = (0, 0);
    for row in order_scenarios(Comparison::Gt) {
        let inputs = row.fixture.import().unwrap();
        let result = inputs[0]
            .gt(&inputs[1])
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
fn half_gt_ieee_rounding_and_empty_expectations_are_independent() {
    let rows = gt_rows();
    let find = |name: String| rows.iter().find(|row| row.name == name).unwrap();
    for half in ["f16", "bf16"] {
        // The integer one above the half's contiguous range rounds onto the threshold natively
        // and stays distinct in the F32-promoted incumbent; operand order flips the result.
        let forward = find(format!("half_gt_i32_{half}_zfalse_zfalse_reversefalse"));
        assert_eq!(forward.native.as_ref().unwrap().bytes(), [0, 0, 0]);
        assert_eq!(forward.mathematical.bytes(), [0, 0, 0]);
        assert_eq!(forward.incumbent.as_ref().unwrap().bytes(), [1, 0, 0]);

        let reverse = find(format!("half_gt_i32_{half}_zfalse_zfalse_reversetrue"));
        assert_eq!(reverse.incumbent.as_ref().unwrap().bytes(), [0, 0, 1]);
        assert_eq!(reverse.native.as_ref().unwrap().bytes(), [0, 0, 1]);

        let row = find(format!("half_gt_{half}_broadcast_[0, 3]"));
        assert_eq!(row.mathematical.shape(), [0, 3]);
        assert!(row.mathematical.bytes().is_empty());

        // NaN is not greater than anything including itself; infinities and signed zeros are equal.
        // Cells: NaN, +Inf, -Inf, +0, -0, subnormal, one, then the pattern repeats.
        let row = find(format!("half_gt_{half}_ieee_tail7"));
        assert_eq!(row.mathematical.bytes(), [0; 7]);

        let row = find(format!("half_gt_{half}_broadcast_[2, 3]"));
        // Left [0, 1, 2] against right [-0, 2, 2]: equal zeros and twos are not greater, 1 < 2.
        assert_eq!(row.mathematical.bytes(), [0; 6]);

        let row = find(format!(
            "half_gt_{half}_layout_Transpose {{ dim0: 0, dim1: 1 }}"
        ));
        assert_eq!(row.mathematical.shape(), [2, 3]);
    }
}

/// Cells where only a distinct NaN, infinity or signed-zero rule can produce the expected bytes.
#[test]
fn half_gt_nan_infinity_and_signed_zero_cells_are_checked() {
    let rows = gt_rows();
    for half in ["f16", "bf16"] {
        let name = format!("half_gt_{half}_{half}_zfalse_zfalse_reversefalse");
        let row = rows.iter().find(|row| row.name == name).unwrap();
        // Left [0.1, 0, 1] against right [0.1, -0, 2]: equal value, equal zeros, then 1 < 2.
        assert_eq!(row.mathematical.bytes(), [0, 0, 0], "{name}");

        // A `>=` or `!(<)` oracle would report the equal cells true.
        assert!(!matches(
            &row.mathematical,
            "bool",
            &EncodedTensor::new(vec![3], vec![1, 1, 0])
        ));

        // An inverted ordering reports the opposite comparison and is rejected.
        let reversed = rows
            .iter()
            .find(|row| row.name == format!("half_gt_{half}_{half}_zfalse_zfalse_reversetrue"))
            .unwrap();
        assert_eq!(reversed.mathematical.bytes(), [0, 0, 1]);
        assert!(!matches(&row.mathematical, "bool", &reversed.mathematical));

        // `!(left <= right)` or `!(left < right)` would report the NaN cells true.
        let ieee = rows
            .iter()
            .find(|row| row.name == format!("half_gt_{half}_ieee_tail7"))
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
fn half_gt_wide_integer_midpoints_distinguish_native_rounding() {
    for row in gt_rows()
        .into_iter()
        .filter(|row| row.name.ends_with("exact_integer_midpoint"))
    {
        // bf16 rounds the wide integers onto the representable value and f16 saturates them to
        // infinity; neither exceeds the half operand, where `lt` has [1, 1, 0] for bf16.
        assert_eq!(row.mathematical.bytes(), [0, 0, 0], "{}", row.name);
        if let Some(native) = &row.native {
            assert_eq!(native.shape(), row.mathematical.shape(), "{}", row.name);
        }
    }
}

/// Production accepts every fixture: an F32-promoted call equals the incumbent and a common-half
/// call equals the independent single-round mathematical result.
#[test]
fn half_gt_incumbent_matrix_and_faults() {
    let (mut accepted, mut common_half, mut faults) = (0, 0, 0);
    for row in gt_rows() {
        let inputs = row.fixture.import().unwrap();
        let before: Vec<_> = inputs
            .iter()
            .map(|input| encode_tensor_bytes(input).unwrap())
            .collect();

        let result = inputs[0]
            .gt(&inputs[1])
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
        "half_gt accepted: accepted={accepted} common_half={common_half} rejected_faults={faults}"
    );
}

#[test]
fn half_gt_unchanged_controls_and_tracked_state() {
    let controls = [
        (
            Tensor::from_slice(&[1.0f32, -1.0, f32::NAN, 2.0, 0.0, f32::NAN]).unwrap(),
            Tensor::from_slice(&[2.0f32, -2.0, 1.0, f32::NAN, -0.0, f32::NAN]).unwrap(),
            [0, 1, 0, 0, 0, 0],
        ),
        (
            Tensor::from_slice(&[1.0f64, -1.0, f64::NAN, 2.0, 0.0, f64::NAN]).unwrap(),
            Tensor::from_slice(&[2.0f64, -2.0, 1.0, f64::NAN, -0.0, f64::NAN]).unwrap(),
            [0, 1, 0, 0, 0, 0],
        ),
        (
            Tensor::from_slice(&[1i64, 2, i64::MAX, i64::MIN, 0, 5]).unwrap(),
            Tensor::from_slice(&[2i64, 2, 0, 0, 0, 4]).unwrap(),
            [0, 0, 1, 0, 0, 1],
        ),
    ];

    for (left, right, expected) in controls {
        let forward = left.gt(&right).unwrap().to_vec::<Bool>().unwrap();
        assert_eq!(forward, expected.map(Bool), "{}", left.dtype().name());

        // Ordering is not symmetric: a reversed call never agrees on a true cell.
        let backward = right.gt(&left).unwrap().to_vec::<Bool>().unwrap();
        assert!(forward.iter().zip(&backward).all(|(a, b)| a.0 & b.0 == 0));
    }

    for row in gt_rows() {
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

        let output = inputs[0].gt(&inputs[1]).unwrap();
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
