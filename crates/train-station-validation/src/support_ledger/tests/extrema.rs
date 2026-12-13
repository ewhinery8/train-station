//! Integer, Bool and overload extrema carry exact obligations beside the float cells.

use crate::contract::libtorch_refusals::libtorch_refuses;
use crate::correctness::{CheckKind, ObligationKind, shipping_ledger};
use crate::support_ledger::facts::CatalogFacts;
use crate::support_ledger::grid::{Grid, Mode, Status};
const OPERATIONS: [&str; 8] = [
    "min", "max", "argmin", "argmax", "min_dim", "max_dim", "min_all", "max_all",
];

#[test]
fn every_ordered_dtype_cell_is_judged_exactly_or_recorded_as_a_reference_gap() {
    let rows = shipping_ledger();
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let grid = Grid::build(rows.rows(), &facts);

    for operation in OPERATIONS {
        let entry = &grid.entries[operation];
        let fact = facts.operation(operation).unwrap();
        for dtype in fact.dtypes.as_ref().unwrap() {
            let complex = matches!(dtype.as_str(), "c64" | "c128");
            if complex {
                continue;
            }

            let status = entry.cpu(dtype, Mode::Forward);
            if libtorch_refuses(operation, dtype, false) {
                assert_eq!(status, Status::ReferenceGap, "{operation} {dtype}");
            } else {
                assert_eq!(status, Status::Supported, "{operation} {dtype}");
            }
        }
    }
}

#[test]
fn integer_cells_carry_three_independent_fixtures_and_no_vjp() {
    let rows = shipping_ledger();
    for family in [
        "min_int",
        "max_int",
        "argmin_int",
        "argmax_int",
        "min_dim_int",
        "max_dim_int",
        "min_all_int",
        "max_all_int",
    ] {
        for dtype in [
            "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
        ] {
            let independent = rows
                .rows()
                .iter()
                .filter(|row| {
                    row.family() == family
                        && row.dtype() == dtype
                        && row.derivative_order() == 0
                        && row.checks().contains(&CheckKind::AccuracyOracle)
                        && row.kind() != ObligationKind::WorkspaceDivergence
                })
                .count();

            assert!(independent >= 3, "{family} {dtype}: {independent}");
            assert!(
                rows.rows()
                    .iter()
                    .filter(|row| row.family() == family)
                    .all(|row| row.derivative_order() == 0),
                "{family} has an integer VJP row"
            );
        }
    }
}

#[test]
fn overload_float_cells_have_a_gradient_row_for_all_four_dtypes() {
    let rows = shipping_ledger();
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let grid = Grid::build(rows.rows(), &facts);

    for operation in ["min_dim", "max_dim", "min_all", "max_all"] {
        for dtype in ["f32", "f64", "f16", "bf16"] {
            assert_eq!(
                grid.entries[operation].cpu(dtype, Mode::Vjp),
                Status::Supported,
                "{operation} {dtype}"
            );
        }
    }
}
