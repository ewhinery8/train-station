//! Typed view cells require independent forward and seeded gradient obligations.

use std::collections::BTreeSet;

use crate::correctness::{CheckKind, ObligationKind, shipping_ledger};
use crate::support_ledger::facts::CatalogFacts;
use crate::support_ledger::grid::{Grid, Mode, Status};

#[test]
fn typed_view_cells_keep_forward_and_seeded_vjp_oracles() {
    let rows = shipping_ledger();
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let grid = Grid::build(rows.rows(), &facts);

    for family in ["select", "index", "unfold"] {
        let entry = &grid.entries[family];

        for dtype in ["f32", "f64", "f16", "bf16", "c64", "c128"] {
            for mode in [Mode::Forward, Mode::Vjp] {
                assert_eq!(
                    entry.cpu(dtype, mode),
                    Status::Supported,
                    "{family} {dtype} {mode:?}"
                );
            }
        }

        for dtype in ["f64", "f16", "bf16", "c64", "c128"] {
            for (order, check) in [
                (0, CheckKind::AccuracyOracle),
                (1, CheckKind::GradientOracle),
            ] {
                let scenarios: BTreeSet<_> = rows
                    .rows()
                    .iter()
                    .filter(|row| {
                        row.family() == family
                            && row.dtype() == dtype
                            && row.derivative_order() == order
                            && row.kind() == ObligationKind::SupportedDomain
                            && row.checks().contains(&check)
                    })
                    .map(|row| row.scenario())
                    .collect();

                assert!(
                    scenarios.len() >= 3,
                    "{family} {dtype} order {order}: {scenarios:?}"
                );
            }
        }
    }
}

#[test]
fn typed_slice_recipes_remain_required_in_both_orders() {
    let rows = shipping_ledger();

    for dtype in ["f64", "f16", "bf16", "c64", "c128"] {
        for (order, check) in [
            (0, CheckKind::AccuracyOracle),
            (1, CheckKind::GradientOracle),
        ] {
            let scenarios: BTreeSet<_> = rows
                .rows()
                .iter()
                .filter(|row| {
                    row.family() == "index"
                        && row.dtype() == dtype
                        && row.scenario().contains("slice")
                        && row.derivative_order() == order
                        && row.kind() == ObligationKind::SupportedDomain
                        && row.checks().contains(&check)
                })
                .map(|row| row.scenario())
                .collect();

            assert!(
                scenarios.len() >= 3,
                "slice {dtype} order {order}: {scenarios:?}"
            );
        }
    }
}

#[test]
fn bool_integer_index_and_typed_assignment_keep_three_independent_oracle_scenarios() {
    let rows = shipping_ledger();
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let grid = Grid::build(rows.rows(), &facts);

    let scenarios = |family: &str, dtype: &str, order: u32, check: CheckKind| {
        rows.rows()
            .iter()
            .filter(|row| {
                row.family() == family
                    && row.dtype() == dtype
                    && row.derivative_order() == order
                    && row.checks().contains(&check)
            })
            .map(|row| row.scenario())
            .collect::<BTreeSet<_>>()
    };

    for dtype in [
        "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
    ] {
        let expected = if matches!(dtype, "i128" | "u128") {
            Status::ReferenceGap
        } else {
            Status::Supported
        };

        assert_eq!(
            grid.entries["index"].cpu(dtype, Mode::Forward),
            expected,
            "index {dtype}"
        );

        let found = scenarios("index", dtype, 0, CheckKind::AccuracyOracle);
        assert!(found.len() >= 3, "index {dtype}: {found:?}");

        // Bool and integers have no gradient: no VJP row exists for them.
        assert!(rows.rows().iter().all(|row| !(row.family() == "index"
            && row.dtype() == dtype
            && row.derivative_order() == 1)));
    }

    for dtype in ["f64", "f16", "bf16", "c64", "c128"] {
        for (order, mode, check) in [
            (0, Mode::Forward, CheckKind::AccuracyOracle),
            (1, Mode::Vjp, CheckKind::GradientOracle),
        ] {
            assert_eq!(
                grid.entries["set_index"].cpu(dtype, mode),
                Status::Supported,
                "set_index {dtype} {mode:?}"
            );

            let found = scenarios("set_index", dtype, order, check);
            assert!(
                found.len() >= 3,
                "set_index {dtype} order {order}: {found:?}"
            );
        }
    }
}
