//! The three-edge-case floor of R03 as far as the generated ledger can state it: every
//! row-backed operation carries at least three distinct required scenarios.
//!
//! A scenario name is a distinct shape, value, alias or lifecycle class, never a parameter of
//! one case, so the count is a lower bound on edge fixtures. Views recorded only in the ledger
//! (`select`, `unfold`, `index`) and internal helpers are not counted here: their floor
//! evidence lives in the g-family tests and the covering operation's rows.

use std::collections::BTreeSet;

use crate::correctness::{CheckKind, LedgerRow, ObligationKind, ReferenceNote, shipping_ledger};
use crate::support_ledger::facts::CatalogFacts;
use crate::support_ledger::grid::{EntryKind, Grid};

const SCENARIO_FLOOR: usize = 3;

/// Row-backed operations with fewer than the floor of distinct required scenarios, with counts.
fn shortfalls(rows: &[LedgerRow], facts: &CatalogFacts) -> Vec<(String, usize)> {
    let grid = Grid::build(rows, facts);
    let mut short = Vec::new();

    for entry in grid
        .entries
        .values()
        .filter(|entry| entry.kind == EntryKind::Operation)
    {
        let scenarios: BTreeSet<&str> = rows
            .iter()
            .filter(|row| entry.families.iter().any(|family| family == row.family()))
            .filter(|row| row.kind().is_required())
            .map(LedgerRow::scenario)
            .collect();

        if scenarios.len() < SCENARIO_FLOOR {
            short.push((entry.name.clone(), scenarios.len()));
        }
    }

    short
}

#[test]
fn every_row_backed_operation_has_three_distinct_required_scenarios() {
    let ledger = shipping_ledger();
    let facts = CatalogFacts::from_default_runtime().expect("catalog");

    assert_eq!(shortfalls(ledger.rows(), &facts), Vec::new());

    // Fault sensitivity: a ledger holding two scenarios (and an unrequired third) for `add`
    // falls short, so the check is not vacuous.
    let forward = &[CheckKind::ForwardValues];
    let planted: Vec<LedgerRow> = [
        ("first", ObligationKind::SupportedDomain),
        ("second", ObligationKind::SupportedDomain),
        ("third", ObligationKind::FutureGap),
    ]
    .into_iter()
    .map(|(scenario, kind)| {
        LedgerRow::new(
            ("add", 0, "path", scenario),
            kind,
            (ReferenceNote::Available, forward),
        )
    })
    .collect();
    assert_eq!(shortfalls(&planted, &facts), [("add".to_string(), 2)]);
}
