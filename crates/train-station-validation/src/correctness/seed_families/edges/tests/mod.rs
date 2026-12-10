use std::collections::BTreeSet;

use super::*;

/// Every row of the table is required and has a case, and the cases name no other row.
#[test]
fn edge_rows_and_seed_cases_are_the_same_set() {
    let ledger = crate::correctness::shipping_ledger();
    let families = edge_matrix::BINARY_FAMILIES
        .iter()
        .chain(edge_matrix::SOFTMAX_FAMILIES)
        .chain(&["clamp", "linear", "mean", "var", "std"]);

    for &family in families {
        let refusals = edge_matrix::MEAN_ERRORS
            .iter()
            .filter(|_| family == "mean")
            .chain(
                edge_matrix::LINEAR_ERRORS
                    .iter()
                    .filter(|_| family == "linear"),
            )
            .chain(
                edge_matrix::VAR_ERRORS
                    .iter()
                    .filter(|_| matches!(family, "var" | "std")),
            )
            .map(|&(name, _)| name);

        let names: BTreeSet<&str> = edge_matrix::edges_of(family)
            .into_iter()
            .map(|(name, _)| name)
            .chain(refusals)
            .collect();

        let wanted: BTreeSet<(u32, String)> = ledger
            .for_family(family)
            .filter(|row| names.contains(row.scenario()))
            .map(|row| (row.derivative_order(), row.scenario().to_string()))
            .collect();

        let built: BTreeSet<(u32, String)> = edge_cases(family)
            .unwrap()
            .iter()
            .map(|case| (case.derivative_order, case.scenario.clone()))
            .collect();

        assert!(!wanted.is_empty(), "{family}");
        assert_eq!(wanted, built, "{family}");
    }
}
