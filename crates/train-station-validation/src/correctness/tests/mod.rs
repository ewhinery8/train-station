//! Ledger helpers shared by the `dtype_int` and `dtype_f64` family tests.

use std::collections::BTreeSet;

use crate::correctness::cases::SeedCase;

/// Ledger row ids of `family`; `dtype` keeps only the rows of that dtype name when given.
pub(super) fn rows_of(
    ledger: &crate::correctness::Ledger,
    family: &str,
    dtype: Option<&str>,
) -> BTreeSet<String> {
    ledger
        .for_family(family)
        .filter(|row| dtype.is_none_or(|name| row.dtype() == name))
        .map(|row| row.id().to_string())
        .collect()
}

/// A case cannot be seeded without a ledger row, or required without a case: the obligation ids
/// of `cases` are exactly the `required` rows, and `family` must have at least one.
pub(super) fn assert_cases_match_rows(
    family: &str,
    required: &BTreeSet<String>,
    cases: &[SeedCase],
) {
    let seeded: BTreeSet<String> = cases
        .iter()
        .flat_map(|case| case.obligation_ids.clone())
        .collect();

    assert!(!required.is_empty(), "{family}");
    assert_eq!(required, &seeded, "{family}");
}
