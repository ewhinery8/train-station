//! Mask reductions have exact forward evidence and no derivative cells for all dtypes.

use crate::correctness::{CheckKind, ObligationKind, shipping_ledger};
use crate::support_ledger::facts::CatalogFacts;
use crate::support_ledger::grid::{Grid, Mode, Status};
#[test]
fn every_mask_dtype_has_independent_truth_obligations_and_no_vjp() {
    let rows = shipping_ledger();
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let grid = Grid::build(rows.rows(), &facts);

    for family in ["all", "any"] {
        let entry = &grid.entries[family];
        assert!(entry.cells.keys().all(|key| key.2 != Mode::Vjp));
        let fact = facts.operation(family).unwrap();
        let dtypes = fact.dtypes.as_ref().unwrap();
        assert_eq!(dtypes.len(), 17);

        for dtype in dtypes {
            assert_eq!(
                entry.cpu(dtype, Mode::Forward),
                Status::Supported,
                "{family} {dtype}"
            );

            let independent = rows
                .rows()
                .iter()
                .filter(|row| {
                    row.family() == family
                        && row.dtype() == dtype
                        && row.kind() == ObligationKind::SupportedDomain
                        && row.checks().contains(&CheckKind::AccuracyOracle)
                })
                .count();

            assert!(
                independent >= 3,
                "{family} {dtype}: {independent} independent fixtures"
            );
        }
    }
}
