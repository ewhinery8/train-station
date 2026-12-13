//! Typed norm source obligations and the named undefined-derivative divergence.

use std::collections::BTreeSet;

use crate::correctness::{CheckKind, ObligationKind, shipping_ledger};
use crate::support_ledger::facts::CatalogFacts;
use crate::support_ledger::grid::{Grid, Mode, Status};

#[test]
fn norm_real_cells_have_forward_and_vjp_evidence_without_hiding_p0() {
    let rows = shipping_ledger();
    let facts = CatalogFacts::from_default_runtime().expect("catalog");
    let grid = Grid::build(rows.rows(), &facts);
    let entry = &grid.entries["norm"];
    for dtype in ["f64", "f16", "bf16"] {
        assert_eq!(entry.cpu(dtype, Mode::Forward), Status::Supported);
        assert_eq!(entry.cpu(dtype, Mode::Vjp), Status::Supported);

        let typed: Vec<_> = rows
            .rows()
            .iter()
            .filter(|row| row.dtype() == dtype && matches!(row.family(), "norm" | "norm_f64"))
            .collect();
        let scenarios: BTreeSet<_> = typed.iter().map(|row| row.scenario()).collect();
        assert!(scenarios.len() >= 3);
        assert!(
            !typed
                .iter()
                .any(|row| row.kind() == ObligationKind::FutureGap)
        );

        let divergence = typed
            .iter()
            .find(|row| row.derivative_order() == 1 && row.scenario().ends_with("dense_zero_p0"))
            .expect("named p0 divergence");

        assert_eq!(divergence.kind(), ObligationKind::WorkspaceDivergence);
        assert!(divergence.checks().contains(&CheckKind::GradientOracle));
        assert!(!divergence.checks().contains(&CheckKind::Vjp));
    }
}
