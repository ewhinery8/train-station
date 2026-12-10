//! Source-backed real logsumexp cells remain distinct from pending complex parity.

use crate::correctness::{CheckKind, ObligationKind, shipping_ledger};
use crate::support_ledger::facts::CatalogFacts;
use crate::support_ledger::grid::{Grid, Mode, Status};

#[test]
fn logsumexp_real_cells_have_forward_and_seeded_vjp_obligations() {
    let rows = shipping_ledger();
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let grid = Grid::build(rows.rows(), &facts);
    let entry = &grid.entries["logsumexp"];
    for dtype in ["f64", "f16", "bf16"] {
        assert_eq!(entry.cpu(dtype, Mode::Forward), Status::Supported);
        assert_eq!(entry.cpu(dtype, Mode::Vjp), Status::Supported);

        let typed: Vec<_> = rows
            .rows()
            .iter()
            .filter(|row| {
                row.dtype() == dtype && matches!(row.family(), "logsumexp" | "logsumexp_f64")
            })
            .collect();

        assert!(typed.len() >= 6);
        assert!(
            typed
                .iter()
                .all(|row| row.kind() == ObligationKind::SupportedDomain)
        );

        for (order, check) in [
            (0, CheckKind::AccuracyOracle),
            (1, CheckKind::GradientOracle),
        ] {
            assert!(
                typed
                    .iter()
                    .any(|row| row.derivative_order() == order && row.checks().contains(&check))
            );
        }
    }
}
