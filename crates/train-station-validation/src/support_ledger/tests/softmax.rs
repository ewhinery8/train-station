//! Real softmax cells carry forward, seeded VJP and independent accuracy obligations.

use crate::correctness::{CheckKind, ObligationKind, shipping_ledger};
use crate::support_ledger::facts::CatalogFacts;
use crate::support_ledger::grid::{Grid, Mode, Status};

#[test]
fn softmax_real_cells_have_forward_and_seeded_vjp_obligations() {
    let rows = shipping_ledger();
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let grid = Grid::build(rows.rows(), &facts);

    for family in ["softmax", "log_softmax"] {
        let entry = &grid.entries[family];

        for dtype in ["f64", "f16", "bf16"] {
            assert_eq!(entry.cpu(dtype, Mode::Forward), Status::Supported);
            assert_eq!(entry.cpu(dtype, Mode::Vjp), Status::Supported);

            let typed: Vec<_> = rows
                .rows()
                .iter()
                .filter(|row| {
                    row.dtype() == dtype
                        && (row.family() == family
                            || row.family().strip_suffix("_f64") == Some(family))
                })
                .collect();

            assert!(typed.len() >= 6);

            for row in &typed {
                let native_conflict = row.scenario() == "half_f16_log_softmax_transposed_axis0"
                    && row.derivative_order() == 1;

                assert_eq!(
                    row.kind(),
                    if native_conflict {
                        ObligationKind::WorkspaceDivergence
                    } else {
                        ObligationKind::SupportedDomain
                    },
                    "{}",
                    row.id()
                );
            }

            assert_eq!(
                typed
                    .iter()
                    .filter(|row| row.kind() == ObligationKind::WorkspaceDivergence)
                    .count(),
                usize::from(family == "log_softmax" && dtype == "f16")
            );

            for (order, check) in [
                (0, CheckKind::AccuracyOracle),
                (1, CheckKind::GradientOracle),
            ] {
                assert!(typed.iter().any(|row| row.derivative_order() == order && row.checks().contains(&check)));
            }
        }
    }
}
