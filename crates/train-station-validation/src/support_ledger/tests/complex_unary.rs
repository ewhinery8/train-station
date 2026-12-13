//! Complex unary B keeps the existing supported cells and independent oracle obligations.

use crate::correctness::{CheckKind, ObligationKind, shipping_ledger};
use crate::support_ledger::{CatalogFacts, Grid, Mode, Status};

#[test]
fn unary_b_cells_preserve_both_widths_and_seeded_oracle_obligations() {
    let ledger = shipping_ledger();
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let grid = Grid::build(ledger.rows(), &facts);
    let mut supported_cells = 0;
    for family in [
        "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh",
        "atanh", "sigmoid", "silu",
    ] {
        let entry = &grid.entries[family];

        for dtype in ["c64", "c128"] {
            assert!(!ledger.rows().iter().any(|row| {
                row.family() == "dtype_complex_gap" && row.path() == family && row.dtype() == dtype
            }));

            for (order, mode) in [(0, Mode::Forward), (1, Mode::Vjp)] {
                let rows: Vec<_> = ledger
                    .rows()
                    .iter()
                    .filter(|row| {
                        row.family() == family
                            && row.dtype() == dtype
                            && row.derivative_order() == order
                    })
                    .collect();
                if family == "silu" && order == 1 {
                    assert_eq!(entry.cpu(dtype, mode), Status::Unsupported);
                    assert!(rows.is_empty(), "complex silu must refuse recording");
                    continue;
                }

                assert_eq!(entry.cpu(dtype, mode), Status::Supported);
                assert!(rows.len() >= 6, "{family}/{dtype}/{order}");

                for row in rows {
                    assert_eq!(row.kind(), ObligationKind::SupportedDomain);

                    let required: &[CheckKind] = if order == 0 {
                        &[CheckKind::ForwardValues, CheckKind::AccuracyOracle]
                    } else {
                        &[
                            CheckKind::Vjp,
                            CheckKind::GradientState,
                            CheckKind::GradientOracle,
                        ]
                    };

                    for check in required {
                        assert!(row.checks().contains(check), "{}: {check:?}", row.id());
                    }
                }

                supported_cells += 1;
            }
        }
    }

    assert_eq!(supported_cells, 54);
}
