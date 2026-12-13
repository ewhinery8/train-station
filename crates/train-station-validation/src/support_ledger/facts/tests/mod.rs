use crate::correctness::shipping_ledger;
use crate::support_ledger::grid::{EntryKind, Grid, Mode, Status};

use super::CatalogFacts;

#[test]
fn numeric_cast_specialists_preserve_all_existing_source_cells() {
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let cast = facts.operation("cast").unwrap();

    assert_eq!(cast.kernels, 3);
    assert_eq!(cast.dtypes.as_ref().unwrap().len(), 17);
    assert!(cast.derivative_edges);

    let ledger = shipping_ledger();
    let grid = Grid::build(ledger.rows(), &facts);

    for dtype in cast.dtypes.as_ref().unwrap() {
        assert_eq!(
            grid.entries["cast"].cpu(dtype, Mode::Forward),
            Status::Supported,
            "{dtype} forward"
        );

        let expected = if ["f32", "f64", "f16", "bf16", "c64", "c128"].contains(&dtype.as_str()) {
            Status::Supported
        } else {
            Status::Unsupported
        };

        assert_eq!(
            grid.entries["cast"].cpu(dtype, Mode::Vjp),
            expected,
            "{dtype} VJP"
        );
    }
}

#[test]
fn eager_constants_have_all_dtype_cells_without_invented_kernels_or_vjps() {
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let ledger = shipping_ledger();

    let rows: Vec<_> = ledger
        .rows()
        .iter()
        .filter(|row| {
            matches!(row.family(), "ones" | "full" | "fill")
                || crate::correctness::ALLOCATION_FAMILIES.contains(&row.family())
        })
        .cloned()
        .collect();

    let grid = Grid::build(&rows, &facts);
    for family in [
        "ones",
        "full",
        "empty",
        "empty_like",
        "zeros_like",
        "ones_like",
        "full_like",
    ] {
        assert!(facts.operation(family).is_none());
        let entry = &grid.entries[family];
        assert_eq!(entry.kind, EntryKind::LedgerOnly);

        for dtype in facts.dtypes() {
            let status = if matches!(dtype.as_str(), "i128" | "u128") {
                Status::ReferenceGap
            } else {
                Status::Supported
            };

            assert_eq!(entry.cpu(dtype, Mode::Forward), status, "{family} {dtype}");
            assert_eq!(entry.cpu(dtype, Mode::Vjp), Status::Unsupported);
        }
    }

    let fill = facts.operation("fill").unwrap();
    assert!(fill.derivative_edges);
    assert_eq!(fill.kernels, 1);

    for dtype in facts.dtypes() {
        let status = if matches!(dtype.as_str(), "i128" | "u128") {
            Status::ReferenceGap
        } else {
            Status::Supported
        };
        assert_eq!(grid.entries["fill"].cpu(dtype, Mode::Forward), status);

        let gradient = if ["f32", "f64", "f16", "bf16", "c64", "c128"].contains(&dtype.as_str()) {
            Status::Supported
        } else {
            Status::Unsupported
        };
        assert_eq!(grid.entries["fill"].cpu(dtype, Mode::Vjp), gradient);
    }

    assert!(
        crate::support_ledger::parity::findings(&grid, &facts)
            .iter()
            .all(|finding| finding.operation != "fill")
    );
}
