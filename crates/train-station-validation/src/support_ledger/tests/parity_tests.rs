//! Tests for the per-operation parity rule on synthetic ledgers: an open cell blocks, a pending
//! entry covers it, and a stale entry or a LibTorch refusal is handled.

use std::sync::OnceLock;

use crate::correctness::{CheckKind, Ledger, LedgerRow, ObligationKind, ReferenceNote};
use crate::support_ledger::facts::{CatalogFacts, OperationFact};
use crate::support_ledger::grid::{Grid, Mode};
use crate::support_ledger::parity::findings;

fn shipping() -> &'static Ledger {
    // Source, features, and runtime stay fixed for this unit-test process. Retain one
    // immutable catalogue; each test still builds its own facts and mutable grid.
    static LEDGER: OnceLock<Ledger> = OnceLock::new();
    LEDGER.get_or_init(crate::correctness::shipping_ledger)
}

fn supported(operation: &str, dtype: &'static str, order: u32) -> LedgerRow {
    LedgerRow::new_typed(
        (operation, order, "path", "scenario", dtype),
        ObligationKind::SupportedDomain,
        (ReferenceNote::Available, &[CheckKind::ForwardValues]),
    )
}

fn facts(operation: &str, dtypes: &[&str]) -> CatalogFacts {
    let fact = OperationFact {
        name: operation.to_string(),
        version: "1.0.0".to_string(),
        derivative_rule: true,
        derivative_edges: true,
        dtypes: None,
        devices: None,
        kernels: 1,
    };

    CatalogFacts::new(
        vec![fact],
        dtypes.iter().map(|dtype| dtype.to_string()).collect(),
        vec!["cpu".to_string()],
    )
}

/// `add` with forward cells on every dtype except those named in `missing`, and the F32 VJP.
fn add_findings(dtypes: &[&str], missing: &[&str]) -> Vec<(String, Option<Mode>)> {
    let facts = facts("add", dtypes);
    let mut rows = vec![supported("add", "f32", 1)];
    rows.extend(
        dtypes
            .iter()
            .filter(|dtype| !missing.contains(dtype))
            .map(|dtype| supported("add", dtype_name(dtype), 0)),
    );
    let grid = Grid::build(&rows, &facts);

    findings(&grid, &facts)
        .into_iter()
        .map(|finding| (finding.dtype.unwrap_or(finding.reason), finding.mode))
        .collect()
}

fn dtype_name(name: &str) -> &'static str {
    ["f32", "bool", "i64", "u16", "i128"]
        .into_iter()
        .find(|candidate| *candidate == name)
        .expect("a dtype of these tests")
}

#[test]
fn a_ledger_with_every_answered_cell_has_no_finding() {
    assert!(add_findings(&["f32", "bool", "i64"], &[]).is_empty());
}

#[test]
fn an_open_cell_that_libtorch_answers_blocks() {
    let open = add_findings(&["f32", "bool", "i64"], &["i64"]);
    assert_eq!(open, [("i64".to_string(), Some(Mode::Forward))]);
}

#[test]
fn replacing_an_answered_cell_with_future_gap_blocks_require_complete() {
    use crate::support_ledger::SupportLedger;
    use crate::support_ledger::grid::Status;

    let facts = facts("bmm", &["c64"]);
    let mut rows = [supported("bmm", "c64", 0), supported("bmm", "c64", 1)];
    let root = crate::support_ledger::workspace_root();
    let complete = SupportLedger::assemble(&rows, facts.clone(), (&[], &root));
    assert!(complete.is_complete() && complete.parity_findings().is_empty());

    // Regress this accepted parity cell's sole supported evidence to FutureGap.
    // A second row beside valid supported evidence would not remove that evidence.
    rows[0] = LedgerRow::new_typed(
        ("bmm", 0, "path", "scenario", "c64"),
        ObligationKind::FutureGap,
        (ReferenceNote::Available, &[CheckKind::ForwardValues]),
    );
    let regressed = SupportLedger::assemble(&rows, facts, (&[], &root));

    assert_eq!(
        regressed.grid.entries["bmm"].cpu("c64", Mode::Forward),
        Status::FutureGap
    );

    let findings = regressed.parity_findings();
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert_eq!(findings[0].operation, "bmm");
    assert_eq!(findings[0].dtype.as_deref(), Some("c64"));
    assert_eq!(findings[0].mode, Some(Mode::Forward));
    assert_eq!(
        findings[0].reason,
        "cell is future-gap and LibTorch answers it"
    );

    // This is the same acceptance conjunction used by ledger --require-complete.
    assert!(!(regressed.is_complete() && findings.is_empty()));
}

#[test]
fn pairs_libtorch_refuses_and_dtypes_it_lacks_are_not_required() {
    // LIBTORCH_GAPS holds add on u16; LibTorch has no i128 scalar type; neither needs a cell.
    assert!(add_findings(&["f32", "u16", "i128"], &["u16", "i128"]).is_empty());
}

#[test]
fn the_vjp_cell_of_a_float_dtype_is_required_and_integer_backward_is_refused_by_rule() {
    let facts = facts("add", &["f32", "i64"]);
    let rows = [supported("add", "f32", 0), supported("add", "i64", 0)];
    let grid = Grid::build(&rows, &facts);

    let open = findings(&grid, &facts);
    assert_eq!(open.len(), 1, "{open:?}");
    assert_eq!(
        (open[0].dtype.as_deref(), open[0].mode),
        (Some("f32"), Some(Mode::Vjp))
    );
}

#[test]
fn integer_unary_cells_close_parity_including_the_bool_square_wrapper() {
    use crate::support_ledger::grid::Status;

    let ledger = shipping();
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let grid = Grid::build(ledger.rows(), &facts);
    let operations = ["neg", "abs", "sign", "square", "relu"];
    for operation in operations {
        let entry = &grid.entries[operation];
        for dtype in ["i8", "u8", "i16", "i32", "i64"] {
            assert_eq!(entry.cpu(dtype, Mode::Forward), Status::Supported);
            assert_eq!(entry.cpu(dtype, Mode::Vjp), Status::Unsupported);
        }
    }

    for operation in ["sign", "square"] {
        assert_eq!(
            grid.entries[operation].cpu("bool", Mode::Forward),
            Status::Supported
        );
        assert_eq!(
            grid.entries[operation].cpu("bool", Mode::Vjp),
            Status::Unsupported
        );
    }

    assert!(
        findings(&grid, &facts)
            .iter()
            .all(|finding| { !operations.contains(&finding.operation.as_str()) })
    );

    let mut missing = grid;
    missing.entries.get_mut("square").unwrap().cells.remove(&(
        "bool".to_string(),
        "cpu",
        Mode::Forward,
    ));
    assert!(findings(&missing, &facts).iter().any(|finding| {
        finding.operation == "square"
            && finding.dtype.as_deref() == Some("bool")
            && finding.mode == Some(Mode::Forward)
    }));
}

#[test]
fn clamp_cells_close_parity_with_exact_superset_gaps_and_the_bool_wrapper() {
    use crate::support_ledger::grid::Status;

    let ledger = shipping();
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let grid = Grid::build(ledger.rows(), &facts);
    let entry = &grid.entries["clamp"];
    for dtype in ["bool", "i8", "u8", "i16", "i32", "i64"] {
        assert_eq!(entry.cpu(dtype, Mode::Forward), Status::Supported);
        assert_eq!(entry.cpu(dtype, Mode::Vjp), Status::Unsupported);
    }

    for dtype in ["u16", "u32", "u64", "i128", "u128"] {
        assert_eq!(entry.cpu(dtype, Mode::Forward), Status::ReferenceGap);
        assert_eq!(entry.cpu(dtype, Mode::Vjp), Status::Unsupported);
    }

    for dtype in ["f32", "f64", "f16", "bf16"] {
        for mode in [Mode::Forward, Mode::Vjp] {
            assert_eq!(entry.cpu(dtype, mode), Status::Supported);
        }
    }

    assert!(
        findings(&grid, &facts)
            .iter()
            .all(|finding| finding.operation != "clamp")
    );

    let mut missing = grid;
    missing.entries.get_mut("clamp").unwrap().cells.remove(&(
        "bool".to_string(),
        "cpu",
        Mode::Forward,
    ));

    assert!(findings(&missing, &facts).iter().any(|finding| {
        finding.operation == "clamp"
            && finding.dtype.as_deref() == Some("bool")
            && finding.mode == Some(Mode::Forward)
    }));
}

#[test]
fn gather_and_index_select_close_every_value_dtype_cell() {
    use crate::support_ledger::grid::Status;

    let ledger = shipping();
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let grid = Grid::build(ledger.rows(), &facts);
    for family in ["gather", "index_select"] {
        let entry = &grid.entries[family];
        for dtype in facts.dtypes() {
            assert_eq!(
                entry.cpu(dtype, Mode::Forward),
                Status::Supported,
                "{family}/{dtype}"
            );
            if matches!(
                dtype.as_str(),
                "f16" | "bf16" | "f32" | "f64" | "c64" | "c128"
            ) {
                assert_eq!(
                    entry.cpu(dtype, Mode::Vjp),
                    Status::Supported,
                    "{family}/{dtype}"
                );
            }
        }

        assert!(
            findings(&grid, &facts)
                .iter()
                .all(|finding| finding.operation != family)
        );
    }

    let mut missing = grid;
    missing.entries.get_mut("gather").unwrap().cells.remove(&(
        "c128".to_string(),
        "cpu",
        Mode::Vjp,
    ));
    assert!(findings(&missing, &facts).iter().any(|finding| {
        finding.operation == "gather"
            && finding.dtype.as_deref() == Some("c128")
            && finding.mode == Some(Mode::Vjp)
    }));
}

#[test]
fn complex_product_mean_cells_are_supported_and_integer_mean_is_a_reference_gap() {
    use crate::support_ledger::grid::Status;

    let rows = shipping();
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let grid = Grid::build(rows.rows(), &facts);
    for family in ["product", "mean"] {
        let entry = &grid.entries[family];
        for dtype in ["c64", "c128", "f64"] {
            assert_eq!(entry.cpu(dtype, Mode::Forward), Status::Supported);
            assert_eq!(entry.cpu(dtype, Mode::Vjp), Status::Supported);
        }
    }

    for dtype in [
        "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
    ] {
        assert_eq!(
            grid.entries["mean"].cpu(dtype, Mode::Forward),
            Status::ReferenceGap
        );
        assert_eq!(
            grid.entries["mean"].cpu(dtype, Mode::Vjp),
            Status::Unsupported
        );
    }
}

#[test]
fn scatter_and_scatter_add_close_every_value_dtype_cell() {
    use crate::support_ledger::grid::Status;

    let ledger = shipping();
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let grid = Grid::build(ledger.rows(), &facts);
    for family in ["scatter", "scatter_add"] {
        let entry = &grid.entries[family];
        for dtype in facts.dtypes() {
            let status = entry.cpu(dtype, Mode::Forward);
            assert!(
                matches!(status, Status::Supported | Status::ReferenceGap),
                "{family}/{dtype}: {status:?}"
            );

            if matches!(
                dtype.as_str(),
                "f16" | "bf16" | "f32" | "f64" | "c64" | "c128"
            ) {
                assert_eq!(
                    entry.cpu(dtype, Mode::Vjp),
                    Status::Supported,
                    "{family}/{dtype}"
                );
            }
        }

        assert!(
            findings(&grid, &facts)
                .iter()
                .all(|finding| finding.operation != family)
        );
    }

    let mut missing = grid;
    missing
        .entries
        .get_mut("scatter_add")
        .unwrap()
        .cells
        .remove(&("bool".to_string(), "cpu", Mode::Forward));
    assert!(findings(&missing, &facts).iter().any(|finding| {
        finding.operation == "scatter_add"
            && finding.dtype.as_deref() == Some("bool")
            && finding.mode == Some(Mode::Forward)
    }));
}

#[test]
fn complex_rms_norm_and_convolution_cells_are_supported() {
    use crate::support_ledger::grid::Status;

    let rows = shipping();
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let grid = Grid::build(rows.rows(), &facts);
    for family in ["rms_norm", "conv1d", "conv2d"] {
        let entry = &grid.entries[family];
        for dtype in ["c64", "c128"] {
            assert_eq!(entry.cpu(dtype, Mode::Forward), Status::Supported);
            assert_eq!(entry.cpu(dtype, Mode::Vjp), Status::Supported);
        }
    }

    assert!(
        findings(&grid, &facts)
            .iter()
            .all(|finding| finding.operation != "rms_norm")
    );
}

#[test]
fn set_index_closes_every_dtype_cell_and_index_covers_bool_and_integers() {
    use crate::support_ledger::grid::Status;

    let ledger = shipping();
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let grid = Grid::build(ledger.rows(), &facts);
    for family in ["index", "set_index"] {
        let entry = &grid.entries[family];
        for dtype in facts.dtypes() {
            let status = entry.cpu(dtype, Mode::Forward);
            assert!(
                matches!(status, Status::Supported | Status::ReferenceGap),
                "{family}/{dtype}: {status:?}"
            );

            if matches!(
                dtype.as_str(),
                "f16" | "bf16" | "f32" | "f64" | "c64" | "c128"
            ) {
                assert_eq!(
                    entry.cpu(dtype, Mode::Vjp),
                    Status::Supported,
                    "{family}/{dtype}"
                );
            }
        }

        assert!(
            findings(&grid, &facts)
                .iter()
                .all(|finding| finding.operation != family)
        );
    }

    let mut missing = grid;
    missing
        .entries
        .get_mut("set_index")
        .unwrap()
        .cells
        .remove(&("bf16".to_string(), "cpu", Mode::Vjp));
    assert!(findings(&missing, &facts).iter().any(|finding| {
        finding.operation == "set_index"
            && finding.dtype.as_deref() == Some("bf16")
            && finding.mode == Some(Mode::Vjp)
    }));
}

#[test]
fn dtype_argument_operations_are_internal_and_their_families_ledger_only() {
    use crate::support_ledger::grid::{EntryKind, Status};

    let ledger = shipping();
    let facts = CatalogFacts::from_default_runtime().unwrap();
    let grid = Grid::build(ledger.rows(), &facts);
    for (internal, cover) in [
        ("sum_dtype", "sum_dims"),
        ("mean_dtype", "mean"),
        ("product_dtype", "product"),
        ("cumsum_dtype", "cumsum"),
        ("cumprod_dtype", "cumprod"),
        ("norm_dtype", "norm"),
        ("softmax_dtype", "softmax"),
        ("log_softmax_dtype", "log_softmax"),
    ] {
        assert!(facts.operation(internal).is_some(), "{internal}");
        assert_eq!(
            grid.entries[internal].kind,
            EntryKind::Internal {
                covered_by: cover.to_string()
            }
        );
    }

    assert!(grid.unclassified().is_empty());

    let families = [
        "sum_dims_with_dtype",
        "mean_with_dtype",
        "product_with_dtype",
        "norm_with_dtype",
        "cumsum_with_dtype",
        "cumprod_with_dtype",
        "softmax_with_dtype",
        "log_softmax_with_dtype",
    ];
    for family in families {
        let entry = &grid.entries[family];
        assert_eq!(entry.kind, EntryKind::LedgerOnly, "{family}");
        for dtype in ["f64", "f32"] {
            assert_eq!(entry.cpu(dtype, Mode::Forward), Status::Supported);
            assert_eq!(entry.cpu(dtype, Mode::Vjp), Status::Supported);
        }
    }

    let argument_rows: Vec<_> = ledger
        .rows()
        .iter()
        .filter(|row| families.contains(&row.family()))
        .cloned()
        .collect();
    let arguments = Grid::build(&argument_rows, &facts);

    // Explicit dtype arguments do not supply default-operation evidence.
    for family in ["mean", "product"] {
        assert_ne!(
            arguments.entries[family].cpu("f64", Mode::Forward),
            Status::Supported,
            "{family}"
        );
        // The default-dtype operations have separately supported F64 rows.
        for mode in [Mode::Forward, Mode::Vjp] {
            assert_eq!(
                grid.entries[family].cpu("f64", mode),
                Status::Supported,
                "{family}"
            );
        }
    }
}
