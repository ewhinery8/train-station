//! Public coverage verdicts must not turn declarations or deferrals into executed parity.

use crate::correctness::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::report::JsonValue;
use crate::support_ledger::spec::CompositionRow;
use crate::support_ledger::{
    CatalogFacts, Mode, OperationFact, Status, SupportLedger, document, render, workspace_root,
};

fn row(operation: &str, order: u32, kind: ObligationKind) -> LedgerRow {
    LedgerRow::new_typed(
        (operation, order, "path", "scenario", "f32"),
        kind,
        (
            ReferenceNote::Available,
            if order == 0 {
                &[CheckKind::ForwardValues]
            } else {
                &[CheckKind::Vjp]
            },
        ),
    )
}

fn ledger(rows: &[LedgerRow], dtypes: &[&str]) -> SupportLedger {
    let facts = CatalogFacts::new(
        vec![OperationFact {
            name: "add".to_string(),
            version: "1.0.0".to_string(),
            derivative_rule: true,
            derivative_edges: true,
            dtypes: None,
            devices: None,
            kernels: 1,
        }],
        dtypes.iter().map(|dtype| dtype.to_string()).collect(),
        vec!["cpu".to_string()],
    );

    SupportLedger::assemble(rows, facts, (&[], &workspace_root()))
}

fn field<'a>(value: &'a JsonValue, name: &str) -> &'a JsonValue {
    value.as_object().unwrap().get(name).unwrap()
}

#[test]
fn complete_coverage_and_deferred_cuda_do_not_claim_executed_parity() {
    let ledger = ledger(
        &[
            row("add", 0, ObligationKind::SupportedDomain),
            row("add", 1, ObligationKind::SupportedDomain),
        ],
        &["f32"],
    );

    assert!(ledger.is_complete());
    for mode in [Mode::Forward, Mode::Vjp] {
        assert_eq!(
            ledger.grid.entries["add"].status(&("f32".into(), "cuda", mode)),
            Status::HardwareDeferred
        );
    }

    let document = document(&ledger).unwrap();
    assert_eq!(
        field(field(&document, "release"), "verdict").as_str(),
        Some("complete")
    );

    let summary = render(&ledger).unwrap().summary;
    assert!(summary.contains("| Open gaps | None |"));
    assert!(!summary.contains("## Open gaps"));

    // Prose wraps at the guide width, so compare with line breaks folded into spaces.
    let prose = summary.split_whitespace().collect::<Vec<_>>().join(" ");
    for qualification in [
        "does not run the programs",
        "records no GPU runs",
        "There is no distributed training",
    ] {
        assert!(prose.contains(qualification), "{qualification}");
    }
}

#[test]
fn a_missing_answered_dtype_blocks_the_public_verdict_without_a_composition_failure() {
    let ledger = ledger(
        &[
            row("add", 0, ObligationKind::SupportedDomain),
            row("add", 1, ObligationKind::SupportedDomain),
        ],
        &["f32", "i64"],
    );

    assert!(ledger.blocking().is_empty());
    assert!(!ledger.is_complete());

    let document = document(&ledger).unwrap();
    let release = field(&document, "release");
    assert_eq!(field(release, "verdict").as_str(), Some("blocked"));
    assert_eq!(
        field(release, "blocking_findings")
            .as_number()
            .unwrap()
            .as_integer(),
        Some(1)
    );

    let summary = render(&ledger).unwrap().summary;
    assert!(summary.contains("| Open gaps | 1 ([list](#open-gaps)) |"));
    assert!(summary.contains(
        "| Operation | `add` | i64 | forward | cell is declared-unvalidated and LibTorch answers it |"
    ));
}

#[test]
fn replacing_supported_evidence_with_future_work_blocks_the_rendered_verdict() {
    let ledger = ledger(
        &[
            row("add", 0, ObligationKind::SupportedDomain),
            row("add", 1, ObligationKind::FutureGap),
        ],
        &["f32"],
    );

    assert!(!ledger.is_complete());

    let summary = render(&ledger).unwrap().summary;
    assert!(summary.contains("## Open gaps"));
    assert!(summary.contains("| Operation | `add` | f32 | vjp | cell is future-gap"));
}

#[test]
fn complete_operation_coverage_does_not_hide_a_missing_composition_test() {
    let complete = ledger(
        &[
            row("add", 0, ObligationKind::SupportedDomain),
            row("add", 1, ObligationKind::SupportedDomain),
        ],
        &["f32"],
    );

    let composition = CompositionRow {
        number: 1,
        name: "missing acceptance",
        primitives: &[],
        recipes: &[],
        tests: &["no/such/composition-test.rs"],
    };

    let incomplete = SupportLedger::assemble(
        &[
            row("add", 0, ObligationKind::SupportedDomain),
            row("add", 1, ObligationKind::SupportedDomain),
        ],
        complete.facts,
        (&[composition], &workspace_root()),
    );

    assert!(incomplete.parity_findings().is_empty());
    assert!(!incomplete.is_complete());

    let summary = render(&incomplete).unwrap().summary;
    assert!(summary.contains("| missing acceptance | **Blocked**"));
    assert!(summary.contains("no/such/composition-test.rs"));
}

#[test]
fn status_definitions_distinguish_obligations_divergences_and_missing_evidence() {
    let document = document(&ledger(&[], &["f32"])).unwrap();
    let definitions = field(&document, "statuses").as_array().unwrap();

    for (status, qualification) in [
        (
            Status::Supported,
            "`train-station-validate validate` runs them",
        ),
        (Status::WorkspaceDivergence, "independent expectation"),
        (Status::ReferenceGap, "independent reference"),
        (Status::FutureGap, "fails the ledger check"),
        (Status::HardwareDeferred, "never counted as supported"),
        (Status::DeclaredUnvalidated, "no validation case"),
        (Status::Unsupported, "fails the ledger check"),
    ] {
        let definition = definitions
            .iter()
            .find(|item| field(item, "name").as_str() == Some(status.as_str()))
            .unwrap();

        assert!(
            field(definition, "meaning")
                .as_str()
                .unwrap()
                .contains(qualification)
        );
    }
}
