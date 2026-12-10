use super::RunReconciliation;
use crate::correctness::artifacts::ArtifactBinder;
use crate::correctness::{CheckKind, CheckStatus, CoverageCounts};
use crate::report::parse_json;

#[test]
fn projection_receipts_preserve_raw_failures_and_leave_other_failures_blocking() {
    let root =
        std::env::temp_dir().join(format!("projection-reconciliation-{}", std::process::id()));
    let binder = ArtifactBinder::new(root.clone()).unwrap();
    binder
        .write(("ledger", "ledger.txt", "txt"), b"unchanged ledger")
        .unwrap();

    let mut report = RunReconciliation::default();
    for family in ["bmm_f64", "linear_f64"] {
        report.note(
            &format!("{family}-large_team-1-vjp"),
            (CheckKind::Vjp, CheckStatus::Fail, true),
        );
    }
    report.note(
        "bmm_f64-matrix-1-vjp",
        (CheckKind::Vjp, CheckStatus::Fail, false),
    );
    report.note(
        "bmm_f64-large_team-1-gradient_oracle",
        (CheckKind::GradientOracle, CheckStatus::Fail, true),
    );

    let coverage = CoverageCounts::tally((2, 2), (0, 0, 0, 0), (0, 0));
    report.write(&binder, coverage).unwrap();

    let bytes = std::fs::read(root.join("ledger-reconciliation.json")).unwrap();
    let object = parse_json(&bytes).unwrap();
    let object = object.as_object().unwrap();
    let number = |name| {
        object
            .get(name)
            .unwrap()
            .as_number()
            .unwrap()
            .as_integer()
            .unwrap()
    };

    assert_eq!(number("raw_failed_checks"), 4);
    assert_eq!(number("certified_native_error_checks"), 2);
    assert_eq!(number("blocking_failed_checks"), 2);
    assert_eq!(object.get("parity").unwrap().as_str(), Some("not_claimed"));
    assert_eq!(
        object.get("raw_status_preserved").unwrap().as_bool(),
        Some(true)
    );

    std::fs::remove_dir_all(root).unwrap();
}
