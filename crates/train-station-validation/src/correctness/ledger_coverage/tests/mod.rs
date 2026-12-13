use super::{
    CheckKind, CheckStatus, InconclusiveAllowance, LedgerRow, ObservedCheck,
    inconclusive_allowance, reconcile,
};
use crate::correctness::shipping_ledger;
use crate::correctness::{ObligationKind, ReferenceNote};

#[test]
fn shipping_ledger_records_matrix_and_gaps() {
    let ledger = shipping_ledger();
    let mut ids: Vec<&str> = ledger.rows().iter().map(|row| row.id()).collect();
    let before = ids.len();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), before, "obligation ids must be unique");
    assert!(ledger.rows().iter().any(|row| {
        row.scenario() == "negative_stride" && row.kind() == ObligationKind::ReferenceGap
    }));
    assert!(ledger.required().count() >= 8);
    assert!(ledger.rows().iter().any(|row| {
        row.family() == "linear"
            && row.scenario() == "matrix_bias"
            && row.kind() == ObligationKind::SupportedDomain
    }));
    assert!(ledger.rows().iter().any(|row| {
        row.family() == "bmm"
            && row.scenario() == "unequal_batch"
            && row.kind() == ObligationKind::SupportedDomain
    }));
    assert!(ledger.rows().iter().any(|row| {
        row.family() == "div"
            && row.scenario() == "zero_divisor"
            && row.kind() == ObligationKind::SupportedDomain
    }));
    assert!(
        ledger
            .rows()
            .iter()
            .any(|row| { row.family() == "eq" && row.scenario() == "nan" && row.dtype() == "f32" })
    );
    assert!(ledger.rows().iter().any(|row| {
        row.family() == "logical_and" && row.dtype() == "bool" && row.derivative_order() == 0
    }));

    // F64 is shipped: typed rows for the seed set, a recorded gap for what still refuses F64.
    assert!(ledger.rows().iter().any(|row| {
        row.family() == "add_f64"
            && row.dtype() == "f64"
            && row.scenario() == "mixed_left_f32"
            && row.kind() == ObligationKind::SupportedDomain
    }));

    for family in ["bmm", "linear"] {
        assert!(!ledger.rows().iter().any(|row| {
            row.family() == "dtype_f64_gap" && row.path() == family && row.dtype() == "f64"
        }));
        for dtype in ["f64", "f16", "bf16"] {
            for order in [0, 1] {
                assert!(
                    ledger.rows().iter().any(|row| {
                        (row.family() == family || row.family() == format!("{family}_f64"))
                            && row.dtype() == dtype
                            && row.derivative_order() == order
                            && row.kind() == ObligationKind::SupportedDomain
                    }),
                    "{family}/{dtype}/{order}"
                );
            }
        }
    }

    assert!(!ledger.rows().iter().any(|row| row.scenario() == "f64"));

    let mut seen = std::collections::HashSet::new();
    for row in ledger.rows() {
        assert!(
            seen.insert(row.id().to_string()),
            "duplicate ledger id {}",
            row.id()
        );
    }
    assert!(ledger.rows().iter().any(|row| {
        row.checks().contains(&CheckKind::AccuracyOracle)
            && row.checks().contains(&CheckKind::CanonicalInvariance)
    }));
}

fn pass(kind: CheckKind) -> ObservedCheck {
    ObservedCheck {
        kind,
        status: CheckStatus::Pass,
        certified: None,
        allowance: None,
    }
}

#[test]
fn unsupported_does_not_satisfy_required_domain() {
    let row = LedgerRow::new(
        ("add", 0, "add_cpu_scalar", "contiguous"),
        ObligationKind::SupportedDomain,
        (ReferenceNote::Available, &[CheckKind::ForwardValues]),
    );
    let observed = vec![vec![ObservedCheck {
        kind: CheckKind::ForwardValues,
        status: CheckStatus::Unsupported,
        certified: None,
        allowance: None,
    }]];

    let counts = reconcile(&[&row], &observed).unwrap();
    assert_eq!(counts.unsupported(), 1);
    assert!(!counts.validated_supported_domain());
}

#[test]
fn missing_checks_and_later_failures_cannot_validate() {
    let row = LedgerRow::new(
        ("add", 1, "add_cpu_scalar", "contiguous"),
        ObligationKind::SupportedDomain,
        (
            ReferenceNote::Available,
            &[CheckKind::ForwardValues, CheckKind::Vjp],
        ),
    );
    let passed = pass(CheckKind::ForwardValues);
    let counts = reconcile(&[&row], &[vec![passed]]).unwrap();
    assert_eq!(counts.pending(), 1);
    assert!(!counts.validated_supported_domain());

    let counts = reconcile(
        &[&row],
        &[vec![
            passed,
            ObservedCheck {
                kind: CheckKind::ForwardValues,
                status: CheckStatus::Fail,
                certified: None,
                allowance: Some(InconclusiveAllowance::Midpoint),
            },
            pass(CheckKind::Vjp),
        ]],
    )
    .unwrap();
    assert_eq!(counts.failed(), 1);
    assert_eq!(counts.allowed_midpoint(), 0);
    assert!(!counts.validated_supported_domain());
}

#[test]
fn supported_domain_is_not_workspace_divergence() {
    use super::super::EquivalenceKind;

    assert_ne!(
        ObligationKind::SupportedDomain,
        ObligationKind::WorkspaceDivergence
    );
    assert!(ObligationKind::SupportedDomain.is_required());
    assert!(ObligationKind::WorkspaceDivergence.is_required());
    assert!(!ObligationKind::FutureGap.is_required());
    assert!(ObligationKind::WorkspaceDivergence.is_workspace_divergence());

    let row = LedgerRow::new(
        ("div", 0, "unshipped", "zero_divisor"),
        ObligationKind::WorkspaceDivergence,
        (ReferenceNote::Available, &[CheckKind::ExpectedError]),
    );
    assert_eq!(row.kind().as_str(), "workspace_divergence");
    let observed = vec![vec![pass(CheckKind::ExpectedError)]];
    let counts = reconcile(&[&row], &observed).unwrap();
    assert_eq!((counts.required(), counts.passed()), (1, 1));
    assert_eq!(counts.workspace_divergence(), 1);
    assert_eq!(
        EquivalenceKind::WorkspaceDivergence.as_str(),
        "workspace_divergence"
    );
    assert_ne!(
        EquivalenceKind::Direct,
        EquivalenceKind::WorkspaceDivergence
    );
}

#[test]
fn planted_accuracy_and_invariance_faults_veto_the_seed_ledger() {
    let ledger = shipping_ledger();
    let rows: Vec<_> = ledger.required().collect();
    assert!(rows.iter().any(|row| {
        row.checks().contains(&CheckKind::AccuracyOracle)
            && row.kind() == ObligationKind::SupportedDomain
    }));
    assert!(
        rows.iter()
            .any(|row| row.checks().contains(&CheckKind::CanonicalInvariance))
    );
    assert!(
        rows.iter()
            .any(|row| row.checks().contains(&CheckKind::GradientOracle))
    );

    let divergence = rows
        .iter()
        .filter(|row| row.kind().is_workspace_divergence())
        .count() as u64;
    assert!(divergence > 0);

    let all_pass = rows
        .iter()
        .map(|row| row.checks().iter().copied().map(pass).collect())
        .collect::<Vec<_>>();
    let clean = reconcile(&rows, &all_pass).unwrap();
    assert_eq!(clean.workspace_divergence(), divergence);
    assert!(clean.validated_supported_domain());

    let accuracy = plant(&rows, CheckKind::AccuracyOracle);
    let vetoed = reconcile(&rows, &accuracy).unwrap();
    assert!(vetoed.failed() >= 1);
    assert!(!vetoed.validated_supported_domain());

    let invariance = plant(&rows, CheckKind::CanonicalInvariance);
    let vetoed = reconcile(&rows, &invariance).unwrap();
    assert!(vetoed.failed() >= 1);
    assert!(!vetoed.validated_supported_domain());
}

#[test]
fn accuracy_and_invariance_verdicts_stay_separate() {
    use crate::correctness::oracle::{
        AccuracyReportBuilder, CanonicalKind, InvarianceReport, OracleStatus, ScoreKind,
    };

    let passing = AccuracyReportBuilder {
        status: OracleStatus::Pass,
        score_kind: ScoreKind::Ulp,
        canonical_kind: CanonicalKind::Canonical,
        max_ulp: Some(0),
        ulp_histogram: None,
        bound_ratio_max: None,
        reason: None,
        exactness: "exact",
    }
    .finish();
    let failed_teams = InvarianceReport::from_counts(CanonicalKind::Canonical, 1, 0, 0, 1);
    let report = passing.with_invariance(failed_teams);
    assert_eq!(report.status(), OracleStatus::Pass);
    assert_eq!(report.max_ulp(), Some(0));
    assert!(report.reason().is_none());
    assert_eq!(report.invariance().status(), OracleStatus::Fail);
    assert_eq!(report.acceptance(), OracleStatus::Fail);

    let numerical_fail = AccuracyReportBuilder {
        status: OracleStatus::Fail,
        score_kind: ScoreKind::Ulp,
        canonical_kind: CanonicalKind::Canonical,
        max_ulp: Some(2),
        ulp_histogram: None,
        bound_ratio_max: None,
        reason: Some("ulp limit".to_string()),
        exactness: "exact",
    }
    .finish();
    let teams_pass = InvarianceReport::from_counts(CanonicalKind::Canonical, 2, 0, 0, 0);
    let reverse = numerical_fail.with_invariance(teams_pass);
    assert_eq!(reverse.status(), OracleStatus::Fail);
    assert_eq!(reverse.reason(), Some("ulp limit"));
    assert_eq!(reverse.max_ulp(), Some(2));
    assert_eq!(reverse.invariance().status(), OracleStatus::Pass);
    assert_eq!(reverse.acceptance(), OracleStatus::Fail);

    let row = LedgerRow::new(
        ("pow_scalar", 0, "pow_scalar_cpu_scalar", "tiny"),
        ObligationKind::SupportedDomain,
        (
            ReferenceNote::Available,
            &[CheckKind::AccuracyOracle, CheckKind::CanonicalInvariance],
        ),
    );

    let invariance_only = vec![vec![
        ObservedCheck {
            kind: CheckKind::AccuracyOracle,
            status: CheckStatus::Pass,
            certified: None,
            allowance: None,
        },
        ObservedCheck {
            kind: CheckKind::CanonicalInvariance,
            status: CheckStatus::Fail,
            certified: None,
            allowance: None,
        },
    ]];

    let vetoed = reconcile(&[&row], &invariance_only).unwrap();
    assert!(!vetoed.validated_supported_domain());
    assert_eq!(invariance_only[0][0].status, CheckStatus::Pass);

    let accuracy_only = vec![vec![
        ObservedCheck {
            kind: CheckKind::AccuracyOracle,
            status: CheckStatus::Fail,
            certified: None,
            allowance: None,
        },
        ObservedCheck {
            kind: CheckKind::CanonicalInvariance,
            status: CheckStatus::Pass,
            certified: None,
            allowance: None,
        },
    ]];

    let vetoed = reconcile(&[&row], &accuracy_only).unwrap();
    assert!(!vetoed.validated_supported_domain());
    assert_eq!(accuracy_only[0][1].status, CheckStatus::Pass);
}

#[test]
fn allowed_inconclusives_are_counted_by_reason_and_do_not_hide_a_fail() {
    assert_eq!(
        inconclusive_allowance(
            CheckStatus::Inconclusive,
            Some("oracle-inconclusive rounding midpoint")
        ),
        Some(InconclusiveAllowance::Midpoint)
    );
    assert_eq!(
        inconclusive_allowance(CheckStatus::Inconclusive, Some("oracle-inconclusive bound")),
        Some(InconclusiveAllowance::Midpoint)
    );
    assert_eq!(
        inconclusive_allowance(
            CheckStatus::Inconclusive,
            Some("no VJP oracle (or nonsmooth/not applicable)")
        ),
        Some(InconclusiveAllowance::Nonsmooth)
    );
    assert_eq!(
        inconclusive_allowance(
            CheckStatus::Fail,
            Some("oracle-inconclusive rounding midpoint")
        ),
        None
    );
    assert_eq!(
        inconclusive_allowance(CheckStatus::Inconclusive, Some("shared-leaf graph")),
        None
    );

    let row = LedgerRow::new(
        ("add", 0, "add_cpu_scalar", "contiguous"),
        ObligationKind::SupportedDomain,
        (
            ReferenceNote::Available,
            &[CheckKind::AccuracyOracle, CheckKind::GradientOracle],
        ),
    );

    let allowed = vec![vec![
        ObservedCheck {
            kind: CheckKind::AccuracyOracle,
            status: CheckStatus::Inconclusive,
            certified: None,
            allowance: Some(InconclusiveAllowance::Midpoint),
        },
        ObservedCheck {
            kind: CheckKind::GradientOracle,
            status: CheckStatus::Inconclusive,
            certified: None,
            allowance: Some(InconclusiveAllowance::Nonsmooth),
        },
    ]];

    let counts = reconcile(&[&row], &allowed).unwrap();
    assert_eq!(counts.allowed_midpoint(), 1);
    assert_eq!(counts.allowed_nonsmooth(), 1);
    assert_eq!(counts.inconclusive(), 0);
    assert!(counts.validated_supported_domain());

    let hidden_fail = vec![vec![
        ObservedCheck {
            kind: CheckKind::AccuracyOracle,
            status: CheckStatus::Fail,
            certified: None,
            allowance: Some(InconclusiveAllowance::Midpoint),
        },
        pass(CheckKind::GradientOracle),
    ]];

    let counts = reconcile(&[&row], &hidden_fail).unwrap();
    assert_eq!(counts.failed(), 1);
    assert_eq!(counts.allowed_midpoint(), 0);
    assert!(!counts.validated_supported_domain());
}

fn plant(rows: &[&LedgerRow], kind: CheckKind) -> Vec<Vec<ObservedCheck>> {
    let mut planted = false;

    rows.iter()
        .map(|row| {
            row.checks()
                .iter()
                .copied()
                .map(|check| {
                    if !planted && check == kind {
                        planted = true;
                        ObservedCheck {
                            kind: check,
                            status: CheckStatus::Fail,
                            certified: None,
                            allowance: None,
                        }
                    } else {
                        pass(check)
                    }
                })
                .collect()
        })
        .collect()
}
