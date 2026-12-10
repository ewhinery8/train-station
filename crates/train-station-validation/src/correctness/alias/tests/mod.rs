use super::alias_status;
use crate::correctness::CheckStatus;
use crate::correctness::cases::seed_cases_for;

#[test]
fn identity_values_cannot_pass_alias() {
    let cases = seed_cases_for("add", false).unwrap();
    let contiguous = cases
        .iter()
        .find(|case| case.scenario == "contiguous" && case.derivative_order == 0)
        .unwrap();

    let (status, _) = alias_status(contiguous);
    assert_eq!(status, CheckStatus::Inconclusive);
}

#[test]
fn transpose_view_alias_inspects_layout() {
    let cases = seed_cases_for("add", false).unwrap();
    let view = cases
        .iter()
        .find(|case| case.scenario == "view" && case.derivative_order == 0)
        .unwrap();

    let (status, reason) = alias_status(view);
    assert_eq!(status, CheckStatus::Pass, "{reason:?}");
}
