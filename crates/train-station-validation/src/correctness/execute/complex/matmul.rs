//! Concrete packed schedules and bitwise forward/seeded-VJP invariance.

use crate::ValidationError;
use crate::correctness::cases::SeedCase;
use crate::correctness::execute::CheckRow;
use crate::correctness::execute::helpers::SplitOutcome;
use crate::correctness::execute::wide::row;
use crate::correctness::oracle::{
    GradBaseline, OracleStatus, enumerate_force_configs, run_invariance,
};
use crate::correctness::{CheckKind, CheckStatus};
use crate::worker::{CaseRequest, IsolatedWorker};

pub(super) fn force_request(
    request: CaseRequest,
    case: &SeedCase,
    (name, version): (&str, &str),
) -> Result<CaseRequest, ValidationError> {
    let configs = enumerate_force_configs(&case.family, 1, &case.fixture)?;
    let config = configs
        .iter()
        .find(|config| config.available && config.name == name)
        .ok_or_else(|| ValidationError::setup("packed complex serial schedule unavailable"))?;

    Ok(request.with_force_schedule(
        (name, version),
        (
            config.configuration.as_deref().expect("packed schedule"),
            config.workers.expect("packed workers"),
        ),
    ))
}

pub(super) fn invariance_row(
    candidate: &mut IsolatedWorker,
    actual: &SplitOutcome,
    request: &CaseRequest,
) -> Result<CheckRow, ValidationError> {
    let baseline = request.seed().map(|seed| GradBaseline {
        slots: actual.grads.as_slice(),
        seed,
    });
    let report = run_invariance(
        candidate,
        &actual.outputs,
        request,
        request.operation_name(),
        if cfg!(feature = "parallel") { 4 } else { 1 },
        baseline,
    )?;

    let status = match report.status() {
        OracleStatus::Pass => CheckStatus::Pass,
        OracleStatus::Fail => CheckStatus::Fail,
        OracleStatus::Inconclusive => CheckStatus::Inconclusive,
    };
    let evidence = format!(
        "complex invariance configs={} mismatches={} hardware_deferred={} ineligible={}\n",
        report.configs_compared(),
        report.bitwise_mismatches(),
        report.hardware_deferred(),
        report.ineligible(),
    );

    Ok(row(
        CheckKind::CanonicalInvariance,
        status,
        report.reason().map(str::to_string),
        report.matched_paths(),
        &evidence,
    ))
}
