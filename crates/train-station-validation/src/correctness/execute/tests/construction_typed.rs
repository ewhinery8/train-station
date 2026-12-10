//! Typed routing of the construction executor: the case must be the scenario its name states,
//! rows come from the exact oracle, and the legacy count path is not entered.
use std::path::PathBuf;

use train_station::ErrorKind;

use super::super::construction::{execute, typed_rows, typed_scenario};
use crate::ValidationErrorKind;
use crate::contract::{RangeKind, RangePlacement, TypedArange};
use crate::correctness::arange_typed::ArangeScenario;
use crate::correctness::{CheckStatus, SeedCase};
use crate::worker::{
    BackendKind, CandidateCall, CandidateRegistry, IsolatedWorker, WorkerConfiguration,
    WorkerOutcome, WorkerRole, WorkerSettings,
};

fn scenario(
    source: RangeKind,
    bounds: [u128; 3],
    (target, placement): (Option<RangeKind>, RangePlacement),
) -> ArangeScenario {
    ArangeScenario::new(TypedArange::try_new(source, bounds, (target, placement)).unwrap()).unwrap()
}

fn seed_case(scenario: &ArangeScenario) -> SeedCase {
    crate::correctness::arange_typed::seed_case(scenario)
}

fn candidate_outcome(scenario: &ArangeScenario) -> WorkerOutcome {
    let result = CandidateRegistry::seed().unwrap().invoke(CandidateCall {
        name: "arange",
        version: "typed-1.0.0",
        attributes: &scenario.request.encode(),
        inputs: &[],
    });

    match result {
        Ok(tensors) => crate::worker::process::encode_outputs(&tensors).unwrap(),
        Err(error) => WorkerOutcome::Failure {
            kind: error.kind(),
            message: error.message().to_string(),
            operation_kind: error.operation_kind(),
            mutation_atomic: error.mutation_atomic(),
        },
    }
}

fn statuses(rows: &[super::super::CheckRow]) -> Vec<CheckStatus> {
    rows.iter().map(|row| row.status).collect()
}

#[test]
fn construction_typed_case_must_match_its_request_and_oracle_outcome() {
    let values = scenario(RangeKind::I32, [0, 4, 1], (None, RangePlacement::Unplaced));
    let case = seed_case(&values);
    assert_eq!(typed_scenario(&case).unwrap(), values);

    let refused = scenario(RangeKind::I32, [0, 4, 0], (None, RangePlacement::Unplaced));
    assert_eq!(
        seed_case(&refused).expected_error_kind,
        Some(ErrorKind::Shape)
    );
    assert_eq!(typed_scenario(&seed_case(&refused)).unwrap(), refused);

    let foreign = scenario(
        RangeKind::I32,
        [0, 4, 1],
        (None, RangePlacement::UnregisteredDevice),
    );
    assert_eq!(
        seed_case(&foreign).expected_error_kind,
        Some(ErrorKind::Device)
    );
    typed_scenario(&seed_case(&foreign)).unwrap();

    // A renamed case, a wrong declared kind, a wrong flag and a bad wire are each refused.
    let mut renamed = case.clone();
    renamed.scenario.push('x');
    let mut wrong_kind = seed_case(&refused);
    wrong_kind.expected_error_kind = Some(ErrorKind::Device);
    let mut wrong_flag = case.clone();
    wrong_flag.expected_error = true;
    let mut wrong_wire = case.clone();
    wrong_wire.attributes.pop();

    for bad in [renamed, wrong_kind, wrong_flag, wrong_wire] {
        assert_eq!(
            typed_scenario(&bad).unwrap_err().kind(),
            ValidationErrorKind::Setup
        );
    }
}

#[test]
fn construction_typed_rows_pass_for_the_oracle_outcome_and_fail_for_a_fault() {
    for (source, bounds, target, placement) in [
        (
            RangeKind::I8,
            [(-2i128) as u128, 2, 1],
            Some(RangeKind::F32),
            RangePlacement::Unplaced,
        ),
        (
            RangeKind::F64,
            [0, 0x4010_0000_0000_0000, 0x3ff0_0000_0000_0000],
            None,
            RangePlacement::RegisteredCpu,
        ),
        (RangeKind::I32, [0, 4, 0], None, RangePlacement::Unplaced),
        (
            RangeKind::I32,
            [0, 4, 1],
            None,
            RangePlacement::UnregisteredDevice,
        ),
    ] {
        let scenario = scenario(source, bounds, (target, placement));
        let case = seed_case(&scenario);
        let honest = candidate_outcome(&scenario);
        let rows = typed_rows(&case, &scenario, (&honest, None));

        assert_eq!(rows.len(), case.checks.len());

        // Without a reference run only the native-carrying check is inconclusive.
        assert!(
            statuses(&rows)
                .iter()
                .all(|status| matches!(status, CheckStatus::Pass | CheckStatus::Inconclusive))
        );

        // A different request's outcome is a fault for this scenario.
        let other = crate::correctness::arange_typed::ArangeScenario::new(
            TypedArange::try_new(RangeKind::I16, [0, 9, 2], (None, RangePlacement::Unplaced))
                .unwrap(),
        )
        .unwrap();
        let rows = typed_rows(&case, &scenario, (&candidate_outcome(&other), None));
        assert!(
            statuses(&rows)
                .iter()
                .all(|status| *status == CheckStatus::Fail)
        );
        assert!(rows.iter().all(|row| row.reason.is_some()));
    }
}

fn candidate_binary() -> PathBuf {
    let mut path = std::env::current_exe().expect("test executable");
    path.pop();
    path.pop();
    path.push("train-station-candidate");
    path
}

/// The routed executor through a real candidate worker process, including the legacy path.
#[test]
#[ignore = "requires a built train-station-candidate beside the test executable"]
fn construction_typed_routing_runs_through_the_candidate_worker() {
    let configuration = WorkerConfiguration::new(
        WorkerRole::Candidate,
        BackendKind::Cpu,
        WorkerSettings::DEFAULT,
    )
    .unwrap();
    let mut worker = IsolatedWorker::spawn(&candidate_binary(), configuration).unwrap();
    worker.handshake(WorkerRole::Candidate).unwrap();

    for (source, bounds, target, placement) in [
        (
            RangeKind::I8,
            [(-2i128) as u128, 2, 1],
            Some(RangeKind::F32),
            RangePlacement::Unplaced,
        ),
        (
            RangeKind::U128,
            [0, 3, 1],
            Some(RangeKind::U64),
            RangePlacement::RegisteredCpu,
        ),
        (RangeKind::I32, [0, 4, 0], None, RangePlacement::Unplaced),
        (
            RangeKind::I32,
            [0, 4, 1],
            None,
            RangePlacement::UnregisteredDevice,
        ),
    ] {
        let scenario = scenario(source, bounds, (target, placement));
        let case = seed_case(&scenario);
        let rows = execute((&mut worker, None), &case, false).unwrap();

        assert_eq!(rows.len(), case.checks.len());
        assert!(
            statuses(&rows)
                .iter()
                .all(|status| matches!(status, CheckStatus::Pass | CheckStatus::Inconclusive)),
            "{}",
            scenario.name()
        );
    }

    let legacy = crate::correctness::construction::cases("arange").unwrap();
    let rows = execute((&mut worker, None), &legacy[2], false).unwrap();
    // Without a reference the legacy forward-values row is inconclusive; nothing fails.
    assert!(rows.iter().all(|row| row.status != CheckStatus::Fail));
    assert!(
        rows.iter()
            .all(|row| String::from_utf8_lossy(&row.evidence).contains("constructor=arange"))
    );
}
