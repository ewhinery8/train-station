//! Typed linspace routing of the construction executor: the case must be the scenario its name
//! states, rows come from the exact oracle, and the legacy count path is not entered.
use std::path::PathBuf;

use train_station::ErrorKind;

use super::super::construction::{execute, linspace_rows, linspace_scenario};
use crate::ValidationErrorKind;
use crate::correctness::linspace_typed::{LinspaceScenario, seed_case};
use crate::correctness::{CheckStatus, SeedCase};
use crate::worker::{
    BackendKind, CandidateCall, CandidateRegistry, IsolatedWorker, WorkerConfiguration,
    WorkerOutcome, WorkerRole, WorkerSettings,
};

const ONE: u32 = 0x3f80_0000;

fn scenario(endpoints: (u32, u32), count: u64) -> LinspaceScenario {
    LinspaceScenario::new(endpoints, count).unwrap()
}

fn candidate_outcome(scenario: &LinspaceScenario) -> WorkerOutcome {
    let result = CandidateRegistry::seed().unwrap().invoke(CandidateCall {
        name: "linspace",
        version: "1.0.0",
        attributes: &scenario.wire().encode(),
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

fn shipped_like() -> [LinspaceScenario; 4] {
    [
        scenario((0xbf80_0000, ONE), 3),
        scenario((0x8000_0000, 0), 5),
        scenario((f32::NAN.to_bits(), ONE), 0),
        scenario((0, ONE), u64::MAX),
    ]
}

#[test]
fn construction_linspace_case_must_match_its_request_and_oracle_outcome() {
    for scenario in shipped_like() {
        let case = seed_case(&scenario);
        assert_eq!(linspace_scenario(&case).unwrap(), scenario);
    }

    let case = seed_case(&shipped_like()[0]);
    let refused = seed_case(&shipped_like()[2]);
    assert_eq!(refused.expected_error_kind, Some(ErrorKind::Shape));

    let mut renamed = case.clone();
    renamed.scenario.push('x');
    let mut wrong_kind = refused.clone();
    wrong_kind.expected_error_kind = Some(ErrorKind::Layout);
    let mut wrong_flag = case.clone();
    wrong_flag.expected_error = true;
    let mut wrong_wire = case.clone();
    wrong_wire.attributes.pop();
    let mut other_wire = case.clone();
    other_wire.attributes = scenario((0, ONE), 3).wire().encode();

    for bad in [renamed, wrong_kind, wrong_flag, wrong_wire, other_wire] {
        assert_eq!(
            linspace_scenario(&bad).unwrap_err().kind(),
            ValidationErrorKind::Setup
        );
    }
}

#[test]
fn construction_linspace_rows_pass_for_the_oracle_outcome_and_fail_for_a_fault() {
    for scenario in shipped_like() {
        let case: SeedCase = seed_case(&scenario);
        let rows = linspace_rows(&case, &scenario, (&candidate_outcome(&scenario), None));
        assert_eq!(rows.len(), case.checks.len());
        // Without a reference run only the native-carrying check of a shipped row is open.
        assert!(
            statuses(&rows)
                .iter()
                .all(|status| *status != CheckStatus::Fail)
        );

        // A different request's outcome is a fault for this scenario.
        let other =
            crate::correctness::execute::tests::construction_linspace::scenario((0, ONE), 4);
        let rows = linspace_rows(&case, &scenario, (&candidate_outcome(&other), None));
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
fn construction_linspace_routing_runs_through_the_candidate_worker() {
    let configuration = WorkerConfiguration::new(
        WorkerRole::Candidate,
        BackendKind::Cpu,
        WorkerSettings::DEFAULT,
    )
    .unwrap();
    let mut worker = IsolatedWorker::spawn(&candidate_binary(), configuration).unwrap();
    worker.handshake(WorkerRole::Candidate).unwrap();

    for scenario in shipped_like() {
        let case = seed_case(&scenario);
        let rows = execute((&mut worker, None), &case, false).unwrap();

        assert_eq!(rows.len(), case.checks.len());
        assert!(
            statuses(&rows)
                .iter()
                .all(|status| *status != CheckStatus::Fail),
            "{}",
            scenario.name()
        );
        assert!(
            rows.iter()
                .all(|row| String::from_utf8_lossy(&row.evidence).contains("typed_linspace="))
        );
    }

    let legacy = crate::correctness::construction::cases("linspace").unwrap();
    let rows = execute((&mut worker, None), &legacy[2], false).unwrap();
    assert!(rows.iter().all(|row| row.status != CheckStatus::Fail));
    assert!(
        rows.iter()
            .all(|row| String::from_utf8_lossy(&row.evidence).contains("constructor=linspace"))
    );
}
