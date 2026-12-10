//! Typed randperm routing of the construction executor: the case must be the scenario its name
//! states, rows come from the exact oracle, the recorded native class is re-checked, and the
//! legacy count path is not entered.
use std::path::PathBuf;

use train_station::ErrorKind;

use super::super::construction::execute;
use super::super::construction_randperm::{randperm_rows, randperm_scenario};
use crate::ValidationErrorKind;
use crate::correctness::arange_typed::NativeOutcome;
use crate::correctness::randperm_typed::{RandpermScenario, native_of, seed_case};
use crate::correctness::{CheckKind, CheckStatus, SeedCase};
use crate::worker::{
    BackendKind, CandidateCall, CandidateRegistry, IsolatedWorker, WorkerConfiguration,
    WorkerOutcome, WorkerRole, WorkerSettings,
};

const KEY: (u64, u64) = (23, 7);

fn scenario(key: (u64, u64), count: u64) -> RandpermScenario {
    RandpermScenario::new(key, count).unwrap()
}

fn candidate_outcome(scenario: &RandpermScenario) -> WorkerOutcome {
    let result = CandidateRegistry::seed().unwrap().invoke(CandidateCall {
        name: "randperm",
        version: "splitmix-substreams-v1",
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

fn shipped_like() -> [RandpermScenario; 4] {
    [
        scenario(KEY, 4),
        scenario((1, 2), 5),
        scenario((1, 7), 0),
        scenario((1, u64::MAX), u64::MAX),
    ]
}

#[test]
fn construction_randperm_case_must_match_its_request_and_oracle_outcome() {
    for scenario in shipped_like() {
        let case = seed_case(&scenario);
        assert_eq!(randperm_scenario(&case).unwrap(), scenario);
    }
    let case = seed_case(&shipped_like()[0]);
    let refused = seed_case(&shipped_like()[3]);
    assert_eq!(refused.expected_error_kind, Some(ErrorKind::Shape));

    let mut renamed = case.clone();
    renamed.scenario.push('x');
    let mut wrong_kind = refused.clone();
    wrong_kind.expected_error_kind = Some(ErrorKind::Layout);
    let mut wrong_flag = case.clone();
    wrong_flag.expected_error = true;
    let mut wrong_wire = case.clone();
    wrong_wire.attributes.pop();
    let mut other_key = case.clone();
    other_key.attributes[8] ^= 1;
    let mut other_word = case.clone();
    other_word.attributes[32] ^= 1;
    for bad in [
        renamed, wrong_kind, wrong_flag, wrong_wire, other_key, other_word,
    ] {
        assert_eq!(
            randperm_scenario(&bad).unwrap_err().kind(),
            ValidationErrorKind::Setup
        );
    }
}

#[test]
fn construction_randperm_rows_pass_for_the_oracle_outcome_and_fail_for_a_fault() {
    for scenario in shipped_like() {
        let case: SeedCase = seed_case(&scenario);
        let rows = randperm_rows(&case, &scenario, (&candidate_outcome(&scenario), None));
        assert_eq!(rows.len(), case.checks.len());
        assert!(
            statuses(&rows)
                .iter()
                .all(|status| *status == CheckStatus::Pass)
        );

        // A different key's stream is a fault for this scenario.
        let other = self::scenario((24, 7), 4);
        let rows = randperm_rows(&case, &scenario, (&candidate_outcome(&other), None));
        if scenario.expected_error().is_none() && scenario.name() != other.name() {
            assert!(
                statuses(&rows)
                    .iter()
                    .all(|status| *status == CheckStatus::Fail)
            );
            assert!(rows.iter().all(|row| row.reason.is_some()));
        }
    }
}

#[test]
fn construction_randperm_rows_check_the_recorded_native_class() {
    // Shipped as `SameDistribution`: another shuffle's bijection of `0..8`.
    let scenario = scenario(KEY, 8);
    assert_eq!(native_of(&scenario), Some(NativeOutcome::SameDistribution));
    let case = seed_case(&scenario);
    let honest = candidate_outcome(&scenario);
    let other = candidate_outcome(&self::scenario((24, 7), 8));
    let duplicate = WorkerOutcome::Outputs(vec![crate::worker::EncodedTensor::new(
        vec![8],
        [0i64, 0, 1, 2, 3, 4, 5, 6]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect(),
    )]);
    let refused = candidate_outcome(&self::scenario((1, u64::MAX), u64::MAX));

    // Without a reference only the native-carrying check is open.
    let rows = randperm_rows(&case, &scenario, (&honest, None));
    for row in &rows {
        let expected = if row.kind == CheckKind::ForwardValues {
            CheckStatus::Inconclusive
        } else {
            CheckStatus::Pass
        };
        assert_eq!(row.status, expected, "{:?}", row.kind);
    }
    // Another valid permutation holds the class; identical bytes (that class is `Agrees`), a
    // repeated value and a refusal do not.
    for (native, holds) in [
        (&other, true),
        (&honest, false),
        (&duplicate, false),
        (&refused, false),
    ] {
        let rows = randperm_rows(&case, &scenario, (&honest, Some(native)));
        let carried = rows
            .iter()
            .find(|row| row.kind == CheckKind::ForwardValues)
            .unwrap();
        assert_eq!(
            carried.status,
            if holds {
                CheckStatus::Pass
            } else {
                CheckStatus::Fail
            }
        );
        assert!(
            rows.iter()
                .filter(|row| row.kind != CheckKind::ForwardValues)
                .all(|row| row.status == CheckStatus::Pass)
        );
        let evidence = String::from_utf8_lossy(&carried.evidence).into_owned();
        assert!(
            evidence.contains(&format!("native_holds=Some({holds})")),
            "{evidence}"
        );
    }

    // A candidate fault fails every check whatever the native class.
    let rows = randperm_rows(&case, &scenario, (&duplicate, Some(&other)));
    assert!(rows.iter().all(|row| row.status == CheckStatus::Fail));
    assert!(rows.iter().all(|row| row.kind != CheckKind::Dispatch));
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
fn construction_randperm_routing_runs_through_the_candidate_worker() {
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
                .all(|status| *status == CheckStatus::Pass),
            "{}",
            scenario.name()
        );
        assert!(
            rows.iter()
                .all(|row| String::from_utf8_lossy(&row.evidence).contains("typed_randperm="))
        );
    }

    let legacy = crate::correctness::construction::cases("randperm").unwrap();
    let rows = execute((&mut worker, None), &legacy[2], false).unwrap();
    assert!(rows.iter().all(|row| row.status != CheckStatus::Fail));
    assert!(
        rows.iter()
            .all(|row| String::from_utf8_lossy(&row.evidence).contains("constructor=randperm"))
    );
}
