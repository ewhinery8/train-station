//! Typed randint routing of the construction executor: the case must be the scenario its name
//! states, rows come from the exact oracle, the recorded native class is re-checked, and the
//! legacy count path is not entered.
use std::path::PathBuf;

use train_station::ErrorKind;

use super::super::construction::execute;
use super::super::construction_randint::{randint_rows, randint_scenario};
use crate::ValidationErrorKind;
use crate::correctness::arange_typed::NativeOutcome;
use crate::correctness::randint_typed::{RandintScenario, native_of, seed_case};
use crate::correctness::{CheckKind, CheckStatus, SeedCase};
use crate::worker::{
    BackendKind, CandidateCall, CandidateRegistry, IsolatedWorker, WorkerConfiguration,
    WorkerOutcome, WorkerRole, WorkerSettings,
};

const KEY: (u64, u64) = (23, 7);

fn scenario(key: (u64, u64), range: (i64, i64), count: u64) -> RandintScenario {
    RandintScenario::new(key, range, count).unwrap()
}

fn candidate_outcome(scenario: &RandintScenario) -> WorkerOutcome {
    let result = CandidateRegistry::seed().unwrap().invoke(CandidateCall {
        name: "randint",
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

fn shipped_like() -> [RandintScenario; 4] {
    [
        scenario(KEY, (-7, 6), 4),
        scenario((1, 2), (i64::MIN, i64::MAX), 5),
        scenario(KEY, (4, 4), 0),
        scenario((1, u64::MAX), (0, 9), 1),
    ]
}

#[test]
fn construction_randint_case_must_match_its_request_and_oracle_outcome() {
    for scenario in shipped_like() {
        let case = seed_case(&scenario);
        assert_eq!(randint_scenario(&case).unwrap(), scenario);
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
    let mut other_key = case.clone();
    other_key.attributes[8] ^= 1;
    let mut other_high = case.clone();
    other_high.attributes[32] ^= 1;

    for bad in [
        renamed, wrong_kind, wrong_flag, wrong_wire, other_key, other_high,
    ] {
        assert_eq!(
            randint_scenario(&bad).unwrap_err().kind(),
            ValidationErrorKind::Setup
        );
    }
}

#[test]
fn construction_randint_rows_pass_for_the_oracle_outcome_and_fail_for_a_fault() {
    for scenario in shipped_like() {
        let case: SeedCase = seed_case(&scenario);
        let rows = randint_rows(&case, &scenario, (&candidate_outcome(&scenario), None));
        assert_eq!(rows.len(), case.checks.len());
        assert!(
            statuses(&rows)
                .iter()
                .all(|status| *status == CheckStatus::Pass)
        );

        // A different key's stream is a fault for this scenario.
        let other = self::scenario((24, 7), (-7, 6), 4);
        let rows = randint_rows(&case, &scenario, (&candidate_outcome(&other), None));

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
fn construction_randint_rows_check_the_recorded_native_class() {
    // Shipped as `SameDistribution`: another sampler's payload inside the declared range.
    let scenario = scenario(KEY, (-7, 6), 3);
    assert_eq!(native_of(&scenario), Some(NativeOutcome::SameDistribution));
    let case = seed_case(&scenario);
    let honest = candidate_outcome(&scenario);
    let other = candidate_outcome(&self::scenario((24, 7), (-7, 6), 3));
    let outside = candidate_outcome(&self::scenario(KEY, (100, 113), 3));
    let refused = candidate_outcome(&self::scenario(KEY, (1, 1), 3));

    // Without a reference only the native-carrying check is open.
    let rows = randint_rows(&case, &scenario, (&honest, None));
    for row in &rows {
        let expected = if row.kind == CheckKind::ForwardValues {
            CheckStatus::Inconclusive
        } else {
            CheckStatus::Pass
        };
        assert_eq!(row.status, expected, "{:?}", row.kind);
    }

    // Another stream inside the range holds the class; identical bytes (that class is
    // `Agrees`), a payload beyond the range and a refusal do not.
    for (native, holds) in [
        (&other, true),
        (&honest, false),
        (&outside, false),
        (&refused, false),
    ] {
        let rows = randint_rows(&case, &scenario, (&honest, Some(native)));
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
    let rows = randint_rows(&case, &scenario, (&outside, Some(&other)));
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
fn construction_randint_routing_runs_through_the_candidate_worker() {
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
                .all(|row| String::from_utf8_lossy(&row.evidence).contains("typed_randint="))
        );
    }

    let legacy = crate::correctness::construction::cases("randint").unwrap();
    let rows = execute((&mut worker, None), &legacy[2], false).unwrap();
    assert!(rows.iter().all(|row| row.status != CheckStatus::Fail));
    assert!(
        rows.iter()
            .all(|row| String::from_utf8_lossy(&row.evidence).contains("constructor=randint"))
    );
}
