//! Typed normal routing of the construction executor: the case must be the scenario its name
//! states, rows come from the exact oracle, and the legacy count path is not entered.
use std::path::PathBuf;

use train_station::ErrorKind;

use super::super::construction::{execute, normal_rows, normal_scenario};
use crate::ValidationErrorKind;
use crate::correctness::arange_typed::NativeOutcome;
use crate::correctness::normal_typed::{NormalScenario, native_of, seed_case};
use crate::correctness::{CheckKind, CheckStatus, SeedCase};
use crate::worker::{
    BackendKind, CandidateCall, CandidateRegistry, IsolatedWorker, WorkerConfiguration,
    WorkerOutcome, WorkerRole, WorkerSettings,
};

const ONE: u32 = 0x3f80_0000;
const KEY: (u64, u64) = (23, 7);

fn scenario(key: (u64, u64), interval: (u32, u32), count: u64) -> NormalScenario {
    NormalScenario::new(key, interval, count).unwrap()
}

fn candidate_outcome(scenario: &NormalScenario) -> WorkerOutcome {
    let result = CandidateRegistry::seed().unwrap().invoke(CandidateCall {
        name: "normal",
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

fn shipped_like() -> [NormalScenario; 4] {
    [
        scenario(KEY, (0, ONE), 3),
        scenario((1, 2), (0x8000_0000, 0), 5),
        scenario(KEY, (f32::NAN.to_bits(), ONE), 0),
        scenario((1, u64::MAX), (0, ONE), 1),
    ]
}

#[test]
fn construction_normal_case_must_match_its_request_and_oracle_outcome() {
    for scenario in shipped_like() {
        let case = seed_case(&scenario);
        assert_eq!(normal_scenario(&case).unwrap(), scenario);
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
    other_key.attributes = scenario(KEY, (0, ONE), 3).wire().encode();
    other_key.attributes[8] ^= 1;
    for bad in [renamed, wrong_kind, wrong_flag, wrong_wire, other_key] {
        assert_eq!(
            normal_scenario(&bad).unwrap_err().kind(),
            ValidationErrorKind::Setup
        );
    }
}

#[test]
fn construction_normal_rows_pass_for_the_oracle_outcome_and_fail_for_a_fault() {
    for scenario in shipped_like() {
        let case: SeedCase = seed_case(&scenario);
        let rows = normal_rows(&case, &scenario, (&candidate_outcome(&scenario), None));
        assert_eq!(rows.len(), case.checks.len());
        assert!(
            statuses(&rows)
                .iter()
                .all(|status| *status == CheckStatus::Pass)
        );

        // A different key's stream is a fault for this scenario.
        let other = self::scenario((24, 7), (0, ONE), 3);
        let rows = normal_rows(&case, &scenario, (&candidate_outcome(&other), None));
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
fn construction_normal_rows_check_the_recorded_native_class() {
    // Shipped as `SameDistribution`: another sampler's payload within the reach of the declared parameters.
    let scenario = scenario((5, 0), (0, ONE), 1);
    assert_eq!(native_of(&scenario), Some(NativeOutcome::SameDistribution));
    let case = seed_case(&scenario);
    let honest = candidate_outcome(&scenario);
    let other = candidate_outcome(&self::scenario((6, 0), (0, ONE), 1));
    let outside = candidate_outcome(&self::scenario((5, 0), (0x42c8_0000, ONE), 1));

    // Without a reference only the native-carrying check is open.
    let rows = normal_rows(&case, &scenario, (&honest, None));
    for row in &rows {
        let expected = if row.kind == CheckKind::ForwardValues {
            CheckStatus::Inconclusive
        } else {
            CheckStatus::Pass
        };
        assert_eq!(row.status, expected, "{:?}", row.kind);
    }
    // Another stream within reach holds the class; identical bytes (that class is `Agrees`), a
    // payload beyond the reach of `(0, 1)` (centered at 100) and a refusal do not.
    for (native, holds) in [
        (&other, true),
        (&honest, false),
        (&outside, false),
        (
            &candidate_outcome(&self::scenario((5, 0), (f32::NAN.to_bits(), ONE), 1)),
            false,
        ),
    ] {
        let rows = normal_rows(&case, &scenario, (&honest, Some(native)));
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
    let rows = normal_rows(&case, &scenario, (&other, Some(&other)));
    assert!(rows.iter().all(|row| row.status == CheckStatus::Fail));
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
fn construction_normal_routing_runs_through_the_candidate_worker() {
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
                .all(|row| String::from_utf8_lossy(&row.evidence).contains("typed_normal="))
        );
    }

    let legacy = crate::correctness::construction::cases("normal").unwrap();
    let rows = execute((&mut worker, None), &legacy[2], false).unwrap();
    assert!(rows.iter().all(|row| row.status != CheckStatus::Fail));
    assert!(
        rows.iter()
            .all(|row| String::from_utf8_lossy(&row.evidence).contains("constructor=normal"))
    );
}
