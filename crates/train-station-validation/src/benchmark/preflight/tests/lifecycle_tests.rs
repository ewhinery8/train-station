//! Lifecycle controls. Subprocess tests run the three role workers under `libtorch-reference`.

#[cfg(feature = "libtorch-reference")]
use std::path::{Path, PathBuf};

use train_station::runtime::CpuThreading;

use super::super::census::Census;
use super::super::execute::prepare;
#[cfg(feature = "libtorch-reference")]
use super::super::execute::{Execution, completed, reimport};
use super::super::frozen::{LIMITS, staged, values_fixture};
#[cfg(feature = "libtorch-reference")]
use super::super::{PreflightRequest, replay, two_processes};
use super::super::{lifecycle, lifecycle_oracle};
use crate::contract::GraphWords;
use crate::worker::stages::{Stage, StageSet};
use crate::worker::{CaseRequest, EncodedTensor, TimingScope, TimingTicket};

#[test]
fn memory_census_binds_all_sixteen_cases_and_eight_policies_without_aliasing_payloads() {
    let mut census = Census::default();
    for case in 0..16 {
        for policy in 0..8 {
            for small in [false, true] {
                let request = lifecycle::memory((case, policy), (small, true), "memory").unwrap();
                let ticket = request.timing().unwrap();
                let stages = StageSet::decode(request.fixture(), ticket, LIMITS).unwrap();
                stages.validate_request(&request).unwrap();
                assert_eq!(stages.stages()[0].inputs().tensors().len(), 0);
                assert_eq!(request.attributes()[8..12], (case as u32).to_le_bytes());
                assert_eq!(request.attributes()[12..16], (policy as u32).to_le_bytes());
                assert!(prepare(&request.clone().with_timing(ticket.with_warmup(1))).is_err());
                census.insert(&request, "memory-control").unwrap();
            }
        }
    }

    assert_eq!(census.rows.len(), 256);
    assert_eq!(census.duplicate_rows, 0);

    let selected = census
        .rows
        .values()
        .filter(|row| {
            Census::selected(
                row,
                &[TimingScope::ForwardCold],
                &["saved-memory-v1-".into()],
            )
        })
        .count();

    assert_eq!(selected, 16);
    assert_eq!(census.rows.len() - selected, 240);
}

#[test]
fn memory_phase_values_and_gradient_presence_match_the_analytic_oracle_after_regrowth() {
    for case in 0..16 {
        let request = lifecycle::memory((case, 3), (true, true), "memory").unwrap();
        let words = GraphWords::decode(request.attributes()).unwrap();
        let output = crate::benchmark::memory::proof(&[], &words).unwrap();
        let values = output.to_vec::<f64>().unwrap();

        assert_eq!(
            values,
            lifecycle_oracle::memory_packet(case as u32, true),
            "case {case}"
        );

        let encoded = |values: &[f64]| {
            EncodedTensor::new(
                vec![values.len() as u64],
                values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            )
        };
        lifecycle_oracle::validate(&request, &[encoded(&values)]).unwrap();

        let mut corrupted = values.clone();
        corrupted[10] += 1.0;
        assert!(lifecycle_oracle::validate(&request, &[encoded(&corrupted)]).is_err());
    }
}

#[test]
fn process_cold_binds_an_inner_cold_request_and_preserves_the_original_descriptor() {
    let original = process_cold();
    let inner = prepare(&original).unwrap();

    assert_eq!(original.timing().unwrap().scope(), TimingScope::ProcessCold);
    assert_eq!(inner.timing().unwrap().scope(), TimingScope::ForwardCold);
    assert_eq!(inner.case_id(), original.case_id());
    assert_eq!(inner.operation_name(), original.operation_name());
    assert_eq!(inner.attributes(), original.attributes());
    assert_eq!(prepare(&original).unwrap(), inner);

    let original = original.with_force_schedule(("example", "1.0.0"), ("serial", 1));
    assert_eq!(
        prepare(&original).unwrap().force_path(),
        original.force_path()
    );
}

#[test]
#[cfg(feature = "libtorch-reference")]
fn lifecycle_process_cold_three_roles_complete_replay_and_reject_outer_inner_substitution() {
    let original = process_cold();
    let (options, directories) = run(std::slice::from_ref(&original), "process-cold");
    let directory = &directories[0];
    let inner = prepare(&original).unwrap();

    for engine in ["candidate", "libtorch", "pytorch-python-eager"] {
        let outcome = reimport(&directory.join(format!("{engine}.bin")), &inner).unwrap();
        let (facts, _) = completed(&outcome, &inner).unwrap();
        assert!(facts.verify(original.timing().unwrap()).is_err());
    }

    reject_modified_file((directory, "process-cold.txt"), &options, |bytes| {
        bytes.push(b'\n')
    });
}

#[test]
#[cfg(feature = "libtorch-reference")]
fn lifecycle_all_memory_cases_three_roles_complete_and_strict_replay() {
    let requests: Vec<_> = (0..16)
        .map(|case| lifecycle::memory((case, 3), (true, true), "memory").unwrap())
        .collect();
    run(&requests, "memory");
}

#[test]
#[cfg(feature = "libtorch-reference")]
fn lifecycle_handoff_first_and_persistent_three_roles_complete_and_strict_replay() {
    let mut requests = Vec::new();
    for origin in ["workload-ingest-38500000", "workload-ingest-154000000"] {
        for repetitions in [1, 2] {
            requests.push(lifecycle::handoff((origin, 17), repetitions, 1).unwrap());
        }
    }
    run(&requests, "handoff");
}

#[test]
#[cfg(feature = "libtorch-reference")]
fn lifecycle_phase_change_trim_and_no_live_trim_three_roles_complete_and_strict_replay() {
    let requests: Vec<_> = [0, 3, 4, 8]
        .into_iter()
        .flat_map(|policy| {
            [true, false].into_iter().map(move |trim| {
                lifecycle::memory((10, policy), (true, trim), "workload-phase-timing").unwrap()
            })
        })
        .collect();
    run(&requests, "phase-change");
}

#[test]
#[cfg(feature = "libtorch-reference")]
fn lifecycle_two_processes_three_roles_join_and_reject_a_skipped_child() {
    let mut requests = Vec::new();
    for processes in [1, 2] {
        for mlp in [false, true] {
            for workers in [0, 4] {
                requests.push(lifecycle::two_processes((processes, mlp), (true, workers)).unwrap());
            }
        }
    }

    let (options, directories) = run(&requests, "two-processes");
    for (request, directory) in requests.iter().zip(directories) {
        assert!(matches!(two_processes::count(request), Some(1 | 2)));

        reject_modified_file((&directory, "two-processes.tsv"), &options, |bytes| {
            let at = bytes.iter().rposition(|&value| value == b'\n').unwrap();
            bytes.truncate(at);
            let at = bytes.iter().rposition(|&value| value == b'\n').unwrap();
            bytes.truncate(at + 1);
        });
    }
}

fn process_cold() -> CaseRequest {
    staged(
        ("process-cold-add17".into(), "add"),
        Stage::new(
            vec![],
            values_fixture(&[vec![17], vec![17]], ("f32", 0), false),
            None,
        ),
        (
            CpuThreading::HelpersAllowed,
            TimingTicket::new(TimingScope::ProcessCold, 1, 1).with_tracking(0),
        ),
    )
    .unwrap()
}

/// The three role executables. Admission refuses a candidate that loads LibTorch, and this build
/// links it into its own candidate, so `TS_CANDIDATE_WORKER` names one built without
/// `libtorch-reference`; `TS_REFERENCE_WORKER` and `TS_PYTHON` default to this build's reference
/// worker and the repository `.venv` interpreter.
#[cfg(feature = "libtorch-reference")]
pub(in super::super) fn roles() -> (PathBuf, PathBuf, PathBuf) {
    let candidate = std::env::var_os("TS_CANDIDATE_WORKER").expect(
        "TS_CANDIDATE_WORKER names a train-station-candidate built without libtorch-reference",
    );
    let python = std::env::var_os("TS_PYTHON").map_or_else(
        || crate::support_ledger::workspace_root().join(".venv/bin/python"),
        PathBuf::from,
    );

    (
        PathBuf::from(candidate),
        crate::worker::test_worker("TS_REFERENCE_WORKER", "train-station-reference"),
        python,
    )
}

/// The `ml_workloads` export (`TS_WORKLOAD_EXPORT`) that
/// `TS_WORKLOAD_FIXTURES` names; the tests that replay it run only when it is set.
#[cfg(feature = "libtorch-reference")]
pub(in super::super) fn workload_fixtures() -> Option<PathBuf> {
    std::env::var_os("TS_WORKLOAD_FIXTURES").map(PathBuf::from)
}

#[cfg(feature = "libtorch-reference")]
pub(in super::super) fn options(label: &str) -> PreflightRequest {
    let output = std::env::temp_dir().join(format!("preflight-{label}-{}", std::process::id()));
    let (candidate, reference, python) = roles();

    PreflightRequest {
        execute: true,
        matrices: vec![],
        scopes: vec![
            TimingScope::ProcessCold,
            TimingScope::ForwardCold,
            TimingScope::ForwardWarm,
            TimingScope::ForwardBackward,
            TimingScope::BackwardOnly,
        ],
        cases: vec![String::new()],
        output: output.clone(),
        candidate,
        reference,
        python,
        wheel: PathBuf::new(),
        workload_fixtures: None,
    }
}

#[cfg(feature = "libtorch-reference")]
pub(in super::super) fn run(
    requests: &[CaseRequest],
    label: &str,
) -> (PreflightRequest, Vec<PathBuf>) {
    let options = options(label);
    let output = &options.output;
    let execution = Execution::new(&options);
    let mut directories = Vec::new();

    for request in requests {
        assert!(execution.selects(request));

        let identity = execution.run(request).unwrap();
        let directory = output.join("completed").join(identity);

        replay(
            &directory,
            (&options.candidate, &options.reference, &options.python),
        )
        .unwrap();

        reject_modified_file((&directory, "descriptor.bin"), &options, |bytes| {
            let (_, payload) = crate::worker::decode_frame_with(bytes, LIMITS).unwrap();
            let request = CaseRequest::decode(payload, LIMITS).unwrap();

            let changed = request
                .timing()
                .unwrap()
                .with_warmup(request.timing().unwrap().warmup().wrapping_add(1));

            *bytes = request.with_timing(changed).encode(LIMITS).unwrap();
        });

        directories.push(directory);
    }

    (options, directories)
}

#[cfg(feature = "libtorch-reference")]
fn reject_modified_file(
    (directory, file): (&Path, &str),
    options: &PreflightRequest,
    corrupt: impl FnOnce(&mut Vec<u8>),
) {
    let path = directory.join(file);
    let original = std::fs::read(&path).unwrap();
    let mut bytes = original.clone();
    corrupt(&mut bytes);
    std::fs::write(&path, bytes).unwrap();

    assert!(
        replay(
            directory,
            (&options.candidate, &options.reference, &options.python)
        )
        .is_err()
    );

    std::fs::write(path, original).unwrap();
}
