//! Real subprocess controls for the shared lifecycle protocol, never a timing panel.

use std::path::PathBuf;

use train_station::CpuThreading;

use super::super::census::digest;
use super::super::launch::Launcher;
use super::super::python::{self, RequestIdentity};
use crate::worker::stages::{Stage, StageSet};
use crate::worker::{
    CaseRequest, EncodedTensor, ProtocolLimits, PublicationSlot, RunKind, TimingPattern,
    TimingScope, TimingTicket, WorkerOutcome, decode_frame,
};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn fixture((rows, columns): (usize, usize), tracked: bool) -> Fixture {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();
    for ordinal in 0..2 {
        let name = format!("operand{ordinal}");
        bases.push(StorageBase::typed(
            &name,
            "f64",
            (
                vec![rows, columns],
                (0..rows * columns)
                    .flat_map(|index| ((index as f64 - 2.0) * 0.25 + ordinal as f64).to_le_bytes())
                    .collect(),
            ),
        ));

        tensors.push(FixtureTensor::new(
            &name,
            TensorLayout {
                shape: vec![columns, rows],
                byte_strides: vec![8, columns as isize * 8],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.clone(),
                leaf_id: tracked.then_some(name.clone()),
                view_recipe: ViewRecipe::Transpose { dim0: 0, dim1: 1 },
            },
        ));
    }

    Fixture::new(bases, tensors)
}

fn seed(rows: usize) -> Fixture {
    Fixture::new(
        vec![StorageBase::typed(
            "seed",
            "f64",
            (
                vec![3, rows],
                (0..3 * rows)
                    .flat_map(|index| ((index as f64 - 2.0) * 0.125).to_le_bytes())
                    .collect(),
            ),
        )],
        vec![FixtureTensor::new(
            "seed",
            TensorLayout {
                shape: vec![3, rows],
                byte_strides: vec![rows as isize * 8, 8],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "seed".into(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        )],
    )
}

fn request(scope: TimingScope, alternating: bool, caller_only: bool) -> CaseRequest {
    let tracked = matches!(
        scope,
        TimingScope::ForwardBackward | TimingScope::BackwardOnly | TimingScope::RetainedBackward
    );

    let ticket = TimingTicket::new(scope, 2, if caller_only { 4 } else { 1 })
        .with_warmup(1)
        .with_tracking(if tracked { 3 } else { 0 })
        .with_shape((2, [3, 2, 1]), (2, [3, 2, 1]))
        .with_pattern(if alternating {
            TimingPattern::AlternatingShape
        } else {
            TimingPattern::Repeated
        });

    let stages = if alternating {
        vec![(2, 3), (3, 2)]
    } else {
        vec![(2, 3)]
    }
    .into_iter()
    .map(|dimensions| {
        Stage::new(
            Vec::new(),
            fixture(dimensions, tracked),
            tracked.then(|| seed(dimensions.0)),
        )
    })
    .collect();

    let stages = StageSet::new(
        if caller_only {
            CpuThreading::CallerOnly
        } else {
            CpuThreading::HelpersAllowed
        },
        stages,
    );

    CaseRequest::new(
        format!(
            "b3-shared-{}-alternate{alternating}-caller{caller_only}",
            scope.as_str()
        ),
        ("mul_f64", "1.0.0"),
        (
            Vec::new(),
            stages.encode(ticket, ProtocolLimits::DEFAULT).unwrap(),
        ),
    )
    .with_run_kind(RunKind::DispatchProof)
    .with_timing(ticket)
}

fn publications(
    outcome: &WorkerOutcome,
    request: &CaseRequest,
) -> (Vec<PublicationSlot>, Vec<EncodedTensor>) {
    let WorkerOutcome::Completed {
        facts,
        publications,
        ..
    } = outcome
    else {
        panic!("no completed lifecycle: {outcome:?}");
    };

    facts.verify(request.timing().unwrap()).unwrap();
    let ticket = request.timing().unwrap();
    assert_eq!(
        facts.owner_calls(),
        vec![ticket.iterations(); ticket.owners().max(1) as usize]
    );
    assert!(facts.output_bytes() > 0);

    let stages = StageSet::decode(request.fixture(), ticket, ProtocolLimits::DEFAULT).unwrap();
    let workers = if stages.helper_permission() == CpuThreading::CallerOnly {
        1
    } else {
        crate::worker::granted_workers(ticket.workers())
    };

    assert_eq!(facts.effective_workers(), workers);
    assert!(!facts.slots().is_empty());
    assert!(!publications.is_empty());

    (facts.slots().to_vec(), publications.clone())
}

#[test]
#[ignore = "requires preserved independent candidate, source-matched native shim and pinned Python environment"]
fn real_three_role_stages_reimport_values_seeded_gradients_and_natural_exits() {
    let requests = [
        TimingScope::ForwardWarm,
        TimingScope::ForwardCold,
        TimingScope::ForwardBackward,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
    ]
    .into_iter()
    .map(|scope| request(scope, false, true))
    .chain([
        request(TimingScope::ForwardWarm, true, true),
        request(TimingScope::ForwardWarm, false, false),
    ])
    .collect::<Vec<_>>();

    run_real_roles(requests, "shared-stages");
}

#[test]
#[ignore = "requires preserved independent candidate, source-matched native shim and pinned Python environment"]
fn real_three_role_cold_adamw_uses_the_controller_producer_and_complete_state_packet() {
    let request = super::super::resolve::cold_adamw(2, 3).unwrap();

    let matrix =
        super::super::matrix::Matrix::read(&[crate::benchmark::preflight::catalog_path()]).unwrap();

    let definition = matrix
        .definitions
        .iter()
        .find(|definition| definition.id == "workload-adamw-packed")
        .unwrap();
    assert!(request.case_id().starts_with(&definition.case_filter));

    run_real_roles(vec![request], "cold-adamw");
}

#[test]
#[ignore = "requires preserved independent candidate, source-matched native shim and pinned Python environment"]
fn real_three_role_fanout_completes_each_owners_seeded_backward() {
    let request = request(TimingScope::ForwardBackward, false, true);
    let ticket = request.timing().unwrap().with_owners(2);
    run_real_roles(vec![request.with_timing(ticket)], "shared-fanout");
}

fn run_real_roles(requests: Vec<CaseRequest>, label: &str) {
    let required =
        |name| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("missing {name}")));

    let root = required("TMPDIR").join(format!("b3-{label}-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();

    let candidate = required("FR_CANDIDATE");
    let native = required("FR_NATIVE_WORKER");
    let executable = required("FR_PYTHON");

    let adapter = crate::support_ledger::workspace_root()
        .join("crates/train-station-validation/python/reference.py");
    let provenance = root.join("python.json");
    let workers = crate::worker::granted_workers(0);

    let mut expected = Vec::new();
    let mut python_requests = Vec::new();
    let mut pids = Vec::new();

    for launcher in [
        Launcher::Candidate(&candidate),
        Launcher::Native(&native),
        Launcher::Python {
            executable: &executable,
            adapter: &adapter,
            provenance: &provenance,
            resolved_workers: workers,
        },
    ] {
        let mut worker = launcher.spawn().unwrap();
        worker.handshake(launcher.role()).unwrap();

        for (index, request) in requests.iter().enumerate() {
            let bytes = request.encode(ProtocolLimits::DEFAULT).unwrap();
            std::fs::write(root.join(format!("request{index}.bin")), &bytes).unwrap();

            let outcome = worker.execute(request).unwrap();
            let frame = outcome
                .encode(request.case_id(), ProtocolLimits::DEFAULT)
                .unwrap();

            let (_, payload) = decode_frame(&frame).unwrap();
            let (case, decoded) = WorkerOutcome::decode(payload, ProtocolLimits::DEFAULT).unwrap();
            assert_eq!(case, request.case_id());
            assert_eq!(decoded, outcome);

            let mut trailing = payload.to_vec();
            trailing.push(0);
            assert!(WorkerOutcome::decode(&trailing, ProtocolLimits::DEFAULT).is_err());

            std::fs::write(
                root.join(format!("{}-{index}.bin", launcher.engine_id())),
                &frame,
            )
            .unwrap();

            let observed = publications(&outcome, request);
            if launcher == Launcher::Candidate(&candidate) {
                expected.push(observed);
            } else {
                assert_eq!(
                    observed,
                    expected[index],
                    "{} {}",
                    launcher.engine_id(),
                    request.case_id()
                );
            }

            if matches!(launcher, Launcher::Python { .. }) {
                let ticket = request.timing().unwrap();
                let stages =
                    StageSet::decode(request.fixture(), ticket, ProtocolLimits::DEFAULT).unwrap();

                let effective_workers = if stages.helper_permission() == CpuThreading::CallerOnly {
                    1
                } else {
                    crate::worker::granted_workers(ticket.workers())
                };

                python_requests.push(RequestIdentity {
                    case_id: request.case_id().into(),
                    request_sha256: digest(&bytes),
                    fixture_sha256: digest(request.fixture()),
                    outcome_sha256: digest(&frame),
                    owner_calls: vec![
                        request.timing().unwrap().iterations();
                        request.timing().unwrap().owners().max(1) as usize
                    ],
                    effective_workers,
                    executed_device: "cpu".into(),
                });
            }
        }

        let exit = worker.finish().unwrap();
        assert_eq!(exit.code(), 0);
        assert!(!exit.stderr_truncated());
        pids.push(exit.pid());
    }

    python::verify(
        &provenance,
        (&executable, &adapter, workers),
        &python_requests,
    )
    .unwrap();

    let original = std::fs::read(&provenance).unwrap();
    let swapped = String::from_utf8(original.clone())
        .unwrap()
        .replace("pytorch-python-eager", "libtorch");
    let negative = root.join("python-swapped.json");
    std::fs::write(&negative, swapped).unwrap();

    assert!(
        python::verify(
            &negative,
            (&executable, &adapter, workers),
            &python_requests
        )
        .is_err()
    );

    let mut changed = python_requests.clone();
    changed[0].owner_calls[0] += 1;
    assert!(python::verify(&provenance, (&executable, &adapter, workers), &changed).is_err());

    std::fs::write(
        root.join("process-exits.txt"),
        format!("successful natural process exits: {pids:?}\n"),
    )
    .unwrap();
    std::fs::write(
        root.join("proof-summary.txt"),
        format!(
            "B3 shared-stage proof: {} requests x 3 real roles; strict re-import and swapped-engine/lifecycle rejection\n",
            requests.len(),
        ),
    )
    .unwrap();
}
