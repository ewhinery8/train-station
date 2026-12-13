//! Bounded untimed protocol smokes through all three real role launchers.

use std::path::{Path, PathBuf};

use train_station::runtime::CpuThreading;

use super::census::digest;
use super::frozen::LIMITS;
use super::launch::Launcher;
use super::python::{self, RequestIdentity};
use super::workload_oracle::PreparedOracle;
use super::{PreflightRequest, io_error};
use crate::ValidationError;
use crate::correctness::{
    CheckStatus, ComparisonPolicy, WidePolicy, compare_values, compare_wide_values, value_policy,
    vjp_policy, wide_gradient_policy,
};
use crate::worker::stages::StageSet;
use crate::worker::{
    CaseRequest, EncodedTensor, PublicationRole, PublicationSlot, RunKind, TimingPattern,
    TimingScope, WorkerOutcome,
};

#[derive(Clone, Debug)]
pub(super) struct Execution {
    candidate: PathBuf,
    reference: PathBuf,
    python: PathBuf,
    adapter: PathBuf,
    output: PathBuf,
    cases: Vec<String>,
    scopes: Vec<TimingScope>,
}

impl Execution {
    pub(super) fn new(request: &PreflightRequest) -> Self {
        Self {
            candidate: request.candidate.clone(),
            reference: request.reference.clone(),
            python: request.python.clone(),
            adapter: crate::support_ledger::workspace_root()
                .join("crates/train-station-validation/python/reference.py"),
            output: request.output.join("completed"),
            cases: request.cases.clone(),
            scopes: request.scopes.clone(),
        }
    }

    pub(super) fn selects(&self, request: &CaseRequest) -> bool {
        request
            .timing()
            .is_some_and(|ticket| self.scopes.contains(&ticket.scope()))
            && self
                .cases
                .iter()
                .any(|prefix| request.case_id().starts_with(prefix))
    }

    pub(super) fn run(&self, original: &CaseRequest) -> Result<String, ValidationError> {
        if let Some(count) = super::two_processes::count(original) {
            return super::two_processes::run(self, original, count);
        }

        self.run_single(original, None)
    }

    pub(super) fn directory(&self, identity: &str) -> PathBuf {
        self.output.join(identity)
    }

    pub(super) fn for_process(&self, identity: &str, index: usize) -> Self {
        let mut execution = self.clone();
        execution.output = self.output.join(identity).join(format!("process{index}"));
        execution
    }

    pub(super) fn run_single(
        &self,
        original: &CaseRequest,
        gate: Option<&super::two_processes::Gate>,
    ) -> Result<String, ValidationError> {
        let request = prepare(original)?;
        let bytes = request.encode(LIMITS)?;

        let identity = if original
            .timing()
            .is_some_and(|ticket| ticket.scope() == TimingScope::ProcessCold)
        {
            digest(&original.encode(LIMITS)?)
        } else {
            digest(&bytes)
        };

        let directory = self.output.join(&identity);
        std::fs::create_dir_all(&directory).map_err(io_error)?;
        std::fs::write(directory.join("request.bin"), &bytes).map_err(io_error)?;
        std::fs::write(directory.join("descriptor.bin"), original.encode(LIMITS)?)
            .map_err(io_error)?;

        let oracle = PreparedOracle::capture(&self.reference, &request, &directory)?;
        let provenance = directory.join("python.json");
        let workers = crate::worker::granted_workers(0);
        let mut expected: Option<(Vec<PublicationSlot>, Vec<EncodedTensor>)> = None;
        let mut python_identity = None;
        let mut exits =
            String::from("engine\tpid\tcode\texecutable_sha256\trequest_sha256\toutcome_sha256\n");

        for launcher in [
            Launcher::Candidate(&self.candidate),
            Launcher::Native(&self.reference),
            Launcher::Python {
                executable: &self.python,
                adapter: &self.adapter,
                provenance: &provenance,
                resolved_workers: workers,
            },
        ] {
            let mut worker = launcher.spawn()?;
            worker.handshake(launcher.role())?;

            if let Some(gate) = gate {
                gate.ready(launcher.engine_id(), worker.id())?;
            }

            let outcome = worker.execute(&request)?;

            if cfg!(target_os = "linux") {
                let maps = worker.loader_maps()?;
                if matches!(launcher, Launcher::Candidate(_)) && maps.contains("libtorch") {
                    return Err(invalid("independent candidate loaded LibTorch"));
                }
                if matches!(launcher, Launcher::Native(_)) && !maps.contains("libtorch_cpu") {
                    return Err(invalid(
                        "native reference did not load its LibTorch runtime",
                    ));
                }
                std::fs::write(
                    directory.join(format!("{}-maps.txt", launcher.engine_id())),
                    maps,
                )
                .map_err(io_error)?;
            }

            let frame = outcome.encode(request.case_id(), LIMITS)?;
            let path = directory.join(format!("{}.bin", launcher.engine_id()));
            std::fs::write(&path, &frame).map_err(io_error)?;
            let outcome = reimport(&path, &request)?;
            let (facts, values) = completed(&outcome, &request)?;

            if let Some(oracle) = &oracle {
                let cells = oracle.check(&outcome)?;
                std::fs::write(
                    directory.join(format!("workload-oracle-{}.txt", launcher.engine_id())),
                    format!("checked_cells={cells}\n"),
                )
                .map_err(io_error)?;
            }

            if let Some((slots, previous)) = &expected {
                if !packet_oracle_request(&request) {
                    compare(&request, (slots, previous), (facts.slots(), values))?;
                }
            } else {
                expected = Some((facts.slots().to_vec(), values.to_vec()));
            }

            if matches!(launcher, Launcher::Python { .. }) {
                python_identity = Some(RequestIdentity {
                    case_id: request.case_id().into(),
                    request_sha256: digest(&bytes),
                    fixture_sha256: digest(request.fixture()),
                    outcome_sha256: digest(&frame),
                    owner_calls: facts.owner_calls().to_vec(),
                    effective_workers: facts.effective_workers(),
                    executed_device: if crate::developer::cuda::is_device(&request) {
                        "cuda:0"
                    } else {
                        "cpu"
                    }
                    .into(),
                });
            }

            let exit = worker.finish()?;
            super::experiment::requests::receipt(&request, launcher.engine_id(), exit.stderr())?;
            if exit.stderr_truncated() {
                return Err(invalid("worker stderr drain was truncated"));
            }

            let executable = match launcher {
                Launcher::Candidate(path) | Launcher::Native(path) => path,
                Launcher::Python { executable, .. } => executable,
            };

            exits.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\n",
                launcher.engine_id(),
                exit.pid(),
                exit.code(),
                crate::worker::file_sha256(executable)?,
                digest(&bytes),
                digest(&frame)
            ));

            std::fs::write(
                directory.join(format!("{}-stderr.txt", launcher.engine_id())),
                exit.stderr(),
            )
            .map_err(io_error)?;
        }

        python::verify(
            &provenance,
            (&self.python, &self.adapter, workers),
            &[python_identity.expect("three launchers include Python")],
        )?;

        if packet_oracle_request(&request) {
            std::fs::write(
                directory.join("w05-oracle-source.sha256"),
                crate::worker::file_sha256(&self.adapter.with_file_name("packet_oracle.py"))?,
            )
            .map_err(io_error)?;

            let output = std::process::Command::new(&self.python)
                .args(["-E", "-s", "-B"])
                .arg(self.adapter.with_file_name("packet_oracle.py"))
                .arg("--request")
                .arg(directory.join("request.bin"))
                .arg("--candidate")
                .arg(directory.join("candidate.bin"))
                .arg("--native")
                .arg(directory.join("libtorch.bin"))
                .arg("--python")
                .arg(directory.join("pytorch-python-eager.bin"))
                .arg("--workers")
                .arg(workers.to_string())
                .output()
                .map_err(io_error)?;
            std::fs::write(directory.join("w05-oracle.json"), &output.stdout).map_err(io_error)?;
            std::fs::write(directory.join("w05-oracle-stderr.txt"), &output.stderr)
                .map_err(io_error)?;

            if !output.status.success() {
                return Err(invalid(
                    "staged packet compatibility and independent trajectory oracle failed",
                ));
            }
        }

        std::fs::write(directory.join("exits.tsv"), exits).map_err(io_error)?;
        super::process_cold::publish(&directory, original, &request)?;

        Ok(identity)
    }
}

pub(super) fn prepare(request: &CaseRequest) -> Result<CaseRequest, ValidationError> {
    let ticket = request
        .timing()
        .ok_or_else(|| invalid("dispatch proof requires an owning lifecycle"))?;

    if ticket.scope() == TimingScope::ProcessCold {
        return super::process_cold::prepare(request);
    }

    if StageSet::is_envelope(request.fixture()) {
        let stages = StageSet::decode(request.fixture(), ticket, LIMITS)?;
        stages.validate_request(request)?;
        return Ok(request.clone().with_run_kind(RunKind::DispatchProof));
    }

    let mut stages = vec![crate::worker::stage_snapshot(request)?];

    if matches!(
        ticket.pattern(),
        TimingPattern::AlternatingShape | TimingPattern::AlternatingEqualShape
    ) {
        let mut left = ticket.dims_a();
        let mut right = ticket.dims_b();

        if ticket.pattern() == TimingPattern::AlternatingShape {
            left.swap(0, 1);
            right.swap(0, 1);
        }
        stages.push(crate::worker::stage_snapshot(
            &request
                .clone()
                .with_timing(ticket.with_shape((ticket.rank_a(), left), (ticket.rank_b(), right))),
        )?);
    }

    let stages = StageSet::new(CpuThreading::HelpersAllowed, stages);
    let mut result = CaseRequest::new(
        request.case_id(),
        (request.operation_name(), request.semantic_version()),
        (
            request.attributes().to_vec(),
            stages.encode(ticket, LIMITS)?,
        ),
    )
    .with_timing(ticket)
    .with_run_kind(RunKind::DispatchProof);

    if let Some(path) = request.force_path() {
        result = if let Some(configuration) = path.configuration() {
            result.with_force_schedule(
                (path.name(), path.version()),
                (
                    configuration,
                    path.workers()
                        .expect("forced schedule owns its worker count"),
                ),
            )
        } else {
            result.with_force_path(path.name(), path.version())
        };
    }

    stages.validate_request(&result)?;

    Ok(result)
}

pub(super) fn reimport(
    path: &Path,
    request: &CaseRequest,
) -> Result<WorkerOutcome, ValidationError> {
    let bytes = crate::report::bundle::read_bounded(path, LIMITS.max_frame() as u64)?;
    let (_, payload) = crate::worker::decode_frame_with(&bytes, LIMITS)?;
    let (case, outcome) = WorkerOutcome::decode(payload, LIMITS)?;

    if case != request.case_id() {
        return Err(invalid("persisted outcome has a different case identity"));
    }

    let mut malformed = payload.to_vec();
    malformed.push(0);
    if WorkerOutcome::decode(&malformed, LIMITS).is_ok() {
        return Err(invalid("strict outcome intake accepted trailing bytes"));
    }

    completed(&outcome, request)?;
    Ok(outcome)
}

pub(super) fn completed<'a>(
    outcome: &'a WorkerOutcome,
    request: &CaseRequest,
) -> Result<(&'a crate::worker::CompletedFacts, &'a [EncodedTensor]), ValidationError> {
    let WorkerOutcome::Completed {
        facts,
        publications,
        ..
    } = outcome
    else {
        return Err(invalid(&format!(
            "{} returned no completed lifecycle: {outcome:?}",
            request.case_id()
        )));
    };

    let ticket = request.timing().expect("proof request has a lifecycle");
    facts.verify(ticket)?;
    facts.verify_publications(publications)?;
    StageSet::decode(request.fixture(), ticket, LIMITS)?.validate_capture(facts.slots())?;
    super::lifecycle_oracle::validate(request, publications)?;
    super::device_bindings::validate(request, facts, publications)?;

    Ok((facts, publications))
}

pub(super) fn compare(
    request: &CaseRequest,
    (expected_slots, expected): (&[PublicationSlot], &[EncodedTensor]),
    (slots, observed): (&[PublicationSlot], &[EncodedTensor]),
) -> Result<(), ValidationError> {
    if expected_slots != slots || expected.len() != observed.len() {
        return Err(invalid(
            "role publication dtype, geometry, ordinal or gradient presence differs",
        ));
    }

    if super::lifecycle_oracle::compare_handoff(request, expected, observed)? {
        return Ok(());
    }

    if request.operation_name() == "graph_probe"
        && request.attributes().get(..4) == Some(19u32.to_le_bytes().as_slice())
    {
        return Ok(());
    }

    for slot in slots {
        let Some(payload) = slot.payload() else {
            continue;
        };

        let expected = std::slice::from_ref(&expected[payload as usize]);
        let observed = std::slice::from_ref(&observed[payload as usize]);

        if slot.role() == PublicationRole::InputGradient && matches!(slot.dtype(), 1 | 4) {
            let stages = StageSet::decode(
                request.fixture(),
                request.timing().expect("proof lifecycle"),
                LIMITS,
            )?;
            let stage = &stages.stages()[slot.stage() as usize];

            if stage
                .inputs()
                .bases()
                .iter()
                .any(|base| base.dtype() == "f64")
            {
                let (policy, narrow) = wide_gradient_policy(
                    request.operation_name(),
                    stage.inputs(),
                    slot.ordinal() as usize,
                );
                let result = compare_wide_values(expected, observed, policy, narrow);

                if result.status() != CheckStatus::Pass {
                    return Err(invalid(&format!(
                        "{} F64 gradient slot{}: {}",
                        request.case_id(),
                        slot.ordinal(),
                        result.reason().unwrap_or("value mismatch")
                    )));
                }

                continue;
            }
        }

        let policy = if slot.role() == PublicationRole::InputGradient {
            vjp_policy(request.operation_name())
        } else {
            value_policy(request.operation_name())
        };

        let result = match slot.dtype() {
            1 => compare_values(expected, observed, policy),
            4 => compare_wide_values(
                expected,
                observed,
                match policy.id() {
                    "f64-reduction" => WidePolicy::REDUCTION,
                    "f64-math" => WidePolicy::MATH,
                    _ => WidePolicy::EXACT,
                },
                false,
            ),
            _ => compare_values(expected, observed, ComparisonPolicy::I64),
        };

        if result.status() != CheckStatus::Pass {
            return Err(invalid(&format!(
                "{} publication {:?}/{}: {}",
                request.case_id(),
                slot.role(),
                slot.ordinal(),
                result.reason().unwrap_or("value mismatch")
            )));
        }
    }
    Ok(())
}

fn invalid(message: &str) -> ValidationError {
    ValidationError::setup(message)
}

pub(super) fn packet_oracle_request(request: &CaseRequest) -> bool {
    request.operation_name() == "graph_probe"
        && request.attributes().get(..12) == Some(super::frozen::words(&[26, 1, 1]).as_slice())
}
