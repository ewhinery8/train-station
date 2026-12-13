//! Role-bound timed transport, raw frame re-import and successful terminal provenance.

use std::path::{Path, PathBuf};

use crate::ValidationError;
use crate::benchmark::preflight::comparison::{Comparator, Pairing};
use crate::benchmark::preflight::launch::Launcher;
use crate::benchmark::preflight::python::{RequestIdentity, TimedIdentity, verify_timing};
use crate::worker::{CaseRequest, IsolatedWorker, TimedFacts, WorkerOutcome};

const LIMITS: crate::worker::ProtocolLimits =
    crate::worker::ProtocolLimits::scaled(512 * 1024 * 1024);

pub(super) struct Session {
    pub(super) worker: IsolatedWorker,
    directory: PathBuf,
    executable: PathBuf,
    python: Option<(PathBuf, PathBuf, u32)>,
    identities: Vec<TimedIdentity>,
    diagnostic: Option<CaseRequest>,
    engine: &'static str,
    next: usize,
}

impl Session {
    pub(super) fn spawn(
        pairing: &Pairing,
        candidate: bool,
        directory: &Path,
    ) -> Result<Self, ValidationError> {
        let workers = crate::worker::granted_workers(0);
        let provenance = directory.join("python.json");

        let launcher = if candidate {
            Launcher::Candidate(&pairing.candidate)
        } else if pairing.comparator == Comparator::Native {
            Launcher::Native(&pairing.reference)
        } else {
            Launcher::Python {
                executable: &pairing.python,
                adapter: &pairing.adapter,
                provenance: &provenance,
                resolved_workers: workers,
            }
        };

        let mut worker = launcher.spawn()?;
        worker.handshake(launcher.role())?;

        Ok(Self {
            worker,
            directory: directory.into(),
            executable: if candidate {
                pairing.candidate.clone()
            } else if pairing.comparator == Comparator::Native {
                pairing.reference.clone()
            } else {
                pairing.python.clone()
            },
            python: (!candidate && pairing.comparator == Comparator::Python)
                .then(|| (pairing.python.clone(), pairing.adapter.clone(), workers)),
            identities: Vec::new(),
            diagnostic: None,
            engine: launcher.engine_id(),
            next: 0,
        })
    }

    pub(super) fn execute(
        &mut self,
        request: &CaseRequest,
    ) -> Result<WorkerOutcome, ValidationError> {
        let outcome = self.worker.execute(request)?;
        self.capture(request, outcome)
    }

    pub(super) fn execute_cold(
        &mut self,
        request: &CaseRequest,
        started: std::time::Instant,
    ) -> Result<(WorkerOutcome, u64), ValidationError> {
        let outcome = self.worker.execute(request)?;
        let wall = started.elapsed().as_nanos() as u64;
        Ok((self.capture(request, outcome)?, wall))
    }

    fn capture(
        &mut self,
        request: &CaseRequest,
        outcome: WorkerOutcome,
    ) -> Result<WorkerOutcome, ValidationError> {
        if let Some(force) = request
            .force_path()
            .filter(|force| matches!(force.name(), "arm-tuning-existing" | "arm-step-stages"))
        {
            self.diagnostic = Some(
                CaseRequest::new(
                    request.case_id(),
                    (request.operation_name(), request.semantic_version()),
                    (request.attributes().to_vec(), vec![]),
                )
                .with_timing(request.timing().expect("timed lifecycle"))
                .with_force_path(force.name(), force.version()),
            );
        }

        let request_bytes = request.encode(LIMITS)?;
        let outcome_bytes = outcome.encode(request.case_id(), LIMITS)?;
        let request_file = self.directory.join(format!("request-{}.bin", self.next));
        let outcome_file = self.directory.join(format!("outcome-{}.bin", self.next));
        self.next += 1;

        std::fs::write(request_file, &request_bytes).map_err(io_error)?;
        std::fs::write(&outcome_file, &outcome_bytes).map_err(io_error)?;

        let bytes = crate::report::bundle::read_bounded(&outcome_file, LIMITS.max_frame() as u64)?;
        let decoded = strict_reimport(request, &outcome, &bytes)?;
        let facts = verify_timed(request, &decoded)?;

        if self.python.is_some() {
            self.identities.push(TimedIdentity {
                request: RequestIdentity {
                    case_id: request.case_id().into(),
                    request_sha256: digest(&request_bytes),
                    fixture_sha256: digest(request.fixture()),
                    outcome_sha256: digest(&bytes),
                    owner_calls: vec![
                        facts.iterations();
                        request.timing().expect("timed ticket").owners().max(1)
                            as usize
                    ],
                    effective_workers: facts.worker_budget(),
                    executed_device: if crate::developer::cuda::is_device(request) {
                        "cuda:0"
                    } else {
                        "cpu"
                    }
                    .into(),
                },
                run_kind: request.run_kind(),
            });
        }

        Ok(decoded)
    }

    pub(super) fn finish(self) -> Result<(), ValidationError> {
        if cfg!(target_os = "linux") {
            let maps = self.worker.loader_maps()?;
            if self.engine == "candidate" && maps.contains("libtorch") {
                return Err(invalid("independent candidate loaded LibTorch"));
            }
            if self.engine == "libtorch" && !maps.contains("libtorch_cpu") {
                return Err(invalid("native reference did not load LibTorch"));
            }
            std::fs::write(self.directory.join("maps.txt"), maps).map_err(io_error)?;
        }

        let exit = self.worker.finish()?;
        if exit.stderr_truncated() {
            return Err(invalid("timed role stderr was truncated"));
        }

        if let Some(diagnostic) = &self.diagnostic {
            crate::benchmark::preflight::experiment::requests::receipt(
                diagnostic,
                self.engine,
                exit.stderr(),
            )?;
        }

        std::fs::write(self.directory.join("stderr.txt"), exit.stderr()).map_err(io_error)?;
        let receipt = format!(
            "engine={}\npid={}\ncode={}\nexecutable_sha256={}\nrequests={}\n",
            self.engine,
            exit.pid(),
            exit.code(),
            crate::worker::file_sha256(&self.executable)?,
            self.next
        );
        std::fs::write(self.directory.join("exit.txt"), receipt).map_err(io_error)?;

        if let Some((python, adapter, workers)) = self.python {
            verify_timing(
                &self.directory.join("python.json"),
                (&python, &adapter, workers),
                &self.identities,
            )?;
        }

        Ok(())
    }
}

fn strict_reimport(
    request: &CaseRequest,
    outcome: &WorkerOutcome,
    bytes: &[u8],
) -> Result<WorkerOutcome, ValidationError> {
    let (kind, payload) = crate::worker::decode_frame_with(bytes, LIMITS)?;
    let (case, decoded) = WorkerOutcome::decode(payload, LIMITS)?;

    let expected_kind = if matches!(outcome, WorkerOutcome::Failure { .. }) {
        crate::worker::MessageKind::Error
    } else {
        crate::worker::MessageKind::Reply
    };

    if kind != expected_kind || case != request.case_id() || decoded != *outcome {
        return Err(invalid("timed frame changed during strict re-import"));
    }

    if let WorkerOutcome::Failure {
        kind,
        message,
        operation_kind,
        mutation_atomic,
    } = decoded
    {
        return Err(match operation_kind {
            Some(operation_kind) => ValidationError::operation(operation_kind, message),
            None => ValidationError::new(kind, message),
        }
        .with_mutation_atomic(mutation_atomic));
    }

    Ok(decoded)
}

pub(super) fn verify_timed(
    request: &CaseRequest,
    outcome: &WorkerOutcome,
) -> Result<TimedFacts, ValidationError> {
    let ticket = request
        .timing()
        .ok_or_else(|| invalid("timed intake has no ticket"))?;

    if !matches!(
        request.run_kind(),
        crate::worker::RunKind::Forward | crate::worker::RunKind::Vjp
    ) {
        return Err(invalid(
            "untimed proof cannot be imported as a timed sample",
        ));
    }

    let WorkerOutcome::Timed {
        facts, owner_walls, ..
    } = outcome
    else {
        return Err(invalid(&format!(
            "timing returned a non-timed outcome: {outcome:?}"
        )));
    };

    if facts.iterations() != ticket.iterations()
        || facts.worker_budget() != crate::worker::granted_workers(ticket.workers())
        || !facts.fence_observed()
        || facts.work_skipped()
        || facts.reused_ready()
        || (facts.materialized_inside() && !includes_cold_preparation(request))
        || facts.kernel_ns() == 0
        || (ticket.owners() > 1 && owner_walls.len() != ticket.owners() as usize)
        || (ticket.owners() <= 1 && owner_walls.len() > 1)
        || owner_walls.contains(&0)
    {
        return Err(invalid(&format!(
            "timed receipt has mismatched work, completion or configured budget: \
                 scope={}, expected iterations={}, expected budget={}, facts={facts:?}, owner_walls={owner_walls:?}",
            ticket.scope().as_str(),
            ticket.iterations(),
            crate::worker::granted_workers(ticket.workers()),
        )));
    }

    Ok(*facts)
}

pub(super) fn includes_cold_preparation(request: &CaseRequest) -> bool {
    request
        .timing()
        .is_some_and(|ticket| ticket.scope() == crate::worker::TimingScope::ForwardCold)
        && crate::worker::stages::StageSet::is_envelope(request.fixture())
        && crate::worker::is_prepared_stateful(request)
}

fn digest(bytes: &[u8]) -> String {
    train_station::io::Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
fn io_error(error: std::io::Error) -> ValidationError {
    ValidationError::process(error.to_string())
}
fn invalid(message: &str) -> ValidationError {
    ValidationError::setup(message)
}

#[cfg(test)]
mod tests;
