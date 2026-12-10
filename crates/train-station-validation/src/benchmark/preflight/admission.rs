//! Persistent real-role sessions stream compact hash-bound admission receipts, never samples.

use std::io::{BufWriter, Write};
use std::path::PathBuf;

use super::census::digest;
use super::launch::Launcher;
use super::python::{AdmissionIdentity, verify_admission};
use super::{PreflightRequest, io_error};
use crate::ValidationError;
use crate::worker::admission::Admission;
use crate::worker::{CaseRequest, IsolatedWorker};

pub(super) struct Admissions {
    candidate: PathBuf,
    reference: PathBuf,
    python: PathBuf,
    adapter: PathBuf,
    output: PathBuf,
    active: Option<Active>,
}

struct Active {
    roles: Vec<Role>,
    python: Vec<AdmissionIdentity>,
    index: BufWriter<std::fs::File>,
}

struct Role {
    engine: &'static str,
    worker: IsolatedWorker,
    receipts: BufWriter<std::fs::File>,
    offset: usize,
}

impl Admissions {
    pub(super) fn new(request: &PreflightRequest) -> Result<Self, ValidationError> {
        let output = request.output.join("admission");
        std::fs::create_dir_all(&request.output).map_err(io_error)?;
        std::fs::create_dir(&output).map_err(io_error)?;

        Ok(Self {
            candidate: request.candidate.clone(),
            reference: request.reference.clone(),
            python: request.python.clone(),
            adapter: crate::support_ledger::workspace_root()
                .join("crates/train-station-validation/python/reference.py"),
            output,
            active: None,
        })
    }

    fn start(&self) -> Result<Active, ValidationError> {
        let provenance = self.output.join("python-role.json");
        let mut roles = Vec::new();

        for launcher in [
            Launcher::Candidate(&self.candidate),
            Launcher::Native(&self.reference),
            Launcher::Python {
                executable: &self.python,
                adapter: &self.adapter,
                provenance: &provenance,
                resolved_workers: crate::worker::granted_workers(0),
            },
        ] {
            let mut worker = launcher.spawn()?;
            worker.handshake(launcher.role())?;

            if cfg!(target_os = "linux") {
                let maps = worker.loader_maps()?;

                if matches!(launcher, Launcher::Candidate(_)) && maps.contains("libtorch") {
                    return Err(super::invalid("admission candidate loaded LibTorch"));
                }

                if matches!(launcher, Launcher::Native(_)) && !maps.contains("libtorch_cpu") {
                    return Err(super::invalid(
                        "admission native reference did not load LibTorch",
                    ));
                }

                std::fs::write(
                    self.output
                        .join(format!("{}-maps.txt", launcher.engine_id())),
                    maps,
                )
                .map_err(io_error)?;
            }

            roles.push(Role {
                engine: launcher.engine_id(),
                worker,
                offset: 0,
                receipts: BufWriter::new(
                    std::fs::File::create(
                        self.output.join(format!("{}.bin", launcher.engine_id())),
                    )
                    .map_err(io_error)?,
                ),
            });
        }

        let mut index = BufWriter::new(
            std::fs::File::create(self.output.join("receipts.tsv")).map_err(io_error)?,
        );
        writeln!(index, "case_id\tengine\tscope\tconfigured_workers\trequest_sha256\tfixture_sha256\tcapsule_sha256\treceipt_sha256\tstream_offset\tframe_bytes\tcompleted_calls\ttiming_eligible").map_err(io_error)?;

        Ok(Active {
            roles,
            python: Vec::new(),
            index,
        })
    }

    pub(super) fn admit(&mut self, request: &CaseRequest) -> Result<String, ValidationError> {
        let admission = Admission::for_request(request)?;
        let capsule = admission.encode()?;

        if self.active.is_none() {
            self.active = Some(self.start()?);
        }

        let active = self.active.as_mut().expect("started admission sessions");
        let ticket = request.timing().expect("admission owns lifecycle");
        let mut combined = Vec::new();

        for role in &mut active.roles {
            let receipt = role
                .worker
                .admit(&admission, role.engine)
                .map_err(|error| ValidationError::setup(format!("{}: {error}", role.engine)))?;
            let identity = digest(&receipt);
            let request_identity = hex(&admission.request_sha256);
            let fixture_identity = hex(&admission.fixture_sha256);
            role.receipts.write_all(&receipt).map_err(io_error)?;

            writeln!(
                active.index,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t0\tfalse",
                request.case_id(),
                role.engine,
                ticket.scope().as_str(),
                ticket.workers(),
                request_identity,
                fixture_identity,
                digest(&capsule),
                identity,
                role.offset,
                receipt.len()
            )
            .map_err(io_error)?;

            role.offset += receipt.len();
            combined.extend_from_slice(identity.as_bytes());

            if role.engine == "pytorch-python-eager" {
                active.python.push(AdmissionIdentity {
                    case_id: request.case_id().into(),
                    request_sha256: request_identity,
                    fixture_sha256: fixture_identity,
                    receipt_sha256: identity,
                    effective_workers: if admission.permission == 1 {
                        1
                    } else {
                        crate::worker::granted_workers(ticket.workers())
                    },
                });
            }
        }

        Ok(digest(&combined))
    }

    pub(super) fn finish(mut self) -> Result<(), ValidationError> {
        let Some(mut active) = self.active.take() else {
            return Ok(());
        };

        active.index.flush().map_err(io_error)?;
        let mut exits =
            BufWriter::new(std::fs::File::create(self.output.join("exits.tsv")).map_err(io_error)?);
        writeln!(
            exits,
            "engine\tpid\tcode\texecutable_sha256\tadmitted_count\tcompleted_calls"
        )
        .map_err(io_error)?;

        for mut role in active.roles {
            role.receipts.flush().map_err(io_error)?;
            let exit = role.worker.finish()?;

            if exit.stderr_truncated() {
                return Err(super::invalid("admission stderr was truncated"));
            }

            let executable = match role.engine {
                "candidate" => &self.candidate,
                "libtorch" => &self.reference,
                _ => &self.python,
            };

            writeln!(
                exits,
                "{}\t{}\t{}\t{}\t{}\t0",
                role.engine,
                exit.pid(),
                exit.code(),
                crate::worker::file_sha256(executable)?,
                active.python.len()
            )
            .map_err(io_error)?;

            std::fs::write(
                self.output.join(format!("{}-stderr.txt", role.engine)),
                exit.stderr(),
            )
            .map_err(io_error)?;
        }

        exits.flush().map_err(io_error)?;
        verify_admission(
            &self.output.join("python-role.json"),
            (
                &self.python,
                &self.adapter,
                crate::worker::granted_workers(0),
            ),
            &active.python,
        )
    }
}

fn hex(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The frozen reverse diagnostic deliberately has no equal-layout reference recipe.
pub(super) fn disposition(request: &CaseRequest) -> Option<String> {
    if request.operation_name() == "graph_probe" && request.attributes().len() == 20 {
        let words = request.attributes().as_chunks::<4>().0;
        if u32::from_le_bytes(words[0]) == 25 && u32::from_le_bytes(words[3]) == 5 {
            return Some("reference-layout-gap: native and Python reject reverse iteration; candidate diagnostic has no equal-layout reference sample".into());
        }
    }

    super::experiment::requests::disposition(request)
}

#[cfg(test)]
mod tests;
