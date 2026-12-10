//! Strict replay of run-owned protocol artifacts, including natural-exit and engine identities.

use std::path::Path;

use super::census::digest;
use super::execute::{compare, completed, packet_oracle_request, prepare, reimport};
use super::frozen::LIMITS;
use super::io_error;
use super::python::{self, RequestIdentity};
use super::workload_oracle::PreparedOracle;
use crate::ValidationError;
use crate::report::parse_json;
use crate::worker::{
    CaseRequest, EncodedTensor, MessageKind, PublicationSlot, decode_frame_with, file_sha256,
};

pub(super) fn run(
    directory: &Path,
    (candidate, native, executable): (&Path, &Path, &Path),
) -> Result<(), ValidationError> {
    if directory.join("two-processes.tsv").exists() {
        return super::two_processes::replay(directory, (candidate, native, executable));
    }

    let bytes = crate::report::bundle::read_bounded(
        &directory.join("request.bin"),
        LIMITS.max_frame() as u64,
    )?;

    let (kind, payload) = decode_frame_with(&bytes, LIMITS)?;
    if kind != MessageKind::Request {
        return Err(invalid("persisted request frame kind differs"));
    }
    let request = CaseRequest::decode(payload, LIMITS)?;

    let descriptor = crate::report::bundle::read_bounded(
        &directory.join("descriptor.bin"),
        LIMITS.max_frame() as u64,
    )?;
    let (kind, payload) = decode_frame_with(&descriptor, LIMITS)?;
    let descriptor = CaseRequest::decode(payload, LIMITS)?;
    if kind != MessageKind::Request || prepare(&descriptor)? != request {
        return Err(invalid(
            "persisted immutable stages differ from their owning descriptor",
        ));
    }

    let text = std::fs::read_to_string(directory.join("exits.tsv")).map_err(io_error)?;
    let mut lines = text.lines();
    if lines.next() != Some("engine\tpid\tcode\texecutable_sha256\trequest_sha256\toutcome_sha256")
    {
        return Err(invalid("natural exit receipt header differs"));
    }

    let mut expected: Option<(Vec<PublicationSlot>, Vec<EncodedTensor>)> = None;
    let mut python_identity = None;
    let oracle = PreparedOracle::replay(native, &request, directory)?;

    for (engine, path) in [
        ("candidate", candidate),
        ("libtorch", native),
        ("pytorch-python-eager", executable),
    ] {
        let fields = lines
            .next()
            .ok_or_else(|| invalid("natural exit receipt is missing"))?
            .split('\t')
            .collect::<Vec<_>>();
        if fields.len() != 6
            || fields[0] != engine
            || fields[1].parse::<u32>().ok().is_none_or(|pid| pid == 0)
            || fields[2] != "0"
            || fields[3] != file_sha256(path)?
            || fields[4] != digest(&bytes)
        {
            return Err(invalid(
                "natural exit engine, process, artifact or request identity differs",
            ));
        }

        let outcome_path = directory.join(format!("{engine}.bin"));
        if file_sha256(&outcome_path)? != fields[5] {
            return Err(invalid("persisted outcome hash differs"));
        }
        let outcome = reimport(&outcome_path, &request)?;
        super::experiment::requests::receipt(
            &request,
            engine,
            &std::fs::read(directory.join(format!("{engine}-stderr.txt"))).map_err(io_error)?,
        )?;

        let (facts, publications) = completed(&outcome, &request)?;

        if let Some(oracle) = &oracle {
            oracle.check(&outcome)?;
        }

        if let Some((slots, values)) = &expected {
            if !packet_oracle_request(&request) {
                compare(&request, (slots, values), (facts.slots(), publications))?;
            }
        } else {
            expected = Some((facts.slots().to_vec(), publications.to_vec()));
        }

        let changed = request
            .timing()
            .expect("proof request owns lifecycle")
            .with_warmup(request.timing().unwrap().warmup().wrapping_add(1));
        if facts.verify(changed).is_ok() {
            return Err(invalid("changed lifecycle was accepted by strict replay"));
        }

        if engine == "pytorch-python-eager" {
            python_identity = Some(RequestIdentity {
                case_id: request.case_id().into(),
                request_sha256: digest(&bytes),
                fixture_sha256: digest(request.fixture()),
                outcome_sha256: fields[5].into(),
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
    }

    if lines.next().is_some() {
        return Err(invalid("trailing natural exit receipt or swapped engine"));
    }

    super::process_cold::verify(directory, &descriptor, &request)?;
    let provenance = directory.join("python.json");
    let value = parse_json(&crate::report::bundle::read_bounded(
        &provenance,
        16 * 1024 * 1024,
    )?)?;

    let workers = value
        .as_object()
        .and_then(|object| object.get("resolved_worker_budget"))
        .and_then(|value| value.as_number())
        .and_then(|number| number.as_integer())
        .and_then(|workers| u32::try_from(workers).ok())
        .filter(|&workers| workers > 0)
        .ok_or_else(|| invalid("Python resolved worker budget is missing"))?;

    let adapter = crate::support_ledger::workspace_root()
        .join("crates/train-station-validation/python/reference.py");

    python::verify(
        &provenance,
        (executable, &adapter, workers),
        &[python_identity.expect("validated three-role receipt")],
    )?;

    if packet_oracle_request(&request) {
        let expected = std::fs::read_to_string(directory.join("w05-oracle-source.sha256"))
            .map_err(io_error)?;
        if file_sha256(&adapter.with_file_name("packet_oracle.py"))? != expected {
            return Err(invalid("packet oracle source changed since execution"));
        }

        let status = std::process::Command::new(executable)
            .args(["-E", "-s", "-B"])
            .arg(adapter.with_file_name("packet_oracle.py"))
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
            .status()
            .map_err(io_error)?;

        if !status.success() {
            return Err(invalid("staged packet oracle rejected replay"));
        }
    }

    Ok(())
}

fn invalid(message: &str) -> ValidationError {
    ValidationError::setup(message)
}
