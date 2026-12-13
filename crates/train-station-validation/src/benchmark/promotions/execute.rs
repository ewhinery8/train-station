//! Real controller/worker boundary for the promotion-only protocol census.

use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::ValidationError;
use crate::worker::{
    BackendKind, CaseRequest, EncodedTensor, GradSlot, IsolatedWorker, ProtocolLimits, TimingScope,
    WorkerConfiguration, WorkerOutcome, WorkerRole, WorkerSettings,
};

use super::{Promotion, invalid, io_error, plain_request, python, tensor_items, write};
use crate::benchmark::timing;

struct Request {
    output: PathBuf,
    candidate: PathBuf,
    native: PathBuf,
    python: PathBuf,
    execute: bool,
    replay: bool,
}

fn parse(arguments: &[String]) -> Result<Request, ValidationError> {
    let mut request = Request {
        output: PathBuf::new(),
        candidate: PathBuf::new(),
        native: PathBuf::new(),
        python: PathBuf::new(),
        execute: false,
        replay: false,
    };

    let mut arguments = arguments.iter();
    while let Some(flag) = arguments.next() {
        if flag == "--execute" {
            request.execute = true;
            continue;
        }
        if flag == "--replay" {
            request.replay = true;
            continue;
        }

        let path = arguments
            .next()
            .ok_or_else(|| invalid("promotion argument value missing"))?;
        match flag.as_str() {
            "--output" => request.output = PathBuf::from(path),
            "--candidate" => request.candidate = PathBuf::from(path),
            "--reference" => request.native = PathBuf::from(path),
            "--python" => request.python = PathBuf::from(path),
            _ => return Err(invalid("unknown promotion argument")),
        }
    }

    if request.output.as_os_str().is_empty() || request.execute && request.replay {
        return Err(invalid(
            "promotion requires --output and one execution mode",
        ));
    }

    if request.execute || request.replay {
        request.candidate = request.candidate.canonicalize().map_err(io_error)?;
        request.native = request.native.canonicalize().map_err(io_error)?;

        // Resolving a venv's interpreter symlink would execute the system
        // environment instead of the installation whose Torch identity we check.
        request.python = std::path::absolute(&request.python).map_err(io_error)?;

        if request.candidate == request.native {
            return Err(invalid(
                "candidate and native workers must be independent artifacts",
            ));
        }
    }

    Ok(request)
}

pub(super) fn run(arguments: &[String]) -> Result<(), ValidationError> {
    let request = parse(arguments)?;
    let entries = tensor_items(&[TimingScope::ForwardWarm, TimingScope::ForwardBackward])?;

    if !request.replay {
        std::fs::create_dir(&request.output).map_err(io_error)?;
    }

    census(&request, &entries)?;

    if !request.execute && !request.replay {
        return Ok(());
    }

    identities(&request)?;
    let selected: Vec<_> = entries.iter().filter(|entry| selected(entry)).collect();

    if selected.is_empty() {
        return Err(invalid("promotion selected zero protocol cases"));
    }

    let adapter = crate::support_ledger::workspace_root()
        .join("crates/train-station-validation/python/reference.py");
    let provenance = request.output.join("python-role.json");

    if request.replay {
        let expected = selected
            .iter()
            .map(|entry| replay(&request.output, entry))
            .collect::<Result<Vec<_>, _>>()?;
        python::verify(&provenance, (&request.python, &adapter, 4), &expected)?;
    } else {
        execute(&request, &adapter, &selected)?;
    }

    super::super::sha256::protocol(&request.output, request.replay)?;

    let summary = format!(
        "{{\"schema\":\"train-station-b4-protocol-v1\",\"timing_eligible\":false,\"definitions\":54,\"tensor_cases\":{},\"selected_tensor_cases\":{},\"unselected_tensor_cases\":{},\"completed_role_samples\":{},\"bitwise_incumbent_controls\":{},\"candidate_hardware_deferred_cases\":{},\"reference_gap_cases_per_comparator\":{},\"sha_stream_cases\":1596}}\n",
        entries.len(),
        selected.len(),
        entries.len() - selected.len(),
        selected.len() * 3,
        selected.len(),
        entries.iter().filter(|entry| !entry.available).count(),
        entries.iter().filter(|entry| entry.reference_gap).count(),
    );

    if request.replay {
        if std::fs::read(request.output.join("summary.json")).map_err(io_error)?
            != summary.as_bytes()
        {
            return Err(invalid("promotion completion census changed"));
        }
    } else {
        write(&request.output.join("summary.json"), summary)?;
    }

    writeln!(
        std::io::stdout().lock(),
        "promotion protocol: {} tensor requests; {} authentic role samples; no timings",
        selected.len(),
        selected.len() * 3
    )
    .map_err(io_error)?;

    Ok(())
}

fn selected(entry: &Promotion) -> bool {
    entry.available
        && !entry.reference_gap
        && entry.dtype
            == if entry.kernel.contains("complex") {
                "c64"
            } else if entry.definition.starts_with("integer-") {
                "i32"
            } else {
                "f64"
            }
}

fn census(request: &Request, entries: &[Promotion]) -> Result<(), ValidationError> {
    let mut text = String::from(
        "definition\tselector\tcase\tdtype\tscope\tkernel\tconfiguration\tworkers\tselected\tcandidate\tlibtorch\tpytorch-python-eager\n",
    );

    let mut definitions = BTreeSet::new();

    for entry in entries {
        definitions.insert(entry.definition);

        let candidate = if !entry.available {
            "hardware-deferred"
        } else if selected(entry) {
            "selected-protocol-request"
        } else {
            "defined-unexecuted"
        };

        let reference = if entry.reference_gap {
            "reference-gap"
        } else {
            "recipe-defined"
        };

        text.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            entry.definition,
            entry.selector,
            entry.item.case_id,
            entry.dtype,
            entry.item.scope.as_str(),
            entry.kernel,
            entry.configuration,
            entry.workers,
            selected(entry),
            candidate,
            reference,
            reference
        ));
    }

    if definitions.len() != 53 {
        return Err(invalid(
            "a tensor promotion definition has no concrete case",
        ));
    }

    text.push_str("sha256-sha-ni\tpromotion-sha256-sha-ni\tbyte-stream-grid\tu8\tconstruct-update-finalize-drop\tSha256::try_new_sha_ni\tstream\t1\ttrue\truntime-guarded\tno-torch-operation\tno-torch-operation\n");

    match request.replay {
        true if std::fs::read(request.output.join("census.tsv")).map_err(io_error)?
            != text.as_bytes() =>
        {
            Err(invalid("promotion census changed"))
        }
        true => Ok(()),
        false => write(&request.output.join("census.tsv"), text),
    }
}

fn identities(request: &Request) -> Result<(), ValidationError> {
    let mut text = String::new();

    for (role, path) in [
        ("candidate", &request.candidate),
        ("libtorch", &request.native),
        ("pytorch-python-eager", &request.python),
    ] {
        text.push_str(&format!(
            "{role}\t{}\t{}\n",
            crate::worker::file_sha256(path)?,
            path.display()
        ));
    }

    if request.replay {
        if std::fs::read(request.output.join("roles.tsv")).map_err(io_error)? != text.as_bytes() {
            return Err(invalid("promotion role artifact identity changed"));
        }
        Ok(())
    } else {
        write(&request.output.join("roles.tsv"), text)
    }
}

fn configuration(role: WorkerRole) -> Result<WorkerConfiguration, ValidationError> {
    WorkerConfiguration::new(
        role,
        BackendKind::Cpu,
        WorkerSettings::new(
            4,
            WorkerSettings::DEFAULT.math_mode(),
            ProtocolLimits::DEFAULT,
        )
        .with_timeout_milliseconds(120_000),
    )
}

fn execute(
    request: &Request,
    adapter: &Path,
    selected: &[&Promotion],
) -> Result<(), ValidationError> {
    let mut candidate =
        IsolatedWorker::spawn(&request.candidate, configuration(WorkerRole::Candidate)?)?;
    let mut native = IsolatedWorker::spawn(&request.native, configuration(WorkerRole::Reference)?)?;

    let provenance = request.output.join("python-role.json");
    let mut command = Command::new(&request.python);
    command
        .arg("-B")
        .arg(adapter)
        .arg("--stdio")
        .arg("--provenance")
        .arg(&provenance)
        .arg("--resolved-workers")
        .arg("4");
    let mut python = IsolatedWorker::from_command(command, configuration(WorkerRole::Reference)?)?;

    handshake(&mut candidate, ("candidate", WorkerRole::Candidate))?;
    handshake(&mut native, ("libtorch", WorkerRole::Reference))?;
    handshake(&mut python, ("pytorch-python-eager", WorkerRole::Reference))?;

    let mut expected = Vec::new();
    for entry in selected {
        let (forced, automatic) = requests(entry);
        let directory = request.output.join(&entry.item.case_id);
        std::fs::create_dir(&directory).map_err(io_error)?;

        write(
            &directory.join("request.bin"),
            forced.encode(ProtocolLimits::DEFAULT)?,
        )?;

        let outcomes = [
            candidate.execute(&forced)?,
            candidate.execute(&automatic)?,
            native.execute(&automatic)?,
            python.execute(&automatic)?,
        ];

        for (role, outcome) in ["candidate", "incumbent", "libtorch", "python"]
            .iter()
            .zip(&outcomes)
        {
            write(
                &directory.join(format!("{role}.bin")),
                outcome.encode(forced.case_id(), ProtocolLimits::DEFAULT)?,
            )?;
        }

        expected.push(replay(&request.output, entry)?);
    }

    write(
        &request.output.join("candidate-maps.txt"),
        candidate.loader_maps()?,
    )?;
    write(
        &request.output.join("libtorch-maps.txt"),
        native.loader_maps()?,
    )?;

    candidate.finish()?;
    native.finish()?;
    python.finish()?;

    super::python::verify(&provenance, (&request.python, adapter, 4), &expected)
}

fn handshake(
    worker: &mut IsolatedWorker,
    (engine, role): (&str, WorkerRole),
) -> Result<(), ValidationError> {
    if let Err(error) = worker.handshake(role) {
        let (stderr, _) = worker.shutdown()?;
        return Err(invalid(&format!(
            "{engine} handshake failed: {error}; {}",
            String::from_utf8_lossy(&stderr)
        )));
    }

    Ok(())
}

fn requests(entry: &Promotion) -> (CaseRequest, CaseRequest) {
    let timed = timing::request(&entry.item, (1, 0, 0));
    let automatic = plain_request(&timed);
    let forced = automatic.clone().with_force_schedule(
        (entry.kernel, "1.0.0"),
        (entry.configuration, entry.workers),
    );

    (forced, automatic)
}

fn decode(path: &Path, case: &str) -> Result<WorkerOutcome, ValidationError> {
    let encoded = std::fs::read(path).map_err(io_error)?;
    let mut bytes = encoded.as_slice();
    let (_, payload) = crate::worker::read_frame_with(&mut bytes, ProtocolLimits::DEFAULT)?;

    if !bytes.is_empty() {
        return Err(invalid("trailing promotion frame"));
    }

    let (identity, outcome) = WorkerOutcome::decode(&payload, ProtocolLimits::DEFAULT)?;
    if identity != case || outcome.encode(case, ProtocolLimits::DEFAULT)? != encoded {
        return Err(invalid("noncanonical promotion sample"));
    }

    Ok(outcome)
}

fn values(outcome: &WorkerOutcome) -> Result<(&[EncodedTensor], &[GradSlot]), ValidationError> {
    match outcome {
        WorkerOutcome::Checked { outputs, grads, .. } => Ok((outputs, grads)),
        WorkerOutcome::Outputs(outputs) => Ok((outputs, &[])),
        _ => Err(invalid(&format!("promotion did not complete: {outcome:?}"))),
    }
}

fn replay(output: &Path, entry: &Promotion) -> Result<python::RequestIdentity, ValidationError> {
    let directory = output.join(&entry.item.case_id);
    let (forced, automatic) = requests(entry);

    if std::fs::read(directory.join("request.bin")).map_err(io_error)?
        != forced.encode(ProtocolLimits::DEFAULT)?
    {
        return Err(invalid("promotion request changed"));
    }

    let candidate = decode(&directory.join("candidate.bin"), forced.case_id())?;
    let WorkerOutcome::Checked { paths, .. } = &candidate else {
        return Err(invalid("promotion lacks path proof"));
    };

    if !paths.iter().any(|path| {
        path.name() == entry.kernel
            && path.version() == "1.0.0"
            && path.configuration() == entry.configuration
            && path.workers() == entry.workers
    }) {
        return Err(invalid("requested promotion body did not execute"));
    }

    let observed = values(&candidate)?;
    if observed.0.is_empty() || observed.0.iter().all(|tensor| tensor.bytes().is_empty()) {
        return Err(invalid("promotion completed zero work"));
    }

    for role in ["incumbent", "libtorch", "python"] {
        let outcome = decode(&directory.join(format!("{role}.bin")), forced.case_id())?;
        if values(&outcome)? != observed {
            return Err(invalid(&format!(
                "{} differs from {role} on exact protocol fixture",
                entry.item.case_id
            )));
        }
    }

    Ok(python::RequestIdentity {
        case_id: automatic.case_id().into(),
        request_sha256: digest(&automatic.encode(ProtocolLimits::DEFAULT)?),
        fixture_sha256: digest(automatic.fixture()),
        outcome_sha256: crate::worker::file_sha256(&directory.join("python.bin"))?,
        owner_calls: vec![1],
        effective_workers: 4,
        run_kind: automatic.run_kind().as_u8(),
        completed_elements: observed
            .0
            .iter()
            .map(|tensor| tensor.shape().iter().product::<u64>())
            .sum(),
    })
}

fn digest(bytes: &[u8]) -> String {
    train_station::io::Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
