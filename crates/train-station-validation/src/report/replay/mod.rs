//! Exact-fixture replay through the existing isolated worker protocol.
mod minimization;
mod policy;

use std::path::{Path, PathBuf};

use self::policy::policy;
use crate::correctness::{
    CheckStatus, ComparisonPolicy, compare_grads, compare_structure, compare_values,
};
use crate::report::bundle::{Artifacts, io_error, load_records, payload, read_bounded, string};
use crate::report::fields::{get, object_of, schema_error};
use crate::report::{JsonObject, JsonValue, verify_bundle};
use crate::worker::{
    BackendKind, CaseRequest, EncodedTensor, IsolatedWorker, MathMode, ProtocolLimits, RecipeId,
    RunKind, WorkerConfiguration, WorkerOutcome, WorkerRole, WorkerSettings, file_sha256,
};
use crate::{Fixture, ValidationError};

pub use minimization::minimize;

/// Explicit artifact paths are verified before execution; an upgrade is a mismatch.
pub struct ReplayRequest {
    pub run: PathBuf,
    pub case: String,
    pub check: String,
    pub candidate: PathBuf,
    pub reference: PathBuf,
    pub output: PathBuf,
    pub minimize: bool,
}

/// Replays one stored case against the explicit artifacts; a verdict that does not reproduce is an error.
pub fn run(request: ReplayRequest) -> Result<(), ValidationError> {
    let ReplayPlan {
        fixture,
        call,
        workers,
        kind,
        policy,
        expected,
        paths,
    } = load(&request)?;

    let kind = kind.as_str();
    let controls = ReplayControls {
        workers,
        kind,
        policy,
        directory: &request.run,
        paths: &paths,
    };

    let observed = execute(&call, (&request.candidate, &request.reference), controls)?;

    if observed.as_str() != expected {
        return Err(schema_error("stored verdict did not reproduce"));
    }

    std::fs::create_dir(&request.output).map_err(io_error)?;
    std::fs::write(request.output.join("original.fixture.bin"), call.fixture())
        .map_err(io_error)?;

    let mut attempts = 0;
    let minimized = if request.minimize {
        if observed != CheckStatus::Fail {
            return Err(schema_error("minimization requires a reproduced failure"));
        }
        minimize(&fixture, |bytes| {
            let trial = CaseRequest::new(
                call.case_id(),
                (call.operation_name(), call.semantic_version()),
                (call.attributes().to_vec(), bytes),
            );
            let trial = copy_controls(trial, &call);
            attempts += 1;
            execute(&trial, (&request.candidate, &request.reference), controls)
                .is_ok_and(|status| status == CheckStatus::Fail)
        })?
        .encode()?
    } else {
        call.fixture().to_vec()
    };

    std::fs::write(request.output.join("minimized.fixture.bin"), minimized).map_err(io_error)?;
    std::fs::write(request.output.join("replay.txt"), format!("case={}\ncheck={}\nstatus={}\nminimization_attempts={attempts}\nfamily={}\nsemantic_version={}\naliases_and_layouts=preserved\n", request.case, request.check, observed.as_str(), call.operation_name(), call.semantic_version())).map_err(io_error)?;

    Ok(())
}

struct ReplayPlan {
    fixture: Fixture,
    call: CaseRequest,
    workers: u32,
    kind: String,
    policy: ComparisonPolicy,
    expected: String,
    paths: Vec<String>,
}

#[derive(Clone, Copy, Debug)]
struct ReplayControls<'a> {
    workers: u32,
    kind: &'a str,
    policy: ComparisonPolicy,
    directory: &'a Path,
    paths: &'a [String],
}

fn load(request: &ReplayRequest) -> Result<ReplayPlan, ValidationError> {
    verify_bundle(&request.run)?;
    let records = load_records(&request.run.join("report.jsonl"))?;
    let manifest = payload(&records[0])?;
    environment(manifest)?;
    let mut artifacts = Artifacts::new(&request.run, manifest)?;
    let (case, check) = stored_identities(&records, request)?;
    let mut workers = profile_workers(manifest, case)?;

    for (role, path) in [
        ("candidate", &request.candidate),
        ("reference", &request.reference),
    ] {
        verify_executable(manifest, (&mut artifacts, role), path)?;
    }

    let (fixture, mut call) = stored_call(request, &artifacts, case)?;
    let kind = string(check, "check_kind")?;

    if kind == "vjp" {
        let seed = read_bounded(
            &artifacts.path(get(case, "seed_fixture")?)?,
            64 * 1024 * 1024,
        )?;
        call = seeded_call(call, (&request.candidate, workers), seed)?;
    } else if !matches!(
        kind,
        "forward_values" | "forward_structure" | "expected_error"
    ) {
        return Err(schema_error(
            "this check needs its specialized validation runner; numerical replay cannot certify it",
        ));
    }

    let selected = selected_paths(check)?;
    if selected.len() == 1
        && let Some(path) = selected.first()
    {
        call = force(call, path)?;
        if let Some(actual) = call.force_path().and_then(|path| path.workers()) {
            if !(1..=4).contains(&actual) {
                return Err(schema_error("replay selected workers exceed bounds"));
            }
            workers = actual;
        }
    }

    let policy = policy(check)?;
    Ok(ReplayPlan {
        fixture,
        call,
        workers,
        kind: kind.to_string(),
        policy,
        expected: string(check, "status")?.to_string(),
        paths: selected,
    })
}

/// The stored case definition and validation result named by the request.
fn stored_identities<'a>(
    records: &'a [JsonValue],
    request: &ReplayRequest,
) -> Result<(&'a JsonObject, &'a JsonObject), ValidationError> {
    let find = |kind, key, id: &str| {
        records
            .iter()
            .find(|record| {
                object_of(record)
                    .ok()
                    .and_then(|object| string(object, "kind").ok())
                    == Some(kind)
                    && payload(record)
                        .ok()
                        .and_then(|object| string(object, key).ok())
                        == Some(id)
            })
            .ok_or_else(|| schema_error("replay identity absent from report"))
    };

    let case = payload(find("case_definition", "case_id", &request.case)?)?;
    let check = payload(find("validation_result", "check_id", &request.check)?)?;

    if string(check, "case_id")? != request.case {
        return Err(schema_error("check belongs to another case"));
    }

    Ok((case, check))
}

/// Strict math mode is required; the worker count comes from the case's stored profile.
fn profile_workers(manifest: &JsonObject, case: &JsonObject) -> Result<u32, ValidationError> {
    let profile = get(manifest, "profiles")?
        .as_array()
        .expect("schema")
        .iter()
        .filter_map(JsonValue::as_object)
        .find(|profile| profile.get("profile_id") == case.get("profile_id"))
        .ok_or_else(|| schema_error("replay profile absent"))?;

    if string(profile, "math_mode")? != "strict" {
        return Err(schema_error("replay math mode is incompatible"));
    }

    let threads = object_of(get(profile, "threads")?)?;
    let workers = threads
        .get("configured_threads")
        .or_else(|| threads.get("worker_limit"))
        .and_then(JsonValue::as_number)
        .and_then(|number| number.as_integer())
        .unwrap_or(1);

    u32::try_from(workers)
        .ok()
        .filter(|count| (1..=4).contains(count))
        .ok_or_else(|| schema_error("replay workers exceed bounded profile"))
}

/// Rebuilds the stored request: recipe availability, mapped recipes, fixture and attributes.
fn stored_call(
    request: &ReplayRequest,
    artifacts: &Artifacts,
    case: &JsonObject,
) -> Result<(Fixture, CaseRequest), ValidationError> {
    let operation = string(case, "operation")?;
    let version = string(case, "semantic_version")?;

    if RecipeId::from_contract(operation, version).is_none() {
        return Err(schema_error("replay recipe unavailable in this build"));
    }

    for mapping in get(case, "mappings")?.as_array().expect("schema") {
        let mapping = object_of(mapping)?;
        let recipe = read_bounded(&artifacts.path(get(mapping, "recipe")?)?, 4096)?;
        if recipe.is_empty() || recipe == b"unmapped" {
            return Err(schema_error("replay recipe is unmapped"));
        }
    }

    let fixture_bytes = read_bounded(&artifacts.path(get(case, "fixture")?)?, 64 * 1024 * 1024)?;
    let fixture = Fixture::decode(&fixture_bytes)?;
    let attributes = read_bounded(&artifacts.path(get(case, "attributes")?)?, 1024 * 1024)?;

    let call = CaseRequest::new(
        &request.case,
        (operation, version),
        (attributes, fixture_bytes.clone()),
    );

    Ok((fixture, call))
}

/// A VJP replay seeds the call with the stored seed, shaped like the candidate's forward output.
fn seeded_call(
    call: CaseRequest,
    (candidate, workers): (&Path, u32),
    seed: Vec<u8>,
) -> Result<CaseRequest, ValidationError> {
    let evidence = forward_outputs(&call, candidate, workers)?;
    let shape = evidence
        .first()
        .ok_or_else(|| schema_error("VJP replay needs stored output shape"))?
        .shape()
        .to_vec();

    Ok(call
        .with_run_kind(RunKind::Vjp)
        .with_seed(EncodedTensor::new(shape, seed)))
}

fn forward_outputs(
    call: &CaseRequest,
    path: &Path,
    workers: u32,
) -> Result<Vec<EncodedTensor>, ValidationError> {
    let config = WorkerConfiguration::new(
        WorkerRole::Candidate,
        BackendKind::Cpu,
        WorkerSettings::new(workers, MathMode::Strict, ProtocolLimits::DEFAULT),
    )?;

    let mut worker = IsolatedWorker::spawn(path, config)?;
    worker.handshake(WorkerRole::Candidate)?;
    let outcome = worker.execute(call)?;
    worker.shutdown()?;

    match outcome {
        WorkerOutcome::Outputs(outputs) | WorkerOutcome::Checked { outputs, .. } => Ok(outputs),
        _ => Err(schema_error("VJP replay forward shape witness failed")),
    }
}

fn environment(manifest: &JsonObject) -> Result<(), ValidationError> {
    let environment = object_of(get(manifest, "environment")?)?;

    if get(environment, "operating_system")?.as_str() != Some(std::env::consts::OS)
        || get(environment, "architecture")?.as_str() != Some(std::env::consts::ARCH)
    {
        return Err(schema_error("replay environment mismatch"));
    }

    Ok(())
}

fn verify_executable(
    manifest: &JsonObject,
    context: (&mut Artifacts, &str),
    path: &Path,
) -> Result<(), ValidationError> {
    let (artifacts, role) = context;

    let engine = get(manifest, "engines")?
        .as_array()
        .expect("schema")
        .iter()
        .filter_map(JsonValue::as_object)
        .find(|engine| engine.get("role").and_then(JsonValue::as_str) == Some(role))
        .ok_or_else(|| schema_error("replay engine absent"))?;

    let reference = get(engine, "executable")?;
    artifacts.audit(reference)?;

    let descriptor = read_bounded(&artifacts.path(reference)?, 16384)?;
    let descriptor = std::str::from_utf8(&descriptor)
        .map_err(|_| schema_error("executable descriptor is not UTF8"))?;
    let expected = descriptor
        .lines()
        .find_map(|line| line.strip_prefix("sha256="))
        .ok_or_else(|| schema_error("executable checksum absent"))?;

    if file_sha256(path)? != expected {
        return Err(schema_error("replay executable environment mismatch"));
    }

    Ok(())
}

fn selected_paths(check: &JsonObject) -> Result<Vec<String>, ValidationError> {
    let mut paths = Vec::new();
    for selection in get(check, "selected_paths")?.as_array().expect("schema") {
        let selection = object_of(selection)?;
        if string(selection, "engine_id")? == "candidate" {
            for path in get(selection, "path_ids")?.as_array().expect("schema") {
                paths.push(path.as_str().expect("schema").to_string());
            }
        }
    }

    Ok(paths)
}

fn force(call: CaseRequest, path: &str) -> Result<CaseRequest, ValidationError> {
    let (kernel, schedule) = path
        .split_once('+')
        .ok_or_else(|| schema_error("replay path lacks configuration"))?;
    let (name, version) = kernel
        .split_once('@')
        .ok_or_else(|| schema_error("invalid kernel identity"))?;
    let (configuration, workers) = schedule
        .rsplit_once('@')
        .ok_or_else(|| schema_error("invalid schedule identity"))?;
    let workers = workers
        .parse()
        .map_err(|_| schema_error("invalid schedule workers"))?;

    Ok(call.with_force_schedule((name, version), (configuration, workers)))
}

fn execute(
    call: &CaseRequest,
    paths: (&Path, &Path),
    controls: ReplayControls<'_>,
) -> Result<CheckStatus, ValidationError> {
    let ReplayControls {
        workers,
        kind,
        policy,
        directory,
        paths: expected,
    } = controls;

    let mut outcomes = Vec::new();
    for (role, path) in [
        (WorkerRole::Candidate, paths.0),
        (WorkerRole::Reference, paths.1),
    ] {
        let config = WorkerConfiguration::new(
            role,
            BackendKind::Cpu,
            WorkerSettings::new(workers, MathMode::Strict, ProtocolLimits::DEFAULT),
        )?;

        let mut worker = IsolatedWorker::spawn(path, config)?;
        worker.handshake(role)?;

        if role == WorkerRole::Reference {
            crate::worker::reference_provenance::verify_loaded(&worker, directory)?;
        }

        outcomes.push(worker.execute(call)?);
        worker.shutdown()?;
    }

    if !expected.is_empty() {
        let WorkerOutcome::Checked { paths, .. } = &outcomes[0] else {
            return Err(schema_error("replay candidate path witness absent"));
        };

        let observed: std::collections::BTreeSet<_> = paths
            .iter()
            .map(|path| {
                format!(
                    "{}@{}+{}@{}",
                    path.name(),
                    path.version(),
                    path.configuration(),
                    path.workers()
                )
            })
            .collect();

        if observed != expected.iter().cloned().collect() {
            return Err(schema_error(
                "replay observed path differs from stored path",
            ));
        }
    }

    match (&outcomes[0], &outcomes[1]) {
        (
            WorkerOutcome::Checked {
                outputs: left,
                grads: left_grads,
                ..
            },
            WorkerOutcome::Checked {
                outputs: right,
                grads: right_grads,
                ..
            },
        ) => {
            let comparison = if kind == "vjp" {
                compare_grads(left_grads, right_grads, policy)
            } else if kind == "forward_structure" {
                compare_structure(left, right)
            } else {
                compare_values(left, right, policy)
            };
            Ok(comparison.status())
        }
        (WorkerOutcome::Checked { outputs: left, .. }, WorkerOutcome::Outputs(right))
        | (WorkerOutcome::Outputs(left), WorkerOutcome::Outputs(right))
            if kind != "vjp" =>
        {
            Ok(if kind == "forward_structure" {
                compare_structure(left, right).status()
            } else {
                compare_values(left, right, policy).status()
            })
        }
        (
            WorkerOutcome::Failure {
                operation_kind: Some(left),
                ..
            },
            WorkerOutcome::Failure {
                operation_kind: Some(right),
                ..
            },
        ) if kind == "expected_error" && left == right => Ok(CheckStatus::Pass),
        _ => Err(schema_error(
            "replay setup/unsupported outcome is not a reproduced mismatch",
        )),
    }
}

fn copy_controls(mut trial: CaseRequest, original: &CaseRequest) -> CaseRequest {
    trial = trial.with_run_kind(original.run_kind());

    if let Some(seed) = original.seed() {
        trial = trial.with_seed(seed.clone());
    }

    if let Some(path) = original.force_path() {
        trial = if let (Some(configuration), Some(workers)) = (path.configuration(), path.workers())
        {
            trial.with_force_schedule((path.name(), path.version()), (configuration, workers))
        } else {
            trial.with_force_path(path.name(), path.version())
        };
    }

    trial
}
