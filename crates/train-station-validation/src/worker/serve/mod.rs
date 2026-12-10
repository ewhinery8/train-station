//! Candidate and reference stdio loops.

mod admission;
mod seeds;
#[cfg(test)]
mod tests;

use std::io::{BufRead, BufReader, Read, Write};

pub(in crate::worker) use self::seeds::output_seed;
use super::process::encode_outputs;
use super::{
    CandidateRegistry, CaseRequest, Handshake, MessageKind, PreparedCase, PreparedHeader,
    ProtocolLimits, WorkerOutcome, WorkerRole, read_frame_with,
};
use crate::contract::operation_error;
use crate::{Fixture, ValidationError, ValidationErrorKind};

/// Candidate worker: protocol handshake then typed `ValidationOperation::candidate` calls.
pub fn run_candidate() -> Result<(), ValidationError> {
    serve_stdio(WorkerRole::Candidate)
}

/// Reference worker: protocol handshake then native C ABI recipes.
pub fn run_reference() -> Result<(), ValidationError> {
    serve_stdio(WorkerRole::Reference)
}

fn serve_stdio(role: WorkerRole) -> Result<(), ValidationError> {
    let mut stdin = std::io::stdin();
    let mut stdout = std::io::stdout();

    let (kind, payload) = read_frame_with(&mut stdin, ProtocolLimits::DEFAULT)?;

    if kind != MessageKind::Handshake {
        return Err(ValidationError::process("expected handshake"));
    }

    // A parent that offers a larger frame (a fixture of tens of MiB) gets the
    // ceilings of that frame; the default offer keeps the default limits.
    let offer = Handshake::decode(&payload)?;
    let limits = ProtocolLimits::scaled(offer.max_frame().max(ProtocolLimits::DEFAULT.max_frame()));

    stdout
        .write_all(&Handshake::new(role, limits.max_frame()).encode()?)
        .map_err(|error| ValidationError::process(error.to_string()))?;
    stdout
        .flush()
        .map_err(|error| ValidationError::process(error.to_string()))?;

    let registry = CandidateRegistry::seed()?;
    let session = StdioSession {
        role,
        registry: &registry,
        limits,
    };
    serve_requests(session, &mut stdin, &mut stdout)
}

struct StdioSession<'a> {
    role: WorkerRole,
    registry: &'a CandidateRegistry,
    limits: ProtocolLimits,
}

fn serve_requests(
    session: StdioSession<'_>,
    stdin: &mut impl Read,
    stdout: &mut impl Write,
) -> Result<(), ValidationError> {
    let mut stdin = BufReader::new(stdin);
    loop {
        let available = stdin
            .fill_buf()
            .map_err(|error| ValidationError::process(error.to_string()))?;

        if available.is_empty() {
            return Ok(());
        }

        let (kind, payload) = read_frame_with(&mut stdin, session.limits)?;
        if kind == MessageKind::Admission {
            admission::serve(&session, &payload, stdout)?;
            continue;
        }
        if kind != MessageKind::Request {
            return Err(ValidationError::process("expected request"));
        }

        let request = CaseRequest::decode(&payload, session.limits)?;
        let outcome = dispatch(&session, &request);

        stdout
            .write_all(&outcome.encode(request.case_id(), session.limits)?)
            .map_err(|error| ValidationError::process(error.to_string()))?;
        stdout
            .flush()
            .map_err(|error| ValidationError::process(error.to_string()))?;
    }
}

fn dispatch(session: &StdioSession<'_>, request: &CaseRequest) -> WorkerOutcome {
    match session.role {
        WorkerRole::Candidate => dispatch_candidate(session.registry, request, session.limits),
        WorkerRole::Reference => dispatch_reference(request, session.limits),
    }
}

fn dispatch_candidate(
    registry: &CandidateRegistry,
    request: &CaseRequest,
    limits: ProtocolLimits,
) -> WorkerOutcome {
    match dispatch_candidate_inner(registry, request, limits) {
        Ok(outcome) => outcome,
        Err(error) => WorkerOutcome::Failure {
            kind: error.kind(),
            message: error.message().to_string(),
            operation_kind: error.operation_kind(),
            mutation_atomic: error.mutation_atomic(),
        },
    }
}

fn dispatch_candidate_inner(
    registry: &CandidateRegistry,
    request: &CaseRequest,
    limits: ProtocolLimits,
) -> Result<WorkerOutcome, ValidationError> {
    if request.run_kind() == super::RunKind::DispatchProof {
        if request.timing().is_none() {
            return Err(ValidationError::setup("lifecycle proof requires a ticket"));
        }
        return super::timed::execute(registry, request);
    }
    if request.timing().is_some() {
        return super::timed::execute(registry, request);
    }

    dispatch_candidate_checked(registry, request, limits)
}

/// Every untimed candidate run records its selected paths so timing rows can
/// match a validated case by shape class and kernel configuration.
fn dispatch_candidate_checked(
    registry: &CandidateRegistry,
    request: &CaseRequest,
    limits: ProtocolLimits,
) -> Result<WorkerOutcome, ValidationError> {
    let runtime = candidate_runtime(request)?;
    runtime.enter(|| {
        runtime.clear_selected_paths();

        let fixture = Fixture::decode_with(request.fixture(), limits)?;

        let prepared = PreparedCase::from_fixture(
            PreparedHeader::new(
                request.case_id(),
                (request.operation_name(), request.semantic_version()),
                request.attributes().to_vec(),
            ),
            &fixture,
            limits,
        )?;

        let inputs: Vec<train_station::Tensor> = prepared.inputs().to_vec();
        let snapshots = snapshot_values(&inputs);

        let outputs = match registry.invoke(super::CandidateCall {
            name: prepared.operation_name(),
            version: prepared.semantic_version(),
            attributes: prepared.attributes(),
            inputs: &inputs,
        }) {
            Ok(outputs) => outputs,
            Err(error) => return Err(atomic(error, &inputs, &snapshots)),
        };

        let encoded =
            encode_outputs(&outputs).map_err(|error| atomic(error, &inputs, &snapshots))?;

        let encoded_outputs = match encoded {
            WorkerOutcome::Outputs(tensors) => tensors,
            other => return Ok(other),
        };

        let grads = if request.run_kind() == super::RunKind::Vjp {
            let seed = request.seed().ok_or_else(|| {
                ValidationError::new(ValidationErrorKind::Setup, "vjp request missing seed")
            })?;
            let seed_tensor = output_seed(&outputs, seed)?;

            match outputs[0].backward_with(
                train_station::BackwardOptions::new()
                    .with_seed(seed_tensor)
                    .with_retain(false),
            ) {
                Ok(()) => share_leaf_grads(&fixture, encode_grads(&inputs, prepared.leaves())?)?,
                Err(error)
                    if error.kind() == train_station::ErrorKind::Gradient
                        && error.message().contains("tracked tensor") =>
                {
                    inputs.iter().map(|_| super::GradSlot::Unused).collect()
                }
                Err(error) => return Err(operation_error(error)),
            }
        } else {
            Vec::new()
        };

        if runtime.dispatch_trace_truncated() {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "dispatch trace exceeded the validation limit",
            ));
        }

        let paths = selected_path_ids(&runtime);

        Ok(WorkerOutcome::Checked {
            outputs: encoded_outputs,
            grads,
            paths,
        })
    })
}

/// Distinct selected kernel paths of the runtime's dispatch trace, in first-use order.
fn selected_path_ids(runtime: &train_station::Runtime) -> Vec<super::PathId> {
    let mut paths = Vec::new();
    for identity in runtime.selected_paths() {
        let path = super::PathId::with_schedule(
            (identity.name, identity.version),
            (identity.configuration().name(), identity.workers()),
        );
        if !paths.contains(&path) {
            paths.push(path);
        }
    }

    paths
}

pub(in crate::worker) fn candidate_runtime(
    request: &CaseRequest,
) -> Result<train_station::Runtime, ValidationError> {
    let builder = train_station::Runtime::builder()
        .dispatch_trace_limit(4096)
        .install(train_station::BuiltinCpuProvider)
        .map_err(|error| ValidationError::new(ValidationErrorKind::Setup, error.to_string()))?;

    let builder =
        if crate::developer::fusion::request(request.operation_name(), request.attributes()) {
            builder
                .install(crate::developer::fusion::ExampleProvider)
                .map_err(|error| {
                    ValidationError::new(ValidationErrorKind::Setup, error.to_string())
                })?
        } else {
            builder
        };

    let builder = if let Some(optimizer) =
        crate::developer::optimizer::request(request.operation_name(), request.attributes())
            .map(|request| request.0)
            .or_else(|| {
                crate::developer::optimizer::frozen_provider(
                    request.operation_name(),
                    request.attributes(),
                )
            }) {
        builder
            .install(crate::developer::optimizer::OptimizerProvider(optimizer))
            .map_err(|error| ValidationError::new(ValidationErrorKind::Setup, error.to_string()))?
    } else {
        builder
    };

    let builder = match crate::developer::fusion::compiled_request(
        request.operation_name(),
        request.attributes(),
    ) {
        Some((_, path)) => crate::developer::fusion::compiled_builder(builder, path)
            .map_err(|error| ValidationError::new(ValidationErrorKind::Setup, error.to_string()))?,
        None => builder,
    };

    let builder =
        if crate::developer::device::request(request.operation_name(), request.attributes()) {
            crate::developer::device::builder(builder).map_err(|error| {
                ValidationError::new(ValidationErrorKind::Setup, error.to_string())
            })?
        } else {
            builder
        };

    let builder = if let Some(path) = crate::developer::cuda::request(request) {
        crate::developer::cuda::builder(builder, path).map_err(operation_error)?
    } else {
        builder
    };

    let builder = match request.force_path() {
        Some(path) => {
            // An explicit validation path must remain runnable on AVX-512 hosts.
            // Automatic requests retain the shipping default feature policy.
            let builder = builder.cpu_features(train_station::CpuFeatures::ALL);
            if let (Some(configuration), Some(workers)) = (path.configuration(), path.workers()) {
                builder.dispatch_mode(train_station::DispatchMode::force_schedule(
                    (path.name(), path.version()),
                    (configuration, workers),
                ))
            } else {
                builder.dispatch_mode(train_station::DispatchMode::force(
                    path.name(),
                    path.version(),
                ))
            }
        }
        None => builder,
    };

    let builder = match std::env::var("TRAIN_STATION_MEMORY_POLICY") {
        Ok(policy) => crate::benchmark::memory::configure_runtime(builder, &policy)?,
        Err(_) => builder,
    };

    builder
        .build()
        .map_err(|error| ValidationError::new(ValidationErrorKind::Setup, error.to_string()))
}

fn share_leaf_grads(
    fixture: &crate::Fixture,
    mut grads: Vec<super::GradSlot>,
) -> Result<Vec<super::GradSlot>, ValidationError> {
    for index in 0..fixture.tensors().len() {
        let Some(leaf) = fixture.tensors()[index].leaf_id() else {
            continue;
        };

        if !matches!(grads.get(index), Some(super::GradSlot::Unused)) {
            continue;
        }

        let source = fixture
            .tensors()
            .iter()
            .enumerate()
            .find(|(other, tensor)| *other != index && tensor.leaf_id() == Some(leaf));

        if let Some((source, _)) = source
            && let Some(super::GradSlot::Defined(grad)) = grads.get(source)
        {
            grads[index] = super::GradSlot::Defined(grad.clone());
        }
    }

    Ok(grads)
}

fn encode_grads(
    inputs: &[train_station::Tensor],
    leaves: &[Option<train_station::Tensor>],
) -> Result<Vec<super::GradSlot>, ValidationError> {
    let mut grads = Vec::with_capacity(inputs.len());
    for (index, input) in inputs.iter().enumerate() {
        let source = leaves
            .get(index)
            .and_then(|leaf| leaf.as_ref())
            .filter(|leaf| leaf.grad().is_some())
            .unwrap_or(input);

        match source.grad() {
            None => grads.push(super::GradSlot::Unused),
            Some(grad) => match encode_outputs(std::slice::from_ref(&grad))? {
                WorkerOutcome::Outputs(mut tensors) => {
                    grads.push(super::GradSlot::Defined(tensors.remove(0)));
                }
                WorkerOutcome::Failure {
                    kind,
                    message,
                    operation_kind,
                    mutation_atomic,
                } => {
                    return Err(from_worker_failure(
                        (kind, message),
                        (operation_kind, mutation_atomic),
                    ));
                }
                WorkerOutcome::Checked { mut outputs, .. } => {
                    grads.push(super::GradSlot::Defined(outputs.remove(0)));
                }
                WorkerOutcome::Timed { .. } | WorkerOutcome::Completed { .. } => {
                    return Err(ValidationError::new(
                        ValidationErrorKind::Setup,
                        "timed outcome has no gradient tensor",
                    ));
                }
            },
        }
    }

    Ok(grads)
}

fn dispatch_reference(request: &CaseRequest, limits: ProtocolLimits) -> WorkerOutcome {
    match dispatch_reference_inner(request, limits) {
        Ok(outcome) => outcome,
        Err(error) => WorkerOutcome::Failure {
            kind: error.kind(),
            message: error.message().to_string(),
            operation_kind: error.operation_kind(),
            mutation_atomic: error.mutation_atomic(),
        },
    }
}

fn dispatch_reference_inner(
    request: &CaseRequest,
    limits: ProtocolLimits,
) -> Result<WorkerOutcome, ValidationError> {
    #[cfg(feature = "libtorch-reference")]
    {
        if request.run_kind() == super::RunKind::DispatchProof {
            return super::native_timed::run_timed(request);
        }
        if request.timing().is_some() {
            return super::native_timed::run_timed(request);
        }
        super::native::run_seed_case(request, limits)
    }

    #[cfg(not(feature = "libtorch-reference"))]
    {
        let _ = (request, limits);
        Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "reference worker requires libtorch-reference",
        ))
    }
}

/// Candidate operation errors, including deferred ones raised while realizing
/// outputs, record whether the inputs survived unchanged.
fn atomic(
    error: ValidationError,
    inputs: &[train_station::Tensor],
    snapshots: &[Snapshot],
) -> ValidationError {
    if error.kind() == ValidationErrorKind::Operation {
        error.with_mutation_atomic(unchanged(inputs, snapshots))
    } else {
        error
    }
}

fn from_worker_failure(
    failure: (ValidationErrorKind, String),
    operation: (Option<train_station::ErrorKind>, bool),
) -> ValidationError {
    let (kind, message) = failure;
    let (operation_kind, mutation_atomic) = operation;

    match operation_kind {
        Some(op) => ValidationError::operation(op, message).with_mutation_atomic(mutation_atomic),
        None => ValidationError::new(kind, message).with_mutation_atomic(mutation_atomic),
    }
}

/// Input elements before the call, as the exact logical bytes of any dtype (a NaN equals itself).
type Snapshot = Option<Vec<u8>>;
fn snapshot_values(inputs: &[train_station::Tensor]) -> Vec<Snapshot> {
    inputs.iter().map(snapshot_of).collect()
}

fn snapshot_of(tensor: &train_station::Tensor) -> Snapshot {
    super::process::encode_tensor_bytes(tensor).ok()
}

fn unchanged(inputs: &[train_station::Tensor], snapshots: &[Snapshot]) -> bool {
    inputs
        .iter()
        .zip(snapshots)
        .all(|(tensor, before)| before.is_none() || snapshot_of(tensor) == *before)
}
