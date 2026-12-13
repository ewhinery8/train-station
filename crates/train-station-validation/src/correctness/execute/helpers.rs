use train_station::no_grad;

use crate::ValidationError;
use crate::ValidationErrorKind;
use crate::correctness::derivatives::{
    add_scaled, directional_inner, f32_step_scale, fd_scales, finite_difference_accepts,
    independent_directions, packed_norm,
};
use crate::correctness::{
    CheckKind, CheckStatus, ComparisonPolicy, EquivalenceKind, SeedCase, f32_values, value_policy,
};
use crate::worker::{CandidateRegistry, EncodedTensor, GradSlot, PathId, WorkerOutcome};

use super::CheckRow;

pub(super) fn dispatch_status(
    force: Option<&(String, String)>,
    paths: &[PathId],
) -> (CheckStatus, Option<String>) {
    let Some((name, version)) = force else {
        return (CheckStatus::Pass, None);
    };

    let matched = paths.iter().any(|path| {
        path.name() == name
            && path.version() == version
            && crate::correctness::training_paths::force_schedule(name)
                .is_none_or(|schedule| path.configuration() == schedule && path.workers() == 1)
    });

    if matched {
        (CheckStatus::Pass, None)
    } else {
        (
            CheckStatus::Fail,
            Some("forced dispatch path was not observed".to_string()),
        )
    }
}

pub(super) struct SplitOutcome {
    pub(super) outputs: Vec<EncodedTensor>,
    pub(super) grads: Vec<GradSlot>,
    pub(super) paths: Vec<PathId>,
}

pub(super) fn split_outcome(outcome: WorkerOutcome) -> Result<SplitOutcome, ValidationError> {
    match outcome {
        WorkerOutcome::Outputs(outputs) => Ok(SplitOutcome {
            outputs,
            grads: Vec::new(),
            paths: Vec::new(),
        }),
        WorkerOutcome::Checked {
            outputs,
            grads,
            paths,
        } => Ok(SplitOutcome {
            outputs,
            grads,
            paths,
        }),
        WorkerOutcome::Timed { .. } | WorkerOutcome::Completed { .. } => Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "correctness path received a timed outcome",
        )),
        WorkerOutcome::Failure {
            kind,
            message,
            operation_kind,
            mutation_atomic,
        } => Err(match operation_kind {
            Some(op) => {
                ValidationError::operation(op, message).with_mutation_atomic(mutation_atomic)
            }
            None => ValidationError::new(kind, message).with_mutation_atomic(mutation_atomic),
        }),
    }
}

pub(super) fn paths_of(outcome: &WorkerOutcome) -> Vec<PathId> {
    match outcome {
        WorkerOutcome::Checked { paths, .. } => paths.clone(),
        _ => Vec::new(),
    }
}

pub(super) fn independent_fd(
    case: &SeedCase,
    grads: &[GradSlot],
    seed: &[f32],
) -> Result<CheckStatus, ValidationError> {
    let registry = CandidateRegistry::seed()?;
    let mut covered = false;

    for (index, slot) in grads.iter().enumerate() {
        let GradSlot::Defined(grad) = slot else {
            continue;
        };
        covered = true;
        let Some(base) = case.fixture.tensors().get(index) else {
            return Ok(CheckStatus::Fail);
        };
        let values = f32_from_base(&case.fixture, base.base_id())?;
        let analytic = f32_values(grad.bytes());

        if values.len() != analytic.len() {
            return Ok(CheckStatus::Inconclusive);
        }

        for direction in independent_directions(values.len()) {
            let projected = directional_inner(&analytic, &direction);
            let scale = f32_step_scale(packed_norm(&values), packed_norm(&direction));
            let mut samples = Vec::new();
            for factor in fd_scales() {
                let step = scale * factor;
                let plus = scalar_forward(
                    (&registry, case),
                    (index, &add_scaled(&values, &direction, step), seed),
                )?;
                let minus = scalar_forward(
                    (&registry, case),
                    (index, &add_scaled(&values, &direction, -step), seed),
                )?;
                samples.push((step, plus, minus));
            }

            if !finite_difference_accepts(projected, &samples, ComparisonPolicy::F32_NUMERICAL)? {
                return Ok(CheckStatus::Fail);
            }
        }
    }

    if covered {
        Ok(CheckStatus::Pass)
    } else {
        Ok(CheckStatus::Fail)
    }
}

pub(super) fn scalar_forward(
    call: (&CandidateRegistry, &SeedCase),
    perturbation: (usize, &[f32], &[f32]),
) -> Result<f32, ValidationError> {
    let (registry, case) = call;
    let (index, perturbed, seed) = perturbation;
    let _guard = no_grad();
    let inputs = case.fixture.import()?;
    let mut rebuilt = Vec::new();

    for (offset, tensor) in inputs.into_iter().enumerate() {
        if offset == index {
            rebuilt.push(
                train_station::Tensor::from_iter(perturbed.iter().copied(), tensor.shape())
                    .map_err(|error| ValidationError::setup(error.to_string()))?,
            );
        } else {
            rebuilt.push(tensor);
        }
    }

    let outputs = registry.invoke(crate::worker::CandidateCall {
        name: case.contract.name(),
        version: case.contract.semantic_version(),
        attributes: &case.attributes,
        inputs: &rebuilt,
    })?;
    let values = outputs[0]
        .to_vec::<f32>()
        .map_err(|error| ValidationError::setup(error.to_string()))?;

    Ok(directional_inner(&values, seed) as f32)
}

pub(super) fn f32_from_base(
    fixture: &crate::Fixture,
    base_id: &str,
) -> Result<Vec<f32>, ValidationError> {
    let base = fixture
        .bases()
        .iter()
        .find(|base| base.id() == base_id)
        .ok_or_else(|| ValidationError::setup("unknown base"))?;
    Ok(f32_values(base.bytes()))
}

pub(super) fn dump_outputs(candidate: &[EncodedTensor], reference: &[EncodedTensor]) -> Vec<u8> {
    let mut bytes = Vec::new();
    dump_group(&mut bytes, b"C", candidate);
    dump_group(&mut bytes, b"R", reference);
    bytes
}

pub(super) fn dump_grads(candidate: &[GradSlot], reference: &[GradSlot]) -> Vec<u8> {
    let mut bytes = Vec::new();
    dump_slots(&mut bytes, b"C", candidate);
    dump_slots(&mut bytes, b"R", reference);
    bytes
}

pub(super) fn dump_group(bytes: &mut Vec<u8>, tag: &[u8], tensors: &[EncodedTensor]) {
    bytes.extend_from_slice(tag);
    bytes.extend_from_slice(&(tensors.len() as u32).to_le_bytes());

    for tensor in tensors {
        bytes.extend_from_slice(&(tensor.bytes().len() as u32).to_le_bytes());
        bytes.extend_from_slice(tensor.bytes());
    }
}

pub(super) fn dump_slots(bytes: &mut Vec<u8>, tag: &[u8], slots: &[GradSlot]) {
    bytes.extend_from_slice(tag);
    bytes.extend_from_slice(&(slots.len() as u32).to_le_bytes());

    for slot in slots {
        match slot {
            GradSlot::Unused => bytes.extend_from_slice(&[0u8, 0, 0, 0, 0]),
            GradSlot::Defined(tensor) => {
                bytes.push(1);
                bytes.extend_from_slice(&(tensor.bytes().len() as u32).to_le_bytes());
                bytes.extend_from_slice(tensor.bytes());
            }
        }
    }
}

/// Forward comparison policy of a case. A selection copies bytes, so an I64
/// source compares exactly; every other family keeps its declared policy.
pub(super) fn case_value_policy(case: &SeedCase) -> ComparisonPolicy {
    let policy = value_policy(&case.family);
    let selection = matches!(
        case.family.as_str(),
        "gather" | "index_select" | "masked_select" | "scatter" | "masked_scatter"
    );
    let integer_source = case
        .fixture
        .tensors()
        .first()
        .and_then(|tensor| {
            case.fixture
                .bases()
                .iter()
                .find(|base| base.id() == tensor.base_id())
        })
        .is_some_and(|base| base.dtype() == "i64");

    if selection && integer_source {
        ComparisonPolicy::I64
    } else {
        policy
    }
}

pub(super) fn expected_error_row(
    case: &SeedCase,
    candidate_outcome: &WorkerOutcome,
    reference_outcome: &WorkerOutcome,
) -> CheckRow {
    // Divergence recipes raise workspace-policy errors that the reference message classifier
    // cannot type; only the candidate kind is compared against `expected_error_kind`.
    let workspace_divergence = case.equivalence == EquivalenceKind::WorkspaceDivergence.as_str();

    let (status, reason) = match (candidate_outcome, reference_outcome) {
        (
            WorkerOutcome::Failure {
                kind: cand_kind,
                operation_kind: cand_op,
                mutation_atomic,
                ..
            },
            WorkerOutcome::Failure {
                kind: ref_kind,
                operation_kind: ref_op,
                ..
            },
        ) => {
            if *cand_kind != ValidationErrorKind::Operation
                || *ref_kind != ValidationErrorKind::Operation
            {
                (
                    CheckStatus::Inconclusive,
                    Some(
                        "two failed workers are inconclusive without typed operation errors"
                            .to_string(),
                    ),
                )
            } else if case.expected_error_kind.is_some() && *cand_op != case.expected_error_kind {
                (
                    CheckStatus::Fail,
                    Some(
                        "candidate operation error kind does not match the expected kind"
                            .to_string(),
                    ),
                )
            } else if !*mutation_atomic {
                (
                    CheckStatus::Fail,
                    Some("candidate mutation was not atomic".to_string()),
                )
            } else if !workspace_divergence && ref_op.is_some() && cand_op != ref_op {
                (
                    CheckStatus::Fail,
                    Some("candidate and reference operation error kinds differ".to_string()),
                )
            } else {
                (CheckStatus::Pass, None)
            }
        }
        _ => (
            CheckStatus::Fail,
            Some("expected both workers to report an operation error".to_string()),
        ),
    };

    let evidence = reason
        .as_deref()
        .unwrap_or("typed operation errors matched")
        .as_bytes()
        .to_vec();

    CheckRow::new(CheckKind::ExpectedError, status, evidence)
        .with_paths(paths_of(candidate_outcome))
        .with_reason(reason)
}
