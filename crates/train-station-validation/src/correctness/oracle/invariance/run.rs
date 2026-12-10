//! Re-execute a case under each forced configuration and compare bits to the baseline.

use super::{ForceConfig, GradBaseline, enumerate_force_configs_with};
use crate::correctness::oracle::types::{CanonicalKind, InvarianceReport};
use crate::fixture::Fixture;
use crate::worker::{
    CaseRequest, EncodedTensor, GradSlot, IsolatedWorker, PathId, RunKind, WorkerOutcome,
};
use crate::{ValidationError, ValidationErrorKind};

/// Re-execute `request` under each available force config; compare bits to baseline.
pub fn run_invariance(
    candidate: &mut IsolatedWorker,
    baseline: &[EncodedTensor],
    request: &CaseRequest,
    family: &str,
    max_workers: u32,
    grads: Option<GradBaseline<'_>>,
) -> Result<InvarianceReport, ValidationError> {
    let fixture = Fixture::decode(request.fixture()).map_err(|error| {
        ValidationError::new(
            ValidationErrorKind::Setup,
            format!("invariance fixture decode: {error}"),
        )
    })?;

    let mut configs =
        enumerate_force_configs_with(family, max_workers, &fixture, request.attributes())?;

    if matches!(family, "conv1d" | "conv2d")
        && grads.as_ref().is_some_and(|baseline| {
            baseline
                .slots
                .iter()
                .take(2)
                .any(|slot| matches!(slot, GradSlot::Defined(tensor) if !tensor.bytes().is_empty()))
        })
    {
        configs.extend(super::conv::adjoints(&configs));
    }

    run_with_configs(candidate, baseline, request, configs, grads)
}

/// Re-execute under caller-enumerated force configs (the F64 matrix names its own kernels).
pub fn run_with_configs(
    candidate: &mut IsolatedWorker,
    baseline: &[EncodedTensor],
    request: &CaseRequest,
    configs: Vec<ForceConfig>,
    grads: Option<GradBaseline<'_>>,
) -> Result<InvarianceReport, ValidationError> {
    let canonical = CanonicalKind::Canonical;
    let mut compared = 0u32;
    let mut compared_names = Vec::new();
    let mut mismatches = 0u32;
    let mut hardware_deferred = 0u32;
    let mut ineligible = 0u32;
    let mut ineligible_name: Option<String> = None;
    let mut matched_paths = Vec::new();

    for config in configs {
        if !config.available {
            hardware_deferred += 1;
            continue;
        }

        let mut forced = CaseRequest::new(
            format!("{}-inv-{}", request.case_id(), compared),
            (request.operation_name(), request.semantic_version()),
            (request.attributes().to_vec(), request.fixture().to_vec()),
        );

        forced = if let (Some(configuration), Some(workers)) =
            (config.configuration.as_deref(), config.workers)
        {
            forced.with_force_schedule((&config.name, &config.version), (configuration, workers))
        } else {
            crate::correctness::training_paths::force_request(forced, &config.name, &config.version)
        };

        let outcome = candidate.execute(&forced)?;
        let (outputs, forward_paths) = match outcome {
            WorkerOutcome::Checked { outputs, paths, .. } => (outputs, paths),
            WorkerOutcome::Outputs(outputs) => (outputs, Vec::new()),
            WorkerOutcome::Timed { .. } | WorkerOutcome::Completed { .. } => {
                return Err(ValidationError::new(
                    ValidationErrorKind::Setup,
                    "invariance force received a timed outcome",
                ));
            }
            WorkerOutcome::Failure { message, .. } => {
                note_force_failure(&message, &config, (&mut ineligible, &mut ineligible_name))?;
                continue;
            }
        };

        let forward_match = bitwise_equal(baseline, &outputs);
        if !forward_match {
            mismatches += 1;
        }

        let vjp_paths = if let Some(ref baseline_grads) = grads {
            let vjp = forced
                .with_run_kind(RunKind::Vjp)
                .with_seed(baseline_grads.seed.clone());

            let plain = CaseRequest::new(
                format!("{}-inv-{}-vjp", request.case_id(), compared + 1),
                (request.operation_name(), request.semantic_version()),
                (request.attributes().to_vec(), request.fixture().to_vec()),
            )
            .with_run_kind(RunKind::Vjp)
            .with_seed(baseline_grads.seed.clone());

            match vjp_bits(candidate, (&vjp, &plain, &config), baseline_grads.slots)? {
                VjpBits::Mismatch => {
                    mismatches += 1;
                    None
                }
                VjpBits::Ineligible(message) => {
                    note_force_failure(&message, &config, (&mut ineligible, &mut ineligible_name))?;
                    None
                }
                VjpBits::Match(paths) => Some(paths),
            }
        } else if forward_match {
            Some(Vec::new())
        } else {
            None
        };

        if forward_match && let Some(paths) = vjp_paths {
            remember_paths(&mut matched_paths, forward_paths);
            remember_paths(&mut matched_paths, paths);
        }

        compared += 1;
        compared_names.push(force_config_label(&config));
    }

    Ok(InvarianceReport::from_counts_named(
        canonical,
        (compared, mismatches, hardware_deferred, ineligible),
        ineligible_name,
    )
    .with_compared(compared_names)
    .with_matched_paths(matched_paths))
}

fn remember_paths(kept: &mut Vec<PathId>, paths: Vec<PathId>) {
    for path in paths {
        if !kept.contains(&path) {
            kept.push(path);
        }
    }
}

enum VjpBits {
    /// Paths from the forced schedule. A fallback that only matches bits contributes none.
    Match(Vec<PathId>),
    Mismatch,
    Ineligible(String),
}

fn vjp_bits(
    candidate: &mut IsolatedWorker,
    requests: (&CaseRequest, &CaseRequest, &ForceConfig),
    expected: &[GradSlot],
) -> Result<VjpBits, ValidationError> {
    let (scheduled, plain, config) = requests;
    let first = candidate.execute(scheduled)?;

    let (outcome, forced) = match first {
        WorkerOutcome::Failure { message, .. }
            if message.contains("forced configuration is ineligible")
                && !config.name.contains("_adjoint_cpu_") =>
        {
            let kernel_only = candidate.execute(
                &scheduled
                    .clone()
                    .with_force_path(&config.name, &config.version),
            )?;
            // A forward schedule that the backward signature does not list is not a
            // required backward configuration. Compare the unforced backward instead.
            match kernel_only {
                WorkerOutcome::Failure { message, .. } if message.contains("ineligible") => {
                    (candidate.execute(plain)?, false)
                }
                other => (other, false),
            }
        }
        other => (other, true),
    };

    match outcome {
        WorkerOutcome::Checked { grads, paths, .. } => Ok(
            if config.name.contains("_adjoint_cpu_")
                && !paths.iter().any(|path| {
                    path.name() == config.name
                        && path.version() == config.version
                        && config
                            .configuration
                            .as_deref()
                            .is_none_or(|name| path.configuration() == name)
                        && config
                            .workers
                            .is_none_or(|workers| path.workers() == workers)
                })
            {
                VjpBits::Ineligible(
                    "forced adjoint configuration is ineligible: not executed".into(),
                )
            } else if grads_equal(expected, &grads) {
                VjpBits::Match(if forced { paths } else { Vec::new() })
            } else {
                VjpBits::Mismatch
            },
        ),
        WorkerOutcome::Failure { message, .. } => Ok(VjpBits::Ineligible(message)),
        _ => Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "invariance gradient force returned no gradients",
        )),
    }
}

fn note_force_failure(
    message: &str,
    config: &ForceConfig,
    counts: (&mut u32, &mut Option<String>),
) -> Result<(), ValidationError> {
    let (ineligible, ineligible_name) = counts;

    if message.contains("ineligible") || message.contains("does not fit") {
        *ineligible += 1;
        if ineligible_name.is_none() {
            *ineligible_name = Some(force_config_label(config));
        }
        return Ok(());
    }

    Err(ValidationError::new(
        ValidationErrorKind::Setup,
        format!("invariance force failed: {message}"),
    ))
}

fn force_config_label(config: &ForceConfig) -> String {
    match (config.configuration.as_deref(), config.workers) {
        (Some(configuration), Some(workers)) => {
            format!("{}:{configuration}:w{workers}", config.name)
        }
        _ => config.name.clone(),
    }
}

fn grads_equal(left: &[GradSlot], right: &[GradSlot]) -> bool {
    if left.len() != right.len() {
        return false;
    }

    left.iter()
        .zip(right)
        .all(|(left_slot, right_slot)| match (left_slot, right_slot) {
            (GradSlot::Unused, GradSlot::Unused) => true,
            (GradSlot::Defined(left_tensor), GradSlot::Defined(right_tensor)) => {
                left_tensor.shape() == right_tensor.shape()
                    && left_tensor.bytes() == right_tensor.bytes()
            }
            _ => false,
        })
}

fn bitwise_equal(left: &[EncodedTensor], right: &[EncodedTensor]) -> bool {
    if left.len() != right.len() {
        return false;
    }

    left.iter().zip(right).all(|(left_tensor, right_tensor)| {
        left_tensor.shape() == right_tensor.shape() && left_tensor.bytes() == right_tensor.bytes()
    })
}
