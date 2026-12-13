//! The runtime a timed worker request runs on.
//!
//! The tuning mode is the one thing a paired comparison needs to vary inside the same
//! binary: `TRAIN_STATION_TUNING=disabled` is the immediate-incumbent control,
//! `explicit` allows only preparation, and unset or `automatic` is the shipped default.
//! An unrecognised value is a setup error rather than a silent default, so a typo can
//! never turn a control arm into the tuned arm.

use train_station::Runtime;
use train_station::runtime::{CpuExecutionOptions, TuningMode, TuningPolicy};

use super::granted_workers;
use crate::contract::operation_error;
use crate::worker::ForcePath;
use crate::worker::experiment_controls::Control;
use crate::{ValidationError, ValidationErrorKind};

/// Environment variable naming the tuning mode of every timed runtime in this process.
pub const TUNING_ENVIRONMENT: &str = "TRAIN_STATION_TUNING";

/// The policy a timed runtime is built with.
fn tuning_policy() -> Result<TuningPolicy, ValidationError> {
    let mode = match std::env::var(TUNING_ENVIRONMENT).as_deref() {
        Err(_) | Ok("automatic") => TuningMode::Automatic,
        Ok("disabled") => TuningMode::Disabled,
        Ok("explicit") => TuningMode::Explicit,
        Ok(_) => {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "TRAIN_STATION_TUNING must be disabled, explicit or automatic",
            ));
        }
    };

    Ok(TuningPolicy::new().with_mode(mode))
}

#[cfg(test)]
pub(super) fn runtime_for(workers: u32) -> Result<Runtime, ValidationError> {
    runtime_for_force(workers, None)
}

#[cfg(test)]
pub(super) fn runtime_for_force(
    workers: u32,
    force: Option<&ForcePath>,
) -> Result<Runtime, ValidationError> {
    runtime_for_providers(workers, (false, None, None), force)
}

pub(super) fn runtime_for_providers(
    workers: u32,
    providers: (
        bool,
        Option<crate::developer::optimizer::Optimizer>,
        Option<u32>,
    ),
    force: Option<&ForcePath>,
) -> Result<Runtime, ValidationError> {
    runtime_for_configuration(
        (
            workers,
            train_station::runtime::CpuThreading::HelpersAllowed,
            None,
        ),
        providers,
        force,
    )
}

pub(super) fn runtime_for_request(
    request: &crate::worker::CaseRequest,
    providers: (
        bool,
        Option<crate::developer::optimizer::Optimizer>,
        Option<u32>,
    ),
) -> Result<Runtime, ValidationError> {
    let ticket = request
        .timing()
        .ok_or_else(|| ValidationError::setup("lifecycle ticket missing"))?;

    let threading = if super::stages::StageSet::is_envelope(request.fixture()) {
        super::stages::permission_from_header(request.fixture())?
    } else {
        train_station::runtime::CpuThreading::HelpersAllowed
    };

    let providers = (
        providers.0
            || crate::developer::fusion::request(request.operation_name(), request.attributes()),
        providers
            .1
            .or_else(|| {
                crate::developer::optimizer::request(request.operation_name(), request.attributes())
                    .map(|request| request.0)
            })
            .or_else(|| {
                crate::developer::optimizer::frozen_provider(
                    request.operation_name(),
                    request.attributes(),
                )
            }),
        providers
            .2
            .or_else(|| {
                crate::developer::fusion::compiled_request(
                    request.operation_name(),
                    request.attributes(),
                )
                .map(|(_, path)| path)
            })
            .or_else(|| crate::developer::cuda::request(request))
            .or_else(|| {
                crate::developer::device::request(request.operation_name(), request.attributes())
                    .then_some(crate::developer::device::PATH)
            }),
    );

    let force = request.force_path();
    let memory = rotating_policy(request)?;
    if memory.is_some() && std::env::var_os("TRAIN_STATION_MEMORY_POLICY").is_some() {
        return Err(ValidationError::setup(
            "rotating slots require their immutable memory budget without an environment override",
        ));
    }

    let runtime = runtime_for_configuration(
        (ticket.workers(), threading, fusion_policy(request)?),
        providers,
        force,
    )?;

    if let Some(policy) = memory {
        runtime.set_memory_policy(policy);
    }

    Ok(runtime)
}

fn rotating_policy(
    request: &crate::worker::CaseRequest,
) -> Result<Option<train_station::memory::MemoryPolicy>, ValidationError> {
    if request.operation_name() != "graph_probe"
        || request.attributes().get(..4) != Some(32u32.to_le_bytes().as_slice())
    {
        return Ok(None);
    }

    let words = crate::contract::GraphWords::decode(request.attributes())?;
    if words.len() != 7 || words.get(1)? != 1 || words.get(6)? != 1 << 30 {
        return Err(ValidationError::setup(
            "invalid immutable rotating-slot memory budget",
        ));
    }

    train_station::memory::MemoryPolicy::bounded(words.get(6)? as usize, 64 << 20)
        .map(Some)
        .map_err(operation_error)
}

/// The optional fourth scalar-chain word records automatic fusion policy in the immutable request.
/// Both reference frontends still execute the identical public Add/Mul sequence.
pub(crate) fn fusion_policy(
    request: &crate::worker::CaseRequest,
) -> Result<Option<bool>, ValidationError> {
    if request.operation_name() != "graph_probe"
        || request.attributes().get(..4) != Some(24u32.to_le_bytes().as_slice())
    {
        return Ok(None);
    }

    let words = crate::contract::GraphWords::decode(request.attributes())?;
    if words.len() == 3 {
        return Ok(None);
    }

    if words.len() != 4 || words.get(1)? != 1 || words.get(3)? > 1 {
        return Err(ValidationError::setup(
            "invalid immutable scalar-chain fusion policy",
        ));
    }

    Ok(Some(words.get(3)? != 0))
}

fn runtime_for_configuration(
    (workers, threading, fusion): (u32, train_station::runtime::CpuThreading, Option<bool>),
    providers: (
        bool,
        Option<crate::developer::optimizer::Optimizer>,
        Option<u32>,
    ),
    force: Option<&crate::worker::ForcePath>,
) -> Result<Runtime, ValidationError> {
    let control = Control::parse(force)?;
    let mut options = CpuExecutionOptions::new().with_threading(threading);
    if workers != 0 {
        options = options.with_max_workers(granted_workers(workers));
    }

    if let Some(control) = control {
        options = control.options(options);
    }

    if let Some(Control::Ceiling(Some(ceiling))) = control
        && ceiling > granted_workers(0)
    {
        return Err(ValidationError::setup(format!(
            "exact experimental ceiling {ceiling} exceeds admitted CPU allocation {}",
            granted_workers(0)
        )));
    }

    let executor = if control == Some(Control::CacheDetect(true)) {
        Some(std::sync::Arc::new(
            train_station::runtime::CpuExecutor::with_cpuid_caches(options.clone())
                .map_err(operation_error)?,
        ))
    } else if matches!(
        control,
        Some(Control::Spin(_) | Control::Ceiling(_) | Control::Placement(_))
    ) {
        Some(std::sync::Arc::new(
            train_station::runtime::CpuExecutor::try_new(options.clone())
                .map_err(operation_error)?,
        ))
    } else {
        None
    };

    let policy = std::env::var("TRAIN_STATION_MEMORY_POLICY").ok();
    if matches!(control, Some(Control::CacheCap(_))) && policy.is_some() {
        return Err(ValidationError::setup(
            "immutable cache-cap experiment refuses an environment memory-policy override",
        ));
    }

    // Both X05 arms admit the same tiny records and forbid online replay. The
    // correctness fixtures retain analytical schedules, never measured winners.
    let tuning = if matches!(control, Some(Control::Tuning(_))) {
        TuningPolicy::new()
            .with_mode(TuningMode::Explicit)
            .with_gate_issued_bytes(1)
            .with_gate_flops(1)
    } else {
        tuning_policy()?
    };

    let builder = Runtime::builder()
        .cpu_execution(options)
        .fusion(fusion.unwrap_or(true))
        .tuning(tuning)
        .install(train_station::BuiltinCpuProvider)
        .map_err(operation_error)?;

    let builder = if let Some(executor) = executor {
        builder.cpu_executor(executor)
    } else {
        builder
    };

    let builder = if control == Some(Control::Linear(true)) {
        builder
            .install(crate::experiment::linear::Provider)
            .map_err(operation_error)?
    } else {
        builder
    };

    let builder = if control == Some(Control::Streaming(true)) {
        builder
            .install(crate::experiment::stores::Provider)
            .map_err(operation_error)?
    } else {
        builder
    };

    let builder = if providers.0 {
        builder
            .install(crate::developer::fusion::ExampleProvider)
            .map_err(operation_error)?
    } else {
        builder
    };

    let builder = if let Some(optimizer) = providers.1 {
        builder
            .install(crate::developer::optimizer::OptimizerProvider(optimizer))
            .map_err(operation_error)?
    } else {
        builder
    };

    let cuda = providers.2.is_some_and(|path| {
        matches!(
            path,
            crate::developer::cuda::PATH_SCALAR
                | crate::developer::cuda::PATH_VECTOR
                | crate::developer::cuda::PATH_UPLOAD
                | crate::developer::cuda::PATH_DOWNLOAD
        )
    });

    let builder = if let Some(path) = providers.2 {
        if cuda {
            crate::developer::cuda::builder(builder, path).map_err(operation_error)?
        } else if path == crate::developer::device::PATH {
            crate::developer::device::builder(builder).map_err(operation_error)?
        } else {
            crate::developer::fusion::compiled_builder(builder, path).map_err(operation_error)?
        }
    } else {
        builder
    };

    let builder = match force.filter(|_| control.is_none() && !cuda) {
        Some(path) => {
            let builder = builder.cpu_features(train_station::runtime::CpuFeatures::ALL);
            if let (Some(configuration), Some(workers)) = (path.configuration(), path.workers()) {
                builder.dispatch_mode(train_station::kernel::DispatchMode::force_schedule(
                    (path.name(), path.version()),
                    (configuration, workers),
                ))
            } else {
                builder.dispatch_mode(train_station::kernel::DispatchMode::force(
                    path.name(),
                    path.version(),
                ))
            }
        }
        None => builder,
    };

    let builder = if let Some(policy) = &policy {
        crate::benchmark::memory::configure_runtime(builder, policy)?
    } else {
        builder
    };

    let runtime = builder.build().map_err(operation_error)?;
    if let Some(control) = control {
        control.apply_memory(&runtime)?;
    }
    if let Some(policy) = &policy {
        crate::benchmark::memory::apply_policy(&runtime, policy);
    }

    Ok(runtime)
}

pub(super) fn memory_scope<T>(
    runtime: &Runtime,
    body: impl FnOnce() -> Result<T, ValidationError>,
) -> Result<T, ValidationError> {
    if matches!(
        std::env::var("TRAIN_STATION_MEMORY_POLICY").as_deref(),
        Ok("whole" | "upstream")
    ) {
        runtime.without_planned_scratch(body)
    } else {
        body()
    }
}

#[cfg(test)]
mod tests;
