//! Immutable validation controls, consumed before ordinary kernel dispatch.

use std::cell::Cell;

use train_station::Runtime;
use train_station::memory::MemoryPolicy;
use train_station::runtime::{AffinityPolicy, CpuExecutionOptions};

use crate::ValidationError;
use crate::worker::{CaseRequest, ForcePath};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Control {
    Shell(bool),
    Memo(bool),
    Spin(u16),
    Backward(bool),
    Linear(bool),
    ConvPacking(bool),
    Tuning(bool),
    TeamGate(Option<usize>),
    CacheCap(Option<usize>),
    Ceiling(Option<u32>),
    Placement(Option<AffinityPolicy>),
    Destination(bool),
    Epilogue(bool),
    Streaming(bool),
    Step(bool),
    NativePacking(bool),
    CacheDetect(bool),
}

thread_local! {
    static HANDOFF_MEMORY_POLICY: Cell<Option<MemoryPolicy>> = const { Cell::new(None) };
}

pub(crate) fn handoff_memory_policy() -> Option<MemoryPolicy> {
    HANDOFF_MEMORY_POLICY.with(Cell::get)
}

fn with_handoff_memory<T>(policy: Option<MemoryPolicy>, body: impl FnOnce() -> T) -> T {
    struct Restore(Option<MemoryPolicy>);
    impl Drop for Restore {
        fn drop(&mut self) {
            HANDOFF_MEMORY_POLICY.with(|policy| policy.set(self.0));
        }
    }
    let _restore = Restore(HANDOFF_MEMORY_POLICY.with(|current| current.replace(policy)));
    body()
}

impl Control {
    pub(crate) fn parse(force: Option<&ForcePath>) -> Result<Option<Self>, ValidationError> {
        let Some(force) = force.filter(|force| force.name().starts_with("arm-")) else {
            return Ok(None);
        };

        if force.version() != "1.0.0"
            || force.configuration().is_some()
            || force.workers().is_some()
        {
            return Err(ValidationError::setup(
                "experiment control requires its exact unscheduled identity",
            ));
        }

        let control = match force.name() {
            "arm-shell-on" => Self::Shell(true),
            "arm-shell-off" => Self::Shell(false),
            "arm-memo-on" => Self::Memo(true),
            "arm-memo-off" => Self::Memo(false),
            "arm-spin-0" => Self::Spin(0),
            "arm-spin-64" => Self::Spin(64),
            "arm-spin-256" => Self::Spin(256),
            "arm-spin-1024" => Self::Spin(1024),
            "arm-backward-indexed" => Self::Backward(true),
            "arm-backward-control" => Self::Backward(false),
            "arm-linear-flat" => Self::Linear(true),
            "arm-linear-control" => Self::Linear(false),
            "arm-conv-pack-run" => Self::ConvPacking(true),
            "arm-conv-pack-control" => Self::ConvPacking(false),
            "arm-tuning-existing" => Self::Tuning(true),
            "arm-tuning-control" => Self::Tuning(false),
            "arm-team-gate-8192" => Self::TeamGate(Some(8192)),
            "arm-team-gate-16384" => Self::TeamGate(Some(16384)),
            "arm-team-gate-32768" => Self::TeamGate(Some(32768)),
            "arm-team-gate-65536" => Self::TeamGate(Some(65536)),
            "arm-team-gate-control" => Self::TeamGate(None),
            "arm-cache-64" => Self::CacheCap(Some(64 << 20)),
            "arm-cache-256" => Self::CacheCap(Some(256 << 20)),
            "arm-cache-512" => Self::CacheCap(Some(512 << 20)),
            "arm-cache-control" => Self::CacheCap(None),
            "arm-ceiling-8" => Self::Ceiling(Some(8)),
            "arm-ceiling-16" => Self::Ceiling(Some(16)),
            "arm-ceiling-32" => Self::Ceiling(Some(32)),
            "arm-ceiling-control" => Self::Ceiling(None),
            "arm-placement-unpinned" => Self::Placement(Some(AffinityPolicy::Unpinned)),
            "arm-placement-pinned" => Self::Placement(Some(AffinityPolicy::Required)),
            "arm-placement-control" => Self::Placement(None),
            "arm-destination-reuse" => Self::Destination(true),
            "arm-destination-control" => Self::Destination(false),
            "arm-epilogue-fused" => Self::Epilogue(true),
            "arm-epilogue-control" => Self::Epilogue(false),
            "arm-stream-store" => Self::Streaming(true),
            "arm-stream-control" => Self::Streaming(false),
            "arm-step-stages" => Self::Step(true),
            "arm-step-control" => Self::Step(false),
            "arm-native-pack" => Self::NativePacking(true),
            "arm-native-pack-control" => Self::NativePacking(false),
            "arm-cache-detect-cpuid" => Self::CacheDetect(true),
            "arm-cache-detect-control" => Self::CacheDetect(false),
            _ => {
                return Err(ValidationError::setup(
                    "unknown immutable experiment control",
                ));
            }
        };

        Ok(Some(control))
    }

    pub(crate) fn scope<T>(self, runtime: &Runtime, body: impl FnOnce() -> T) -> T {
        match self {
            Self::Shell(false) => runtime.without_shell_reuse(body),
            Self::Memo(false) => runtime.without_selection_memo(body),
            Self::Backward(true) => runtime.with_indexed_backward(body),
            Self::ConvPacking(enabled) => runtime.with_nchw_run_packing(enabled, body),
            Self::Tuning(true) => runtime.with_tracked_tuning_lookup(body),
            Self::TeamGate(Some(threshold)) => runtime.with_elementwise_gate(threshold, body),
            Self::NativePacking(true) => runtime.with_native_packing(body),
            Self::Linear(true) => crate::experiment::linear::with_flat(body),
            Self::Destination(true) => crate::experiment::destination::with_reuse(body),
            Self::Epilogue(true) => crate::experiment::epilogue::with_fusion(runtime, body),
            Self::Step(true) => crate::experiment::step::with_stages(body),
            Self::CacheCap(bytes) => with_handoff_memory(
                bytes.map(|bytes| {
                    MemoryPolicy::bounded(1 << 30, bytes)
                        .expect("closed immutable cache caps fit the backing limit")
                        .with_retention(train_station::memory::RetentionMode::Fixed)
                }),
                body,
            ),
            _ => body(),
        }
    }

    pub(crate) fn options(self, options: CpuExecutionOptions) -> CpuExecutionOptions {
        match self {
            Self::Spin(iterations) => options.with_spin_iterations(iterations),
            Self::Ceiling(Some(workers)) => {
                let workers = options
                    .max_workers()
                    .map_or(workers, |limit| workers.min(limit));
                options.with_max_workers(workers)
            }
            Self::Placement(Some(affinity)) => options.with_affinity(affinity),
            _ => options,
        }
    }

    pub(crate) fn apply_memory(self, runtime: &Runtime) -> Result<(), ValidationError> {
        if let Self::CacheCap(Some(bytes)) = self {
            let policy =
                MemoryPolicy::bounded(1 << 30, bytes).map_err(crate::contract::operation_error)?;
            runtime.set_memory_policy(policy);
            runtime.freeze_memory_retention();
        }
        Ok(())
    }
}

pub(crate) fn admits_reference_force(request: &CaseRequest) -> Result<bool, ValidationError> {
    Ok(request.force_path().is_none() || Control::parse(request.force_path())?.is_some())
}

pub(crate) fn request_scope<T>(
    request: &CaseRequest,
    runtime: &Runtime,
    body: impl FnOnce() -> Result<T, ValidationError>,
) -> Result<T, ValidationError> {
    match Control::parse(request.force_path())? {
        Some(control) => control.scope(runtime, body),
        None => body(),
    }
}

#[cfg(test)]
mod tests;
