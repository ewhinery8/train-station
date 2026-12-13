//! Checked output checkout and 75/76 schedule binding for private adjoints.

#[cfg(test)]
use std::cell::Cell;

use crate::dtype::{CatalogDtypeId, Dtype, Element};
use crate::error::{ErrorKind, TensorError};
use crate::execution::{ReadyValue, Value};
use crate::kernel::{
    CostInput, FallbackReason, ForcedSchedule, KernelConfiguration, KernelIdentity, SelectedPath,
    bind_configuration, estimate_cost,
};
use crate::layout::Layout;
use crate::memory::{Allocation, AllocationRequest};
use crate::runtime::{AdmissionPriority, AdmissionRequest, Runtime, TeamGrant};
use crate::tensor::Tensor;

/// One admitted disjoint-row adjoint with its declared work model.
pub(crate) struct RowWork<'a> {
    pub runtime: &'a Runtime,
    pub jobs: usize,
    pub elements: usize,
    pub bytes: u64,
    pub flops_per_element: u64,
    pub kernel_name: &'static str,
}

/// Use the existing admission/binding owner for a scalar adjoint row partition.
pub(crate) fn for_rows(work: RowWork<'_>, body: impl Fn(usize) + Sync) -> Result<(), TensorError> {
    if work.jobs == 0 {
        return Ok(());
    }

    let runtime = work.runtime;
    let worker_limit = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        .min(work.jobs)
        .min(u32::MAX as usize)
        .max(1) as u32;

    let candidates = crate::kernel::elementwise_candidates(crate::kernel::ElementwiseSpec {
        isa: crate::kernel::IsaLane::Scalar,
        span: crate::kernel::LiveSpan::Packed,
        numel: work.elements,
        worker_limit,
        flops_per_element: work.flops_per_element,
        logical_bytes: work.bytes,
        issued_bytes: work.bytes,
        cache_bytes: work.bytes,
        dtype_bytes: 4,
        proposal: crate::kernel::Proposal::SEED,
    });
    let panic_after_admit = take_adjoint_panic();

    bind_and_run(
        ScheduleBind {
            runtime,
            preferred: prefer_schedule(candidates.as_slice()),
            candidates: candidates.as_slice(),
            forced: elementwise_force(runtime),
            kernel_name: work.kernel_name,
            kernel_version: "1.0.0",
        },
        |grant, configuration| {
            let workers = configuration.workers().max(1) as usize;
            grant.run(|rank| {
                assert!(
                    !panic_after_admit || rank != 0,
                    "injected adjoint worker panic"
                );

                let (start, end) = crate::kernel::partition_contiguous(work.jobs, rank, workers);
                for row in start..end {
                    body(row);
                }
            })
        },
    )
}

/// Preferred schedule plus the candidates `bind_configuration` may select.
pub(crate) struct ScheduleBind<'a> {
    pub runtime: &'a Runtime,
    pub preferred: KernelConfiguration,
    pub candidates: &'a [KernelConfiguration],
    pub forced: Option<ForcedSchedule<'a>>,
    pub kernel_name: &'static str,
    pub kernel_version: &'static str,
}

/// Exclusive dense checkout. Bytes are uninitialized until the caller writes them.
pub(crate) struct CheckedDense {
    pub allocation: Allocation,
    pub layout: Layout,
    pub dtype: CatalogDtypeId,
}

/// Admit `preferred` (or the forced schedule), bind a complete team, then run `body`.
///
/// `body` finishes before this returns. The caller publishes only after that join.
pub(crate) fn bind_and_run(
    bind: ScheduleBind<'_>,
    body: impl FnOnce(&TeamGrant<'_>, KernelConfiguration) -> Result<(), TensorError>,
) -> Result<(), TensorError> {
    let requested = bind
        .forced
        .map(|forced| forced.workers)
        .unwrap_or(bind.preferred.workers())
        .max(1) as usize;
    let runtime = bind.runtime;

    runtime.cpu_executor().scoped_with(
        AdmissionRequest::new(
            runtime.cpu_client(),
            requested,
            AdmissionPriority::Production,
        ),
        |grant| {
            let (configuration, fallback) = bind_configuration(
                bind.preferred,
                bind.candidates,
                (grant.team_size(), bind.forced),
            )?;

            let workers = configuration.workers().max(1) as usize;
            let exact = grant.exact_team(grant.client(), workers)?;
            exact.bind(configuration.resources());

            body(&exact, configuration)?;
            record_path(PathRecord {
                runtime,
                bind: &bind,
                configuration,
                fallback,
            });

            Ok(())
        },
    )?
}

/// Lowest analytical cost, then the smaller team. Same key as catalog selection.
pub(crate) fn prefer_schedule(candidates: &[KernelConfiguration]) -> KernelConfiguration {
    candidates
        .iter()
        .copied()
        .filter(|configuration| !configuration.force_only())
        .filter(|configuration| {
            #[cfg(any(test, feature = "validation"))]
            if crate::kernel::elementwise_gate::skip(*configuration, candidates) {
                return false;
            }
            let _ = configuration;
            true
        })
        .min_by_key(|configuration| {
            let cost = schedule_cost(*configuration);
            (cost.ranking(), configuration.workers())
        })
        .expect("adjoint schedule set is nonempty")
}

/// Reduction-tree force. Other kernel schedules stay on their own op.
pub(crate) fn reduction_force(runtime: &Runtime) -> Option<ForcedSchedule<'_>> {
    named_force(runtime, |name| {
        matches!(
            name,
            "serial-reduction-tree" | "team2-reduction-tree" | "team4-reduction-tree"
        )
    })
}

/// Elementwise force for disjoint scatter. Reduction-tree names are not applied.
pub(crate) fn elementwise_force(runtime: &Runtime) -> Option<ForcedSchedule<'_>> {
    named_force(runtime, |name| {
        matches!(
            name,
            "serial-scalar-cleanup" | "team2-scalar-cleanup" | "team4-scalar-cleanup"
        )
    })
}

/// Pool checkout for a packed shape of the catalog dtype `dtype`; width, alignment
/// and stride come from that descriptor. No public uninitialized tensor.
///
/// # Errors
///
/// [`ErrorKind::Dtype`] if `dtype` is not in this runtime's catalog.
pub(crate) fn checkout_dense(
    runtime: &Runtime,
    shape: &[usize],
    dtype: CatalogDtypeId,
) -> Result<CheckedDense, TensorError> {
    let Some(descriptor) = runtime.dtype(dtype) else {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "adjoint dtype is not in the runtime catalog",
        ));
    };

    let Some(device) = runtime.cpu_device().copied() else {
        return Err(TensorError::new(
            ErrorKind::Device,
            "CPU device is not installed",
        ));
    };

    let layout = Layout::from_shape(shape, descriptor.element_stride())?;
    let bytes = layout.checkout_bytes(descriptor.width());

    let allocation = runtime.retry_storage(|| {
        runtime.pool().checkout(&AllocationRequest {
            kind: crate::runtime::MemoryKind::Host,
            bytes,
            alignment: crate::memory::payload_alignment(bytes, descriptor.alignment()),
            device,
        })
    })?;
    allocation.bind_layout(&layout, descriptor.width())?;

    Ok(CheckedDense {
        allocation,
        layout,
        dtype,
    })
}

/// [`checkout_dense`] for adjoint engines whose bodies are F32 only. A tracked
/// value of any other dtype fails closed here instead of being walked as F32.
///
/// # Errors
///
/// [`ErrorKind::Dtype`] unless `dtype` is the installed F32 dtype.
pub(crate) fn checkout_f32(
    runtime: &Runtime,
    shape: &[usize],
    dtype: CatalogDtypeId,
) -> Result<CheckedDense, TensorError> {
    checkout_for::<f32>(runtime, shape, dtype)
}

/// [`checkout_dense`] for an adjoint engine whose body computes in `E`: any other dtype
/// fails closed instead of being walked as `E`.
///
/// # Errors
///
/// [`ErrorKind::Dtype`] unless `dtype` is the installed dtype of `E`.
pub(crate) fn checkout_for<E: Element>(
    runtime: &Runtime,
    shape: &[usize],
    dtype: CatalogDtypeId,
) -> Result<CheckedDense, TensorError> {
    if runtime.dtype(dtype).map(Dtype::identity) != Some(E::descriptor().identity()) {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "this adjoint does not support the tensor dtype",
        ));
    }

    checkout_dense(runtime, shape, dtype)
}

/// Set every logical f32 to `+0` before any worker runs.
pub(crate) fn zero_f32(pointer: *mut f32, count: usize) {
    zero_dense(pointer, count);
}

/// Set `count` floating elements of any width to `+0` (all-zero bits) before any worker runs.
pub(crate) fn zero_dense<T: Copy>(pointer: *mut T, count: usize) {
    if count == 0 {
        return;
    }
    // SAFETY: exclusive checkout covers `count` elements of `T`; the caller joins before reuse.
    unsafe { std::ptr::write_bytes(pointer, 0, count) }
}

/// Publish a fully initialized checkout. Call only after workers have joined.
pub(crate) fn publish_checked(runtime: &Runtime, checked: CheckedDense) -> Tensor {
    let CheckedDense {
        allocation,
        layout,
        dtype,
    } = checked;
    let device = allocation.device();

    Tensor::from_value(Value::ready(ReadyValue {
        runtime: Runtime::clone(runtime),
        dtype,
        layout,
        device,
        lease: allocation.into_lease(),
    }))
}

fn named_force(runtime: &Runtime, accept: impl Fn(&str) -> bool) -> Option<ForcedSchedule<'_>> {
    match runtime.dispatch_mode() {
        crate::kernel::DispatchMode::Force {
            configuration: Some(name),
            workers: Some(workers),
            configuration_version,
            ..
        } if accept(name) => Some(ForcedSchedule {
            name,
            workers: *workers,
            version: configuration_version.as_deref(),
        }),
        _ => None,
    }
}

fn schedule_cost(configuration: KernelConfiguration) -> crate::kernel::CostEstimate {
    let bandwidth = configuration.traversal().elementwise_bandwidth();
    estimate_cost(CostInput::from_work(
        configuration.workers(),
        configuration.work(),
        bandwidth,
    ))
}

struct PathRecord<'a> {
    runtime: &'a Runtime,
    bind: &'a ScheduleBind<'a>,
    configuration: KernelConfiguration,
    fallback: FallbackReason,
}

fn record_path(record: PathRecord<'_>) {
    let PathRecord {
        runtime,
        bind,
        configuration,
        fallback,
    } = record;

    runtime.record_selected_path(|| {
        SelectedPath::capture(
            KernelIdentity {
                name: bind.kernel_name,
                version: bind.kernel_version,
            },
            configuration,
            (
                configuration.workers(),
                schedule_cost(configuration),
                fallback,
            ),
        )
    });
}

#[cfg(test)]
thread_local! {
    static ADJOINT_PANIC: Cell<bool> = const { Cell::new(false) };
}

/// Next adjoint team on this owner panics inside the worker, after admission.
#[cfg(test)]
pub(crate) fn arm_adjoint_worker_panic() {
    ADJOINT_PANIC.with(|cell| cell.set(true));
}

/// Owner thread reads the flag and passes the bool into the worker closure.
pub(crate) fn take_adjoint_panic() -> bool {
    #[cfg(test)]
    {
        ADJOINT_PANIC.with(|cell| cell.replace(false))
    }

    #[cfg(not(test))]
    {
        false
    }
}
