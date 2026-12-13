//! Persistent CPU workers, bounded admission, and scoped numeric jobs.

pub use self::team::{ScopedNumeric, TeamGrant};
pub(crate) use crate::runtime::admission::in_cpu_worker;
pub use crate::runtime::admission::{AdmissionPriority, AdmissionRequest, ClientId};

use std::cell::Cell;
use std::fmt::{self, Debug, Formatter};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread::ThreadId;

use self::acquire::{GrantTls, acquire, current_grant};
use self::state::ExecutorState;
use self::workers::{DormantSpec, WorkerSet};
use crate::error::{ErrorKind, TensorError};
use crate::runtime::{
    admission::caller_share::end_caller_use,
    admission::{
        ADMISSION_ACTIVE, ADMISSION_CALLERS, ADMISSION_CAP, ADMISSION_RESERVED, current_worker,
        init_process_cap, release_active, reserve_exclusive,
    },
    hardware::{
        AffinityPolicy, CpuExecutionOptions, HardwareProfile, HardwareSnapshot, PinningSupport,
        PlacementClass,
    },
};

thread_local! {
    pub(in crate::runtime) static CURRENT_GRANT: Cell<*const ExecutionGrant> = const { Cell::new(ptr::null()) };
}

pub(in crate::runtime) struct IssuedGrant {
    pub team: usize,
    pub active: usize,
    pub client: ClientId,
    pub workers: WorkerSet,
    pub occupying: bool,
    pub leased: bool,
}

fn stale_client_registration() -> TensorError {
    TensorError::catalog("CPU client registration is stale or belongs to another executor")
}

#[cfg(not(feature = "parallel"))]
fn library_helpers_missing() -> TensorError {
    TensorError::catalog("library helpers are not included in this build")
}

fn team_exceeds_granted_workers() -> TensorError {
    TensorError::catalog("bound CPU team exceeds the granted workers")
}

/// Shared, sendable handle to a pool of persistent CPU worker threads with bounded admission.
///
/// The executor owns the workers, client slots, hardware topology and worker budget. Helper
/// threads use an 8 MiB stack.
///
/// `fork(2)` the process before the first use of library helpers. A child forked after
/// helpers have started inherits the executor state without the helper threads, and
/// submitting a team can then wait forever; use
/// [`CpuThreading::CallerOnly`](crate::runtime::CpuThreading::CallerOnly) in such a child.
pub struct CpuExecutor {
    inner: Arc<ExecutorState>,
}

impl CpuExecutor {
    /// Creates an executor that shares the process-wide worker budget.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] for an invalid CPU subset, unavailable required
    /// pinning, when 256 executors are already live in this process, or when
    /// process-local executor instance identities are exhausted.
    pub fn try_new(options: CpuExecutionOptions) -> Result<Self, TensorError> {
        Self::construct(options, false)
    }

    /// Creates an executor with capacity reserved for it alone; it never oversubscribes.
    ///
    /// The reservation lasts until this executor is dropped. Other live executors, including
    /// retained process-default handles, can leave too little capacity. Dropping the last
    /// handle releases its workers and reservation before returning.
    ///
    /// # Errors
    ///
    /// As [`CpuExecutor::try_new`], and [`ErrorKind::Catalog`] if the reservation exceeds the
    /// free capacity.
    pub fn isolated(options: CpuExecutionOptions) -> Result<Self, TensorError> {
        Self::construct(options, true)
    }

    /// Returns the process-default executor shared by all overlapping runtimes and handles.
    ///
    /// The process holds only a weak reference. Dropping the last owner joins its workers and
    /// releases their reservation, and a later call creates a fresh executor. Keep the
    /// returned handle to reuse workers across sequential runtimes.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] when 256 executors are already live in this process
    /// or process-local executor instance identities are exhausted.
    pub fn process_default() -> Result<Arc<Self>, TensorError> {
        default::process_default()
    }

    fn dormant_shared() -> Result<Self, TensorError> {
        init_process_cap();
        let profile = HardwareProfile::process();
        let want = profile
            .preferred_workers(CpuExecutionOptions::DEFAULT.placement())
            .max(1) as usize;

        Ok(Self {
            inner: ExecutorState::dormant(DormantSpec {
                options: CpuExecutionOptions::DEFAULT,
                profile,
                slots: want.max(HardwareProfile::slot_ceiling()),
                cap: want,
                persistent: 0,
            })?,
        })
    }

    /// Uses validation-only native CPUID cache capacities in this dedicated executor.
    #[cfg(feature = "validation")]
    #[doc(hidden)]
    pub fn with_cpuid_caches(options: CpuExecutionOptions) -> Result<Self, TensorError> {
        Self::construct_profile(options, false, HardwareProfile::detect_cpuid_caches()?)
    }

    fn construct(options: CpuExecutionOptions, exclusive: bool) -> Result<Self, TensorError> {
        Self::construct_profile(options, exclusive, HardwareProfile::process())
    }

    fn construct_profile(
        options: CpuExecutionOptions,
        exclusive: bool,
        mut profile: HardwareProfile,
    ) -> Result<Self, TensorError> {
        init_process_cap();
        if let Some(cpus) = options.allowed_cpus() {
            profile = profile.restrict(cpus)?;
        }

        if options.affinity() == AffinityPolicy::Required
            && profile.pinning() != PinningSupport::HardAffinity
        {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "required CPU pinning is unavailable on this platform",
            ));
        }

        let want = options
            .max_workers()
            .unwrap_or(profile.preferred_workers(options.placement())) as usize;
        let want = want.max(1);

        let slots = if options.max_workers().is_some() {
            want
        } else {
            want.max(HardwareProfile::slot_ceiling())
        };

        let persistent = if exclusive {
            reserve_exclusive(want)?
        } else {
            0
        };

        Ok(Self {
            inner: ExecutorState::dormant(DormantSpec {
                options,
                profile,
                slots,
                cap: want,
                persistent,
            })?,
        })
    }

    /// Whether a production admission is waiting for capacity.
    #[inline]
    pub fn production_waiting(&self) -> bool {
        self.inner.admission.production_waiting()
    }

    /// Owned snapshot of the current hardware profile.
    #[inline]
    pub fn hardware(&self) -> HardwareSnapshot {
        self.inner.load_profile()
    }

    /// The options this executor was built with.
    #[inline]
    pub fn options(&self) -> &CpuExecutionOptions {
        &self.inner.options
    }

    /// Workers this executor may run at once, including the calling thread.
    #[inline]
    pub fn worker_capacity(&self) -> usize {
        self.inner.local_cap.load(Ordering::Acquire)
    }

    /// Number of worker threads that have started.
    #[inline]
    pub fn started_worker_count(&self) -> usize {
        self.inner.live_count()
    }

    /// Counter that increases on each topology refresh.
    #[inline]
    pub fn topology_epoch(&self) -> u64 {
        self.inner.epoch.load(Ordering::Acquire)
    }

    /// CPU capacity shared by every executor in the process.
    #[inline]
    pub fn process_capacity() -> usize {
        ADMISSION_CAP.load(Ordering::Acquire)
    }

    /// Process capacity reserved by persistent executors and clients.
    #[inline]
    pub fn process_reserved() -> usize {
        ADMISSION_RESERVED.load(Ordering::Acquire)
    }

    /// Process capacity held by running grants.
    #[inline]
    pub fn process_active() -> usize {
        ADMISSION_ACTIVE.load(Ordering::Acquire)
    }

    /// Callers currently admitted in the process.
    #[inline]
    pub fn process_callers() -> usize {
        ADMISSION_CALLERS.load(Ordering::Acquire)
    }

    /// Address of the worker table, stable while the executor lives; an identity token, not for
    /// dereferencing.
    #[inline]
    pub fn task_storage(&self) -> *const () {
        self.inner.workers.as_ptr().cast()
    }

    /// Thread ids of the worker threads that have started.
    pub fn worker_thread_ids(&self) -> Vec<ThreadId> {
        self.inner.started_ids()
    }

    /// Placement class of worker `index`, when that worker exists.
    pub fn worker_placement(&self, index: usize) -> Option<PlacementClass> {
        self.inner
            .workers
            .get(index)
            .map(|worker| worker.placement_class())
    }

    pub(crate) fn preferred_numa(
        &self,
        client: ClientId,
        profile: &HardwareProfile,
    ) -> Option<u32> {
        let restricted = self.inner.admission.cpu_restricted(client);
        let mask = restricted.then(|| self.inner.admission.cpu_mask(client));

        profile.cores().iter().find_map(|core| {
            if mask
                .as_ref()
                .is_none_or(|mask| mask.contains(core.logical()))
            {
                core.numa()
            } else {
                None
            }
        })
    }

    /// Changes the executor's worker capacity, clamped to between one and the executor's
    /// number of worker slots.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] when called inside an active CPU execution scope or a worker
    /// thread, where it would wait on resources held by the caller.
    pub fn set_capacity(&self, workers: usize) -> Result<(), TensorError> {
        Self::check_reconfiguration()?;
        self.inner.set_capacity(workers)
    }

    /// Re-detects the process hardware profile and refreshes this executor with it.
    ///
    /// New executors reuse the refreshed profile; snapshots already taken stay valid.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] when called inside an active CPU execution scope or a worker
    /// thread.
    pub fn refresh_topology(&self) -> Result<(), TensorError> {
        Self::check_reconfiguration()?;
        self.inner.refresh_topology()
    }

    fn check_reconfiguration() -> Result<(), TensorError> {
        if current_grant().is_some() || in_cpu_worker() {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "CPU resources cannot be reconfigured inside an active execution scope",
            ));
        }
        Ok(())
    }

    /// Runs `body` with a team of up to `requested` workers (counting the caller), admitted
    /// for the home client at production priority.
    ///
    /// # Errors
    ///
    /// See [`Self::scoped_with`].
    pub fn scoped<R>(
        &self,
        requested: usize,
        body: impl FnOnce(&TeamGrant<'_>) -> R,
    ) -> Result<R, TensorError> {
        self.scoped_with(
            AdmissionRequest::new(ClientId::HOME, requested, AdmissionPriority::Production),
            body,
        )
    }

    /// Runs `body` with a team admitted for `request`; nested calls reuse the enclosing grant.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::Catalog`] if the request's client registration is stale or belongs to
    ///   another executor, or if nested work targets another executor or has a placement that
    ///   conflicts with the enclosing grant.
    /// - [`ErrorKind::Execution`] if CPU execution is unavailable because this thread's
    ///   admission state has already been destroyed (thread teardown).
    pub fn scoped_with<R>(
        &self,
        request: AdmissionRequest,
        body: impl FnOnce(&TeamGrant<'_>) -> R,
    ) -> Result<R, TensorError> {
        let slot = self.inner.admission.slot(request.client());
        if slot.is_none() {
            return Err(stale_client_registration());
        }

        if let Some(existing) = current_grant() {
            if !ptr::eq(existing.executor(), Arc::as_ptr(&self.inner)) {
                return Err(TensorError::new(
                    ErrorKind::Catalog,
                    "nested CPU work cannot wait on another executor",
                ));
            }

            let grant = self.nested_subgrant(existing, request)?;
            return Ok(body(&grant));
        }

        if in_cpu_worker() {
            return self.inline_worker(request, body);
        }

        let grant = acquire(&self.inner, request, slot)?;
        let _tls = GrantTls::enter(&grant);
        Ok(body(&TeamGrant::full(&grant)))
    }

    fn inline_worker<R>(
        &self,
        request: AdmissionRequest,
        body: impl FnOnce(&TeamGrant<'_>) -> R,
    ) -> Result<R, TensorError> {
        if !self.worker_matches() || !self.placement_allows(request) {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "nested CPU placement is incompatible with the parent grant",
            ));
        }

        if !self.inner.admission.try_retain(request.client()) {
            return Err(stale_client_registration());
        }

        let grant = ExecutionGrant::inline_nested(&self.inner, request.client());
        Ok(body(&TeamGrant::full(&grant)))
    }

    fn worker_matches(&self) -> bool {
        current_worker().is_some_and(|(state, _)| state == Arc::as_ptr(&self.inner).cast())
    }

    fn nested_subgrant<'a>(
        &self,
        parent: &'a ExecutionGrant,
        request: AdmissionRequest,
    ) -> Result<TeamGrant<'a>, TensorError> {
        let client = request.client();
        if parent.busy().get() {
            if !self.inner.admission.try_retain(client) {
                return Err(stale_client_registration());
            }

            return match TeamGrant::full(parent).exact_team(client, 1) {
                Ok(mut grant) => {
                    grant.mark_leased();
                    Ok(grant)
                }
                Err(error) => {
                    self.inner.admission.release_lease(client);
                    Err(error)
                }
            };
        }

        let limit = self.inner.admission.client_workers(client);
        if limit == 0 || !self.inner.admission.try_retain(client) {
            return Err(stale_client_registration());
        }

        let want = request.requested().max(1);
        let team = parent.team_size().min(limit).min(want).max(1);

        match TeamGrant::full(parent).exact_team(client, team) {
            Ok(mut grant) => {
                grant.mark_leased();
                Ok(grant)
            }
            Err(error) => {
                self.inner.admission.release_lease(client);
                Err(error)
            }
        }
    }

    fn placement_allows(&self, request: AdmissionRequest) -> bool {
        inline_placement(&self.inner, request)
    }
}

impl Debug for CpuExecutor {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CpuExecutor")
            .field("worker_capacity", &self.worker_capacity())
            .field("started_workers", &self.started_worker_count())
            .field("epoch", &self.topology_epoch())
            .finish_non_exhaustive()
    }
}

impl Drop for CpuExecutor {
    fn drop(&mut self) {
        // The state stays shared-borrowed until every worker and admission
        // reader has left. Its own destructor may then borrow it exclusively.
        crate::runtime::admission::unregister_admission(ptr::from_ref(&self.inner.admission));
        self.inner.stop_workers();
    }
}

mod acquire;
mod client_constraints;
mod clients;
mod default;
mod grant;
mod lifecycle;
pub(in crate::runtime) mod state;
mod team;
#[cfg(test)]
mod tests;
pub(in crate::runtime) mod worker;
mod worker_loop;
pub(in crate::runtime) mod workers;

pub use grant::ExecutionGrant;
pub(in crate::runtime) use grant::GrantRun;
pub(in crate::runtime) use grant::{inline_placement, slot_placement, subset_fits};
