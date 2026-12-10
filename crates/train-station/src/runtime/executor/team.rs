//! Lifetime-bound subteam capability over a live parent reservation.

use std::cell::Cell;
use std::marker::PhantomData;
use std::ptr;
use std::sync::atomic::Ordering;

use crate::NumaLocation;
use crate::error::{ErrorKind, TensorError};
use crate::kernel::ResourceRequirements;
use crate::runtime::admission::clients::ClientSlot;
use crate::runtime::admission::{
    AdmissionPriority, AdmissionRequest, ClientId, current_worker, in_cpu_worker,
};
#[cfg(feature = "parallel")]
use crate::runtime::executor::workers::RankPublish;
use crate::runtime::executor::workers::WorkerSet;
use crate::runtime::executor::{ExecutionGrant, GrantRun, slot_placement, subset_fits};
#[cfg(feature = "parallel")]
use crate::runtime::hardware::AffinityPolicy;

/// Audited numeric work transferred to a joined worker.
///
/// # Safety
///
/// Implementors promise every captured pointer or borrow remains valid until the
/// owner observes completion, outputs are exclusively owned for the job, and no
/// owner-local `Cell`, `Rc`, `Runtime`, or `Tensor` handle is moved. Prefer this
/// over capturing raw pointers in a [`TeamGrant::place_serial`] closure.
pub unsafe trait ScopedNumeric: Send {
    /// Sendable result transferred back after the joined numeric work completes.
    type Output: Send;
    /// Executes the audited job, returning its result or execution failure.
    fn run(self) -> Result<Self::Output, TensorError>;
}

/// Borrowed subset of a live [`ExecutionGrant`]. Cannot outlive the parent reservation.
///
/// Publication exclusion is the parent's `busy` cell. Drop releases an optional
/// nested client lease and never unoccupies parent workers.
///
/// ```compile_fail
/// use train_station::{CpuExecutionOptions, CpuExecutor};
/// let executor = CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).unwrap();
/// let child = executor.scoped(2, |parent| parent.exact_team(parent.client(), 2)).unwrap().unwrap();
/// child.run(|_| {});
/// ```
///
/// ```compile_fail
/// use train_station::{CpuExecutionOptions, CpuExecutor};
/// let executor = CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).unwrap();
/// executor.scoped(2, |parent| {
///     std::thread::scope(|scope| {
///         scope.spawn(|| parent.run(|_| {})); // owner-local publication cannot be shared
///     });
/// }).unwrap();
/// ```
///
/// ```compile_fail
/// use train_station::{CpuExecutionOptions, CpuExecutor};
/// use std::rc::Rc;
/// let executor = CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).unwrap();
/// executor.scoped(2, |parent| {
///     let child = parent.exact_team(parent.client(), 1).unwrap();
///     let _ = child.place_serial(|| Rc::new(42usize));
/// }).unwrap();
/// ```
///
/// ```compile_fail
/// use train_station::{CpuExecutionOptions, CpuExecutor};
/// use std::rc::Rc;
/// let executor = CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).unwrap();
/// let local = Rc::new(1usize);
/// executor.scoped(2, |parent| {
///     let child = parent.exact_team(parent.client(), 1).unwrap();
///     let _ = child.place_serial(move || *local);
/// }).unwrap();
/// ```
pub struct TeamGrant<'a> {
    root: &'a ExecutionGrant,
    team: usize,
    client: ClientId,
    workers: WorkerSet,
    publishes: bool,
    leased: bool,
    bound_workers: Cell<u32>,
    bound_scratch: Cell<u64>,
    bound_barrier: Cell<bool>,
    _not_send: PhantomData<*const ()>,
}

impl<'a> TeamGrant<'a> {
    /// Known NUMA group of the actual pinned team. Caller participation or an
    /// unverified pin remains unknown; a requested CPU alone is insufficient.
    pub(crate) fn numa_location(&self) -> NumaLocation {
        if !self.publishes {
            return NumaLocation::Unknown;
        }

        let state = self.root.executor();
        let profile = state.load_profile();
        let mut node = None;

        for index in self.workers.iter() {
            let worker = &state.workers[index];
            if !worker.pin_ok.load(Ordering::Acquire) {
                return NumaLocation::Unknown;
            }

            let cpu = worker.pin_cpu.load(Ordering::Acquire);
            let Some(numa) = profile
                .cores()
                .iter()
                .find(|core| core.logical() == cpu)
                .and_then(|core| core.numa())
            else {
                return NumaLocation::Unknown;
            };

            if node.is_some_and(|old| old != numa) {
                return NumaLocation::Mixed;
            }

            node = Some(numa);
        }

        node.map_or(NumaLocation::Unknown, NumaLocation::Node)
    }

    /// Full team view of a live root reservation.
    pub(super) fn full(root: &'a ExecutionGrant) -> Self {
        let publishes = root.occupying() && root.workers().count() == root.team_size();

        Self {
            root,
            team: root.team_size(),
            client: root.client(),
            workers: if publishes {
                root.workers()
            } else {
                WorkerSet::empty()
            },
            publishes,
            leased: false,
            bound_workers: Cell::new(0),
            bound_scratch: Cell::new(0),
            bound_barrier: Cell::new(false),
            _not_send: PhantomData,
        }
    }

    /// Nested client view that retains an invocation lease until drop.
    pub(super) fn mark_leased(&mut self) {
        self.leased = true;
    }

    #[inline]
    /// Number of workers in this borrowed team.
    pub const fn team_size(&self) -> usize {
        self.team
    }

    #[inline]
    /// Workers admitted by this team's live parent reservation.
    pub const fn admitted_workers(&self) -> usize {
        self.team
    }

    #[inline]
    /// Registered CPU client associated with this team.
    pub const fn client(&self) -> ClientId {
        self.client
    }

    /// Exact subset of this team. Borrows the same parent reservation and busy cell.
    #[inline]
    pub fn exact_team(
        &self,
        client: ClientId,
        requested: usize,
    ) -> Result<TeamGrant<'a>, TensorError> {
        let workers = self.exact_workers(client, requested)?;

        Ok(TeamGrant {
            root: self.root,
            team: requested,
            client,
            workers: workers.unwrap_or(WorkerSet::empty()),
            publishes: workers.is_some(),
            leased: false,
            bound_workers: Cell::new(0),
            bound_scratch: Cell::new(0),
            bound_barrier: Cell::new(false),
            _not_send: PhantomData,
        })
    }

    /// Checks an [`Self::exact_team`] request. `Some` is the worker subset the exact
    /// team publishes to; `None` is a team of one that runs on the calling thread.
    fn exact_workers(
        &self,
        client: ClientId,
        requested: usize,
    ) -> Result<Option<WorkerSet>, TensorError> {
        let state = self.root.executor();
        // One slot resolution serves the limit, helper and inline placement checks.
        let slot = state.admission.slot(client);
        let limit = slot.map_or(0, ClientSlot::workers);
        if limit == 0 {
            return Err(super::stale_client_registration());
        }

        if requested == 0 || requested > self.team {
            return Err(super::team_exceeds_granted_workers());
        }

        if requested > limit {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "bound CPU team exceeds the client limit",
            ));
        }

        let request = AdmissionRequest::new(client, requested, AdmissionPriority::Production);
        let caller_only = !slot.is_some_and(ClientSlot::permits_helpers);

        if caller_only || !self.publishes {
            if requested != 1 {
                return Err(super::team_exceeds_granted_workers());
            }

            if !slot_placement(state, request, slot) {
                return Err(TensorError::new(
                    ErrorKind::Catalog,
                    if caller_only {
                        "required CPU placement is incompatible with the calling thread"
                    } else {
                        "bound CPU team does not fit placement"
                    },
                ));
            }

            return Ok(None);
        }

        let subset = self.workers.prefix(requested);
        if subset.count() != requested {
            return Err(super::team_exceeds_granted_workers());
        }

        if !subset_fits(state, request, subset) {
            return Err(TensorError::new(
                ErrorKind::Catalog,
                "bound CPU team does not fit placement",
            ));
        }

        Ok(Some(subset))
    }

    /// True when serial numeric work must run on this team's occupied worker.
    #[inline]
    pub fn places_on_worker(&self) -> bool {
        self.publishes && self.team == 1 && self.workers.count() == 1
    }

    /// Run `body` on the occupied worker, or inline when this team has none.
    ///
    /// Moved closures and results must be [`Send`]. The owner waits for join;
    /// waiting does not make thread-affine values transferable. Worker reentry
    /// runs inline without republishing into the occupied slot.
    pub fn place_serial<R: Send>(&self, body: impl FnOnce() -> R + Send) -> Result<R, TensorError> {
        if !self.places_on_worker() {
            return Ok(body());
        }

        // Rank 0 is already running on this caller. A one-worker reentry stays here.
        if !in_cpu_worker() && self.root.busy().get() {
            return Ok(body());
        }

        if let Some((state, index)) = current_worker()
            && state == ptr::from_ref(self.root.executor()).cast()
            && self.workers.contains(index)
        {
            return Ok(body());
        }

        #[cfg(feature = "parallel")]
        {
            self.root.executor().place_once(self.workers, body)
        }

        #[cfg(not(feature = "parallel"))]
        {
            let _ = body;
            Err(super::library_helpers_missing())
        }
    }

    /// Run an audited [`ScopedNumeric`] job on the occupied worker.
    pub fn place_numeric<J: ScopedNumeric>(&self, job: J) -> Result<J::Output, TensorError> {
        if !self.places_on_worker() {
            return job.run();
        }

        #[cfg(feature = "parallel")]
        {
            self.root
                .executor()
                .place_once(self.workers, move || job.run())?
        }

        #[cfg(not(feature = "parallel"))]
        {
            let _ = job;
            Err(super::library_helpers_missing())
        }
    }

    /// Record the bound schedule's resource facts. Does not allocate scratch.
    pub fn bind(&self, requirements: ResourceRequirements) {
        self.bound_workers.set(requirements.workers());
        self.bound_scratch.set(requirements.scratch_bytes());
        self.bound_barrier.set(requirements.needs_barrier());
    }

    #[inline]
    /// Worker requirement most recently recorded by [`Self::bind`].
    pub fn bound_workers(&self) -> u32 {
        self.bound_workers.get()
    }

    #[inline]
    /// Scratch-byte requirement most recently recorded by [`Self::bind`].
    pub fn bound_scratch_bytes(&self) -> u64 {
        self.bound_scratch.get()
    }

    #[inline]
    /// Whether the last bound schedule requires a team barrier.
    pub fn bound_barrier(&self) -> bool {
        self.bound_barrier.get()
    }

    /// Publish `body` across this team's workers. Shares the parent's busy cell.
    ///
    /// One-worker teams skip RankJob publication when the caller can run rank
    /// zero: non-occupying teams and the occupied worker itself run inline (no
    /// self-wait). An owner placing onto an occupied one-worker team still uses
    /// publication because the ranked body is `Sync` and not moved. Multi-worker
    /// teams still publish. Worker reentry admits only a one-worker team at local
    /// rank zero, matching [`crate::kernel::KernelCall::run_ranked`]. A larger
    /// nested team errors before any callback runs.
    pub fn run<F: Fn(usize) + Sync>(&self, body: F) -> Result<(), TensorError> {
        if !self.publishes || self.team <= 1 && self.workers.count() == 0 {
            body(0);
            return Ok(());
        }

        // Occupying one-worker: skip publication when the caller is that worker.
        if self.team == 1
            && self.workers.count() == 1
            && let Some((state, index)) = current_worker()
            && state == ptr::from_ref(self.root.executor()).cast()
            && self.workers.contains(index)
        {
            body(0);
            return Ok(());
        }

        if self.root.busy().replace(true) {
            if self.team > 1 {
                return Err(TensorError::new(
                    ErrorKind::Catalog,
                    "nested CPU team exceeds the bound worker",
                ));
            }
            body(0);
            return Ok(());
        }

        let _run = GrantRun(self.root.busy());
        self.publish_team(body)
    }

    #[cfg(feature = "parallel")]
    fn publish_team<F: Fn(usize) + Sync>(&self, body: F) -> Result<(), TensorError> {
        if self.caller_runs_rank0() {
            let helpers = self.workers.without_first();
            if helpers.count() == 0 {
                body(0);
                return Ok(());
            }

            return self.root.executor().publish_ranked(RankPublish {
                workers: helpers,
                rank_base: 1,
                caller_rank0: true,
                body,
            });
        }

        if self.workers.count() == 0 {
            body(0);
            Ok(())
        } else {
            self.root.executor().publish(self.workers, body)
        }
    }

    #[cfg(not(feature = "parallel"))]
    fn publish_team<F: Fn(usize) + Sync>(&self, body: F) -> Result<(), TensorError> {
        let _ = body;
        Err(super::library_helpers_missing())
    }

    #[cfg(feature = "parallel")]
    fn caller_runs_rank0(&self) -> bool {
        if !self.publishes || in_cpu_worker() {
            return false;
        }

        let state = self.root.executor();
        let restricted = state.admission.cpu_restricted(self.client);
        let required = state.admission.client_affinity(self.client) == AffinityPolicy::Required;

        if restricted || required {
            return false;
        }

        subset_fits(
            state,
            AdmissionRequest::new(self.client, 1, AdmissionPriority::Production),
            WorkerSet::empty(),
        )
    }
}

impl Drop for TeamGrant<'_> {
    fn drop(&mut self) {
        if self.leased {
            self.root.executor().admission.release_lease(self.client);
        }
    }
}
