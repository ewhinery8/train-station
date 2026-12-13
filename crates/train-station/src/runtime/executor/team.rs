//! Lifetime-bound subteam capability over a live parent reservation.

use std::cell::Cell;
use std::marker::PhantomData;
use std::ptr;
use std::sync::atomic::Ordering;

use crate::error::{ErrorKind, TensorError};
use crate::kernel::ResourceRequirements;
use crate::memory::NumaLocation;
#[cfg(feature = "parallel")]
use crate::runtime::executor::workers::RankPublish;
#[cfg(feature = "parallel")]
use crate::runtime::hardware::AffinityPolicy;
use crate::runtime::{
    admission::clients::ClientSlot,
    admission::{AdmissionPriority, AdmissionRequest, ClientId, current_worker, in_cpu_worker},
};
use crate::runtime::{
    executor::workers::WorkerSet,
    executor::{ExecutionGrant, GrantRun, slot_placement, subset_fits},
};

/// Audited numeric work that runs on a joined worker; see [`TeamGrant::place_numeric`].
///
/// Prefer this over capturing raw pointers in a [`TeamGrant::place_serial`] closure.
///
/// # Safety
///
/// Implementors promise that every captured pointer or borrow stays valid until the owner
/// observes completion, that the job exclusively owns its outputs, and that no owner-local
/// `Cell`, `Rc`, [`Runtime`](crate::Runtime) or [`Tensor`](crate::Tensor) handle is moved
/// into it.
pub unsafe trait ScopedNumeric: Send {
    /// Result sent back to the owner when the job completes.
    type Output: Send;
    /// Executes the job.
    ///
    /// # Errors
    ///
    /// The job's execution failure.
    fn run(self) -> Result<Self::Output, TensorError>;
}

/// Borrowed team of workers within a live [`ExecutionGrant`]; it cannot outlive the parent
/// reservation.
///
/// Dropping a team releases its nested client lease, if any, and leaves the parent's workers
/// reserved.
///
/// A team is used inside the scope, on the owner thread, with `Send` jobs and results:
///
/// ```no_run
/// use train_station::runtime::{CpuExecutionOptions, CpuExecutor};
/// let executor = CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).unwrap();
/// let local = 1usize;
/// executor.scoped(2, |parent| {
///     std::thread::scope(|_scope| {
///         parent.run(|_| {}).unwrap();
///     });
///     let child = parent.exact_team(parent.client(), 2).unwrap();
///     child.run(|_| {}).unwrap();
///     let child = parent.exact_team(parent.client(), 1).unwrap();
///     let _ = child.place_serial(|| 42usize);
///     let _ = child.place_serial(move || local);
/// }).unwrap();
/// ```
///
/// It cannot escape the scope, be shared with another thread, or carry owner-local values:
///
/// ```compile_fail
/// use train_station::runtime::{CpuExecutionOptions, CpuExecutor};
/// let executor = CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).unwrap();
/// let child = executor.scoped(2, |parent| parent.exact_team(parent.client(), 2)).unwrap().unwrap();
/// child.run(|_| {});
/// ```
///
/// ```compile_fail
/// use train_station::runtime::{CpuExecutionOptions, CpuExecutor};
/// let executor = CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).unwrap();
/// executor.scoped(2, |parent| {
///     std::thread::scope(|scope| {
///         scope.spawn(|| parent.run(|_| {})); // owner-local publication cannot be shared
///     });
/// }).unwrap();
/// ```
///
/// ```compile_fail
/// use train_station::runtime::{CpuExecutionOptions, CpuExecutor};
/// use std::rc::Rc;
/// let executor = CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).unwrap();
/// executor.scoped(2, |parent| {
///     let child = parent.exact_team(parent.client(), 1).unwrap();
///     let _ = child.place_serial(|| Rc::new(42usize));
/// }).unwrap();
/// ```
///
/// ```compile_fail
/// use train_station::runtime::{CpuExecutionOptions, CpuExecutor};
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

    /// Borrows a team of exactly `requested` workers for `client` from this team.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] if `client` is stale, `requested` is zero or exceeds this team
    /// or the client's worker limit, or the team does not fit the required placement.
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

    /// Whether serial numeric work must run on this team's occupied worker.
    #[inline]
    pub fn places_on_worker(&self) -> bool {
        self.publishes && self.team == 1 && self.workers.count() == 1
    }

    /// Runs `body` on the occupied worker, or inline when this team has none.
    ///
    /// The closure and its result must be [`Send`]; the owner waits for the join, which
    /// does not make thread-affine values transferable. Called from the worker itself,
    /// `body` runs inline.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] if this build omits library helpers (the `parallel` feature),
    /// or an error from dispatching to the worker.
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

    /// Runs an audited [`ScopedNumeric`] job on the occupied worker, or inline when this team
    /// has none.
    ///
    /// # Errors
    ///
    /// The job's own failure, or [`ErrorKind::Catalog`] if this build omits library helpers
    /// (the `parallel` feature).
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

    /// Records the resource requirements of the schedule bound to this team; allocates nothing.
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

    /// Runs `body(rank)` once for every worker rank in this team and waits for all of them.
    ///
    /// A one-worker team runs `body(0)` inline when the caller can act as rank zero. Nested
    /// inside a running team, only a one-worker team is admitted, at rank zero, as with
    /// [`KernelCall::run_ranked`](crate::kernel::KernelCall::run_ranked).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] if called while a larger team of the same grant is already
    /// running (no callback runs) or this build omits library helpers (the `parallel`
    /// feature) for a multi-worker team, or an error from worker dispatch.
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
