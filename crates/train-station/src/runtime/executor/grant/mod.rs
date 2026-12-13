//! Invocation-scoped worker reservation handed to numeric work.

use super::{
    AdmissionRequest, AffinityPolicy, Cell, ClientId, CpuExecutionOptions, CpuExecutor,
    ExecutorState, HardwareProfile, IssuedGrant, Ordering, PlacementClass, WorkerSet,
    current_worker, end_caller_use, ptr, release_active,
};
use crate::runtime::admission::clients::ClientSlot;

/// Worker reservation for one invocation, released after every access ends.
///
/// Grants are neither `Send` nor `Sync`. Every grant lives inside a
/// [`CpuExecutor::scoped_with`](crate::runtime::CpuExecutor::scoped_with) frame, which borrows the
/// executor and keeps it alive for the grant's lifetime.
pub struct ExecutionGrant {
    pub(super) executor: ptr::NonNull<ExecutorState>,
    pub(super) team: usize,
    pub(super) active: usize,
    pub(super) client: ClientId,
    pub(super) caller: bool,
    pub(super) occupying: bool,
    pub(super) leased: bool,
    pub(super) workers: WorkerSet,
    pub(super) busy: Cell<bool>,
}

pub(in crate::runtime) struct GrantRun<'a>(pub(in crate::runtime) &'a Cell<bool>);
impl Drop for GrantRun<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

impl ExecutionGrant {
    /// `executor` must outlive the grant (see the type docs).
    pub(in crate::runtime) fn issued(executor: &ExecutorState, grant: IssuedGrant) -> Self {
        Self {
            executor: ptr::NonNull::from(executor),
            team: grant.team,
            active: grant.active,
            client: grant.client,
            caller: true,
            occupying: grant.occupying,
            leased: grant.leased,
            workers: grant.workers,
            busy: Cell::new(false),
        }
    }

    /// `executor` must outlive the grant (see the type docs).
    pub(in crate::runtime) fn inline_nested(executor: &ExecutorState, client: ClientId) -> Self {
        Self {
            executor: ptr::NonNull::from(executor),
            team: 1,
            active: 0,
            client,
            caller: false,
            occupying: false,
            leased: true,
            workers: WorkerSet::empty(),
            busy: Cell::new(false),
        }
    }

    /// Workers in the team, counting the calling thread.
    #[inline]
    pub const fn team_size(&self) -> usize {
        self.team
    }

    /// Worker units the grant holds in the process budget; zero for serial inline work.
    #[inline]
    pub const fn admitted_workers(&self) -> usize {
        self.active
    }

    /// Client the grant was admitted for.
    #[inline]
    pub const fn client(&self) -> ClientId {
        self.client
    }

    #[inline]
    pub(in crate::runtime) const fn occupying(&self) -> bool {
        self.occupying
    }

    #[inline]
    pub(in crate::runtime) const fn workers(&self) -> WorkerSet {
        self.workers
    }

    #[inline]
    pub(in crate::runtime) const fn busy(&self) -> &Cell<bool> {
        &self.busy
    }

    #[inline]
    pub(in crate::runtime) const fn executor(&self) -> &ExecutorState {
        // SAFETY: grants are built only inside `scoped_with`, whose `&CpuExecutor`
        // borrow keeps this state's `Arc` alive until the grant drops there.
        unsafe { self.executor.as_ref() }
    }
}

impl Drop for ExecutionGrant {
    fn drop(&mut self) {
        let executor = self.executor();
        if self.occupying {
            executor.drain(self.workers);
            // Wakes placement waiters; release_active below wakes budget waiters.
            executor.unoccupy(self.workers);
        }

        if self.caller {
            release_active(self.active);
            // Steady serial inline: active is 0, so this does not RMW.
            // end_caller_use writes only this thread's share word unless a
            // published waiter can reclaim the idle slot.
            end_caller_use();
        }

        if self.leased {
            executor.admission.release_lease(self.client);
        }
    }
}

pub(in crate::runtime) fn subset_fits(
    state: &ExecutorState,
    request: AdmissionRequest,
    workers: WorkerSet,
) -> bool {
    if workers.count() > 0 {
        return workers
            .iter()
            .all(|index| worker_pin_fits(state, request, index));
    }
    inline_placement(state, request)
}

pub(in crate::runtime) fn worker_pin_fits(
    state: &ExecutorState,
    request: AdmissionRequest,
    index: usize,
) -> bool {
    let restricted = state.admission.cpu_restricted(request.client());
    let required = state.admission.client_affinity(request.client()) == AffinityPolicy::Required;

    if !restricted && !required {
        return true;
    }

    let worker = &state.workers[index];
    let cpu = worker.pin_cpu.load(Ordering::Acquire);

    if !worker.pin_ok.load(Ordering::Acquire)
        || cpu == u32::MAX
        || worker.placement_class() == PlacementClass::Unpinned
    {
        return false;
    }

    !restricted || state.admission.cpu_mask(request.client()).contains(cpu)
}

pub(in crate::runtime) fn inline_placement(
    state: &ExecutorState,
    request: AdmissionRequest,
) -> bool {
    slot_placement(state, request, state.admission.slot(request.client()))
}

/// [`inline_placement`] for a caller that already resolved the request's client slot.
/// An absent slot is a stale client, which counts as restricted.
pub(in crate::runtime) fn slot_placement(
    state: &ExecutorState,
    request: AdmissionRequest,
    slot: Option<&ClientSlot>,
) -> bool {
    let restricted = slot.is_none_or(ClientSlot::restricted);
    let required = slot.is_some_and(|slot| slot.affinity() == AffinityPolicy::Required);

    if !restricted && !required {
        return true;
    }

    if let Some((pointer, index)) = current_worker() {
        if pointer == ptr::from_ref(state).cast() && index < state.workers.len() {
            let worker = &state.workers[index];
            let cpu = worker.pin_cpu.load(Ordering::Acquire);
            if worker.pin_ok.load(Ordering::Acquire)
                && cpu != u32::MAX
                && worker.placement_class() != PlacementClass::Unpinned
            {
                return inline_cpus_fit(state, request, &[cpu]);
            }
        }
        return false;
    }

    HardwareProfile::current_thread_affinity_cpus()
        .is_some_and(|live| inline_cpus_fit(state, request, &live))
}

fn inline_cpus_fit(state: &ExecutorState, request: AdmissionRequest, live: &[u32]) -> bool {
    if state.admission.cpu_restricted(request.client()) {
        state.admission.cpu_mask(request.client()).allows_all(live)
    } else {
        !live.is_empty()
    }
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<CpuExecutor>();
const _: () = assert_send_sync::<CpuExecutionOptions>();
const _: () = assert_send_sync::<HardwareProfile>();

#[cfg(test)]
mod tests;
