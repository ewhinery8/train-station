//! Grant admission: actual permits, selected workers, and owner-thread TLS.

use std::ptr;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::error::{ErrorKind, TensorError};
use crate::runtime::admission::caller_share::{
    CallerHold, abandon_share, activate_caller, end_caller_use, reclaim_idle_budget,
};
use crate::runtime::admission::clients::ClientSlot;
use crate::runtime::admission::{
    AdmissionPriority, AdmissionRequest, ClientId, free_budget_units, in_cpu_worker,
    release_active, try_active,
};
use crate::runtime::executor::state::ExecutorState;
use crate::runtime::executor::workers::WorkerSet;
use crate::runtime::executor::{CURRENT_GRANT, ExecutionGrant, IssuedGrant, slot_placement};
use crate::runtime::hardware::AffinityPolicy;

pub(super) struct GrantTls {
    previous: *const ExecutionGrant,
}

impl GrantTls {
    pub(super) fn enter(grant: &ExecutionGrant) -> Self {
        let previous = CURRENT_GRANT.replace(ptr::from_ref(grant));
        Self { previous }
    }
}

impl Drop for GrantTls {
    fn drop(&mut self) {
        CURRENT_GRANT.set(self.previous);
    }
}

pub(super) fn current_grant<'a>() -> Option<&'a ExecutionGrant> {
    let ptr = CURRENT_GRANT.get();
    if ptr.is_null() {
        None
    } else {
        // SAFETY: pointer is set only for a live owner-stack grant.
        Some(unsafe { &*ptr })
    }
}

struct TakePlan<'a> {
    request: AdmissionRequest,
    requested: usize,
    age: bool,
    /// The request's client slot as resolved for this attempt; `None` is a stale client.
    slot: Option<&'a ClientSlot>,
}

/// Every error path has already undone its own share and lease (`fail_take`).
pub(super) fn acquire(
    state: &Arc<ExecutorState>,
    request: AdmissionRequest,
    slot: Option<&ClientSlot>,
) -> Result<ExecutionGrant, TensorError> {
    if !state.admission.has_waiters()
        && let TakeOutcome::Ready(grant) = try_take(
            state,
            TakePlan {
                request,
                requested: request.requested,
                age: false,
                slot,
            },
        )?
    {
        return Ok(grant);
    }

    let index = state.admission.enqueue(request);

    loop {
        // Before any check this pass makes; see `Admission::mark_unplaced`.
        state.admission.clear_unplaced(index);

        if request.priority == AdmissionPriority::Tuning && state.admission.production_waiting() {
            state.admission.park();
            continue;
        }

        let oldest = state.admission.oldest_ticket();
        let mine = state.admission.waiter_ticket(index);
        let want = request
            .requested
            .max(1)
            .min(state.admission.client_workers(request.client).max(1));
        let aged = oldest == mine || oldest == u64::MAX;

        if !aged && leftover_permits(state) == 0 {
            state.admission.park();
            continue;
        }

        let taken = try_take(
            state,
            TakePlan {
                request,
                requested: if aged { want } else { 1 },
                age: aged,
                // A client released while this request waited must read as stale.
                slot: state.admission.slot(request.client),
            },
        );

        match taken {
            Ok(TakeOutcome::Ready(grant)) => {
                if aged {
                    state.admission.clear_reserve(mine);
                }
                state.admission.dequeue(index);
                return Ok(grant);
            }
            Ok(blocked) => {
                if matches!(blocked, TakeOutcome::Unplaced) {
                    state.admission.mark_unplaced(index);
                }
                if aged {
                    state.admission.reserve(mine, want);
                }
            }
            Err(error) => {
                state.admission.dequeue(index);
                return Err(error);
            }
        }

        state.admission.park();
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct HeldClient {
    client: ClientId,
    leased: bool,
}

fn release_failed(state: &ExecutorState, held: HeldClient) {
    end_caller_use();
    if held.leased {
        state.admission.release_lease(held.client);
    }
}

fn fail_take(state: &ExecutorState, held: HeldClient, error: TensorError) -> TensorError {
    release_failed(state, held);
    error
}

fn leftover_permits(state: &ExecutorState) -> usize {
    free_budget_units().saturating_sub(state.admission.reserved_need())
}

enum TakeOutcome {
    Ready(ExecutionGrant),
    /// Short of budget units or a caller share.
    Unavailable,
    /// An eligible worker was occupied or closed.
    Unplaced,
    /// Placement changed after the eligibility sample; retry.
    Moved,
}

fn hold_share(
    state: &ExecutorState,
    client: ClientId,
    limit: usize,
) -> Result<Option<HeldClient>, TensorError> {
    match activate_caller(client, limit) {
        CallerHold::Unavailable => Ok(None),
        CallerHold::Exiting => Err(TensorError::new(
            ErrorKind::Execution,
            "CPU execution is unavailable after this thread's admission state was destroyed",
        )),
        CallerHold::Reused => Ok(Some(HeldClient {
            client,
            leased: false,
        })),
        CallerHold::Fresh => {
            if !state.admission.try_retain(client) {
                abandon_share();
                return Err(super::stale_client_registration());
            }
            Ok(Some(HeldClient {
                client,
                leased: true,
            }))
        }
    }
}

/// `Ready`, `Unavailable` or `Unplaced`; `Moved` is retried here.
fn try_take(state: &Arc<ExecutorState>, plan: TakePlan<'_>) -> Result<TakeOutcome, TensorError> {
    let client = plan.request.client;
    // Every per-client fact of this attempt reads the one resolved slot.
    let slot = plan.slot;
    let limit = slot.map_or(1, ClientSlot::outstanding);
    let Some(held) = hold_share(state, client, limit)? else {
        return Ok(TakeOutcome::Unavailable);
    };

    let leased = held.leased;
    let cap = state.local_cap.load(Ordering::Acquire).max(1);
    let client_cap = slot.map_or(0, ClientSlot::workers).min(cap);

    if client_cap == 0 {
        return Err(fail_take(state, held, super::stale_client_registration()));
    }

    if !slot.is_some_and(ClientSlot::permits_helpers) {
        return take_caller_only(state, held, (plan.request, slot));
    }

    let mut team = plan.requested.max(1).min(client_cap);
    for _attempt in 0..8 {
        let eligible = state.eligible(client);
        if eligible.count() == 0 {
            return Err(fail_take(
                state,
                held,
                TensorError::new(
                    ErrorKind::Catalog,
                    "no CPU worker is compatible with this client's placement",
                ),
            ));
        }

        #[cfg(test)]
        state.pause_after_eligibility_sample();

        let mut ask = team.min(eligible.count());
        if ask > 1 {
            state.grow_reservation(ask);
            ask = ask.min(state.reserved_units().max(1)).min(eligible.count());
        }

        if ask > 1 {
            match take_parallel(
                state,
                OwnedAsk {
                    client,
                    eligible,
                    team: ask,
                    leased,
                    preferred_numa: plan.request.preferred_numa,
                },
            ) {
                Ok(TakeOutcome::Moved) => continue,
                Ok(TakeOutcome::Ready(grant)) => return Ok(TakeOutcome::Ready(grant)),
                Ok(blocked) => {
                    if !plan.age {
                        release_failed(state, held);
                        return Ok(blocked);
                    }
                    team = ask - 1;
                    continue;
                }
                Err(error) => return Err(fail_take(state, held, error)),
            }
        }

        match take_serial(state, held, (eligible, plan.request.preferred_numa, slot)) {
            Ok(TakeOutcome::Moved) => continue,
            Ok(TakeOutcome::Ready(grant)) => return Ok(TakeOutcome::Ready(grant)),
            Ok(blocked) => {
                release_failed(state, held);
                return Ok(blocked);
            }
            Err(error) => return Err(fail_take(state, held, error)),
        }
    }

    Err(fail_take(
        state,
        held,
        TensorError::new(
            ErrorKind::Catalog,
            "CPU worker placement changed before the grant was issued",
        ),
    ))
}

fn take_caller_only(
    state: &Arc<ExecutorState>,
    held: HeldClient,
    (request, slot): (AdmissionRequest, Option<&ClientSlot>),
) -> Result<TakeOutcome, TensorError> {
    if !slot_placement(state, request, slot) {
        return Err(fail_take(
            state,
            held,
            TensorError::new(
                ErrorKind::Catalog,
                "required CPU placement is incompatible with the calling thread",
            ),
        ));
    }

    let client = held.client;
    let leased = held.leased;

    Ok(TakeOutcome::Ready(ExecutionGrant::issued(
        state,
        IssuedGrant {
            team: 1,
            active: 0,
            client,
            workers: WorkerSet::empty(),
            occupying: false,
            leased,
        },
    )))
}

fn take_serial(
    state: &Arc<ExecutorState>,
    held: HeldClient,
    (eligible, preferred_numa, slot): (WorkerSet, Option<u32>, Option<&ClientSlot>),
) -> Result<TakeOutcome, TensorError> {
    let client = held.client;
    let leased = held.leased;
    let restricted = slot.is_none_or(ClientSlot::restricted);
    let required = slot.is_some_and(|slot| slot.affinity() == AffinityPolicy::Required);

    if restricted || required || in_cpu_worker() {
        // The standing share is the one budget unit. A pinned serial grant must
        // be admissible at cap 1, so it does not also take an active unit.
        let active = usize::from(in_cpu_worker() && !restricted && !required);
        return take_owned(
            state,
            OwnedAsk {
                client,
                eligible,
                team: 1,
                leased,
                preferred_numa,
            },
            active,
        );
    }

    Ok(TakeOutcome::Ready(ExecutionGrant::issued(
        state,
        IssuedGrant {
            team: 1,
            active: 0,
            client,
            workers: WorkerSet::empty(),
            occupying: false,
            leased,
        },
    )))
}

struct OwnedAsk {
    preferred_numa: Option<u32>,
    client: ClientId,
    eligible: WorkerSet,
    team: usize,
    leased: bool,
}

struct OwnedTeam {
    client: ClientId,
    workers: WorkerSet,
    team: usize,
    active: usize,
    leased: bool,
}

fn admit_workers(active: usize) -> bool {
    if try_active(active) {
        return true;
    }
    if reclaim_idle_budget() {
        return try_active(active);
    }
    false
}

fn take_owned(
    state: &Arc<ExecutorState>,
    ask: OwnedAsk,
    active: usize,
) -> Result<TakeOutcome, TensorError> {
    let local = ask.preferred_numa.and_then(|node| {
        let profile = state.load_profile();
        let mut local = WorkerSet::empty();

        for index in ask.eligible.iter() {
            let cpu = state.assign_from(&profile, index).0;
            if profile
                .cores()
                .iter()
                .any(|core| core.logical() == cpu && core.numa() == Some(node))
            {
                local.insert(index);
            }
        }

        if local.count() >= ask.team {
            state.occupy_set(ask.team, local)
        } else {
            None
        }
    });

    let Some(workers) = local.or_else(|| state.occupy_set(ask.team, ask.eligible)) else {
        return Ok(TakeOutcome::Unplaced);
    };

    if active > 0 && !admit_workers(active) {
        state.unoccupy(workers);
        return Ok(TakeOutcome::Unavailable);
    }

    finish_owned(
        state,
        OwnedTeam {
            client: ask.client,
            workers,
            team: ask.team,
            active,
            leased: ask.leased,
        },
    )
}

fn finish_owned(state: &Arc<ExecutorState>, owned: OwnedTeam) -> Result<TakeOutcome, TensorError> {
    if let Err(error) = state.ensure_set(owned.workers) {
        state.unoccupy(owned.workers);
        release_active(owned.active);
        return Err(error);
    }

    match state.confirm_placement(owned.client, owned.workers) {
        Ok(true) => Ok(TakeOutcome::Ready(ExecutionGrant::issued(
            state,
            IssuedGrant {
                team: owned.team,
                active: owned.active,
                client: owned.client,
                workers: owned.workers,
                occupying: true,
                leased: owned.leased,
            },
        ))),
        Ok(false) => {
            state.unoccupy(owned.workers);
            release_active(owned.active);
            Ok(TakeOutcome::Moved)
        }
        Err(error) => {
            state.unoccupy(owned.workers);
            release_active(owned.active);
            Err(error)
        }
    }
}

fn take_parallel(state: &Arc<ExecutorState>, ask: OwnedAsk) -> Result<TakeOutcome, TensorError> {
    // The caller's share counts as one unit, including a restricted team.
    // Nested worker entry is already inside a charged parent and still asks
    // for the whole team when it reaches this path.
    let active = if in_cpu_worker() {
        ask.team
    } else {
        ask.team.saturating_sub(1)
    };
    take_owned(state, ask, active)
}
