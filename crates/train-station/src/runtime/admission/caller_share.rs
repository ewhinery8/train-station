//! One standing admission share per owner thread.
//!
//! The share is a process budget unit taken once, kept while the thread is
//! between ops, and either returned when that thread drops or transferred to a
//! waiter. Transfer bumps the slot generation and does not change the process
//! count: the unit stays charged, and the previous owner's local record no
//! longer matches. An in-use share cannot be taken. Idle shares yield to a
//! published waiter; ticket order in the admission wake keeps that from
//! starving the owner that gave the share up.
//!
//! `SHARE_SLOTS` is 256 concurrent standing shares. The table is a static
//! array, so it is not resized from the detected CPU count. A host that sets
//! the process cap above 256 still cannot hold more than 256 shares at once.
//! `claim_new` retries while it can see an empty slot, and a failed claim
//! wakes published waiters.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

#[cfg(test)]
use crate::runtime::admission::note_process_rmw;
use crate::runtime::admission::{
    ClientId, free_budget_units, published_waiters, try_admit_callers, uncount_callers,
    wake_budget_after,
};

/// Concurrent standing shares. Not derived from the CPU count: the storage is
/// this fixed table, and the process cap may be set above the CPU count.
pub(in crate::runtime) const SHARE_SLOTS: usize = 256;
const NO_HINT: usize = usize::MAX;
const STATE_EMPTY: u64 = 0;
const STATE_IDLE: u64 = 1;
const STATE_ACTIVE: u64 = 2;
const STATE_ORPHAN: u64 = 3;
const NONE: u16 = u16::MAX;

static SHARES: [ShareSlot; SHARE_SLOTS] = [const { ShareSlot::empty() }; SHARE_SLOTS];
/// Slot a finishing owner left idle while waiters were published. A miss falls
/// back to a scan; the slot stays idle either way.
static IDLE_HINT: AtomicUsize = AtomicUsize::new(NO_HINT);

/// How this thread's standing share was entered.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in crate::runtime) enum CallerHold {
    /// Share was already ours. Only the slot word was written.
    Reused,
    /// A budget unit was taken or reclaimed for this call.
    Fresh,
    /// No unit is available.
    Unavailable,
    /// This thread's share record was destroyed during thread exit.
    Exiting,
}

#[repr(C, align(64))]
struct ShareSlot {
    word: AtomicU64,
    client_slot: AtomicU64,
    client_gen: AtomicU64,
    executor: AtomicU64,
}

struct LocalShare {
    index: Cell<u16>,
    generation: Cell<u64>,
}

thread_local! {
    static LOCAL: LocalShare = const { LocalShare::empty() };
}

impl ShareSlot {
    const fn empty() -> Self {
        Self {
            word: AtomicU64::new(0),
            client_slot: AtomicU64::new(0),
            client_gen: AtomicU64::new(0),
            executor: AtomicU64::new(0),
        }
    }
}

impl LocalShare {
    const fn empty() -> Self {
        Self {
            index: Cell::new(NONE),
            generation: Cell::new(0),
        }
    }
}

impl Drop for LocalShare {
    fn drop(&mut self) {
        release_local(self.index.get(), self.generation.get(), true);
    }
}

/// Idle shares a waiter can reclaim. Loads slot words; no shared counter.
pub(in crate::runtime) fn idle_slot_count() -> usize {
    SHARES
        .iter()
        .filter(|slot| state_of(slot.word.load(Ordering::SeqCst)) == STATE_IDLE)
        .count()
}

/// Marks this thread's share in use. `limit` is that client's invocation cap.
pub(in crate::runtime) fn activate_caller(client: ClientId, limit: usize) -> CallerHold {
    LOCAL
        .try_with(|local| {
            if activate_held(local, client, limit) {
                return CallerHold::Reused;
            }

            // At the cap, move an idle unit (no admit). With room, admit a new
            // one so an idle share is not stolen.
            if free_budget_units() == 0 && claim_handoff(local, client, limit)
                || claim_capped(local, client, limit)
                || claim_handoff(local, client, limit)
            {
                return CallerHold::Fresh;
            }

            if reclaim_idle() && claim_capped(local, client, limit) {
                CallerHold::Fresh
            } else {
                CallerHold::Unavailable
            }
        })
        .unwrap_or(CallerHold::Exiting)
}

// The `try_with` failures below are no-ops: `LocalShare::drop` already
// returned whatever share the destroyed record held.

/// Drops this thread's share and returns its budget unit.
pub(in crate::runtime) fn abandon_share() {
    let _ = LOCAL.try_with(|local| {
        let index = local.index.get();
        let generation = local.generation.get();

        clear_local(local);
        release_local(index, generation, true);
    });
}

/// Ends an in-use share. Idle shares stay counted until drop or reclaim.
pub(in crate::runtime) fn end_caller_use() {
    let _ = LOCAL.try_with(|local| {
        let index = local.index.get();

        if index == NONE {
            return;
        }

        let generation = local.generation.get();
        let slot = &SHARES[index as usize];
        loop {
            let word = slot.word.load(Ordering::Acquire);

            if generation_of(word) != generation {
                clear_local(local);
                return;
            }

            match state_of(word) {
                STATE_ACTIVE => {
                    if swap_state(slot, word, STATE_IDLE) {
                        // Idle keeps the budget unit. A published waiter transfers
                        // it (generation bump, no uncount) instead of scanning
                        // for a fresh admit on every op.
                        if published_waiters() > 0 {
                            IDLE_HINT.store(usize::from(index), Ordering::Release);
                            wake_budget_after();
                        }
                        return;
                    }
                }
                STATE_ORPHAN => {
                    if swap_state(slot, word, STATE_EMPTY) {
                        uncount_callers(1);
                        clear_local(local);
                        wake_budget_after();
                        return;
                    }
                }
                STATE_IDLE => return,
                _ => {
                    clear_local(local);
                    return;
                }
            }
        }
    });
}

/// Drops every share tagged with `client`. Active shares become orphaned
/// until the grant that holds them finishes.
pub(in crate::runtime) fn release_client_shares(client: ClientId) {
    for (index, slot) in SHARES.iter().enumerate() {
        if !client_matches(slot, client) {
            continue;
        }
        loop {
            let word = slot.word.load(Ordering::Acquire);

            if !client_matches(slot, client) {
                break;
            }

            match state_of(word) {
                STATE_IDLE => {
                    if swap_state(slot, word, STATE_EMPTY) {
                        uncount_callers(1);
                        forget_local(index as u16, generation_of(word));
                        wake_budget_after();
                        break;
                    }
                }
                STATE_ACTIVE => {
                    // The holder keeps its LOCAL index even when it is this
                    // thread: its `end_caller_use` (or `release_local` at exit)
                    // empties the ORPHAN slot, uncounts it and wakes waiters.
                    if swap_state(slot, word, STATE_ORPHAN) {
                        break;
                    }
                }
                _ => break,
            }
        }
    }
}

fn activate_held(local: &LocalShare, client: ClientId, limit: usize) -> bool {
    let index = local.index.get();

    if index == NONE {
        return false;
    }

    let generation = local.generation.get();
    let slot = &SHARES[index as usize];
    loop {
        let word = slot.word.load(Ordering::Acquire);

        if generation_of(word) != generation {
            clear_local(local);
            return false;
        }

        match state_of(word) {
            STATE_ACTIVE => return true,
            STATE_IDLE => {
                if swap_state(slot, word, STATE_ACTIVE) {
                    if client_matches(slot, client) {
                        return true;
                    }

                    // Retagging moves the share to `client`; its cap applies.
                    tag(slot, client);
                    if shares_for(client) <= limit.max(1) {
                        return true;
                    }

                    clear_local(local);
                    release_local(index, generation, true);
                    return false;
                }
            }
            _ => {
                clear_local(local);
                return false;
            }
        }
    }
}

fn claim_new(local: &LocalShare, client: ClientId) -> bool {
    #[cfg(test)]
    note_process_rmw();

    if !try_admit_callers(1) {
        return false;
    }

    for _ in 0..8 {
        let mut saw_empty = false;

        for (index, slot) in SHARES.iter().enumerate() {
            let word = slot.word.load(Ordering::SeqCst);
            if state_of(word) != STATE_EMPTY {
                continue;
            }

            saw_empty = true;
            let generation = generation_of(word).wrapping_add(1).max(1);
            let next = pack(STATE_ACTIVE, generation);

            if slot
                .word
                .compare_exchange(word, next, Ordering::SeqCst, Ordering::Acquire)
                .is_ok()
            {
                tag(slot, client);
                local.index.set(index as u16);
                local.generation.set(generation);
                return true;
            }
        }

        if !saw_empty {
            break;
        }
    }

    // Every observed empty slot was taken, or none was empty. Wake so a
    // published waiter retries; do not return failure while skipping that wake.
    uncount_callers(1);
    wake_budget_after();
    false
}

/// Moves an idle share onto this thread. The process count stays the same.
fn claim_handoff(local: &LocalShare, client: ClientId, limit: usize) -> bool {
    let claim = ShareClaim {
        local,
        client,
        limit,
    };

    let hinted = IDLE_HINT.swap(NO_HINT, Ordering::AcqRel);
    if hinted < SHARE_SLOTS && transfer(hinted, claim) {
        return true;
    }

    for (index, slot) in SHARES.iter().enumerate() {
        if state_of(slot.word.load(Ordering::Acquire)) == STATE_IDLE && transfer(index, claim) {
            return true;
        }
    }

    false
}

#[derive(Clone, Copy)]
struct ShareClaim<'a> {
    local: &'a LocalShare,
    client: ClientId,
    limit: usize,
}

fn transfer(index: usize, claim: ShareClaim<'_>) -> bool {
    let ShareClaim {
        local,
        client,
        limit,
    } = claim;

    let slot = &SHARES[index];
    let word = slot.word.load(Ordering::SeqCst);

    if state_of(word) != STATE_IDLE {
        return false;
    }

    let generation = generation_of(word).wrapping_add(1).max(1);

    if slot
        .word
        .compare_exchange(
            word,
            pack(STATE_ACTIVE, generation),
            Ordering::SeqCst,
            Ordering::Acquire,
        )
        .is_err()
    {
        return false;
    }

    if !client_matches(slot, client) {
        tag(slot, client);
        if shares_for(client) > limit.max(1) {
            release_local(index as u16, generation, true);
            return false;
        }
    }

    local.index.set(index as u16);
    local.generation.set(generation);
    true
}

/// Returns one idle share to the process budget. The owner thread is not run.
pub(in crate::runtime) fn reclaim_idle_budget() -> bool {
    reclaim_idle()
}

fn claim_capped(local: &LocalShare, client: ClientId, limit: usize) -> bool {
    if !claim_new(local, client) {
        return false;
    }

    if shares_for(client) <= limit.max(1) {
        return true;
    }

    let index = local.index.get();
    let generation = local.generation.get();
    clear_local(local);
    release_local(index, generation, true);

    false
}

fn shares_for(client: ClientId) -> usize {
    SHARES
        .iter()
        .filter(|slot| {
            let state = state_of(slot.word.load(Ordering::Acquire));
            state != STATE_EMPTY && client_matches(slot, client)
        })
        .count()
}

fn reclaim_idle() -> bool {
    for slot in &SHARES {
        let word = slot.word.load(Ordering::SeqCst);
        if state_of(word) != STATE_IDLE {
            continue;
        }

        if swap_state(slot, word, STATE_EMPTY) {
            uncount_callers(1);
            wake_budget_after();
            return true;
        }
    }

    false
}

fn release_local(index: u16, generation: u64, wake: bool) {
    if index == NONE {
        return;
    }

    let slot = &SHARES[index as usize];
    loop {
        let word = slot.word.load(Ordering::Acquire);

        if generation_of(word) != generation {
            return;
        }

        match state_of(word) {
            STATE_IDLE => {
                if swap_state(slot, word, STATE_EMPTY) {
                    uncount_callers(1);
                    if wake {
                        wake_budget_after();
                    }
                    return;
                }
            }
            STATE_ACTIVE | STATE_ORPHAN => {
                if swap_state(slot, word, STATE_EMPTY) {
                    uncount_callers(1);
                    if wake {
                        wake_budget_after();
                    }
                    return;
                }
            }
            _ => return,
        }
    }
}

fn forget_local(index: u16, generation: u64) {
    let _ = LOCAL.try_with(|local| {
        if local.index.get() == index && local.generation.get() == generation {
            clear_local(local);
        }
    });
}

fn clear_local(local: &LocalShare) {
    local.index.set(NONE);
    local.generation.set(0);
}

fn tag(slot: &ShareSlot, client: ClientId) {
    slot.client_slot
        .store(u64::from(client.index()), Ordering::Release);
    slot.client_gen
        .store(client.generation(), Ordering::Release);
    slot.executor
        .store(client.executor_key() as u64, Ordering::Release);
}

fn client_matches(slot: &ShareSlot, client: ClientId) -> bool {
    slot.client_slot.load(Ordering::Acquire) == u64::from(client.index())
        && slot.client_gen.load(Ordering::Acquire) == client.generation()
        && slot.executor.load(Ordering::Acquire) == client.executor_key() as u64
}

fn swap_state(slot: &ShareSlot, word: u64, state: u64) -> bool {
    slot.word
        .compare_exchange(
            word,
            pack(state, generation_of(word)),
            Ordering::SeqCst,
            Ordering::Acquire,
        )
        .is_ok()
}

#[inline]
const fn pack(state: u64, generation: u64) -> u64 {
    (generation << 2) | state
}

#[inline]
const fn state_of(word: u64) -> u64 {
    word & 3
}

#[inline]
const fn generation_of(word: u64) -> u64 {
    word >> 2
}
