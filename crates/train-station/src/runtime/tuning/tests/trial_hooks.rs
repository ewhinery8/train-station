//! Test-only seams that make trial outcomes scriptable.
//!
//! A built-in kernel takes whatever time it takes and always writes the right bits,
//! so a session over tiled schedules or compiled variants could not be driven to a
//! chosen verdict by the real kernels. These two hooks run inside a trial, after the
//! kernel and before the clock is read: one adds scripted nanoseconds to the injected
//! fake clock, the other plants a wrong bit in the private output. Production
//! builds compile neither.

use std::cell::Cell;

use super::super::record::Candidate;
use crate::runtime::tuning::tests::kit_tests_support::advance_clock;

type Cost = fn(&Candidate) -> u64;
type Fault = fn(&Candidate) -> bool;

thread_local! {
    static COST: Cell<Option<Cost>> = const { Cell::new(None) };
    static FAULT: Cell<Option<Fault>> = const { Cell::new(None) };
    static OUTPUT: Cell<usize> = const { Cell::new(0) };
}

/// Scripts the nanoseconds each trial of a candidate takes, on the fake clock.
pub(crate) fn script_cost(cost: Cost) {
    COST.set(Some(cost));
}

/// Scripts which candidates write a wrong bit.
pub(crate) fn script_fault(fault: Fault) {
    FAULT.set(Some(fault));
}

/// Clears both scripts.
pub(crate) fn clear() {
    COST.set(None);
    FAULT.set(None);
    OUTPUT.set(0);
}

/// Called by every trial run with the spans of its private outputs.
pub(crate) fn after_trial(candidate: &Candidate, spans: &[(*const u8, usize)]) {
    if let Some(cost) = COST.get() {
        advance_clock(cost(candidate));
    }

    if FAULT.get().is_some_and(|fault| fault(candidate))
        && let Some((pointer, bytes)) = spans.get(OUTPUT.get())
        && *bytes > 0
    {
        // SAFETY: the span is the selected output of this trial run: a private block the
        // run owns exclusively, initialized and not yet compared or published.
        unsafe {
            let first = pointer.cast_mut();
            first.write(first.read() ^ 1);
        }
    }
}

/// Selects which private output receives a planted fault.
#[cfg(feature = "parallel")]
pub(crate) fn script_fault_output(ordinal: usize) {
    OUTPUT.set(ordinal);
}
