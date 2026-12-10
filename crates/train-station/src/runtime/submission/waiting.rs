//! Current-thread completion callback detection; ownership stays in submissions.
use std::cell::Cell;
use std::ptr;

use crate::error::TensorError;
use crate::runtime::submission::Flight;

struct Waiting {
    flight: *const Flight,
    previous: *const Waiting,
}
thread_local! {
    static CURRENT: Cell<*const Waiting> = const { Cell::new(ptr::null()) };
}

struct Restore<'a> {
    current: &'a Cell<*const Waiting>,
    previous: *const Waiting,
}

impl Drop for Restore<'_> {
    fn drop(&mut self) {
        self.current.set(self.previous);
    }
}

pub(super) fn contains(flight: &Flight) -> bool {
    CURRENT.with(|current| {
        let mut next = current.get();

        while !next.is_null() {
            // SAFETY: each frame is on this thread's active wait stack. Restore
            // unlinks it before its local frame leaves, including unwind.
            let frame = unsafe { &*next };
            if ptr::eq(frame.flight, flight) {
                return true;
            }
            next = frame.previous;
        }

        false
    })
}

pub(super) fn complete(flight: &Flight) -> Result<(), TensorError> {
    CURRENT.with(|current| {
        let previous = current.get();
        let frame = Waiting { flight, previous };
        let _restore = Restore { current, previous };
        current.set(&frame);
        flight.completion.wait()
    })
}
