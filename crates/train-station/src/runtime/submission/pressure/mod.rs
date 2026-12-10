//! Bounded terminal retirement at the prelaunch allocation boundary.

use std::collections::VecDeque;
use std::mem;
use std::sync::atomic::Ordering;

use crate::runtime::{Runtime, Submission};

/// Detached records retain their launch slots through polling and destruction.
struct Sweep<'a> {
    runtime: &'a Runtime,
    submissions: VecDeque<Submission>,
    reserved: usize,
}

impl<'a> Sweep<'a> {
    fn new(runtime: &'a Runtime) -> Self {
        let submissions = mem::take(&mut *runtime.inner.submissions.borrow_mut());
        let reserved = submissions.len();
        let launches = &runtime.inner.submission_launches;
        launches.set(launches.get() + reserved);

        Self {
            runtime,
            submissions,
            reserved,
        }
    }
}

impl Drop for Sweep<'_> {
    fn drop(&mut self) {
        let inner = &self.runtime.inner;
        let mut queue = inner.submissions.borrow_mut();
        // Restore older pending work ahead of launches made by callbacks. Moving
        // records under the borrow invokes neither completions nor destructors.
        self.submissions.append(&mut queue);
        *queue = mem::take(&mut self.submissions);
        inner
            .submission_launches
            .set(inner.submission_launches.get() - self.reserved);
    }
}

impl Runtime {
    /// Retires at most the current 64 queued records. True means terminal
    /// resource ownership was released, rather than only an empty queue record.
    /// Original values and dependents keep each submission's cached verdict.
    #[cold]
    pub(crate) fn reclaim_submissions(&self) -> bool {
        let mut sweep = Sweep::new(self);
        let count = sweep.submissions.len();
        let mut retired = false;

        for _ in 0..count {
            let next = sweep.submissions.front().expect("snapshot record");
            let owns_resources = !next.flight().resources.load(Ordering::Acquire).is_null();

            if next.waiting_here() || !next.is_complete() {
                sweep.submissions.rotate_left(1);
                continue;
            }

            // Polling proved last access. Save failures instead of reporting
            // unrelated work's error from this allocation boundary.
            let _ = next.wait();
            drop(sweep.submissions.pop_front());
            sweep.reserved -= 1;
            let launches = &self.inner.submission_launches;
            launches.set(launches.get() - 1);
            retired |= owns_resources;
        }

        retired
    }
}

#[cfg(test)]
mod tests;
