//! Process profile publication. Detection is cold; ordinary executor creation reuses it.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::thread;

use crate::runtime::hardware::HardwareProfile;

static PROCESS: OnceLock<ProcessProfile> = OnceLock::new();

struct ProcessProfile {
    profile: AtomicPtr<HardwareProfile>,
    readers: AtomicUsize,
}

impl ProcessProfile {
    fn new(profile: HardwareProfile) -> Self {
        Self {
            profile: AtomicPtr::new(Box::into_raw(Box::new(profile))),
            readers: AtomicUsize::new(0),
        }
    }

    fn shared() -> &'static Self {
        PROCESS.get_or_init(|| Self::new(HardwareProfile::detect()))
    }

    fn load(&self) -> HardwareProfile {
        self.readers.fetch_add(1, Ordering::SeqCst);
        let profile = self.profile.load(Ordering::SeqCst);

        // SAFETY: the reader lease delays reclamation until this owned clone is complete.
        let snapshot = unsafe { (&*profile).clone() };
        self.readers.fetch_sub(1, Ordering::SeqCst);

        snapshot
    }

    fn replace(&self, profile: HardwareProfile) {
        let next = Box::into_raw(Box::new(profile));
        let previous = self.profile.swap(next, Ordering::SeqCst);

        // SeqCst pairs entry and swap: readers either see the replacement or delay this drop.
        while self.readers.load(Ordering::SeqCst) != 0 {
            thread::yield_now();
        }

        // SAFETY: this swap owns the removed Box and all readers of it have left.
        drop(unsafe { Box::from_raw(previous) });
    }
}

impl Drop for ProcessProfile {
    fn drop(&mut self) {
        // SAFETY: exclusive ownership excludes readers/writers; this is the final published Box.
        drop(unsafe { Box::from_raw(*self.profile.get_mut()) });
    }
}

impl HardwareProfile {
    pub(in crate::runtime) fn process() -> Self {
        ProcessProfile::shared().load()
    }

    pub(in crate::runtime) fn refresh_process() -> Self {
        let process = ProcessProfile::shared();
        let detected = Self::detect();
        process.replace(detected.clone());
        detected
    }
}

#[cfg(test)]
mod tests;
