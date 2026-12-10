//! Destructor release status and bounded diagnostics. Failed extents are never retried.

use std::cell::Cell;
use std::io::{self, Write};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::memory::vm::platform;

const DIAGNOSTIC_LIMIT: usize = 8;
static FAILURES: [OnceLock<ReleaseFailure>; DIAGNOSTIC_LIMIT] =
    [const { OnceLock::new() }; DIAGNOSTIC_LIMIT];
static NEXT_DIAGNOSTIC: AtomicUsize = AtomicUsize::new(0);

/// An unconfirmed physical release, retaining the original OS call's facts.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct ReleaseFailure {
    operation: &'static str,
    base: usize,
    bytes: usize,
    os_code: i32,
}

impl ReleaseFailure {
    pub(super) fn new(base: *mut u8, bytes: usize, error: io::Error) -> Self {
        Self {
            operation: if cfg!(target_os = "windows") {
                "VirtualFree"
            } else {
                "munmap"
            },
            base: base.addr(),
            bytes,
            // OS release errors are captured immediately after the failing call.
            os_code: error.raw_os_error().expect("OS error has a raw code"),
        }
    }

    #[inline]
    pub(super) const fn os_code(self) -> i32 {
        self.os_code
    }

    pub(super) fn report(self) {
        let _ = OBSERVATION.try_with(|observation| {
            if let Some(mut current) = observation.get()
                && current.bytes == self.bytes
                && current.address.wrapping_sub(self.base) < self.bytes
            {
                current.failed = true;
                observation.set(Some(current));
            }
        });

        // Fixed process-wide storage and at most eight best-effort writes, even
        // during unwind. No allocation, panic or physical retry in this path.
        let Ok(index) =
            NEXT_DIAGNOSTIC.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                (next < DIAGNOSTIC_LIMIT).then_some(next + 1)
            })
        else {
            return;
        };

        let _ = FAILURES[index].set(self);
        let _ = writeln!(
            io::stderr().lock(),
            "virtual-memory {} failed: base={:#x}, extent={}, OS code={}; \
             release unconfirmed, backing not reclaimed, no retry \
             (diagnostic {}/{DIAGNOSTIC_LIMIT})",
            self.operation,
            self.base,
            self.bytes,
            self.os_code(),
            index + 1,
        );
    }
}

/// Only the current release scope's status lives in TLS; it owns no backing.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct ReleaseObservation {
    address: usize,
    bytes: usize,
    failed: bool,
}

thread_local! {
    static OBSERVATION: Cell<Option<ReleaseObservation>> = const { Cell::new(None) };
}

#[derive(Debug)]
struct ObservationGuard(Option<ReleaseObservation>);

impl Drop for ObservationGuard {
    fn drop(&mut self) {
        OBSERVATION.with(|observation| observation.set(self.0));
    }
}

/// Observes allocation cleanup or a mapping destructor through `Block`'s drop
/// glue. Returns the closure result and whether no matching release failed.
/// The payload address can be interior to its original mapping extent.
pub(crate) fn observe_release<T>(
    extent: (*const u8, usize),
    release: impl FnOnce() -> T,
) -> (T, bool) {
    let previous = OBSERVATION.with(|observation| {
        observation.replace(Some(ReleaseObservation {
            address: extent.0.addr(),
            bytes: extent.1,
            failed: false,
        }))
    });
    let guard = ObservationGuard(previous);

    let result = release();
    let success = OBSERVATION.with(|observation| !observation.get().unwrap().failed);
    drop(guard);

    (result, success)
}

/// # Safety
/// `base` (including a successful null mmap result) and `bytes` identify a
/// unique original mapping. The caller relinquishes it even on an OS error;
/// an ambiguous failure must never be retried.
pub(super) unsafe fn release_extent(base: *mut u8, bytes: usize) -> Result<(), ReleaseFailure> {
    #[cfg(all(
        test,
        target_pointer_width = "64",
        target_abi = "",
        any(
            all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ),
            target_os = "macos",
            target_os = "windows"
        )
    ))]
    if let Some(result) = crate::memory::vm::tests::release_tests::injected_release(base, bytes) {
        return result;
    }

    // SAFETY: the caller owns the complete original extent, including at null.
    let result = unsafe { platform::release(base, bytes) }
        .map_err(|error| ReleaseFailure::new(base, bytes, error));

    #[cfg(all(
        test,
        target_pointer_width = "64",
        target_abi = "",
        any(
            all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ),
            target_os = "macos",
            target_os = "windows"
        )
    ))]
    crate::memory::vm::tests::release_tests::record_release(base, bytes, result);
    result
}
