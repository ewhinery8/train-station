//! Diagnostics for device memory whose release was not confirmed.

use crate::runtime::MemoryKind;

/// One device-memory release the driver did not confirm. A failed release is never retried.
///
/// Read the records with
/// [`CudaProvider::release_failures`](crate::cuda::CudaProvider::release_failures).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ReleaseFailure {
    pub(crate) operation: &'static str,
    pub(crate) address: usize,
    pub(crate) bytes: usize,
    pub(crate) kind: MemoryKind,
    pub(crate) status: i32,
}

impl ReleaseFailure {
    #[inline]
    /// Name of the driver release call that failed.
    pub const fn operation(self) -> &'static str {
        self.operation
    }

    #[inline]
    /// Address of the allocation.
    pub const fn address(self) -> usize {
        self.address
    }

    #[inline]
    /// Size of the allocation in bytes.
    pub const fn bytes(self) -> usize {
        self.bytes
    }

    #[inline]
    /// Memory kind of the allocation.
    pub const fn kind(self) -> MemoryKind {
        self.kind
    }

    #[inline]
    /// Driver status code the release call returned.
    pub const fn status(self) -> i32 {
        self.status
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
))]
mod native {
    use std::io::{self, Write};
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::cuda::release::ReleaseFailure;

    const DIAGNOSTIC_LIMIT: usize = 8;

    #[derive(Debug)]
    pub(crate) struct ReleaseDiagnostics {
        records: [OnceLock<ReleaseFailure>; DIAGNOSTIC_LIMIT],
        count: AtomicUsize,
        bytes: AtomicUsize,
    }

    impl ReleaseDiagnostics {
        pub(crate) const fn new() -> Self {
            Self {
                records: [const { OnceLock::new() }; DIAGNOSTIC_LIMIT],
                count: AtomicUsize::new(0),
                bytes: AtomicUsize::new(0),
            }
        }

        #[inline]
        pub(crate) fn count(&self) -> usize {
            self.count.load(Ordering::Relaxed)
        }

        #[inline]
        pub(crate) fn bytes(&self) -> usize {
            self.bytes.load(Ordering::Relaxed)
        }

        pub(crate) fn records(&self) -> Vec<ReleaseFailure> {
            self.records
                .iter()
                .filter_map(|record| record.get().copied())
                .collect()
        }

        pub(crate) fn report(&self, failure: ReleaseFailure) {
            // Both counters saturate: diagnostic exhaustion never prevents
            // quarantine or lets another failure look like reclaimed backing.
            let index = self
                .count
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
                    Some(count.saturating_add(1))
                })
                .unwrap();
            let _ = self
                .bytes
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |bytes| {
                    Some(bytes.saturating_add(failure.bytes))
                });
            let Some(record) = self.records.get(index) else {
                return;
            };
            let _ = record.set(failure);
            let _ = writeln!(
                io::stderr().lock(),
                "CUDA {} failed: address={:#x}, extent={}, kind={:?}, status={}; \
                 release unconfirmed, backing and context quarantined, no retry \
                 (diagnostic {}/{DIAGNOSTIC_LIMIT})",
                failure.operation,
                failure.address,
                failure.bytes,
                failure.kind,
                failure.status,
                index + 1
            );
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
))]
pub(crate) use native::ReleaseDiagnostics;
