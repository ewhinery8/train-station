//! Optional counters at the native context's launch and completion boundaries.
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Counts native calls from one or more explicitly observed CUDA contexts.
/// Counters are diagnostic totals, not timings or proof that a wait blocked.
#[derive(Debug, Default)]
pub struct CudaProbe {
    launches: AtomicUsize,
    host_waits: AtomicUsize,
}

impl CudaProbe {
    /// Creates shared counters at zero, also available without native CUDA.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Successful `cuLaunchKernel` calls, including ordinary and generated kernels.
    /// Graph launches, copies and fills implemented without a kernel are excluded.
    #[inline]
    pub fn launches(&self) -> usize {
        self.launches.load(Ordering::Relaxed)
    }

    /// Flight event/stream synchronization calls, including error and drop drains.
    /// Queries and explicit backend synchronization are excluded.
    #[inline]
    pub fn host_waits(&self) -> usize {
        self.host_waits.load(Ordering::Relaxed)
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu",
        target_pointer_width = "64"
    ))]
    pub(crate) fn record_launch(&self) {
        self.launches.fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu",
        target_pointer_width = "64"
    ))]
    pub(crate) fn record_host_wait(&self) {
        self.host_waits.fetch_add(1, Ordering::Relaxed);
    }
}
