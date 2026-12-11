//! Optional counters of kernel launches and host waits.
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Counts kernel launches and host waits of the CUDA contexts it is attached to, through
/// [`CudaProvider::try_new_with_probe`](crate::cuda::CudaProvider::try_new_with_probe).
///
/// The counters are diagnostic totals, not timings, and a counted wait did not necessarily
/// block.
#[derive(Debug, Default)]
pub struct CudaProbe {
    launches: AtomicUsize,
    host_waits: AtomicUsize,
}

impl CudaProbe {
    /// Creates a probe with every counter at zero. Available without native CUDA support.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Successful kernel launches, including generated fused kernels. Graph launches, and
    /// copies and fills that use no kernel, are not counted.
    #[inline]
    pub fn launches(&self) -> usize {
        self.launches.load(Ordering::Relaxed)
    }

    /// Host waits for submitted work to finish, including the waits made while draining after an
    /// error or a drop. Non-blocking queries and explicit device synchronization are not
    /// counted.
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
