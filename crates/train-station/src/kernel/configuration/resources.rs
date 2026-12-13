//! Worker, scratch and barrier requirements of a complete configuration.

/// Scratch/barrier/worker requirements. Binding picks a whole schedule that fits the grant.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ResourceRequirements {
    pub(super) workers: u32,
    pub(super) scratch_bytes: u64,
    pub(super) barrier: bool,
}

impl ResourceRequirements {
    /// Requires at least one worker, initially with no scratch or barrier.
    #[inline]
    pub const fn new(workers: u32) -> Self {
        Self {
            workers: if workers == 0 { 1 } else { workers },
            scratch_bytes: 0,
            barrier: false,
        }
    }

    /// Team size the complete schedule requires.
    #[inline]
    pub const fn workers(self) -> u32 {
        self.workers
    }

    /// Scratch backing bytes required by the schedule.
    #[inline]
    pub const fn scratch_bytes(self) -> u64 {
        self.scratch_bytes
    }

    /// Whether the configured team needs a barrier.
    #[inline]
    pub const fn needs_barrier(self) -> bool {
        self.barrier
    }

    /// Record scratch the schedule needs. Binding stores it; the schedule itself does not allocate
    /// it.
    #[inline]
    pub const fn with_scratch(mut self, scratch_bytes: u64, barrier: bool) -> Self {
        self.scratch_bytes = scratch_bytes;
        self.barrier = barrier;
        self
    }

    /// Whether the worker requirement fits the grant, treating zero as a serial grant.
    #[inline]
    pub const fn fits_grant(self, team: usize) -> bool {
        self.workers as usize <= if team == 0 { 1 } else { team }
    }
}
