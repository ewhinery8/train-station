//! What generated fusion built and ran: driver-reported entry resources, the probe counters,
//! and the test-only fault switches.
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
))]
use crate::TensorError;

/// Resource use the driver reports for one generated entry.
#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
))]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct FunctionAttributes {
    pub(crate) registers: u32,
    /// Per-thread local memory, nonzero only after a spill or stack frame.
    pub(crate) local_bytes: u32,
    pub(crate) shared_bytes: u32,
}

/// Test-only fault and gate switches.
#[cfg(all(
    test,
    all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu",
        target_pointer_width = "64"
    )
))]
#[derive(Debug, Default)]
pub(crate) struct Inject {
    /// Emit text the JIT rejects.
    pub(crate) corrupt_ptx: std::sync::atomic::AtomicBool,
    /// Launch with an empty grid, which the driver rejects.
    pub(crate) bad_launch: std::sync::atomic::AtomicBool,
    /// Fail after the kernel was enqueued, before the event was recorded.
    pub(crate) fail_after_enqueue: std::sync::atomic::AtomicBool,
    /// Graph instantiation rejects the launch geometry.
    pub(crate) bad_build: std::sync::atomic::AtomicBool,
    /// The address rebind of a reused graph instance is rejected.
    pub(crate) bad_update: std::sync::atomic::AtomicBool,
    /// The driver rejects the graph launch itself (after the bind succeeded).
    pub(crate) bad_graph_launch: std::sync::atomic::AtomicBool,
    /// Driver errors seen destroying graph instances.
    pub(crate) destroy_errors: AtomicUsize,
    /// Launches of this schedule ordinal run with another operand order, so its result is
    /// wrong: the wrong-candidate injection of the tuning tests (ordinal plus one; 0 off).
    pub(crate) corrupt_schedule: AtomicU32,
    /// Replaces the schedule of every launch (ordinal plus one; 0 off).
    pub(crate) force_schedule: AtomicU32,
    /// Extra launches of the default schedule (the same values again): a deterministic
    /// handicap that makes it clearly the slowest, so a tuning winner is a neighbour.
    pub(crate) handicap_default: AtomicU32,
}

#[cfg(all(
    test,
    all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu",
        target_pointer_width = "64"
    )
))]
thread_local! {
    /// Extra launches of each unfused add or mul on this thread: the complete source made
    /// slow, so a generated schedule (not the source) is the deterministic tuning winner.
    pub(crate) static SOURCE_EXTRA: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Counts what the generator built and what actually ran. Optional: a provider without a
/// probe pays no shared-line write per call.
#[derive(Debug, Default)]
pub struct FusedProbe {
    pub(crate) requests: AtomicUsize,
    pub(crate) declined: AtomicUsize,
    pub(crate) failed: AtomicUsize,
    pub(crate) generated: AtomicUsize,
    pub(crate) emitted: AtomicUsize,
    pub(crate) artifact_modules: AtomicUsize,
    pub(crate) artifact_mismatches: AtomicUsize,
    pub(crate) modules_loaded: AtomicUsize,
    pub(crate) modules_unloaded: AtomicUsize,
    pub(crate) launches: AtomicUsize,
    pub(crate) width: AtomicU32,
    pub(crate) block: AtomicU32,
    pub(crate) schedule_launches: [AtomicUsize; crate::cuda::fused::schedule::MAX_SCHEDULES],
    pub(crate) schedules_pruned: AtomicUsize,
    pub(crate) timed_flights: AtomicUsize,
    pub(crate) timed: AtomicUsize,
    pub(crate) timing_errors: AtomicUsize,
    pub(crate) gpu_nanos_total: AtomicU64,
    pub(crate) gpu_nanos_last: AtomicU64,
    pub(crate) graph_launches: AtomicUsize,
    pub(crate) graph_rebinds: AtomicUsize,
    pub(crate) graph_builds: AtomicUsize,
    pub(crate) graph_destroyed: AtomicUsize,
    pub(crate) graph_fallbacks: AtomicUsize,
    pub(crate) graph_busy_ordinary: AtomicUsize,
    registers: [AtomicU32; 4],
    max_local_bytes: AtomicU32,
    max_shared_bytes: AtomicU32,
    inspected: AtomicUsize,
    first_error: OnceLock<String>,
    #[cfg(all(
        test,
        all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        )
    ))]
    pub(crate) inject: Inject,
}

impl FusedProbe {
    /// A probe with every counter at zero, shared by the provider and its observers.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Generator requests seen (compile-time cost, never paid when applying).
    #[inline]
    pub fn requests(&self) -> usize {
        self.requests.load(Ordering::Relaxed)
    }

    /// Requests declined before any effect; the unfused expression serves them.
    #[inline]
    pub fn declined(&self) -> usize {
        self.declined.load(Ordering::Relaxed)
    }

    /// Requests that failed (emission, JIT load or contract); the unfused expression serves.
    #[inline]
    pub fn failed(&self) -> usize {
        self.failed.load(Ordering::Relaxed)
    }

    /// Entries handed to core.
    #[inline]
    pub fn generated(&self) -> usize {
        self.generated.load(Ordering::Relaxed)
    }

    /// Modules whose PTX the runtime emitter produced (compile time only; applying never
    /// emits). Zero for a request served by a build-produced artifact.
    #[inline]
    pub fn emitted(&self) -> usize {
        self.emitted.load(Ordering::Relaxed)
    }

    /// Modules handed to the driver from a build-produced artifact.
    #[inline]
    pub fn artifact_modules(&self) -> usize {
        self.artifact_modules.load(Ordering::Relaxed)
    }

    /// Requests an installed artifact did not serve (runtime emission or a decline follows).
    #[inline]
    pub fn artifact_mismatches(&self) -> usize {
        self.artifact_mismatches.load(Ordering::Relaxed)
    }

    /// Successful generated module loads, including modules already unloaded.
    #[inline]
    pub fn modules_loaded(&self) -> usize {
        self.modules_loaded.load(Ordering::Relaxed)
    }

    /// Modules loaded and not yet unloaded.
    #[inline]
    pub fn modules_live(&self) -> usize {
        self.modules_loaded
            .load(Ordering::Relaxed)
            .saturating_sub(self.modules_unloaded.load(Ordering::Relaxed))
    }

    /// Kernels enqueued by generated entries, in total.
    #[inline]
    pub fn launches(&self) -> usize {
        self.launches.load(Ordering::Relaxed)
    }

    /// Kernels launched through a bound CUDA graph instance (a subset of [`Self::launches`]).
    #[inline]
    pub fn graph_launches(&self) -> usize {
        self.graph_launches.load(Ordering::Relaxed)
    }

    /// Address rebinds of an already built instance (one per reuse).
    #[inline]
    pub fn graph_rebinds(&self) -> usize {
        self.graph_rebinds.load(Ordering::Relaxed)
    }

    /// Graph instances built (create, add node, instantiate).
    #[inline]
    pub fn graph_builds(&self) -> usize {
        self.graph_builds.load(Ordering::Relaxed)
    }

    /// Calls whose build or rebind failed before anything was launched and that ran as
    /// one ordinary kernel launch instead.
    #[inline]
    pub fn graph_fallbacks(&self) -> usize {
        self.graph_fallbacks.load(Ordering::Relaxed)
    }

    /// Calls that found every instance in flight and ran as an ordinary launch.
    #[inline]
    pub fn graph_busy_ordinary(&self) -> usize {
        self.graph_busy_ordinary.load(Ordering::Relaxed)
    }

    /// Instances built and not yet destroyed.
    #[inline]
    pub fn graph_instances_live(&self) -> usize {
        self.graph_builds
            .load(Ordering::Relaxed)
            .saturating_sub(self.graph_destroyed.load(Ordering::Relaxed))
    }

    /// Bytes charged for the live instances: an estimate (the driver reports no size),
    /// 16 KiB each.
    #[inline]
    pub fn graph_bytes(&self) -> usize {
        #[cfg(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        ))]
        {
            self.graph_instances_live() * crate::cuda::fused::graph::INSTANCE_ESTIMATE
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        )))]
        {
            0
        }
    }

    /// Vector width of the most recently launched function (0 before the first).
    #[inline]
    pub fn selected_width(&self) -> u32 {
        self.width.load(Ordering::Relaxed)
    }

    /// Threads per block of the most recently launched function (0 before the first).
    #[inline]
    pub fn selected_block(&self) -> u32 {
        self.block.load(Ordering::Relaxed)
    }

    /// Launches that ran the schedule at `ordinal` of the entry's configurations (0 is the
    /// analytical default).
    #[inline]
    pub fn schedule_launches(&self, ordinal: usize) -> usize {
        self.schedule_launches
            .get(ordinal)
            .map_or(0, |count| count.load(Ordering::Relaxed))
    }

    /// Candidate schedules left out at compile time because their module would not load or
    /// the driver reports their block over the function's thread limit.
    #[inline]
    pub fn schedules_pruned(&self) -> usize {
        self.schedules_pruned.load(Ordering::Relaxed)
    }

    /// Launches that asked for CUDA event timing (see
    /// [`crate::cuda::FusedOptions::with_timing`]); zero when the option is off.
    #[inline]
    pub fn timed_flights(&self) -> usize {
        self.timed_flights.load(Ordering::Relaxed)
    }

    /// Timed launches whose elapsed device time was read.
    #[inline]
    pub fn timed(&self) -> usize {
        self.timed.load(Ordering::Relaxed)
    }

    /// Timed launches whose elapsed-time query the driver refused.
    #[inline]
    pub fn timing_errors(&self) -> usize {
        self.timing_errors.load(Ordering::Relaxed)
    }

    /// Sum of the event-measured device nanoseconds of the timed launches. Evidence only:
    /// no selection reads it.
    #[inline]
    pub fn gpu_nanos(&self) -> u64 {
        self.gpu_nanos_total.load(Ordering::Relaxed)
    }

    /// Event-measured device nanoseconds of the most recently observed timed launch.
    #[inline]
    pub fn last_gpu_nanos(&self) -> u64 {
        self.gpu_nanos_last.load(Ordering::Relaxed)
    }

    /// Driver-reported registers per thread of the width-`width` entry of the most recently
    /// loaded module that carried it (0 if none was loaded).
    #[inline]
    pub fn registers(&self, width: u32) -> u32 {
        crate::cuda::fused::ptx::width_slot(width)
            .map_or(0, |slot| self.registers[slot].load(Ordering::Relaxed))
    }

    /// Largest per-thread local memory any loaded entry reported: nonzero means a spill or
    /// stack frame.
    #[inline]
    pub fn max_local_bytes(&self) -> u32 {
        self.max_local_bytes.load(Ordering::Relaxed)
    }

    /// Largest static shared memory any loaded entry reported.
    #[inline]
    pub fn max_shared_bytes(&self) -> u32 {
        self.max_shared_bytes.load(Ordering::Relaxed)
    }

    /// Entries inspected so far, across modules.
    #[inline]
    pub fn entries_inspected(&self) -> usize {
        self.inspected.load(Ordering::Relaxed)
    }

    /// Message of the first failed generation (for example the driver's JIT log).
    #[inline]
    pub fn first_error(&self) -> Option<&str> {
        self.first_error.get().map(String::as_str)
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu",
        target_pointer_width = "64"
    ))]
    pub(crate) fn record_elapsed(&self, ok: bool, nanos: f64) {
        if !ok {
            self.timing_errors.fetch_add(1, Ordering::Relaxed);
            return;
        }

        // The driver reports a float of milliseconds with about 0.5 microsecond resolution.
        let nanos = nanos.round().max(0.0) as u64;
        self.gpu_nanos_total.fetch_add(nanos, Ordering::Relaxed);
        self.gpu_nanos_last.store(nanos, Ordering::Relaxed);
        self.timed.fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu",
        target_pointer_width = "64"
    ))]
    pub(crate) fn fail(&self, error: &TensorError) {
        self.failed.fetch_add(1, Ordering::Relaxed);
        let _ = self.first_error.set(error.message().to_owned());
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu",
        target_pointer_width = "64"
    ))]
    pub(crate) fn record(&self, slot: usize, attributes: FunctionAttributes) {
        self.registers[slot].store(attributes.registers, Ordering::Relaxed);
        self.max_local_bytes
            .fetch_max(attributes.local_bytes, Ordering::Relaxed);
        self.max_shared_bytes
            .fetch_max(attributes.shared_bytes, Ordering::Relaxed);
        self.inspected.fetch_add(1, Ordering::Relaxed);
    }
}
