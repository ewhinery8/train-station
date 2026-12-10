//! Forward admission policy, independent of backward's internal work budget.

use crate::runtime::Runtime;

/// Bounds one result's pending forward history. Never changes numerical values.
///
/// Backward retains its internal cut of 64 invocations and 16 MiB, regardless of
/// this policy. Bytes include retained input backing and potential output bytes;
/// this is not a pool, gradient-save, metadata, or process-memory budget.
/// Fields are private; use the constructors and read-only accessors.
///
/// ```compile_fail
/// use train_station::DeferralPolicy;
/// let _ = DeferralPolicy { max_invocations: 8, max_bytes: 1024 };
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DeferralPolicy {
    max_invocations: usize,
    max_bytes: usize,
}

impl DeferralPolicy {
    /// Realizes each pure call before returning, including content errors.
    /// Gives up deferred fusion capture and chain planning, without changing values.
    #[inline]
    pub const fn immediate() -> Self {
        Self::bounded(0, 0)
    }

    /// Allows history and retained memory to grow until observation, without
    /// changing values. Observation can stall on the whole chain. Automatic
    /// fusion still plans at most 64 nodes; no speed benefit is promised.
    #[inline]
    pub const fn unbounded() -> Self {
        Self::bounded(usize::MAX, usize::MAX)
    }

    /// Realizes history exceeding either bound, without changing values.
    /// Either zero prevents pending invocations (even empty outputs count as one).
    /// Smaller bounds trade deferred planning opportunities for earlier realization.
    #[inline]
    pub const fn bounded(max_invocations: usize, max_bytes: usize) -> Self {
        Self {
            max_invocations,
            max_bytes,
        }
    }

    #[inline]
    /// Maximum pending forward invocations before automatic realization.
    pub const fn max_invocations(self) -> usize {
        self.max_invocations
    }

    #[inline]
    /// Maximum estimated retained-input and potential-output bytes before realization.
    pub const fn max_bytes(self) -> usize {
        self.max_bytes
    }

    #[inline]
    pub(crate) const fn is_immediate(self) -> bool {
        self.max_invocations == 0 || self.max_bytes == 0
    }

    #[inline]
    pub(crate) fn for_runtime(runtime: &Runtime) -> Self {
        if runtime.air_brake_held() {
            Self::default()
        } else {
            runtime.deferral_policy()
        }
    }
}

impl Default for DeferralPolicy {
    /// Allows 64 invocations and 16 MiB of pending history. Preserves values,
    /// while trading bounded retention for occasional automatic realization.
    #[inline]
    fn default() -> Self {
        Self::bounded(64, 16 * 1024 * 1024)
    }
}
