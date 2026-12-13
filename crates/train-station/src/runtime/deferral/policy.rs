//! Forward admission policy, independent of backward's internal work budget.

use crate::runtime::Runtime;

/// Bounds the pending forward history behind one result; it never changes numerical values.
///
/// When pending history exceeds either bound, it is realized automatically. Backward passes
/// use their own fixed bound of 64 invocations and 16 MiB regardless of this policy. Bytes
/// count retained input backing and potential output bytes, not pool, gradient-save,
/// metadata or process memory.
///
/// Fields are private; use the constructors and accessors.
///
/// ```
/// use train_station::runtime::DeferralPolicy;
/// let _ = DeferralPolicy::bounded(8, 1024);
/// ```
///
/// ```compile_fail
/// use train_station::runtime::DeferralPolicy;
/// let _ = DeferralPolicy { max_invocations: 8, max_bytes: 1024 };
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DeferralPolicy {
    max_invocations: usize,
    max_bytes: usize,
}

impl DeferralPolicy {
    /// Realizes each pure call before it returns, so content errors surface at the call.
    ///
    /// Gives up deferred fusion capture and chain planning, without changing values.
    #[inline]
    pub const fn immediate() -> Self {
        Self::bounded(0, 0)
    }

    /// Lets pending history and retained memory grow until a value is observed.
    ///
    /// Observation can then stall on the whole chain. Automatic fusion still plans at most
    /// 64 nodes, and no speed benefit is promised.
    #[inline]
    pub const fn unbounded() -> Self {
        Self::bounded(usize::MAX, usize::MAX)
    }

    /// Realizes pending history that exceeds either bound.
    ///
    /// A zero in either bound prevents any pending invocation (an empty output counts as
    /// one). Smaller bounds trade deferred planning opportunities for earlier realization.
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
    /// Allows 64 pending invocations and 16 MiB of pending history.
    #[inline]
    fn default() -> Self {
        Self::bounded(64, 16 * 1024 * 1024)
    }
}
