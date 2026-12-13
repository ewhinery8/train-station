//! Per-owner forward admission counters.

/// Cumulative forward-admission counters of one runtime; forks keep separate counters.
///
/// High-water marks describe the pending history left after an admission, excluding roots
/// realized at that admission. Shared edges can overcount until a policy bound triggers an
/// exact recount. Bytes cover potential outputs and retained input backing, not all live
/// tensors, backward saves, metadata, pool charge or RSS. Counters saturate and include
/// automatic realizations that failed. Backward passes are not counted.
///
/// Read them with [`Runtime::deferral_diagnostics`](crate::Runtime::deferral_diagnostics).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct DeferralDiagnostics {
    pub(in crate::runtime) forced_realizations: usize,
    pub(in crate::runtime) high_water_invocations: usize,
    pub(in crate::runtime) high_water_bytes: usize,
}

impl DeferralDiagnostics {
    #[inline]
    /// Automatic forward realizations attempted after a policy bound was exceeded.
    pub const fn forced_realizations(self) -> usize {
        self.forced_realizations
    }

    #[inline]
    /// Largest pending invocation count retained after admission.
    pub const fn high_water_invocations(self) -> usize {
        self.high_water_invocations
    }

    #[inline]
    /// Largest pending-history byte estimate retained after admission.
    pub const fn high_water_bytes(self) -> usize {
        self.high_water_bytes
    }
}
