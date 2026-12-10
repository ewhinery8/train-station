//! Per-owner forward admission counters.

/// Cumulative forward admissions for one runtime owner; forks have separate counters.
///
/// High waters describe pending history left after admission, excluding roots
/// realized at that admission. Shared edges can conservatively overcount until
/// a bound triggers an exact recount. Bytes include potential outputs and retained
/// input backing, not all live tensors, backward saves, metadata, pool charge or RSS.
/// Counters saturate and include failed automatic realizations. Backward is excluded.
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
