//! Comparison policy, metrics and outcome types.

use crate::correctness::CheckStatus;

/// NaN locations in a floating comparison.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum NanPolicy {
    Reject,
    MatchingLocations,
}

/// Infinity sign policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum InfinityPolicy {
    Reject,
    MatchingSigns,
}

/// Signed-zero equality.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SignedZeroPolicy {
    Exact,
    Ignore,
}

/// Absent gradients stay distinct from numeric zero unless declared otherwise.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum UnusedGradientPolicy {
    Distinguish,
    DeclaredZeroNormalization,
}

/// Fixed structural, nonfinite, and tolerance rules. Never auto-expanded after failure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComparisonPolicy {
    id: &'static str,
    pub(super) rtol: f64,
    pub(super) atol: f64,
    pub(super) relative_floor: f64,
    pub(super) nan_policy: NanPolicy,
    pub(super) infinity_policy: InfinityPolicy,
    pub(super) signed_zero_policy: SignedZeroPolicy,
    pub(super) unused_gradient_policy: UnusedGradientPolicy,
}

impl ComparisonPolicy {
    pub const F32: Self = Self {
        id: "f32-strict",
        rtol: 1.3e-6,
        atol: 1e-5,
        relative_floor: 1e-12,
        nan_policy: NanPolicy::Reject,
        infinity_policy: InfinityPolicy::Reject,
        signed_zero_policy: SignedZeroPolicy::Exact,
        unused_gradient_policy: UnusedGradientPolicy::Distinguish,
    };

    /// Finite tolerance with matching NaN locations and infinity signs (IEEE ops).
    pub const F32_IEEE: Self = Self {
        id: "f32-ieee",
        rtol: 1.3e-6,
        atol: 1e-5,
        relative_floor: 1e-12,
        nan_policy: NanPolicy::MatchingLocations,
        infinity_policy: InfinityPolicy::MatchingSigns,
        signed_zero_policy: SignedZeroPolicy::Exact,
        unused_gradient_policy: UnusedGradientPolicy::Distinguish,
    };

    pub const F32_NUMERICAL: Self = Self {
        id: "f32-numerical-check",
        rtol: 2e-2,
        atol: 2e-3,
        relative_floor: 1e-8,
        nan_policy: NanPolicy::Reject,
        infinity_policy: InfinityPolicy::Reject,
        signed_zero_policy: SignedZeroPolicy::Ignore,
        unused_gradient_policy: UnusedGradientPolicy::Distinguish,
    };

    /// F64 elementwise operations and casts: bit-exact finite values, matching non-finite classes.
    pub const F64_EXACT: Self = Self {
        id: "f64-exact",
        rtol: 0.0,
        atol: 0.0,
        relative_floor: 1e-300,
        nan_policy: NanPolicy::MatchingLocations,
        infinity_policy: InfinityPolicy::MatchingSigns,
        signed_zero_policy: SignedZeroPolicy::Exact,
        unused_gradient_policy: UnusedGradientPolicy::Distinguish,
    };

    /// F64 reductions: the F32 IEEE tolerance scaled by the precision ratio `2^-29`.
    pub const F64_REDUCTION: Self = Self {
        id: "f64-reduction",
        rtol: 1.3e-6 / 536_870_912.0,
        atol: 1e-5 / 536_870_912.0,
        relative_floor: 1e-300,
        nan_policy: NanPolicy::MatchingLocations,
        infinity_policy: InfinityPolicy::MatchingSigns,
        signed_zero_policy: SignedZeroPolicy::Exact,
        unused_gradient_policy: UnusedGradientPolicy::Distinguish,
    };

    /// F64 exponential family against LibTorch: neither side is correctly rounded, so values agree
    /// within the F32 IEEE relative tolerance scaled by `2^-29` (about 11 ulp) plus an absolute
    /// floor of about 40 subnormal steps, never the loose absolute term of the reductions. The
    /// accuracy oracle bounds each side against the exact value.
    pub const F64_MATH: Self = Self {
        id: "f64-math",
        rtol: 1.3e-6 / 536_870_912.0,
        atol: 2e-322,
        relative_floor: 1e-300,
        nan_policy: NanPolicy::MatchingLocations,
        infinity_policy: InfinityPolicy::MatchingSigns,
        signed_zero_policy: SignedZeroPolicy::Exact,
        unused_gradient_policy: UnusedGradientPolicy::Distinguish,
    };

    /// Exact byte equality for Bool outputs (`0` / `1`). Not a floating tolerance.
    pub const BOOL: Self = Self {
        id: "bool-exact",
        rtol: 0.0,
        atol: 0.0,
        relative_floor: 1.0,
        nan_policy: NanPolicy::Reject,
        infinity_policy: InfinityPolicy::Reject,
        signed_zero_policy: SignedZeroPolicy::Exact,
        unused_gradient_policy: UnusedGradientPolicy::Distinguish,
    };

    /// Exact little-endian `i64` equality for index reductions.
    pub const I64: Self = Self {
        id: "i64-exact",
        rtol: 0.0,
        atol: 0.0,
        relative_floor: 1.0,
        nan_policy: NanPolicy::Reject,
        infinity_policy: InfinityPolicy::Reject,
        signed_zero_policy: SignedZeroPolicy::Exact,
        unused_gradient_policy: UnusedGradientPolicy::Distinguish,
    };

    #[inline]
    pub const fn id(self) -> &'static str {
        self.id
    }

    #[inline]
    pub const fn rtol(self) -> f64 {
        self.rtol
    }

    #[inline]
    pub const fn atol(self) -> f64 {
        self.atol
    }

    #[inline]
    pub const fn relative_floor(self) -> f64 {
        self.relative_floor
    }

    #[inline]
    pub const fn nan_policy(self) -> NanPolicy {
        self.nan_policy
    }

    #[inline]
    pub const fn infinity_policy(self) -> InfinityPolicy {
        self.infinity_policy
    }

    #[inline]
    pub const fn signed_zero_policy(self) -> SignedZeroPolicy {
        self.signed_zero_policy
    }

    #[inline]
    pub const fn unused_gradient_policy(self) -> UnusedGradientPolicy {
        self.unused_gradient_policy
    }
}

/// Structure-then-value comparison of one ordinal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComparisonMetrics {
    pub(super) max_abs: f64,
    pub(super) max_rel: f64,
    pub(super) rms: f64,
    pub(super) mismatches: u64,
}

impl ComparisonMetrics {
    #[inline]
    pub const fn max_abs(self) -> f64 {
        self.max_abs
    }

    #[inline]
    pub const fn max_rel(self) -> f64 {
        self.max_rel
    }

    #[inline]
    pub const fn rms(self) -> f64 {
        self.rms
    }

    #[inline]
    pub const fn mismatches(self) -> u64 {
        self.mismatches
    }
}

/// Result of comparing candidate and reference tensors or gradients.
#[derive(Clone, Debug, PartialEq)]
pub struct ComparisonOutcome {
    pub(super) status: CheckStatus,
    pub(super) reason: Option<String>,
    pub(super) metrics: Option<ComparisonMetrics>,
}

impl ComparisonOutcome {
    #[inline]
    pub const fn status(&self) -> CheckStatus {
        self.status
    }

    #[inline]
    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    #[inline]
    pub const fn metrics(&self) -> Option<ComparisonMetrics> {
        self.metrics
    }
}
