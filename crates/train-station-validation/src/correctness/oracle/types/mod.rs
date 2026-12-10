//! Shared oracle identifiers and verdict containers.

mod invariance_report;

pub use self::invariance_report::InvarianceReport;

/// Floating-point class for ULP matching (NaN payload ignored).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum FloatClass {
    /// Not a number (payload ignored).
    Nan,
    /// Positive infinity.
    PosInf,
    /// Negative infinity.
    NegInf,
    /// Positive zero.
    PosZero,
    /// Negative zero.
    NegZero,
    /// Finite and positive.
    PosFinite,
    /// Finite and negative.
    NegFinite,
}

/// When `−0` vs `+0` counts as a mismatch.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SignedZeroRule {
    /// Op contract fixes the sign of zero.
    Exact,
    /// Sign of zero is not part of the contract.
    Ignore,
}

/// Certified accuracy / invariance outcome.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum OracleStatus {
    Pass,
    Fail,
    Inconclusive,
}

impl OracleStatus {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
            Self::Inconclusive => "inconclusive",
        }
    }

    #[inline]
    pub const fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Fail, _) | (_, Self::Fail) => Self::Fail,
            (Self::Inconclusive, _) | (_, Self::Inconclusive) => Self::Inconclusive,
            _ => Self::Pass,
        }
    }
}

/// Whether bitwise canonical invariance is required yet.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum CanonicalKind {
    /// Bits must match across forced configs.
    Canonical,
    /// Differences reported; do not fail the run.
    NonCanonicalPending84,
}

impl CanonicalKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Canonical => "canonical",
            Self::NonCanonicalPending84 => "non_canonical_pending_84",
        }
    }
}

/// How the forward result is scored.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ScoreKind {
    Ulp,
    BoundRatio,
    ExactClass,
}

impl ScoreKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ulp => "ulp",
            Self::BoundRatio => "bound_ratio",
            Self::ExactClass => "exact_class",
        }
    }

    #[inline]
    pub fn for_family(family: &str) -> Self {
        match family {
            "sum"
            | "sum_dims"
            | "product"
            | "mean"
            | "matmul"
            | "bmm"
            | "linear"
            | "conv1d"
            | "conv2d"
            | "softmax"
            | "norm"
            | "var"
            | "std"
            | "logsumexp"
            | "log_softmax"
            | "cumsum"
            | "layer_norm"
            | "rms_norm"
            | "cross_entropy"
            | "scaled_dot_product_attention"
            | "layer_norm_primitives"
            | "rms_norm_primitives"
            | "cross_entropy_primitives"
            | "scaled_dot_product_attention_primitives" => Self::BoundRatio,
            "eq" | "ne" | "lt" | "le" | "gt" | "ge" | "logical_and" | "logical_or"
            | "logical_not" | "isfinite" | "isnan" | "isinf" | "argmin" | "argmax" | "any"
            | "all" => Self::ExactClass,
            _ => Self::Ulp,
        }
    }
}

/// True for the fused training operations and their primitive-graph controls.
#[inline]
pub(super) fn is_training_family(family: &str) -> bool {
    matches!(
        family,
        "layer_norm"
            | "rms_norm"
            | "cross_entropy"
            | "scaled_dot_product_attention"
            | "layer_norm_primitives"
            | "rms_norm_primitives"
            | "cross_entropy_primitives"
            | "scaled_dot_product_attention_primitives"
    )
}

/// True for the one- and two-dimensional convolution operations.
#[inline]
pub(super) fn is_convolution_family(family: &str) -> bool {
    matches!(family, "conv1d" | "conv2d")
}

/// One certified accuracy row for a case.
#[derive(Clone, Debug, PartialEq)]
pub struct AccuracyReport {
    status: OracleStatus,
    score_kind: ScoreKind,
    canonical_kind: CanonicalKind,
    max_ulp: Option<u32>,
    ulp_histogram: Option<super::ulp::UlpHistogram>,
    bound_ratio_max: Option<f64>,
    invariance: InvarianceReport,
    oracle_disagrees_with_libtorch: Option<bool>,
    reason: Option<String>,
    exactness: &'static str,
}

impl AccuracyReport {
    #[inline]
    pub const fn status(&self) -> OracleStatus {
        self.status
    }

    #[inline]
    pub const fn score_kind(&self) -> ScoreKind {
        self.score_kind
    }

    #[inline]
    pub const fn canonical_kind(&self) -> CanonicalKind {
        self.canonical_kind
    }

    #[inline]
    pub const fn max_ulp(&self) -> Option<u32> {
        self.max_ulp
    }

    #[inline]
    pub const fn ulp_histogram(&self) -> Option<super::ulp::UlpHistogram> {
        self.ulp_histogram
    }

    #[inline]
    pub const fn bound_ratio_max(&self) -> Option<f64> {
        self.bound_ratio_max
    }

    #[inline]
    pub fn invariance(&self) -> &InvarianceReport {
        &self.invariance
    }

    #[inline]
    pub const fn oracle_disagrees_with_libtorch(&self) -> Option<bool> {
        self.oracle_disagrees_with_libtorch
    }

    #[inline]
    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    #[inline]
    pub const fn exactness(&self) -> &'static str {
        self.exactness
    }

    pub fn with_libtorch_disagreement(mut self, disagrees: Option<bool>) -> Self {
        self.oracle_disagrees_with_libtorch = disagrees;
        self
    }

    pub fn with_invariance(mut self, invariance: InvarianceReport) -> Self {
        self.invariance = invariance;
        self
    }

    /// Numerical status combined with the invariance status. Ledger acceptance uses this.
    #[inline]
    pub const fn acceptance(&self) -> OracleStatus {
        self.status.combine(self.invariance.status())
    }
}

/// Builder used by the scorer.
pub struct AccuracyReportBuilder {
    pub status: OracleStatus,
    pub score_kind: ScoreKind,
    pub canonical_kind: CanonicalKind,
    pub max_ulp: Option<u32>,
    pub ulp_histogram: Option<super::ulp::UlpHistogram>,
    pub bound_ratio_max: Option<f64>,
    pub reason: Option<String>,
    pub exactness: &'static str,
}

impl AccuracyReportBuilder {
    /// A failing verdict that carries no numeric metric.
    pub fn failed(
        score_kind: ScoreKind,
        canonical_kind: CanonicalKind,
        reason: impl Into<String>,
        exactness: &'static str,
    ) -> AccuracyReport {
        Self::metricless(
            OracleStatus::Fail,
            score_kind,
            canonical_kind,
            reason,
            exactness,
        )
    }

    /// An inconclusive verdict that carries no numeric metric.
    pub fn inconclusive(
        score_kind: ScoreKind,
        canonical_kind: CanonicalKind,
        reason: impl Into<String>,
        exactness: &'static str,
    ) -> AccuracyReport {
        Self::metricless(
            OracleStatus::Inconclusive,
            score_kind,
            canonical_kind,
            reason,
            exactness,
        )
    }

    fn metricless(
        status: OracleStatus,
        score_kind: ScoreKind,
        canonical_kind: CanonicalKind,
        reason: impl Into<String>,
        exactness: &'static str,
    ) -> AccuracyReport {
        Self {
            status,
            score_kind,
            canonical_kind,
            max_ulp: None,
            ulp_histogram: None,
            bound_ratio_max: None,
            reason: Some(reason.into()),
            exactness,
        }
        .finish()
    }

    pub fn finish(self) -> AccuracyReport {
        AccuracyReport {
            status: self.status,
            score_kind: self.score_kind,
            canonical_kind: self.canonical_kind,
            max_ulp: self.max_ulp,
            ulp_histogram: self.ulp_histogram,
            bound_ratio_max: self.bound_ratio_max,
            invariance: InvarianceReport::skipped("not_run"),
            oracle_disagrees_with_libtorch: None,
            reason: self.reason,
            exactness: self.exactness,
        }
    }
}

/// Exhaustive-mode coverage record.
#[derive(Clone, Debug, PartialEq)]
pub struct ExhaustiveReport {
    pub operation: &'static str,
    pub tested_count: u64,
    pub shard_count: u32,
    pub max_ulp: u32,
    pub unresolved_oracle: u64,
    /// Candidate class matched no admissible oracle endpoint.
    pub class_failures: u64,
    /// Inputs outside the mathematical domain (`log(0)`, `sqrt(-1)`, ...), scored against the
    /// oracle's IEEE result like every other input.
    pub outside_domain: u64,
    pub complete: bool,
    pub contract_identity: &'static str,
    /// ULP histogram over scored finite/class-matching elements (`exact`/`one`/…).
    pub ulp_histogram: super::ulp::UlpHistogram,
    /// Sum of this lane's measured kernel intervals across workers.
    pub wall_time_ns: u64,
    /// Forced kernel identity. Empty for the automatic square path.
    pub kernel: String,
    /// `scalar`, `sse2`, or `avx2`, with `_fused` for attribute tiles.
    /// Empty when the run did not force an ISA.
    pub isa: String,
    /// Bit patterns still inside the certified band after the double-double tiebreak.
    pub unresolved_inputs: Vec<u32>,
    /// Inputs differing from AVX2 (direct), or the same-ISA direct run (fused).
    pub bitwise_mismatch_count: u64,
    /// A prefix of those inputs. The count is the full total.
    pub bitwise_examples: Vec<u32>,
    /// In-place `foo_` bits that differed from the out-of-place result on the shard.
    pub inplace_mismatch_count: u64,
    /// SHA-256 of the JSON body whose `artifact_sha256` field is empty.
    pub artifact_sha256: String,
}

impl ExhaustiveReport {
    #[inline]
    pub const fn operation(&self) -> &'static str {
        self.operation
    }

    #[inline]
    pub const fn tested_count(&self) -> u64 {
        self.tested_count
    }

    #[inline]
    pub const fn max_ulp(&self) -> u32 {
        self.max_ulp
    }

    #[inline]
    pub const fn complete(&self) -> bool {
        self.complete
    }

    #[inline]
    pub const fn ulp_histogram(&self) -> super::ulp::UlpHistogram {
        self.ulp_histogram
    }
}
