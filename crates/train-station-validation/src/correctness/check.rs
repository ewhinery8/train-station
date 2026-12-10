//! Schema `check_kind` and status names for correctness checks.

/// Schema `check_kind` for one correctness assertion.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum CheckKind {
    ForwardStructure,
    ForwardValues,
    Vjp,
    FiniteDifference,
    AnalyticIdentity,
    HigherOrder,
    ExpectedError,
    Alias,
    GradientState,
    Dispatch,
    Cache,
    Lifetime,
    Harness,
    AccuracyOracle,
    GradientOracle,
    CanonicalInvariance,
}

impl CheckKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ForwardStructure => "forward_structure",
            Self::ForwardValues => "forward_values",
            Self::Vjp => "vjp",
            Self::FiniteDifference => "finite_difference",
            Self::AnalyticIdentity => "analytic_identity",
            Self::HigherOrder => "higher_order",
            Self::ExpectedError => "expected_error",
            Self::Alias => "alias",
            Self::GradientState => "gradient_state",
            Self::Dispatch => "dispatch",
            Self::Cache => "cache",
            Self::Lifetime => "lifetime",
            Self::Harness => "harness",
            Self::AccuracyOracle => "accuracy_oracle",
            Self::GradientOracle => "gradient_oracle",
            Self::CanonicalInvariance => "canonical_invariance",
        }
    }
}

/// The checks of a forward-only seed: result structure, then result values.
pub(crate) const FORWARD_VALUES: &[CheckKind] =
    &[CheckKind::ForwardStructure, CheckKind::ForwardValues];

/// The checks of a gradient seed: the VJP, then the gradient state.
pub(crate) const VJP_VALUES: &[CheckKind] = &[CheckKind::Vjp, CheckKind::GradientState];

/// Schema status for one check or summary.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum CheckStatus {
    Pass,
    Fail,
    Unsupported,
    Skipped,
    Inconclusive,
    HarnessError,
}

impl CheckStatus {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
            Self::Unsupported => "unsupported",
            Self::Skipped => "skipped",
            Self::Inconclusive => "inconclusive",
            Self::HarnessError => "harness_error",
        }
    }
}
