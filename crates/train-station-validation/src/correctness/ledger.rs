//! Authoritative coverage: family × dtype × device × order × path × scenario.

use super::CheckKind;

/// Whether a ledger row is required for the advertised shipping domain.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ObligationKind {
    /// Must pass against the reference; `unsupported` does not satisfy this check.
    SupportedDomain,
    /// Workspace policy diverges from the reference; required for our contract,
    /// not as unmodified oracle equivalence.
    WorkspaceDivergence,
    /// Recorded future work; not required for this profile's validated label.
    FutureGap,
    /// Reference cannot represent the case; annotate, do not count as pass.
    ReferenceGap,
}

impl ObligationKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SupportedDomain => "supported_domain",
            Self::WorkspaceDivergence => "workspace_divergence",
            Self::FutureGap => "future_gap",
            Self::ReferenceGap => "reference_gap",
        }
    }

    #[inline]
    pub const fn is_required(self) -> bool {
        matches!(self, Self::SupportedDomain | Self::WorkspaceDivergence)
    }

    #[inline]
    pub const fn is_workspace_divergence(self) -> bool {
        matches!(self, Self::WorkspaceDivergence)
    }
}

/// Candidate-to-reference mapping class for one case.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum EquivalenceKind {
    Direct,
    Functional,
    Normalized,
    NativeContractOnly,
    WorkspaceDivergence,
}

impl EquivalenceKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Functional => "functional",
            Self::Normalized => "normalized",
            Self::NativeContractOnly => "native_contract_only",
            Self::WorkspaceDivergence => "workspace_divergence",
        }
    }
}

/// Reference capability annotation. Never used to shrink the required set.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ReferenceNote {
    Available,
    Unavailable,
    NormalizedOracle,
}

impl ReferenceNote {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Available => "available",
            Self::Unavailable => "unavailable",
            Self::NormalizedOracle => "normalized",
        }
    }
}

/// One coverage obligation.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct LedgerRow {
    id: String,
    family: String,
    dtype: &'static str,
    device: &'static str,
    derivative_order: u32,
    path: String,
    scenario: String,
    kind: ObligationKind,
    reference: ReferenceNote,
    checks: &'static [CheckKind],
}

impl LedgerRow {
    #[inline]
    pub fn id(&self) -> &str {
        &self.id
    }

    #[inline]
    pub fn family(&self) -> &str {
        &self.family
    }

    #[inline]
    pub const fn dtype(&self) -> &'static str {
        self.dtype
    }

    #[inline]
    pub const fn device(&self) -> &'static str {
        self.device
    }

    #[inline]
    pub const fn derivative_order(&self) -> u32 {
        self.derivative_order
    }

    #[inline]
    pub fn path(&self) -> &str {
        &self.path
    }

    #[inline]
    pub fn scenario(&self) -> &str {
        &self.scenario
    }

    #[inline]
    pub const fn kind(&self) -> ObligationKind {
        self.kind
    }

    #[inline]
    pub const fn reference(&self) -> ReferenceNote {
        self.reference
    }

    #[inline]
    pub const fn checks(&self) -> &'static [CheckKind] {
        self.checks
    }

    pub fn new(
        identity: (&str, u32, &str, &str),
        kind: ObligationKind,
        note: (ReferenceNote, &'static [CheckKind]),
    ) -> Self {
        let (family, derivative_order, path, scenario) = identity;
        Self::new_typed(
            (family, derivative_order, path, scenario, "f32"),
            kind,
            note,
        )
    }

    pub(crate) fn new_typed(
        identity: (&str, u32, &str, &str, &'static str),
        kind: ObligationKind,
        note: (ReferenceNote, &'static [CheckKind]),
    ) -> Self {
        let (family, derivative_order, path, scenario, dtype) = identity;
        let (reference, checks) = note;
        let mut check_names: Vec<&str> = checks.iter().map(|kind| kind.as_str()).collect();
        check_names.sort_unstable();
        Self {
            id: format!(
                "{family}/{dtype}/cpu/{derivative_order}/{path}/{scenario}/{}",
                check_names.join("+")
            ),
            family: family.to_string(),
            dtype,
            device: "cpu",
            derivative_order,
            path: path.to_string(),
            scenario: scenario.to_string(),
            kind,
            reference,
            checks,
        }
    }
}

/// Coverage ledger. Required set is the shipping matrix, not candidate∩reference.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Ledger {
    rows: Vec<LedgerRow>,
}

impl Ledger {
    #[inline]
    pub fn rows(&self) -> &[LedgerRow] {
        &self.rows
    }

    pub fn for_family(&self, family: &str) -> impl Iterator<Item = &LedgerRow> {
        self.rows.iter().filter(move |row| row.family == family)
    }

    pub fn required(&self) -> impl Iterator<Item = &LedgerRow> {
        self.rows.iter().filter(|row| row.kind.is_required())
    }

    pub(crate) fn from_rows(rows: Vec<LedgerRow>) -> Self {
        debug_assert!(
            {
                let mut ids: Vec<&str> = rows.iter().map(|row| row.id.as_str()).collect();
                ids.sort_unstable();
                ids.windows(2).all(|pair| pair[0] != pair[1])
            },
            "shipping ledger obligation ids must be unique"
        );
        Self { rows }
    }
}
