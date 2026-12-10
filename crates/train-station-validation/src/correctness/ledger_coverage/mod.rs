//! Reconcile required ledger checks, including allowed 88 inconclusives.

use super::{CheckKind, CheckStatus, LedgerRow};
use crate::ValidationError;

/// Certified-uncertainty or nonsmooth inconclusives. A `Fail` is never one of these.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum InconclusiveAllowance {
    /// `oracle-inconclusive rounding midpoint` or `oracle-inconclusive bound`.
    Midpoint,
    /// `no VJP oracle (or nonsmooth/not applicable)`.
    Nonsmooth,
}

impl InconclusiveAllowance {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Midpoint => "oracle midpoint within certified uncertainty",
            Self::Nonsmooth => "nonsmooth point",
        }
    }
}

/// Map an inconclusive reason string. Any other status returns `None`.
#[inline]
pub fn inconclusive_allowance(
    status: CheckStatus,
    reason: Option<&str>,
) -> Option<InconclusiveAllowance> {
    if status != CheckStatus::Inconclusive {
        return None;
    }
    allowance_text(reason)
}

/// Same list as [`inconclusive_allowance`], for string statuses outside the ledger.
#[inline]
pub fn allowance_text(reason: Option<&str>) -> Option<InconclusiveAllowance> {
    match reason {
        Some("oracle-inconclusive rounding midpoint") | Some("oracle-inconclusive bound") => {
            Some(InconclusiveAllowance::Midpoint)
        }
        Some("no VJP oracle (or nonsmooth/not applicable)") => {
            Some(InconclusiveAllowance::Nonsmooth)
        }
        _ => None,
    }
}

/// Reconciled coverage counts for a completed or incomplete run.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CoverageCounts {
    required: u64,
    passed: u64,
    failed: u64,
    unsupported: u64,
    skipped: u64,
    inconclusive: u64,
    harness_errors: u64,
    pending: u64,
    workspace_divergence: u64,
    allowed_midpoint: u64,
    allowed_nonsmooth: u64,
    certified_native_errors: u64,
}

impl CoverageCounts {
    pub const fn tally(
        required_passed: (u64, u64),
        defects: (u64, u64, u64, u64),
        rest: (u64, u64),
    ) -> Self {
        Self {
            required: required_passed.0,
            passed: required_passed.1,
            failed: defects.0,
            unsupported: defects.1,
            skipped: defects.2,
            inconclusive: defects.3,
            harness_errors: rest.0,
            pending: rest.1,
            workspace_divergence: 0,
            allowed_midpoint: 0,
            allowed_nonsmooth: 0,
            certified_native_errors: 0,
        }
    }

    #[inline]
    pub const fn required(self) -> u64 {
        self.required
    }

    #[inline]
    pub const fn passed(self) -> u64 {
        self.passed
    }

    #[inline]
    pub const fn failed(self) -> u64 {
        self.failed
    }

    #[inline]
    pub const fn unsupported(self) -> u64 {
        self.unsupported
    }

    #[inline]
    pub const fn skipped(self) -> u64 {
        self.skipped
    }

    #[inline]
    pub const fn inconclusive(self) -> u64 {
        self.inconclusive
    }

    #[inline]
    pub const fn harness_errors(self) -> u64 {
        self.harness_errors
    }

    #[inline]
    pub const fn pending(self) -> u64 {
        self.pending
    }

    /// `WorkspaceDivergence` rows in the reconciled slice.
    #[inline]
    pub const fn workspace_divergence(self) -> u64 {
        self.workspace_divergence
    }

    /// Allowed midpoint/bound inconclusives. These also count as passed.
    #[inline]
    pub const fn allowed_midpoint(self) -> u64 {
        self.allowed_midpoint
    }

    /// Allowed nonsmooth inconclusives. These also count as passed.
    #[inline]
    pub const fn allowed_nonsmooth(self) -> u64 {
        self.allowed_nonsmooth
    }

    /// Required obligations satisfied by verified native-error exceptions; raw rows remain Fail.
    #[inline]
    pub const fn certified_native_errors(self) -> u64 {
        self.certified_native_errors
    }

    /// Advertised-domain validation: every required supported check passed.
    /// Allowed inconclusives count as passed. Any other inconclusive blocks.
    #[inline]
    pub const fn validated_supported_domain(self) -> bool {
        self.required > 0
            && self.failed == 0
            && self.unsupported == 0
            && self.skipped == 0
            && self.inconclusive == 0
            && self.harness_errors == 0
            && self.pending == 0
            && self.passed == self.required
    }
}

/// One observed check used to reconcile the ledger.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ObservedCheck {
    pub kind: CheckKind,
    pub status: CheckStatus,
    /// Set only for an allowed inconclusive. Ignored unless `status` is inconclusive.
    pub allowance: Option<InconclusiveAllowance>,
    pub certified: Option<super::NativeErrorAcceptance>,
}

impl ObservedCheck {
    #[inline]
    const fn accepted_native_error(self) -> bool {
        matches!(self.kind, CheckKind::Vjp)
            && matches!(self.status, CheckStatus::Fail)
            && self.certified.is_some()
    }
}

/// Counts required supported-domain and workspace-divergence checks. `unsupported` never passes.
pub fn reconcile(
    rows: &[&LedgerRow],
    observed: &[Vec<ObservedCheck>],
) -> Result<CoverageCounts, ValidationError> {
    if rows.len() != observed.len() {
        return Err(ValidationError::setup("ledger observation arity mismatch"));
    }

    let mut counts = CoverageCounts {
        required: 0,
        passed: 0,
        failed: 0,
        unsupported: 0,
        skipped: 0,
        inconclusive: 0,
        harness_errors: 0,
        pending: 0,
        workspace_divergence: 0,
        allowed_midpoint: 0,
        allowed_nonsmooth: 0,
        certified_native_errors: 0,
    };

    for (row, checks) in rows.iter().zip(observed) {
        if row.kind().is_workspace_divergence() {
            counts.workspace_divergence += 1;
        }
        if !row.kind().is_required() {
            continue;
        }

        for expected in row.checks() {
            counts.required += 1;
            let found = checks
                .iter()
                .find(|item| {
                    item.kind == *expected
                        && item.status != CheckStatus::Pass
                        && !item.accepted_native_error()
                })
                .or_else(|| {
                    checks
                        .iter()
                        .find(|item| item.kind == *expected && item.accepted_native_error())
                })
                .or_else(|| checks.iter().find(|item| item.kind == *expected));

            if found.is_some_and(|item| item.accepted_native_error()) {
                counts.certified_native_errors += 1;
                counts.passed += 1;
                continue;
            }

            match found.map(|item| item.status) {
                Some(CheckStatus::Pass) => counts.passed += 1,
                Some(CheckStatus::Fail) => counts.failed += 1,
                Some(CheckStatus::Unsupported) => counts.unsupported += 1,
                Some(CheckStatus::Skipped) => counts.skipped += 1,
                Some(CheckStatus::Inconclusive) => note_inconclusive(&mut counts, found),
                Some(CheckStatus::HarnessError) => counts.harness_errors += 1,
                None => counts.pending += 1,
            }
        }
    }

    Ok(counts)
}

fn note_inconclusive(counts: &mut CoverageCounts, found: Option<&ObservedCheck>) {
    match found.and_then(|item| item.allowance) {
        Some(InconclusiveAllowance::Midpoint) => {
            counts.allowed_midpoint += 1;
            counts.passed += 1;
        }
        Some(InconclusiveAllowance::Nonsmooth) => {
            counts.allowed_nonsmooth += 1;
            counts.passed += 1;
        }
        None => counts.inconclusive += 1,
    }
}

#[cfg(test)]
mod tests;
