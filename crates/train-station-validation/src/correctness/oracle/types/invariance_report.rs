//! The canonical-invariance verdict of one case.

use super::{CanonicalKind, OracleStatus};

/// Canonical-invariance outcome for one case.
#[derive(Clone, Debug, PartialEq)]
pub struct InvarianceReport {
    status: OracleStatus,
    canonical_kind: CanonicalKind,
    configs_compared: u32,
    bitwise_mismatches: u32,
    hardware_deferred: u32,
    ineligible: u32,
    fusion_note: &'static str,
    reason: Option<String>,
    compared: Vec<String>,
    /// Path ids from forces whose forward bits matched, and whose VJP matched
    /// when a gradient baseline was supplied. Mismatches, ineligible forces,
    /// and hardware-deferred configs are absent.
    matched_paths: Vec<crate::worker::PathId>,
}

impl InvarianceReport {
    pub fn skipped(reason: &'static str) -> Self {
        Self {
            status: OracleStatus::Inconclusive,
            canonical_kind: CanonicalKind::Canonical,
            configs_compared: 0,
            bitwise_mismatches: 0,
            hardware_deferred: 0,
            ineligible: 0,
            fusion_note: "fusion_not_shipped",
            reason: Some(reason.to_string()),
            compared: Vec::new(),
            matched_paths: Vec::new(),
        }
    }

    /// Build a report from sweep counts. `ineligible > 0` fails even when bits match.
    pub fn from_counts(
        canonical_kind: CanonicalKind,
        configs_compared: u32,
        bitwise_mismatches: u32,
        hardware_deferred: u32,
        ineligible: u32,
    ) -> Self {
        Self::from_counts_named(
            canonical_kind,
            (
                configs_compared,
                bitwise_mismatches,
                hardware_deferred,
                ineligible,
            ),
            None,
        )
    }

    /// Like [`Self::from_counts`], naming the first ineligible configuration when present.
    pub fn from_counts_named(
        canonical_kind: CanonicalKind,
        counts: (u32, u32, u32, u32),
        ineligible_configuration: Option<String>,
    ) -> Self {
        let (configs_compared, bitwise_mismatches, hardware_deferred, ineligible) = counts;

        let status = if ineligible > 0 {
            OracleStatus::Fail
        } else if configs_compared == 0 && hardware_deferred > 0 {
            OracleStatus::Inconclusive
        } else {
            match canonical_kind {
                CanonicalKind::Canonical if bitwise_mismatches == 0 => OracleStatus::Pass,
                CanonicalKind::Canonical => OracleStatus::Fail,
                CanonicalKind::NonCanonicalPending84 => OracleStatus::Pass,
            }
        };

        let reason = if ineligible > 0 {
            Some(match ineligible_configuration {
                Some(name) => format!("ineligible configuration: {name}"),
                None => format!("ineligible configurations: {ineligible}"),
            })
        } else if configs_compared == 0 && hardware_deferred > 0 {
            Some("all force configs hardware-deferred".to_string())
        } else if bitwise_mismatches > 0 && canonical_kind == CanonicalKind::NonCanonicalPending84 {
            Some(format!(
                "non-canonical differences reported ({bitwise_mismatches}); pending 84"
            ))
        } else {
            None
        };

        Self {
            status,
            canonical_kind,
            configs_compared,
            bitwise_mismatches,
            hardware_deferred,
            ineligible,
            fusion_note: "fusion_not_shipped",
            reason,
            compared: Vec::new(),
            matched_paths: Vec::new(),
        }
    }

    pub fn with_compared(mut self, compared: Vec<String>) -> Self {
        self.compared = compared;
        self
    }

    pub fn with_matched_paths(mut self, matched_paths: Vec<crate::worker::PathId>) -> Self {
        self.matched_paths = matched_paths;
        self
    }

    #[inline]
    pub const fn status(&self) -> OracleStatus {
        self.status
    }

    #[inline]
    pub const fn canonical_kind(&self) -> CanonicalKind {
        self.canonical_kind
    }

    #[inline]
    pub const fn configs_compared(&self) -> u32 {
        self.configs_compared
    }

    #[inline]
    pub const fn bitwise_mismatches(&self) -> u32 {
        self.bitwise_mismatches
    }

    #[inline]
    pub const fn hardware_deferred(&self) -> u32 {
        self.hardware_deferred
    }

    #[inline]
    pub const fn ineligible(&self) -> u32 {
        self.ineligible
    }

    #[inline]
    pub const fn fusion_note(&self) -> &'static str {
        self.fusion_note
    }

    #[inline]
    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    #[inline]
    pub fn compared_configurations(&self) -> &[String] {
        &self.compared
    }

    #[inline]
    pub fn matched_paths(&self) -> &[crate::worker::PathId] {
        &self.matched_paths
    }
}
