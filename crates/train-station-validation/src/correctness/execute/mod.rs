//! Execution and comparisons for one V3 case.

pub(super) mod accuracy;
pub(in crate::correctness) mod copy_public;
mod dtype_arg;
mod extrema;
mod generic;
mod gradient_state;
mod helpers;
mod int;
mod join_typed;
mod masked_typed;
mod pow_mixed;
mod scan;
mod scatter_typed;
mod select;
mod selection_typed;
mod set_index_typed;
#[cfg(test)]
mod tests;
mod tracked_views;
mod view_dispatch;
mod where_typed;
mod wide;
pub(crate) use wide::wide_gradient_policy;
mod wide_oracle;

mod complex;
mod floor_remainder;
mod half;
mod half_arithmetic;
mod half_div_floor;
mod half_equality;
mod half_fmod;
pub(in crate::correctness) mod half_quotient;
mod half_remainder;

mod cast_gradient;
mod scalar_rhs;
mod ternary_typed;
#[cfg(test)]
pub(super) use cast_gradient::{rows as cast_gradient_rows, scenario_of as cast_gradient_scenario};
mod allocation;
mod construction;
mod construction_constant;
mod construction_linspace_extended;
mod construction_randint;
mod construction_randperm;

use crate::correctness::cases::SeedCase;
use crate::correctness::certificates::CertifiedNativeError;
use crate::correctness::oracle::AccuracyReport;
use crate::correctness::{CheckKind, CheckStatus, ComparisonOutcome};
use crate::worker::PathId;

pub(super) use generic::run_case;

pub(super) struct CheckRow {
    pub kind: CheckKind,
    pub status: CheckStatus,
    pub reason: Option<String>,
    pub comparison: Option<ComparisonOutcome>,
    pub paths: Vec<PathId>,
    pub evidence: Vec<u8>,
    pub accuracy: Option<AccuracyReport>,
    pub certified: Option<CertifiedNativeError>,
}

impl CheckRow {
    /// Row with no reason, comparison, dispatch paths, accuracy report or certificate.
    #[inline]
    pub(super) const fn new(kind: CheckKind, status: CheckStatus, evidence: Vec<u8>) -> Self {
        Self {
            kind,
            status,
            reason: None,
            comparison: None,
            paths: Vec::new(),
            evidence,
            accuracy: None,
            certified: None,
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn with_paths(mut self, paths: Vec<PathId>) -> Self {
        self.paths = paths;
        self
    }

    #[inline]
    #[must_use]
    pub(super) fn with_reason(mut self, reason: Option<String>) -> Self {
        self.reason = reason;
        self
    }

    #[inline]
    #[must_use]
    pub(super) fn with_comparison(mut self, comparison: Option<ComparisonOutcome>) -> Self {
        self.comparison = comparison;
        self
    }

    #[inline]
    #[must_use]
    pub(super) fn with_accuracy(mut self, accuracy: Option<AccuracyReport>) -> Self {
        self.accuracy = accuracy;
        self
    }

    #[inline]
    #[must_use]
    pub(super) fn with_certified(mut self, certified: Option<CertifiedNativeError>) -> Self {
        self.certified = certified;
        self
    }
}
