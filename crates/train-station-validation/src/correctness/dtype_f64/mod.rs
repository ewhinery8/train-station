//! The F64 and F32<->F64 matrix: cases, ledger rows and their shared scenario table.
//!
//! Each family below runs the same LibTorch recipe as its F32 base operation (the
//! operand dtype selects the kernel) and is judged by the double-double oracle, so the
//! F32 matrix and its ledger stay untouched. A scenario names one case; the ledger rows
//! and the seed cases are both generated from the scenario table, so they cannot drift.

pub(in crate::correctness) mod attention;
mod attr;
mod binary;
mod cast;
pub(in crate::correctness) mod cross_entropy;
mod families;
mod force;
mod leaf;
mod logsumexp;
mod moment;
mod norm;
mod normalization;
mod operand;
mod pointwise;
mod pow;
mod projection;
mod reduce;
mod softmax;
#[cfg(test)]
mod tests;
mod unary;
mod values;

use crate::correctness::shipping::{DISPATCH_CHECKS, ERROR_CHECKS, FORWARD_CHECKS, VJP_CHECKS};
use crate::correctness::{CheckKind, EquivalenceKind, ObligationKind};
#[cfg(test)]
use families::{FAMILIES, GAP_FAMILY, scenarios, unsupported_operations};
pub(super) use families::{family_cases, forces_each_path, is_f64_family, ledger_rows, row_dtype};
pub(super) use force::force_configs;
pub(super) use leaf::{leaf_targets, logical_operands};

/// The scenario whose F64 scalar does not outrank a dimensioned F32 operand: the call runs the
/// F32 kernels on the rounded scalar and returns F32.
pub(super) const NARROWED_SCENARIO: &str = "mixed_zero_dim_f64";

/// Whether the fixture is a binary call of a rank-zero F64 scalar and a dimensioned F32 operand.
pub(super) fn narrows_scalar(fixture: &crate::Fixture) -> bool {
    logical_operands(fixture)
        .is_ok_and(|operands| super::oracle::narrowed_scalar(&operands).is_some())
}

pub(super) use operand::{Operand, fixture};
use train_station::ErrorKind;

/// What a scenario expects of the call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Expect {
    Value,
    Error(ErrorKind),
}

/// One case of the matrix.
#[derive(Clone, Debug)]
pub(super) struct Scenario {
    pub name: String,
    pub order: u32,
    pub operands: Vec<Operand>,
    /// The case's attribute bytes (`gelu` approximation, `leaky_relu` slope, `clamp` bounds).
    pub attributes: Vec<u8>,
    pub seed: Option<Vec<f64>>,
    pub expect: Expect,
    pub checks: &'static [CheckKind],
    pub kind: ObligationKind,
    pub equivalence: EquivalenceKind,
}

impl Scenario {
    /// A forward case judged against LibTorch and the oracle.
    pub(super) fn forward(name: impl Into<String>, operands: Vec<Operand>) -> Self {
        Self {
            name: name.into(),
            order: 0,
            operands,
            attributes: Vec::new(),
            seed: None,
            expect: Expect::Value,
            checks: FORWARD_CHECKS,
            kind: ObligationKind::SupportedDomain,
            equivalence: EquivalenceKind::Direct,
        }
    }

    /// A VJP case with an F64 seed of the output's length (taken from the oracle's own output).
    pub(super) fn vjp(family: &str, name: impl Into<String>, operands: Vec<Operand>) -> Self {
        let seed_len = output_len(family, &operands);
        let mut seed = values::seeds(seed_len, 11 + seed_len as u64);
        let wide: Vec<_> = operands.iter().map(Operand::wide_operand).collect();

        if family == "cast_f64_to_f32" || super::oracle::narrowed_scalar(&wide).is_some() {
            // The output is F32 (a narrowing cast, or an F32 vector with an F64 scalar), so its
            // cotangent is an F32 tensor.
            for value in &mut seed {
                *value = f64::from(*value as f32);
            }
        }

        Self {
            seed: Some(seed),
            order: 1,
            checks: VJP_CHECKS,
            ..Self::forward(name, operands)
        }
    }

    pub(super) fn error(name: impl Into<String>, operands: Vec<Operand>, kind: ErrorKind) -> Self {
        Self {
            expect: Expect::Error(kind),
            checks: ERROR_CHECKS,
            ..Self::forward(name, operands)
        }
    }

    /// The case with these attribute bytes.
    pub(super) fn with_attributes(mut self, attributes: Vec<u8>) -> Self {
        self.attributes = attributes;
        self
    }

    /// The case with an explicit cotangent in place of the generated one.
    pub(super) fn seeded(mut self, seed: Vec<f64>) -> Self {
        self.seed = Some(seed);
        self
    }

    /// A gradient judged against LibTorch alone: the F64 oracle does not score a nonfinite
    /// gradient, so the row carries the parity checks.
    pub(super) fn parity(mut self) -> Self {
        self.checks = crate::correctness::edge_matrix::VJP_PARITY_CHECKS;
        self
    }

    /// [`Self::parity`] when `condition` holds.
    pub(super) fn parity_if(self, condition: bool) -> Self {
        if condition { self.parity() } else { self }
    }

    pub(super) fn dispatch(mut self) -> Self {
        self.checks = DISPATCH_CHECKS;
        self
    }
}

/// Output element count of the family on these operands.
fn output_len(family: &str, operands: &[Operand]) -> usize {
    if matches!(
        family,
        "gelu_f64"
            | "leaky_relu_f64"
            | "clamp_f64"
            | "pow_scalar_f64"
            | "softmax_f64"
            | "log_softmax_f64"
            | "layer_norm_f64"
            | "rms_norm_f64"
    ) {
        // Same-shape and attribute-independent: one output element per logical input element.
        return operands
            .first()
            .map_or(0, |operand| operand.wide_operand().values.len());
    }

    let wide: Vec<_> = operands.iter().map(Operand::wide_operand).collect();
    super::oracle::forward_targets(family, &wide).map_or(0, |forward| forward.targets.len())
}
