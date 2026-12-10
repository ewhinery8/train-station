//! Case assembly of the gather and mask seed families.

use super::fixture_parts::Built;
use super::matrix_assembler::{Matrix, Outcome, Recipe, assemble_matrix};
use crate::ValidationError;
use crate::contract::ValidationOperation;
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::SeedCase;
use crate::correctness::gather_mask_matrix::{Mode, Scenario, matrix};
use crate::correctness::shipping::{FORWARD_CHECKS, VJP_CHECKS};
use crate::correctness::{
    CheckKind, FORWARD_VALUES, LedgerRow, ObligationKind, ReferenceNote, VJP_VALUES,
};

/// The scenario name and outcome of one row of the gather and join matrices.
pub(super) fn describe(row: &Scenario) -> (&'static str, Outcome) {
    let outcome = match row.mode {
        Mode::Error(kind) => Outcome::Error(kind),
        Mode::Forward => Outcome::Forward,
        Mode::Gradient => Outcome::Gradient,
    };
    (row.name, outcome)
}

/// The seed cases of `family`: every scenario of the matrix, built exactly once.
pub(super) fn assemble<V: ValidationOperation>(
    family: &str,
    scenarios: Vec<Built>,
) -> Result<Vec<SeedCase>, ValidationError> {
    let (rows, path) = matrix(family);
    let table = Matrix {
        family,
        path,
        rows,
        describe,
    };
    assemble_matrix::<V, _>(&table, scenarios, &|row, order| {
        let (checks, ledger_checks) = match (row.mode, order) {
            (Mode::Error(_), _) => (
                &[CheckKind::ExpectedError][..],
                &[CheckKind::ExpectedError][..],
            ),
            (_, 0) => (FORWARD_VALUES, FORWARD_CHECKS),
            _ => (VJP_VALUES, VJP_CHECKS),
        };
        let obligation = LedgerRow::new_typed(
            (family, order, path, row.name, row.dtype),
            ObligationKind::SupportedDomain,
            (ReferenceNote::Available, ledger_checks),
        );
        Recipe {
            checks,
            equivalence: EquivalenceKind::Direct,
            obligation: Some(obligation.id().to_string()),
        }
    })
}
