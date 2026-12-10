//! Case assembly of the scatter families.

use super::fixture_parts::Built;
use super::matrix_assembler::{Matrix, Outcome, Recipe, assemble_matrix};
use crate::ValidationError;
use crate::contract::ValidationOperation;
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::SeedCase;
use crate::correctness::scatter_matrix::{Mode, Scenario, matrix, scenario_row};
use crate::correctness::shipping::{ERROR_CHECKS, FORWARD_CHECKS, VJP_CHECKS};
use crate::correctness::{CheckKind, FORWARD_VALUES, VJP_VALUES};

/// The scenario name and outcome of one row of the scatter matrices.
fn describe(row: &Scenario) -> (&'static str, Outcome) {
    let outcome = match row.mode {
        Mode::Error(kind) => Outcome::Error(kind),
        Mode::Forward => Outcome::Forward,
        Mode::Gradient | Mode::Divergent => Outcome::Gradient,
    };
    (row.name, outcome)
}

/// The seed cases of `family`: every scenario of the matrix, built exactly once.
pub(super) fn assemble_scatter<V: ValidationOperation>(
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
            (Mode::Error(_), _) => (&[CheckKind::ExpectedError][..], ERROR_CHECKS),
            (_, 0) => (FORWARD_VALUES, FORWARD_CHECKS),
            _ => (VJP_VALUES, VJP_CHECKS),
        };
        let equivalence = if row.mode == Mode::Divergent && order == 1 {
            EquivalenceKind::WorkspaceDivergence
        } else {
            EquivalenceKind::Direct
        };

        Recipe {
            checks,
            equivalence,
            obligation: Some(
                scenario_row(family, (order, ledger_checks), row)
                    .id()
                    .to_string(),
            ),
        }
    })
}
