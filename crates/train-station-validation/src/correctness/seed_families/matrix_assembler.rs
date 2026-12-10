//! The one case assembler of the matrix-driven seed families (gather, mask, scatter, join).

use train_station::ErrorKind;

use super::fixture_parts::Built;
use super::spec;
use crate::ValidationError;
use crate::contract::ValidationOperation;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::{CheckKind, EquivalenceKind};

/// What a matrix row asks of its cases, whichever family's `Mode` it came from.
#[derive(Clone, Copy)]
pub(super) enum Outcome {
    /// One forward case.
    Forward,
    /// A forward case and a seeded VJP case.
    Gradient,
    /// One case in which both workers fail with this operation error kind.
    Error(ErrorKind),
}

/// How one case of a row is checked and recorded.
pub(super) struct Recipe {
    pub checks: &'static [CheckKind],
    pub equivalence: EquivalenceKind,
    /// The ledger obligation the case answers; `None` for a family that records none per case.
    pub obligation: Option<String>,
}

/// The scenario table of one family.
pub(super) struct Matrix<'a, R> {
    pub family: &'a str,
    pub path: &'a str,
    pub rows: &'a [R],
    /// The scenario name and outcome of one row.
    pub describe: fn(&R) -> (&'static str, Outcome),
}

/// The seed cases of the family: every scenario of the matrix, built exactly once.
///
/// `recipe` gives the checks, equivalence and obligation of one row at one derivative order.
pub(super) fn assemble_matrix<V: ValidationOperation, R>(
    matrix: &Matrix<'_, R>,
    scenarios: Vec<Built>,
    recipe: &dyn Fn(&R, u32) -> Recipe,
) -> Result<Vec<SeedCase>, ValidationError> {
    let Matrix {
        family,
        path,
        rows,
        describe,
    } = matrix;

    if scenarios.len() != rows.len()
        || rows.iter().any(|row| {
            scenarios
                .iter()
                .filter(|item| item.scenario == describe(row).0)
                .count()
                != 1
        })
    {
        return Err(ValidationError::setup(format!(
            "{family} seed scenarios do not match the scenario matrix"
        )));
    }

    let contract = V::contract();
    let mut cases = Vec::new();
    for item in scenarios {
        let row = rows
            .iter()
            .find(|row| describe(row).0 == item.scenario)
            .ok_or_else(|| ValidationError::setup("scenario vanished"))?;
        let outcome = describe(row).1;
        let one = |order: u32, seed: Option<Vec<f32>>| {
            let recipe = recipe(row, order);
            let error = matches!(outcome, Outcome::Error(_));
            let mut case = order_case(
                contract,
                (family, path, item.scenario),
                spec(
                    &item.fixture,
                    (item.attributes.clone(), order, seed, error),
                    (recipe.checks, recipe.equivalence),
                ),
            );
            if let Outcome::Error(kind) = outcome {
                case.expected_error_kind = Some(kind);
            }

            if let Some(obligation) = recipe.obligation {
                case.obligation_ids = vec![obligation];
            }

            case
        };
        cases.push(one(0, None));

        if matches!(outcome, Outcome::Gradient) {
            let seed = item
                .seed
                .ok_or_else(|| ValidationError::setup("gradient scenario needs a seed"))?;
            cases.push(one(1, Some(seed)));
        }
    }

    Ok(cases)
}
