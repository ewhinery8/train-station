//! The independent half `add`/`sub`/`mul`/`div` fixtures as ledger obligations and seed cases.
//!
//! Every fixture has a forward case. Since the shared single-rounding half switch every accepted
//! fixture
//! returns the independent single-rounding half, also the integer/Bool-half pairs that formerly
//! promoted to F32; the native conversion equals it except at the BF16 I64/U64 exact integer
//! midpoints, and the native ABI does not carry I128/U128. A refused fixture (a Bool subtraction)
//! is an expected-error case that both the core and LibTorch answer with a dtype error. A fixture
//! also has one seeded VJP case per seed, with every floating operand
//! tracked: `add` gives the seed to both operands and `sub` gives it to the first and its
//! negation to the second, `mul` and `div` the half products and quotients ATen's backward
//! formulas give (the cells whose single-element second operand is read by its original value
//! included), each in the operand's dtype.

use std::sync::OnceLock;

use super::{split_seed, vjp_scenario};
use crate::OperationContract;
use crate::contract::{AddValidation, SubValidation, ValidationOperation};
use crate::correctness::cases::SeedCase;
use crate::correctness::dtype_half::arithmetic::{
    Arithmetic, Scenario, Vjp, matches_cotangent, scenarios,
};
use crate::correctness::dtype_half::fmod_cases::{
    DTYPES, GRADIENT_INDEPENDENT, GRADIENT_PARITY, seed_values, tracked,
};
use crate::correctness::dtype_half::quotient_cases::{Disposition, label};
use crate::correctness::shipping::ERROR_CHECKS;
use crate::correctness::{EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::worker::EncodedTensor;

/// The fixtures of `operation` are built once; every case and ledger row reads the same list.
fn fixtures(operation: Arithmetic) -> &'static [Scenario] {
    static ROWS: [OnceLock<Vec<Scenario>>; 4] = [const { OnceLock::new() }; 4];

    ROWS[operation as usize].get_or_init(|| scenarios(operation))
}

fn path(operation: Arithmetic) -> String {
    format!("{}_cpu_scalar", operation.name())
}

fn contract(operation: Arithmetic) -> OperationContract {
    match operation {
        Arithmetic::Add => AddValidation::contract(),
        Arithmetic::Sub => SubValidation::contract(),
        Arithmetic::Mul => crate::contract::MulValidation::contract(),
        Arithmetic::Div => crate::contract::DivValidation::contract(),
    }
    .dtypes(DTYPES)
}

/// Whether the accepted fixture has independently defined seeded storage-leaf cotangents.
fn has_vjps(fixture: &Scenario) -> bool {
    !fixture.vjps.is_empty()
}

/// Whether every cotangent of `vjp` has a native expectation equal to the independent one. The
/// BF16 I64/U64 exact integer midpoint differs between LibTorch's double rounding and the core's
/// single rounding, and a cotangent that depends on it stands on the independent value alone.
fn has_native_gradient(vjp: &Vjp) -> bool {
    [&vjp.first, &vjp.second]
        .into_iter()
        .flatten()
        .all(|cotangent| {
            cotangent
                .native
                .as_ref()
                .is_some_and(|native| matches_cotangent(cotangent, cotangent.dtype, native))
        })
}

/// The classification of an accepted fixture against the native conversion.
fn disposition(fixture: &Scenario) -> Option<Disposition> {
    let expected = fixture.expected.as_ref()?;

    Some(Disposition::classify(
        fixture.native.as_ref(),
        (expected, fixture.half),
    ))
}

/// The fixture and, for a VJP case, the seed a scenario names.
pub(in crate::correctness) fn named(
    scenario: &str,
) -> Option<(&'static Scenario, Option<&'static Vjp>)> {
    let (name, seed_name) = split_seed(scenario);
    let operation = Arithmetic::ALL
        .into_iter()
        .find(|operation| name.starts_with(&format!("half_{}_", operation.name())))?;
    let fixture = fixtures(operation)
        .iter()
        .find(|fixture| label(&fixture.name) == name)?;
    let vjp = match seed_name {
        Some(seed_name) => Some(fixture.vjps.iter().find(|vjp| vjp.seed_name == seed_name)?),
        None => None,
    };

    Some((fixture, vjp))
}

/// The forward tensor the capability returns on `fixture`: the independent single-rounding half,
/// which the native half equals wherever the native ABI carries the operands. A refused fixture
/// has no case this accessor serves.
pub(in crate::correctness) fn accepted(fixture: &Scenario) -> &EncodedTensor {
    fixture
        .expected
        .as_ref()
        .expect("a refused fixture is an expected-error case")
}

/// Whether `case` is a half arithmetic fixture case rather than one of the original half cases.
pub(in crate::correctness) fn is_fixture_case(case: &SeedCase) -> bool {
    Arithmetic::ALL.into_iter().any(|operation| {
        operation.name() == case.family
            && case
                .scenario
                .starts_with(&format!("half_{}_", operation.name()))
    })
}

/// Whether the forced-path copies of this case exist: forward cases only. Half calls have only
/// serial configurations, so the forced kernels are the three ISA entries and the portable one.
pub(in crate::correctness) fn forces_path(case: &SeedCase) -> bool {
    case.derivative_order == 0 || !is_fixture_case(case)
}

fn forward_row(operation: Arithmetic, fixture: &Scenario) -> LedgerRow {
    let (kind, reference, checks) = match disposition(fixture) {
        Some(disposition) => disposition.obligation(fixture.native.is_some()),
        None => (
            ObligationKind::SupportedDomain,
            ReferenceNote::Available,
            ERROR_CHECKS,
        ),
    };

    LedgerRow::new_typed(
        (
            operation.name(),
            0,
            &path(operation),
            &label(&fixture.name),
            fixture.half,
        ),
        kind,
        (reference, checks),
    )
}

fn gradient_row(operation: Arithmetic, fixture: &Scenario, vjp: &Vjp) -> LedgerRow {
    let (kind, reference, checks) = if has_native_gradient(vjp) {
        (
            ObligationKind::SupportedDomain,
            ReferenceNote::Available,
            GRADIENT_PARITY,
        )
    } else {
        (
            ObligationKind::WorkspaceDivergence,
            ReferenceNote::Unavailable,
            GRADIENT_INDEPENDENT,
        )
    };

    LedgerRow::new_typed(
        (
            operation.name(),
            1,
            &path(operation),
            &vjp_scenario(&label(&fixture.name), vjp.seed_name),
            fixture.half,
        ),
        kind,
        (reference, checks),
    )
}

/// The obligations of the four operations: a forward row per fixture, then a gradient row per seed of
/// the fixtures with plain operands.
pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    let mut rows = Vec::new();
    for operation in Arithmetic::ALL {
        rows.extend(
            fixtures(operation)
                .iter()
                .map(|fixture| forward_row(operation, fixture)),
        );
        for fixture in fixtures(operation)
            .iter()
            .filter(|fixture| has_vjps(fixture))
        {
            rows.extend(
                fixture
                    .vjps
                    .iter()
                    .map(|vjp| gradient_row(operation, fixture, vjp)),
            );
        }
    }

    rows
}

fn case(operation: Arithmetic, fixture: &Scenario, vjp: Option<&Vjp>) -> SeedCase {
    let (scenario, ledger, gradient_fixture) = match vjp {
        Some(vjp) => (
            vjp_scenario(&label(&fixture.name), vjp.seed_name),
            gradient_row(operation, fixture, vjp),
            Some(tracked(&fixture.fixture)),
        ),
        None => (label(&fixture.name), forward_row(operation, fixture), None),
    };
    let equivalence = if ledger.kind().is_workspace_divergence() {
        EquivalenceKind::WorkspaceDivergence.as_str()
    } else {
        EquivalenceKind::Direct.as_str()
    };
    let refused = fixture.expected.is_none();

    SeedCase {
        case_id: format!(
            "{}-{scenario}-{}",
            operation.name(),
            u32::from(vjp.is_some())
        ),
        family: operation.name().to_string(),
        path: path(operation),
        contract: contract(operation),
        fixture: gradient_fixture.unwrap_or_else(|| fixture.fixture.clone()),
        attributes: Vec::new(),
        scenario,
        obligation_ids: vec![ledger.id().to_string()],
        derivative_order: u32::from(vjp.is_some()),
        expected_error: refused,
        expected_error_kind: refused.then_some(train_station::ErrorKind::Dtype),
        seed: vjp.map(|vjp| seed_values(fixture.half, &vjp.seed)),
        seed_wide: None,
        force_path: None,
        checks: ledger.checks().to_vec(),
        equivalence,
        gap: false,
    }
}

/// The seed cases of `operation`: one forward case per fixture, then one VJP case per seed of the
/// fixtures with plain operands.
pub(in crate::correctness) fn cases(operation: Arithmetic) -> Vec<SeedCase> {
    let mut cases: Vec<SeedCase> = fixtures(operation)
        .iter()
        .map(|fixture| case(operation, fixture, None))
        .collect();
    for fixture in fixtures(operation)
        .iter()
        .filter(|fixture| has_vjps(fixture))
    {
        cases.extend(
            fixture
                .vjps
                .iter()
                .map(|vjp| case(operation, fixture, Some(vjp))),
        );
    }

    cases
}

#[cfg(test)]
mod tests;
