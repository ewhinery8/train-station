//! The independent F32/F64 floor `remainder` fixtures as `remainder` ledger obligations and seed
//! cases.
//!
//! Every fixture has a forward case judged against the independent expectation, which the
//! capability equals bit for bit (any NaN equals any NaN), and against LibTorch's
//! `at::remainder` wherever the native lane answers: a fixture holding a finite pair whose
//! quotient overflows the dtype is judged by the independent expectation alone (the recorded vector
//! lane exception). A fixture with plain operands also has one seeded VJP case per seed with
//! every floating operand tracked: the dividend gradient is the seed and the divisor gradient is
//! `-seed * floor_quotient(dividend, divisor)`, each in the operand's dtype.

use std::sync::OnceLock;

use super::{split_seed, vjp_scenario};
use crate::OperationContract;
use crate::contract::{RemainderValidation, ValidationOperation};
use crate::correctness::cases::SeedCase;
use crate::correctness::dtype_half::equality::number;
use crate::correctness::dtype_half::floor_remainder::{Scenario, matches_cotangent, scenarios};
use crate::correctness::dtype_half::fmod::Vjp;
use crate::correctness::dtype_half::fmod_cases::{GRADIENT_INDEPENDENT, GRADIENT_PARITY, tracked};
use crate::correctness::dtype_half::quotient_cases::label;
use crate::correctness::{CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::worker::EncodedTensor;

const OPERATION: &str = "remainder";
const PATH: &str = "remainder_cpu_scalar";

const PARITY: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
];
const INDEPENDENT: &[CheckKind] = &[CheckKind::AccuracyOracle];

/// The fixtures are built once; every case and ledger row reads the same list.
fn fixtures() -> &'static [Scenario] {
    static ROWS: OnceLock<Vec<Scenario>> = OnceLock::new();
    ROWS.get_or_init(scenarios)
}

/// Whether `fixture` has seeded VJP cases: only plain operands do (a view operand's gradient has
/// its storage's shape, which the view family owns), and not an F64 result without elements: the
/// worker wire carries no dtype, so both workers read an empty seed as F32 and the backward pass
/// refuses it against the F64 output.
fn has_vjps(fixture: &Scenario) -> bool {
    let is_empty = fixture.expected.shape().iter().product::<u64>() == 0;

    !fixture.vjps.is_empty() && !(is_empty && fixture.dtype == "f64")
}

/// Whether every cotangent of `vjp` has a native expectation equal to the independent one; the
/// divisor gradient of an overflowing quotient stands on the independent cotangent alone.
pub(super) fn has_native_gradient(vjp: &Vjp) -> bool {
    [&vjp.dividend, &vjp.divisor]
        .into_iter()
        .flatten()
        .all(|cotangent| {
            cotangent
                .native
                .as_ref()
                .is_some_and(|native| matches_cotangent(cotangent, cotangent.dtype, native))
        })
}

/// The fixture and, for a VJP case, the seed a scenario names.
pub(in crate::correctness) fn named(
    scenario: &str,
) -> Option<(&'static Scenario, Option<&'static Vjp>)> {
    let (name, seed_name) = split_seed(scenario);
    let fixture = fixtures()
        .iter()
        .find(|fixture| label(&fixture.name) == name)?;
    let vjp = match seed_name {
        Some(seed_name) => Some(fixture.vjps.iter().find(|vjp| vjp.seed_name == seed_name)?),
        None => None,
    };

    Some((fixture, vjp))
}

/// The result dtype of the fixture a case names, which selects the F32 or F64 kernels it forces.
pub(in crate::correctness) fn result_dtype(case: &SeedCase) -> Option<&'static str> {
    if case.family != OPERATION {
        return None;
    }

    named(&case.scenario).map(|(fixture, _)| fixture.dtype)
}

/// Whether the forced-path copies of this case exist: forward cases only.
pub(in crate::correctness) fn forces_path(case: &SeedCase) -> bool {
    case.derivative_order == 0
}

fn forward_row(fixture: &Scenario) -> LedgerRow {
    let (reference, checks) = match fixture.native() {
        Some(_) => (ReferenceNote::Available, PARITY),
        None => (ReferenceNote::Unavailable, INDEPENDENT),
    };

    LedgerRow::new_typed(
        (OPERATION, 0, PATH, &label(&fixture.name), fixture.dtype),
        ObligationKind::SupportedDomain,
        (reference, checks),
    )
}

fn gradient_row(fixture: &Scenario, vjp: &Vjp) -> LedgerRow {
    let (reference, checks) = if has_native_gradient(vjp) {
        (ReferenceNote::Available, GRADIENT_PARITY)
    } else {
        (ReferenceNote::Unavailable, GRADIENT_INDEPENDENT)
    };

    LedgerRow::new_typed(
        (
            OPERATION,
            1,
            PATH,
            &vjp_scenario(&label(&fixture.name), vjp.seed_name),
            fixture.dtype,
        ),
        ObligationKind::SupportedDomain,
        (reference, checks),
    )
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    let mut rows: Vec<LedgerRow> = fixtures().iter().map(forward_row).collect();
    for fixture in fixtures().iter().filter(|fixture| has_vjps(fixture)) {
        rows.extend(fixture.vjps.iter().map(|vjp| gradient_row(fixture, vjp)));
    }

    rows
}

/// The cotangent of `seed` in the dtype the cases carry it: F32 values, or F64 values for an
/// F64 result.
pub(super) fn seed_of(dtype: &str, seed: &EncodedTensor) -> (Option<Vec<f32>>, Option<Vec<f64>>) {
    let width = if dtype == "f64" { 8 } else { 4 };
    let values: Vec<f64> = seed
        .bytes()
        .chunks_exact(width)
        .map(|bytes| number(dtype, bytes))
        .collect();

    if dtype == "f64" {
        (None, Some(values))
    } else {
        (
            Some(values.into_iter().map(|value| value as f32).collect()),
            None,
        )
    }
}

fn contract() -> OperationContract {
    RemainderValidation::contract()
}

fn case(fixture: &Scenario, vjp: Option<&Vjp>) -> SeedCase {
    let (scenario, ledger, gradient_fixture) = match vjp {
        Some(vjp) => (
            vjp_scenario(&label(&fixture.name), vjp.seed_name),
            gradient_row(fixture, vjp),
            Some(tracked(&fixture.fixture)),
        ),
        None => (label(&fixture.name), forward_row(fixture), None),
    };
    let equivalence = if ledger.reference() == ReferenceNote::Available {
        EquivalenceKind::Direct
    } else {
        EquivalenceKind::NativeContractOnly
    };
    let (seed, seed_wide) = match vjp {
        Some(vjp) => seed_of(fixture.dtype, &vjp.seed),
        None => (None, None),
    };

    SeedCase {
        case_id: format!("{OPERATION}-{scenario}-{}", u32::from(vjp.is_some())),
        family: OPERATION.to_string(),
        path: PATH.to_string(),
        contract: contract(),
        fixture: gradient_fixture.unwrap_or_else(|| fixture.fixture.clone()),
        attributes: Vec::new(),
        scenario,
        obligation_ids: vec![ledger.id().to_string()],
        derivative_order: u32::from(vjp.is_some()),
        expected_error: false,
        expected_error_kind: None,
        seed,
        seed_wide,
        force_path: None,
        checks: ledger.checks().to_vec(),
        equivalence: equivalence.as_str(),
        gap: false,
    }
}

/// The seed cases: one forward case per fixture, then one VJP case per seed of the fixtures
/// with plain operands.
pub(in crate::correctness) fn cases() -> Vec<SeedCase> {
    let mut cases: Vec<SeedCase> = fixtures()
        .iter()
        .map(|fixture| case(fixture, None))
        .collect();
    for fixture in fixtures().iter().filter(|fixture| has_vjps(fixture)) {
        cases.extend(fixture.vjps.iter().map(|vjp| case(fixture, Some(vjp))));
    }

    cases
}

#[cfg(test)]
mod tests;
