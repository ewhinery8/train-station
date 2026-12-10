//! Seeded F64 and F32-extent `fmod` VJP obligations, per fixture, seed and requested-input subset.
//!
//! The fixtures are the floor `remainder` operand grid (sign, exact-multiple, IEEE, extreme,
//! zero-divisor, broadcast, layout and promotion rows) whose common dtype is F64, plus the
//! missing rank-nine, empty and quotient-class F32/F64 extents. The dividend's
//! cotangent is the seed and the divisor's is `-seed * trunc(dividend / divisor)` with the
//! truncating quotient of `derivatives.yaml` `fmod.Tensor`, each cast to its operand's dtype. A
//! requested input receives its cotangent and every other slot stays undefined. A row whose
//! quotient overflows the dtype keeps the independent checks without a LibTorch comparison.

use std::sync::OnceLock;

use super::SEED_SEPARATOR;
use crate::contract::{FmodValidation, ValidationOperation};
use crate::correctness::cases::SeedCase;
use crate::correctness::dtype_half::div_floor_cases::requested;
use crate::correctness::dtype_half::floor_remainder::{
    Scenario, fmod_f32_extent_scenarios, fmod_f64_scenarios,
};
use crate::correctness::dtype_half::floor_remainder_cases::{has_native_gradient, seed_of};
use crate::correctness::dtype_half::fmod::Vjp;
use crate::correctness::dtype_half::fmod_cases::{GRADIENT_INDEPENDENT, GRADIENT_PARITY};
use crate::correctness::dtype_half::quotient_cases::label;
use crate::correctness::{EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote};

const OPERATION: &str = "fmod";
const PATH: &str = "fmod_cpu_scalar";
const DEMAND_SEPARATOR: &str = "__demand_";

/// Historical F64 scenario identities remain stable when F32 extent cases are added.
const PREFIX: &str = "fmod_f64_gradient_";

/// Distinguish typed F32 extent cases without changing historical F64 scenario identities.
pub(in crate::correctness) fn is_case(scenario: &str) -> bool {
    scenario.starts_with(PREFIX) || scenario.starts_with("fmod_f32_gradient_")
}

fn fixtures() -> &'static [Scenario] {
    static ROWS: OnceLock<Vec<Scenario>> = OnceLock::new();
    ROWS.get_or_init(|| {
        let mut rows = fmod_f64_scenarios();
        rows.extend(fmod_f32_extent_scenarios());
        rows
    })
}

/// Whether `fixture` has seeded VJP cases: plain operands only (a view operand's gradient has
/// its storage's shape, which the view family owns), and not an F64 result without elements: the
/// worker wire carries no dtype, so both workers read an empty seed as F32 and the backward pass
/// refuses it against the F64 output.
fn has_vjps(fixture: &Scenario) -> bool {
    let is_empty = fixture.expected.shape().iter().product::<u64>() == 0;

    !fixture.vjps.is_empty() && !(is_empty && fixture.dtype == "f64")
}

/// The requested-input subsets (dividend 1, divisor 2) the fixture's floating operands allow.
fn demands(fixture: &Scenario) -> impl Iterator<Item = u8> {
    let slots = fixture.gradient_slots();

    (1..=3u8).filter(move |demand| demand & !slots == 0)
}

fn scenario(fixture: &Scenario, vjp: &Vjp, demand: u8) -> String {
    format!(
        "{}{SEED_SEPARATOR}{}{DEMAND_SEPARATOR}{demand}",
        label(&fixture.name),
        vjp.seed_name
    )
}

/// The fixture and seed a gradient scenario names.
pub(in crate::correctness) fn named(scenario: &str) -> Option<(&'static Scenario, &'static Vjp)> {
    let (scenario, _) = scenario.rsplit_once(DEMAND_SEPARATOR)?;
    let (name, seed) = scenario.rsplit_once(SEED_SEPARATOR)?;
    let fixture = fixtures()
        .iter()
        .find(|fixture| label(&fixture.name) == name)?;
    let vjp = fixture.vjps.iter().find(|vjp| vjp.seed_name == seed)?;

    Some((fixture, vjp))
}

fn gradient_row(fixture: &Scenario, vjp: &Vjp, demand: u8) -> LedgerRow {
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
            &scenario(fixture, vjp, demand),
            fixture.dtype,
        ),
        ObligationKind::SupportedDomain,
        (reference, checks),
    )
}

fn case(fixture: &Scenario, vjp: &Vjp, demand: u8) -> SeedCase {
    let ledger = gradient_row(fixture, vjp, demand);
    let equivalence = if ledger.reference() == ReferenceNote::Available {
        EquivalenceKind::Direct
    } else {
        EquivalenceKind::NativeContractOnly
    };
    let (seed, seed_wide) = seed_of(fixture.dtype, &vjp.seed);
    let scenario = scenario(fixture, vjp, demand);

    SeedCase {
        case_id: format!("{OPERATION}-{scenario}-1"),
        family: OPERATION.to_string(),
        path: PATH.to_string(),
        contract: FmodValidation::contract(),
        fixture: requested(&fixture.fixture, demand),
        attributes: Vec::new(),
        scenario,
        obligation_ids: vec![ledger.id().to_string()],
        derivative_order: 1,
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

fn each<T>(build: impl Fn(&Scenario, &Vjp, u8) -> T) -> Vec<T> {
    let mut rows = Vec::new();
    for fixture in fixtures().iter().filter(|fixture| has_vjps(fixture)) {
        for vjp in &fixture.vjps {
            rows.extend(demands(fixture).map(|demand| build(fixture, vjp, demand)));
        }
    }

    rows
}

pub(in crate::correctness) fn cases() -> Vec<SeedCase> {
    each(case)
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    each(gradient_row)
}

#[cfg(test)]
mod tests;
