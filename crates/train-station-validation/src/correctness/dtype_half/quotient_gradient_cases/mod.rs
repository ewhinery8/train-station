//! Present-zero `div_trunc` gradient obligations for F32, F64, F16 and BF16.
//!
//! Each prepared gradient fixture with plain operands yields one seeded VJP obligation per seed
//! and per requested-input subset the fixture can track. Every requested gradient is a positive
//! zero of its own input shape and dtype and every unrequested slot stays undefined. A row the
//! native ABI cannot carry (I128/U128 operands) keeps the independent state and value checks
//! without a LibTorch comparison.

use std::sync::OnceLock;

use crate::contract::{DivTruncValidation, ValidationOperation};
use crate::correctness::cases::SeedCase;
use crate::correctness::dtype_half::div_floor_cases::requested;
use crate::correctness::dtype_half::floor_remainder_cases::seed_of;
use crate::correctness::dtype_half::fmod::Vjp;
use crate::correctness::dtype_half::fmod_cases::seed_values;
use crate::correctness::dtype_half::quotient::{GradientScenario, gradient_scenarios};
use crate::correctness::dtype_half::quotient_cases::label;
use crate::correctness::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};

const OPERATION: &str = "div_trunc";
const PATH: &str = "div_trunc_cpu_scalar";
const NATIVE: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
];
const INDEPENDENT: &[CheckKind] = &[CheckKind::GradientState, CheckKind::GradientOracle];

fn fixtures() -> &'static [GradientScenario] {
    static ROWS: OnceLock<Vec<GradientScenario>> = OnceLock::new();
    ROWS.get_or_init(gradient_scenarios)
}

/// Empty F64 seeds have no dtype on the worker wire; the typed core and native tests own that
/// case.
fn has_vjps(fixture: &GradientScenario) -> bool {
    !(fixture.dtype() == "f64" && fixture.expected().shape().contains(&0))
}

/// The requested-input subsets (dividend 1, divisor 2) the fixture's floating operands allow.
pub(super) fn demands(fixture: &GradientScenario) -> impl Iterator<Item = u8> {
    let slots = fixture.gradient_slots();

    (1..=3u8).filter(move |demand| demand & !slots == 0)
}

fn scenario(fixture: &GradientScenario, vjp: &Vjp, demand: u8) -> String {
    format!(
        "{}__vjp_{}__demand_{demand}",
        label(fixture.name()),
        vjp.seed_name
    )
}

/// The fixture, seed and demand a gradient scenario names.
pub(in crate::correctness) fn named(
    scenario: &str,
) -> Option<(&'static GradientScenario, &'static Vjp)> {
    let (scenario, _) = scenario.rsplit_once("__demand_")?;
    let (name, seed) = scenario.rsplit_once("__vjp_")?;
    let fixture = fixtures()
        .iter()
        .find(|fixture| label(fixture.name()) == name)?;
    let vjp = fixture.vjps().iter().find(|vjp| vjp.seed_name == seed)?;

    Some((fixture, vjp))
}

fn gradient_row(fixture: &GradientScenario, vjp: &Vjp, demand: u8) -> LedgerRow {
    let (reference, checks) = match fixture.native() {
        Some(_) => (ReferenceNote::Available, NATIVE),
        None => (ReferenceNote::Unavailable, INDEPENDENT),
    };

    LedgerRow::new_typed(
        (
            OPERATION,
            1,
            PATH,
            &scenario(fixture, vjp, demand),
            fixture.dtype(),
        ),
        ObligationKind::SupportedDomain,
        (reference, checks),
    )
}

/// The cotangent in the width the worker protocol carries: F64 for an F64 result, otherwise F32
/// (every half value is exact in it).
pub(super) fn seed_in_wire(
    fixture: &GradientScenario,
    vjp: &Vjp,
) -> (Option<Vec<f32>>, Option<Vec<f64>>) {
    match fixture.dtype() {
        "f16" | "bf16" => (Some(seed_values(fixture.dtype(), &vjp.seed)), None),
        dtype => seed_of(dtype, &vjp.seed),
    }
}

fn case(fixture: &GradientScenario, vjp: &Vjp, demand: u8) -> SeedCase {
    let ledger = gradient_row(fixture, vjp, demand);
    let (seed, seed_wide) = seed_in_wire(fixture, vjp);
    let scenario = scenario(fixture, vjp, demand);

    SeedCase {
        case_id: format!("{OPERATION}-{scenario}-1"),
        family: OPERATION.to_string(),
        path: PATH.to_string(),
        contract: DivTruncValidation::contract(),
        fixture: requested(fixture.fixture(), demand),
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
        equivalence: "direct",
        gap: false,
    }
}

fn each<T>(build: impl Fn(&GradientScenario, &Vjp, u8) -> T) -> Vec<T> {
    let mut rows = Vec::new();

    for fixture in fixtures().iter().filter(|fixture| has_vjps(fixture)) {
        for vjp in fixture.vjps() {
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
