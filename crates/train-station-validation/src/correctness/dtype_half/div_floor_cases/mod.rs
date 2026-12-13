//! F32/F64 floor division obligations: exact forward and present-zero seeded gradients for
//! every requested-input subset. Native v2.14.0 answers every fixture, including wide quotients.

use std::sync::OnceLock;

use crate::contract::{DivFloorValidation, ValidationOperation};
use crate::correctness::cases::SeedCase;
use crate::correctness::dtype_half::floor_remainder::div_floor::{Scenario, scenarios};
use crate::correctness::dtype_half::floor_remainder_cases::seed_of;
use crate::correctness::dtype_half::fmod::Vjp;
use crate::correctness::dtype_half::quotient_cases::label;
use crate::correctness::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::{Fixture, FixtureTensor, TensorIdentity, TensorLayout};

const OPERATION: &str = "div_floor";
const PATH: &str = "div_floor_cpu_scalar";
const FORWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
];
const GRADIENT: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
];

fn fixtures() -> &'static [Scenario] {
    static ROWS: OnceLock<Vec<Scenario>> = OnceLock::new();
    ROWS.get_or_init(scenarios)
}

/// Empty F64 seeds have no dtype on the worker wire. Direct typed-native and core tests own
/// that case; view-operand gradients belong to the view family's storage-shaped contract.
fn has_vjps(fixture: &Scenario) -> bool {
    !fixture.vjps.is_empty() && !(fixture.dtype == "f64" && fixture.expected.shape().contains(&0))
}

fn scenario(fixture: &Scenario, gradient: Option<(&Vjp, u8)>) -> String {
    let name = label(&fixture.name);
    match gradient {
        Some((vjp, demand)) => format!("{name}__vjp_{}__demand_{demand}", vjp.seed_name),
        None => name,
    }
}

pub(in crate::correctness) fn named(
    scenario: &str,
) -> Option<(&'static Scenario, Option<&'static Vjp>)> {
    let (scenario, _) = scenario.rsplit_once("__demand_").unwrap_or((scenario, ""));
    let (name, seed) = match scenario.rsplit_once("__vjp_") {
        Some((name, seed)) => (name, Some(seed)),
        None => (scenario, None),
    };
    let fixture = fixtures()
        .iter()
        .find(|fixture| label(&fixture.name) == name)?;
    let vjp = match seed {
        Some(seed) => Some(fixture.vjps.iter().find(|vjp| vjp.seed_name == seed)?),
        None => None,
    };

    Some((fixture, vjp))
}

pub(in crate::correctness) fn result_dtype(case: &SeedCase) -> Option<&'static str> {
    if case.family != OPERATION {
        return None;
    }

    named(&case.scenario).map(|(fixture, _)| fixture.dtype)
}

fn ledger(fixture: &Scenario, gradient: Option<(&Vjp, u8)>) -> LedgerRow {
    LedgerRow::new_typed(
        (
            OPERATION,
            u32::from(gradient.is_some()),
            PATH,
            &scenario(fixture, gradient),
            fixture.dtype,
        ),
        ObligationKind::SupportedDomain,
        (
            ReferenceNote::Available,
            if gradient.is_some() {
                GRADIENT
            } else {
                FORWARD
            },
        ),
    )
}

pub(super) fn requested(fixture: &Fixture, demand: u8) -> Fixture {
    let tensors = fixture
        .tensors()
        .iter()
        .enumerate()
        .map(|(slot, tensor)| {
            FixtureTensor::new(
                tensor.name(),
                TensorLayout {
                    shape: tensor.shape().to_vec(),
                    byte_strides: tensor.byte_strides().to_vec(),
                    byte_offset: tensor.byte_offset(),
                },
                TensorIdentity {
                    base_id: tensor.base_id().to_string(),
                    leaf_id: (demand & (1 << slot) != 0).then(|| format!("leaf-{}", tensor.name())),
                    view_recipe: tensor.view_recipe().clone(),
                },
            )
        })
        .collect();

    Fixture::new(fixture.bases().to_vec(), tensors)
}

fn case(fixture: &Scenario, gradient: Option<(&Vjp, u8)>) -> SeedCase {
    let ledger = ledger(fixture, gradient);
    let (seed, seed_wide) = gradient
        .map(|(vjp, _)| seed_of(fixture.dtype, &vjp.seed))
        .unwrap_or((None, None));
    let scenario = scenario(fixture, gradient);

    SeedCase {
        case_id: format!("{OPERATION}-{scenario}-{}", u32::from(gradient.is_some())),
        family: OPERATION.to_string(),
        path: PATH.to_string(),
        contract: DivFloorValidation::contract(),
        fixture: gradient
            .map(|(_, demand)| requested(&fixture.fixture, demand))
            .unwrap_or_else(|| fixture.fixture.clone()),
        attributes: Vec::new(),
        scenario,
        obligation_ids: vec![ledger.id().to_string()],
        derivative_order: u32::from(gradient.is_some()),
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

pub(in crate::correctness) fn cases() -> Vec<SeedCase> {
    let mut cases: Vec<_> = fixtures()
        .iter()
        .map(|fixture| case(fixture, None))
        .collect();

    for fixture in fixtures().iter().filter(|fixture| has_vjps(fixture)) {
        for vjp in &fixture.vjps {
            cases.extend((1..=3).map(|demand| case(fixture, Some((vjp, demand)))));
        }
    }

    cases
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    let mut rows: Vec<_> = fixtures()
        .iter()
        .map(|fixture| ledger(fixture, None))
        .collect();

    for fixture in fixtures().iter().filter(|fixture| has_vjps(fixture)) {
        for vjp in &fixture.vjps {
            rows.extend((1..=3).map(|demand| ledger(fixture, Some((vjp, demand)))));
        }
    }

    rows
}

#[cfg(test)]
mod tests;
