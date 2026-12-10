//! The independent half `fmod` fixtures as `fmod` ledger obligations and seed cases.
//!
//! Every fixture has a forward case. Since the shared single-rounding half switch every fixture
//! returns a
//! half, also the integer/Bool-half pairs that formerly promoted to F32, judged like the half
//! `div_trunc` cells. A fixture with plain operands has one VJP case per seed and per
//! supported requested-input subset. The dividend gradient is the seed, the divisor gradient
//! is `-seed * div_trunc(dividend, divisor)`, each in the operand's dtype. Full-demand IDs stay
//! unchanged; additional subsets append their demand mask.

use std::sync::OnceLock;

use super::split_seed;
use crate::contract::{FmodValidation, ValidationOperation};
use crate::correctness::cases::SeedCase;
use crate::correctness::dtype_half::equality::{is_float, number};
use crate::correctness::dtype_half::fmod::{Scenario, Vjp, matches_cotangent, scenarios};
use crate::correctness::dtype_half::quotient_cases::{Disposition, label};
use crate::correctness::{CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::worker::EncodedTensor;
use crate::{Fixture, FixtureTensor, OperationContract, TensorIdentity, TensorLayout};

const OPERATION: &str = "fmod";
const PATH: &str = "fmod_cpu_scalar";

/// Every operand dtype of the half fixtures: the half pairs, F32/F64 divisors and the integers.
pub(super) const DTYPES: &[&str] = &[
    "f16", "bf16", "f32", "f64", "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64",
    "i128", "u128",
];
pub(super) const GRADIENT_PARITY: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
];
/// The native ABI cannot carry the operands, so the independent cotangents stand alone.
pub(super) const GRADIENT_INDEPENDENT: &[CheckKind] =
    &[CheckKind::GradientState, CheckKind::GradientOracle];

/// The fixtures are built once; every case and ledger row reads the same list.
fn fixtures() -> &'static [Scenario] {
    static ROWS: OnceLock<Vec<Scenario>> = OnceLock::new();
    ROWS.get_or_init(scenarios)
}

fn disposition(fixture: &Scenario) -> Disposition {
    Disposition::classify(fixture.native.as_ref(), (&fixture.expected, fixture.half))
}

/// Whether the half `fmod` of `fixture` has seeded VJP cases: it has only plain operands (a
/// view operand's gradient has its storage's shape, which the view family owns).
fn has_vjps(fixture: &Scenario) -> bool {
    !fixture.vjps.is_empty()
}

/// Whether every requested cotangent of `vjp` has a native expectation equal to the independent one. The
/// BF16 I64/U64 exact integer midpoint quotient differs between LibTorch's double rounding and the
/// core's single rounding, and so does the divisor gradient built from it: that seed stands on the
/// independent cotangent alone.
fn has_native_gradient(vjp: &Vjp, demand: u8) -> bool {
    [&vjp.dividend, &vjp.divisor]
        .into_iter()
        .enumerate()
        .filter(|(slot, _)| demand & (1 << slot) != 0)
        .filter_map(|(_, cotangent)| cotangent.as_ref())
        .all(|cotangent| {
            cotangent
                .native
                .as_ref()
                .is_some_and(|native| matches_cotangent(cotangent, cotangent.dtype, native))
        })
}

/// A VJP case names its fixture and seed in one scenario string.
fn vjp_scenario(fixture: &Scenario, vjp: &Vjp, demand: u8) -> String {
    let name = super::vjp_scenario(&label(&fixture.name), vjp.seed_name);
    if demand == fixture.gradient_slots() {
        name
    } else {
        format!("{name}__demand_{demand}")
    }
}

fn demands(fixture: &Scenario) -> impl Iterator<Item = u8> {
    let slots = fixture.gradient_slots();

    (1..=3u8).filter(move |demand| demand & !slots == 0)
}

/// The fixture and, for a VJP case, the seed a scenario names.
pub(in crate::correctness) fn named(
    scenario: &str,
) -> Option<(&'static Scenario, Option<&'static Vjp>)> {
    let (scenario, _) = scenario.rsplit_once("__demand_").unwrap_or((scenario, ""));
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

/// The forward tensor the capability returns on `fixture`: the independent single-rounding half,
/// which the native half equals wherever the native ABI carries the operands.
pub(in crate::correctness) fn accepted(fixture: &Scenario) -> &EncodedTensor {
    &fixture.expected
}

/// Whether the forced-path copies of this case exist: forward cases only. Half calls have only
/// serial configurations, so the forced kernels are the three ISA entries and the portable one.
pub(in crate::correctness) fn forces_path(case: &SeedCase) -> bool {
    case.derivative_order == 0
}

fn forward_row(fixture: &Scenario) -> LedgerRow {
    let (kind, reference, checks) = disposition(fixture).obligation(fixture.native.is_some());

    LedgerRow::new_typed(
        (OPERATION, 0, PATH, &label(&fixture.name), fixture.half),
        kind,
        (reference, checks),
    )
}

fn gradient_row(fixture: &Scenario, vjp: &Vjp, demand: u8) -> LedgerRow {
    let (kind, reference, checks) = if has_native_gradient(vjp, demand) {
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
            OPERATION,
            1,
            PATH,
            &vjp_scenario(fixture, vjp, demand),
            fixture.half,
        ),
        kind,
        (reference, checks),
    )
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    let mut rows: Vec<LedgerRow> = fixtures().iter().map(forward_row).collect();
    for fixture in fixtures().iter().filter(|fixture| has_vjps(fixture)) {
        for vjp in &fixture.vjps {
            rows.extend(demands(fixture).map(|demand| gradient_row(fixture, vjp, demand)));
        }
    }

    rows
}

/// The fixture with a leaf on every floating operand, so the worker requests their gradients.
pub(super) fn tracked(fixture: &Fixture) -> Fixture {
    let tensors = fixture
        .tensors()
        .iter()
        .zip(fixture.bases())
        .map(|(tensor, base)| {
            FixtureTensor::new(
                tensor.name(),
                TensorLayout {
                    shape: tensor.shape().to_vec(),
                    byte_strides: tensor.byte_strides().to_vec(),
                    byte_offset: tensor.byte_offset(),
                },
                TensorIdentity {
                    base_id: tensor.base_id().to_string(),
                    leaf_id: is_float(base.dtype()).then(|| format!("leaf-{}", tensor.name())),
                    view_recipe: tensor.view_recipe().clone(),
                },
            )
        })
        .collect();

    Fixture::new(fixture.bases().to_vec(), tensors)
}

/// The cotangent in the F32 the worker protocol carries; every half is exact in it.
pub(super) fn seed_values(half: &str, seed: &EncodedTensor) -> Vec<f32> {
    seed.bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| number(half, pair) as f32)
        .collect()
}

fn contract() -> OperationContract {
    FmodValidation::contract().dtypes(DTYPES)
}

fn case(fixture: &Scenario, gradient: Option<(&Vjp, u8)>) -> SeedCase {
    let (scenario, ledger, gradient_fixture) = match gradient {
        Some((vjp, demand)) => (
            vjp_scenario(fixture, vjp, demand),
            gradient_row(fixture, vjp, demand),
            Some(super::div_floor_cases::requested(&fixture.fixture, demand)),
        ),
        None => (label(&fixture.name), forward_row(fixture), None),
    };
    let equivalence = if ledger.kind().is_workspace_divergence() {
        EquivalenceKind::WorkspaceDivergence.as_str()
    } else {
        EquivalenceKind::Direct.as_str()
    };

    SeedCase {
        case_id: format!("{OPERATION}-{scenario}-{}", u32::from(gradient.is_some())),
        family: OPERATION.to_string(),
        path: PATH.to_string(),
        contract: contract(),
        fixture: gradient_fixture.unwrap_or_else(|| fixture.fixture.clone()),
        attributes: Vec::new(),
        scenario,
        obligation_ids: vec![ledger.id().to_string()],
        derivative_order: u32::from(gradient.is_some()),
        expected_error: false,
        expected_error_kind: None,
        seed: gradient.map(|(vjp, _)| seed_values(fixture.half, &vjp.seed)),
        seed_wide: None,
        force_path: None,
        checks: ledger.checks().to_vec(),
        equivalence,
        gap: false,
    }
}

/// One forward case per fixture and one VJP per seed/requested subset of each plain fixture.
pub(in crate::correctness) fn cases() -> Vec<SeedCase> {
    let mut cases: Vec<SeedCase> = fixtures()
        .iter()
        .map(|fixture| case(fixture, None))
        .collect();
    for fixture in fixtures().iter().filter(|fixture| has_vjps(fixture)) {
        for vjp in &fixture.vjps {
            cases.extend(demands(fixture).map(|demand| case(fixture, Some((vjp, demand)))));
        }
    }

    cases
}

#[cfg(test)]
mod tests;
