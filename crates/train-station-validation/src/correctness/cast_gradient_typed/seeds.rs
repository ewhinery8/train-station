//! Seed cases and ledger obligations of the shipped typed cast-gradient scenarios, filed under
//! family `cast_int` at derivative order 1 on the cast path, with the source dtype as the row's
//! dtype. Each scenario keeps its own obligation: reference parity where the native backward
//! agrees with the oracle, a workspace divergence with the native class recorded where it returns no gradient or a
//! twice-rounded one, and an independent workspace obligation where the native shim cannot
//! answer.
use super::scenarios_bf16::scenarios_bf16;
use super::scenarios_c64::scenarios_c64;
use super::scenarios_c128::scenarios_c128;
use super::scenarios_f16::scenarios_f16;
use super::scenarios_f64::scenarios_f64;
use super::{CastGradientScenario, Expected, NativeClass};
use crate::contract::{CastIntValidation, ValidationOperation};
use crate::correctness::cases::SeedCase;
use crate::correctness::cast_gradient_typed::scenarios::scenarios;
use crate::correctness::{CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote};

const FAMILY: &str = "cast_int";
const PATH: &str = "cast_cpu_portable";

/// The candidate's gradient state and values, and the native outcome on the carrying check.
const NATIVE: &[CheckKind] = &[
    CheckKind::GradientState,
    CheckKind::GradientOracle,
    CheckKind::Vjp,
];
const INDEPENDENT: &[CheckKind] = &[CheckKind::GradientState, CheckKind::GradientOracle];

/// The checks a recorded native class prescribes: the native outcome is judged on `Vjp`
/// wherever the shim answers.
pub(in crate::correctness) const fn checks(class: NativeClass) -> &'static [CheckKind] {
    if class.has_reference() {
        NATIVE
    } else {
        INDEPENDENT
    }
}

/// The obligation kind and reference note of a recorded class.
const fn obligation(class: NativeClass) -> (ObligationKind, ReferenceNote) {
    match class {
        NativeClass::Agrees => (ObligationKind::SupportedDomain, ReferenceNote::Available),
        NativeClass::DoubleRounds | NativeClass::NoGradient => (
            ObligationKind::WorkspaceDivergence,
            ReferenceNote::Available,
        ),
        NativeClass::NoAnalogue => (
            ObligationKind::WorkspaceDivergence,
            ReferenceNote::Unavailable,
        ),
    }
}

fn row(scenario: &CastGradientScenario) -> LedgerRow {
    let class = NativeClass::of(scenario);
    let (kind, reference) = obligation(class);

    LedgerRow::new_typed(
        (
            FAMILY,
            1,
            PATH,
            &scenario.name(),
            scenario.source_dtype().name(),
        ),
        kind,
        (reference, checks(class)),
    )
}

/// The shipped set: the F32-source table, then the F64-source, F16-source, BF16-source,
/// C64-source and C128-source tables.
pub(super) fn shipped() -> impl Iterator<Item = &'static CastGradientScenario> {
    scenarios()
        .iter()
        .chain(scenarios_f64())
        .chain(scenarios_f16())
        .chain(scenarios_bf16())
        .chain(scenarios_c64())
        .chain(scenarios_c128())
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    shipped().map(row).collect()
}

pub(in crate::correctness) fn seed_case(scenario: &CastGradientScenario) -> SeedCase {
    let name = scenario.name();
    let class = NativeClass::of(scenario);
    let ledger = row(scenario);
    let refused = match scenario.expected() {
        Expected::Refused(kind) => Some(*kind),
        Expected::Gradient { .. } => None,
    };
    let equivalence = match class {
        NativeClass::Agrees => EquivalenceKind::Direct,
        _ => EquivalenceKind::WorkspaceDivergence,
    };

    SeedCase {
        case_id: format!("cast-{name}-1"),
        family: FAMILY.to_string(),
        path: PATH.to_string(),
        contract: CastIntValidation::contract(),
        fixture: scenario.fixture().expect("a table fixture"),
        attributes: scenario.attributes(),
        scenario: name,
        obligation_ids: vec![ledger.id().to_string()],
        derivative_order: 1,
        expected_error: refused.is_some(),
        expected_error_kind: refused,
        seed: None,
        seed_wide: None,
        force_path: None,
        checks: ledger.checks().to_vec(),
        equivalence: equivalence.as_str(),
        gap: false,
    }
}

/// Every shipped scenario as a case; automatic dispatch permits eligible SIMD casts.
pub(in crate::correctness) fn cases() -> Vec<SeedCase> {
    shipped().map(seed_case).collect()
}
