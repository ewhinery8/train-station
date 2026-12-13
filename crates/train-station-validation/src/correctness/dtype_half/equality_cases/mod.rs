//! The 280 independent half-equality fixtures as `eq` ledger obligations and seed cases, the
//! same 280 inverse fixtures as `ne` obligations and seed cases, and the same 280 ordering
//! fixtures plus 36 operand-order cells as `lt` obligations and seed cases, and the 280 `left <=
//! right` fixtures plus their 36 operand-order cells as `le` obligations and seed cases, the
//! 280 `left > right` fixtures plus their 36 operand-order cells as `gt` obligations and seed
//! cases, and the 280 `left >= right` fixtures plus their 36 operand-order cells as `ge`
//! obligations and seed cases.
//!
//! Each fixture keeps its own obligation so an F16/BF16 cell is supported only by the exact
//! cases that discharged it. A fixture whose pinned native result equals the accepted result is a
//! reference-parity obligation. Where the native result differs (the single-round conversion
//! disagreement) or does not exist (I128/U128), the obligation is a workspace divergence that
//! requires the independent expectation and, where native exists, its shape.

use std::sync::OnceLock;

use crate::OperationContract;
use crate::contract::{
    EqValidation, GeValidation, GtValidation, LeValidation, LtValidation, NeValidation,
    ValidationOperation,
};
use crate::correctness::cases::SeedCase;
use crate::correctness::dtype_half::equality::{
    Comparison, Scenario, order_scenarios, scenarios_for,
};
use crate::correctness::{CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote};

const DTYPES: &[&str] = &[
    "f16", "bf16", "f32", "f64", "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64",
    "i128", "u128",
];
const PARITY: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
];
const DIVERGENT: &[CheckKind] = &[CheckKind::ForwardStructure, CheckKind::AccuracyOracle];
const INDEPENDENT: &[CheckKind] = &[CheckKind::AccuracyOracle];

/// The comparisons whose fixtures are registered as ledger obligations and seed cases.
const COMPARISONS: [Comparison; 6] = [
    Comparison::Eq,
    Comparison::Ne,
    Comparison::Lt,
    Comparison::Le,
    Comparison::Gt,
    Comparison::Ge,
];

/// The fixtures are built once per comparison; every case and ledger row reads the same list.
fn fixtures(comparison: Comparison) -> &'static [Scenario] {
    static EQ: OnceLock<Vec<Scenario>> = OnceLock::new();
    static NE: OnceLock<Vec<Scenario>> = OnceLock::new();
    static LT: OnceLock<Vec<Scenario>> = OnceLock::new();
    static LE: OnceLock<Vec<Scenario>> = OnceLock::new();
    static GT: OnceLock<Vec<Scenario>> = OnceLock::new();
    static GE: OnceLock<Vec<Scenario>> = OnceLock::new();

    match comparison {
        Comparison::Eq => EQ.get_or_init(|| scenarios_for(Comparison::Eq)),
        Comparison::Ne => NE.get_or_init(|| scenarios_for(Comparison::Ne)),
        // The operand-order cells keep swapped operands observable in the 18 rank-zero groups
        // whose 280 fixtures compare equal values in both orders.
        Comparison::Lt => LT.get_or_init(|| {
            let mut rows = scenarios_for(Comparison::Lt);
            rows.extend(order_scenarios(Comparison::Lt));
            rows
        }),
        // `le` has the same operand-order cells: equal values give one result in both orders.
        Comparison::Le => LE.get_or_init(|| {
            let mut rows = scenarios_for(Comparison::Le);
            rows.extend(order_scenarios(Comparison::Le));
            rows
        }),
        // `gt` has the same operand-order cells: equal values give one result in both orders.
        Comparison::Gt => GT.get_or_init(|| {
            let mut rows = scenarios_for(Comparison::Gt);
            rows.extend(order_scenarios(Comparison::Gt));
            rows
        }),
        // `ge` has the same operand-order cells: equal values give one result in both orders.
        Comparison::Ge => GE.get_or_init(|| {
            let mut rows = scenarios_for(Comparison::Ge);
            rows.extend(order_scenarios(Comparison::Ge));
            rows
        }),
    }
}

/// The operation family, kernel path and validation contract a comparison's cases belong to.
fn family(comparison: Comparison) -> (&'static str, &'static str, OperationContract) {
    match comparison {
        Comparison::Eq => ("eq", "eq_cpu_scalar", EqValidation::contract()),
        Comparison::Ne => ("ne", "ne_cpu_scalar", NeValidation::contract()),
        Comparison::Lt => ("lt", "lt_cpu_scalar", LtValidation::contract()),
        Comparison::Le => ("le", "le_cpu_scalar", LeValidation::contract()),
        Comparison::Gt => ("gt", "gt_cpu_scalar", GtValidation::contract()),
        Comparison::Ge => ("ge", "ge_cpu_scalar", GeValidation::contract()),
    }
}

/// Case identifiers become artifact file names, so shape and view punctuation is replaced.
fn label(fixture: &Scenario) -> String {
    fixture
        .name
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || character == '_' {
                character
            } else {
                '_'
            }
        })
        .collect()
}

/// The fixture a seed case names by its label.
pub(in crate::correctness) fn named(name: &str) -> Option<&'static Scenario> {
    COMPARISONS.into_iter().find_map(|comparison| {
        fixtures(comparison)
            .iter()
            .find(|fixture| label(fixture) == name)
    })
}

/// The half dtype whose ledger cell this fixture discharges: the first half operand.
fn half_dtype(fixture: &Scenario) -> &'static str {
    let base = fixture
        .fixture
        .bases()
        .iter()
        .find(|base| matches!(base.dtype(), "f16" | "bf16"))
        .expect("every equality fixture has a half operand");

    if base.dtype() == "bf16" {
        "bf16"
    } else {
        "f16"
    }
}

/// The forced comparison kernels are the F32 family, which serves F32, F16 and BF16 comparisons. A pair
/// that promotes to F64 runs the separate F64 kernels, which the F64 matrix forces.
pub(in crate::correctness) fn forces_path(case: &SeedCase) -> bool {
    named(&case.scenario).is_some_and(|fixture| fixture.common != "f64")
}

fn obligation(fixture: &Scenario) -> (ObligationKind, ReferenceNote, &'static [CheckKind]) {
    match &fixture.native {
        Some(native) if native.bytes() == fixture.accepted().bytes() => (
            ObligationKind::SupportedDomain,
            ReferenceNote::Available,
            PARITY,
        ),
        Some(_) => (
            ObligationKind::WorkspaceDivergence,
            ReferenceNote::Available,
            DIVERGENT,
        ),
        None => (
            ObligationKind::WorkspaceDivergence,
            ReferenceNote::Unavailable,
            INDEPENDENT,
        ),
    }
}

fn row(fixture: &Scenario) -> LedgerRow {
    let (kind, reference, checks) = obligation(fixture);
    let (operation, path, _) = family(fixture.comparison);

    LedgerRow::new_typed(
        (operation, 0, path, &label(fixture), half_dtype(fixture)),
        kind,
        (reference, checks),
    )
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    COMPARISONS
        .into_iter()
        .flat_map(|comparison| fixtures(comparison).iter().map(row))
        .collect()
}

/// The seed cases of one comparison, one per fixture.
pub(in crate::correctness) fn cases(comparison: Comparison) -> Vec<SeedCase> {
    let (operation, path, contract) = family(comparison);
    fixtures(comparison)
        .iter()
        .map(|fixture| {
            let ledger = row(fixture);
            let equivalence = if ledger.kind().is_workspace_divergence() {
                EquivalenceKind::WorkspaceDivergence.as_str()
            } else {
                EquivalenceKind::Direct.as_str()
            };

            SeedCase {
                case_id: format!("{operation}-{}-0", label(fixture)),
                family: operation.to_string(),
                path: path.to_string(),
                contract: contract.dtypes(DTYPES),
                fixture: fixture.fixture.clone(),
                attributes: Vec::new(),
                scenario: label(fixture),
                obligation_ids: vec![ledger.id().to_string()],
                derivative_order: 0,
                expected_error: false,
                expected_error_kind: None,
                seed: None,
                seed_wide: None,
                force_path: None,
                checks: ledger.checks().to_vec(),
                equivalence,
                gap: false,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests;
