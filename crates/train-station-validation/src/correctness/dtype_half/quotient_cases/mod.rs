//! The 358 independent half `div_trunc` fixtures as `div_trunc` ledger obligations and seed
//! cases.
//!
//! Each fixture keeps its own obligation so an F16/BF16 cell is supported only by the exact
//! case that discharged it. Since the shared single-rounding half switch every cell returns the
//! independent single-rounding half, also the integer/Bool-half pairs that formerly promoted to
//! F32; the native conversion equals it except at the BF16 I64/U64 exact integer midpoints. The
//! incumbent in each fixture is the pre-switch pin and no longer classifies a cell.

use std::sync::OnceLock;

use crate::contract::{DivTruncValidation, ValidationOperation};
use crate::correctness::cases::SeedCase;
use crate::correctness::dtype_half::quotient::{Scenario, matches, scenarios};
use crate::correctness::{CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::worker::EncodedTensor;

const OPERATION: &str = "div_trunc";
const PATH: &str = "div_trunc_cpu_scalar";
const PARITY: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
];
const INDEPENDENT: &[CheckKind] = &[CheckKind::AccuracyOracle];

/// What the capability returns for one fixture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Disposition {
    /// A half equal to both the native conversion and the independent result.
    NativeParity,
    /// A half equal to the independent result, which differs from the native conversion (a BF16
    /// I64/U64 exact integer midpoint, where LibTorch rounds twice and the core rounds once).
    NativeDisagreement,
    /// A half equal to the independent result; the native ABI cannot carry the operands.
    Independent,
}

impl Disposition {
    pub(super) fn of(fixture: &Scenario) -> Self {
        Self::classify(fixture.native.as_ref(), (&fixture.expected, fixture.half))
    }

    /// The disposition from the native result and the independent result of a fixture, shared
    /// with the `fmod` fixtures that judge the same way.
    pub(super) fn classify(
        native: Option<&EncodedTensor>,
        (expected, half): (&EncodedTensor, &'static str),
    ) -> Self {
        match native {
            Some(native) if matches(expected, half, half, native) => Self::NativeParity,
            Some(_) => Self::NativeDisagreement,
            None => Self::Independent,
        }
    }

    /// The ledger kind, reference note and forward checks of a fixture with or without a native
    /// result.
    pub(super) fn obligation(
        self,
        has_native: bool,
    ) -> (ObligationKind, ReferenceNote, &'static [CheckKind]) {
        let reference = if has_native {
            ReferenceNote::Available
        } else {
            ReferenceNote::Unavailable
        };

        match self {
            Self::NativeParity => (ObligationKind::SupportedDomain, reference, PARITY),
            Self::NativeDisagreement => {
                (ObligationKind::WorkspaceDivergence, reference, INDEPENDENT)
            }
            Self::Independent => (ObligationKind::WorkspaceDivergence, reference, INDEPENDENT),
        }
    }
}

/// The fixtures are built once; every case and ledger row reads the same list.
fn fixtures() -> &'static [Scenario] {
    static ROWS: OnceLock<Vec<Scenario>> = OnceLock::new();
    ROWS.get_or_init(scenarios)
}

/// Case identifiers become artifact file names, so shape and view punctuation is replaced.
pub(super) fn label(name: &str) -> String {
    name.chars()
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
    fixtures()
        .iter()
        .find(|fixture| label(&fixture.name) == name)
}

/// The tensor the capability returns on `fixture`: the independent single-rounding half, which
/// the native half equals everywhere except the two exact integer midpoint cells.
pub(in crate::correctness) fn accepted(fixture: &Scenario) -> &EncodedTensor {
    &fixture.expected
}

fn row(fixture: &Scenario) -> LedgerRow {
    let (kind, reference, checks) = Disposition::of(fixture).obligation(fixture.native.is_some());

    LedgerRow::new_typed(
        (OPERATION, 0, PATH, &label(&fixture.name), fixture.half),
        kind,
        (reference, checks),
    )
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    fixtures().iter().map(row).collect()
}

/// The seed cases, one per fixture.
pub(in crate::correctness) fn cases() -> Vec<SeedCase> {
    fixtures()
        .iter()
        .map(|fixture| {
            let ledger = row(fixture);
            let equivalence = if ledger.kind().is_workspace_divergence() {
                EquivalenceKind::WorkspaceDivergence.as_str()
            } else {
                EquivalenceKind::Direct.as_str()
            };

            SeedCase {
                case_id: format!("{OPERATION}-{}-0", label(&fixture.name)),
                family: OPERATION.to_string(),
                path: PATH.to_string(),
                contract: DivTruncValidation::contract(),
                fixture: fixture.fixture.clone(),
                attributes: Vec::new(),
                scenario: label(&fixture.name),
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
