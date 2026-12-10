//! The independent half floor `remainder` fixtures and the promoted-result pairs as `remainder`
//! ledger obligations and seed cases.
//!
//! Each fixture keeps its own obligation so an F16/BF16 cell is supported only by the exact case
//! that discharged it. A half-result fixture is judged against the independent result and, where
//! the native ABI carries its operands, against LibTorch. Three rows differ from native and
//! stand on the independent result alone (a workspace divergence): the BF16 rows holding a
//! finite pair whose F32 quotient overflows (the vector `fmod` lane answers NaN), the integer
//! rows whose native conversion detours through F32, and the I128/U128 rows the native ABI cannot
//! carry. A pair whose pinned result is F32 or F64 runs the wide floor remainder on exactly
//! converted operands, so it is judged against both the independent result and LibTorch under its
//! result dtype, except where the F32 vector lane overflows.

use std::sync::OnceLock;

use crate::Fixture;
use crate::contract::{RemainderValidation, ValidationOperation};
use crate::correctness::cases::SeedCase;
use crate::correctness::dtype_half::floor_remainder_half::pin::{Native, promoted_pins};
use crate::correctness::dtype_half::floor_remainder_half::{Scenario, scenarios};
use crate::correctness::dtype_half::quotient_cases::{Disposition, label};
use crate::correctness::{EquivalenceKind, LedgerRow};
use crate::worker::EncodedTensor;

const OPERATION: &str = "remainder";
const PATH: &str = "remainder_cpu_scalar";

/// One forward fixture of the half floor remainder capability.
#[derive(Debug)]
pub(in crate::correctness) struct Forward {
    name: String,
    /// The result dtype: a half, or F32/F64 for a promoted pair.
    dtype: &'static str,
    fixture: Fixture,
    expected: EncodedTensor,
    disposition: Disposition,
    has_native: bool,
}

impl Forward {
    fn half(row: Scenario) -> Self {
        // The native vector lane NaNs are not modelled in the native expectation, so a row that
        // holds an overflowing quotient is a disagreement whatever the model says.
        let disposition = if row.wide_quotient {
            Disposition::NativeDisagreement
        } else {
            Disposition::classify(row.native.as_ref(), (&row.expected, row.half))
        };

        Self {
            disposition,
            has_native: row.native.is_some(),
            name: row.name,
            dtype: row.half,
            fixture: row.fixture,
            expected: row.expected,
        }
    }

    fn promoted(pin: super::floor_remainder_half::pin::Pin) -> Self {
        let disposition = match pin.native {
            Native::Equal => Disposition::NativeParity,
            Native::QuotientOverflow => Disposition::NativeDisagreement,
            Native::WideInteger => Disposition::Independent,
        };

        Self {
            disposition,
            has_native: pin.native != Native::WideInteger,
            name: pin.name,
            dtype: pin.result,
            fixture: pin.fixture,
            expected: pin.expected,
        }
    }

    /// The tensor the capability returns: the independent result, which the native one equals
    /// wherever the row's disposition says so.
    #[inline]
    pub(in crate::correctness) const fn expected(&self) -> &EncodedTensor {
        &self.expected
    }

    /// The result dtype the independent tensor is judged in.
    #[inline]
    pub(in crate::correctness) const fn dtype(&self) -> &'static str {
        self.dtype
    }
}

/// The fixtures are built once; every case and ledger row reads the same list. The promoted
/// pairs with a half result belong to the shared half fixtures.
fn fixtures() -> &'static [Forward] {
    static ROWS: OnceLock<Vec<Forward>> = OnceLock::new();
    ROWS.get_or_init(|| {
        let mut rows: Vec<Forward> = scenarios().into_iter().map(Forward::half).collect();
        rows.extend(promoted_pins().into_iter().map(Forward::promoted));

        rows
    })
}

/// The forward fixture a seed case names by its label.
pub(in crate::correctness) fn named(name: &str) -> Option<&'static Forward> {
    fixtures().iter().find(|row| label(&row.name) == name)
}

/// The result dtype of a forward case of this family.
pub(in crate::correctness) fn result_dtype(case: &SeedCase) -> Option<&'static str> {
    if case.family != OPERATION || case.derivative_order != 0 {
        return None;
    }

    named(&case.scenario).map(Forward::dtype)
}

fn row(fixture: &Forward) -> LedgerRow {
    let (kind, reference, checks) = fixture.disposition.obligation(fixture.has_native);

    LedgerRow::new_typed(
        (OPERATION, 0, PATH, &label(&fixture.name), fixture.dtype),
        kind,
        (reference, checks),
    )
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    fixtures().iter().map(row).collect()
}

/// The seed cases: one forward case per fixture, then every seeded gradient case.
pub(in crate::correctness) fn cases() -> Vec<SeedCase> {
    let mut cases = forward_cases();
    cases.extend(super::floor_remainder_half_gradient_cases::cases());

    cases
}

fn forward_cases() -> Vec<SeedCase> {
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
                contract: RemainderValidation::contract(),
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
