//! CPU operand tuples required by pinned LibTorch 2.14 behavior.

use crate::contract::NormalizationWords;
use crate::correctness::{
    CheckKind, LedgerRow, ObligationKind, ReferenceNote, SeedCase, seed_cases_for,
};
use crate::support_ledger::{CatalogFacts, Mode, coverage};
use crate::{ValidationError, ViewRecipe};

#[cfg(test)]
mod tests;

const OPERATIONS: &[&str] = &["layer_norm", "rms_norm", "scatter", "scatter_add"];
const HALF_DTYPES: &[&str] = &["f16", "bf16"];

// ATen's CPU scatter tensor overloads dispatch the standard real, integer, complex,
// bare-bones unsigned, Bool and half types. I128 and U128 have no native storage dtype.
const SCATTER_VJP_DTYPES: &[&str] = &["f16", "bf16", "f32", "f64", "c64", "c128"];
const SCATTER_FORWARD_ONLY_DTYPES: &[&str] =
    &["bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Operands {
    Weight,
    WeightAndBias,
    Bias,
    Scatter,
}

impl Operands {
    fn matches(self, case: &SeedCase, requirement: Requirement) -> bool {
        let tensors = case.fixture.tensors();
        let (dtypes, affine_flags): (&[&str], _) = match self {
            Self::Weight => (&[requirement.dtype, "f32"], Some(1)),
            Self::WeightAndBias => (&[requirement.dtype, "f32", "f32"], Some(3)),
            Self::Bias => (&[requirement.dtype, "f32"], Some(2)),
            Self::Scatter => (&[requirement.dtype, "i32", requirement.dtype], None),
        };

        if tensors.len() != dtypes.len() {
            return false;
        }

        let exercised_slot = if let Some(expected_flags) = affine_flags {
            let Ok(NormalizationWords([rank, flags, _])) =
                NormalizationWords::decode(&case.attributes)
            else {
                return false;
            };
            if flags != expected_flags || rank == 0 || rank > tensors[0].shape().len() as u64 {
                return false;
            }
            0
        } else {
            if case.attributes.len() != size_of::<i64>()
                || (requirement.mode == Mode::Vjp && tensors[1].shape() != tensors[2].shape())
            {
                return false;
            }
            1
        };

        // Empty indices bypass ATen's index dtype check. Empty activations do not
        // exercise the affine calculation.
        !tensors[exercised_slot].shape().contains(&0)
            && tensors
                .iter()
                .zip(dtypes)
                .enumerate()
                .all(|(slot, (tensor, &dtype))| {
                    let needs_grad =
                        requirement.mode == Mode::Vjp && (self != Self::Scatter || slot != 1);
                    (!needs_grad
                        || (tensor.leaf_id().is_some()
                            && !matches!(tensor.view_recipe(), ViewRecipe::DetachAlias)))
                        && case.fixture.bases().iter().any(|base| {
                            base.id() == tensor.base_id()
                                && base.device() == "cpu"
                                && base.dtype() == dtype
                        })
                })
    }

    fn description(self, dtype: &str) -> String {
        match self {
            Self::Weight => format!("input={dtype}, weight=f32, bias=absent"),
            Self::WeightAndBias => format!("input={dtype}, weight=f32, bias=f32"),
            Self::Bias => format!("input={dtype}, weight=absent, bias=f32"),
            Self::Scatter => format!("target={dtype}, index=i32, source={dtype}"),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Requirement {
    operation: &'static str,
    dtype: &'static str,
    operands: Operands,
    mode: Mode,
}

impl Requirement {
    fn matches<'a>(self, case: &SeedCase, rows: impl FnOnce() -> &'a [LedgerRow]) -> bool {
        let (order, check) = match self.mode {
            Mode::Forward => (0, CheckKind::ForwardValues),
            Mode::Vjp => (1, CheckKind::Vjp),
            Mode::HigherOrder => unreachable!("operand requirements cover forward and first VJP"),
        };

        if case.family != self.operation
            || case.contract.name() != self.operation
            || case.gap
            || case.expected_error
            || case.expected_error_kind.is_some()
            || !case.checks.contains(&check)
            || case.fixture.output_ordinals() != [0]
            || !self.operands.matches(case, self)
            || case.fixture.encode().is_err()
        {
            return false;
        }

        rows().iter().any(|row| {
            row.family() == self.operation
                && row.dtype() == self.dtype
                && row.device() == "cpu"
                && row.kind() == ObligationKind::SupportedDomain
                && row.reference() != ReferenceNote::Unavailable
                && row.derivative_order() == order
                && row.checks().contains(&check)
                && case.obligation_ids.iter().any(|id| id == row.id())
                && coverage::matches(row, case)
        })
    }
}

fn requirements(operation: &'static str) -> impl Iterator<Item = Requirement> {
    use Operands::{Bias, Scatter, Weight, WeightAndBias};

    const BOTH: &[Mode] = &[Mode::Forward, Mode::Vjp];
    const FORWARD: &[Mode] = &[Mode::Forward];

    let domains: &[(&[&str], Operands, &[Mode])] = match operation {
        // With no weight, native LayerNorm's half backward dispatch selects the
        // activation dtype for its parameters, although forward saved F32 stats.
        "layer_norm" => &[
            (HALF_DTYPES, Weight, BOTH),
            (HALF_DTYPES, WeightAndBias, BOTH),
            (HALF_DTYPES, Bias, FORWARD),
        ],
        "rms_norm" => &[(HALF_DTYPES, Weight, BOTH)],
        "scatter" | "scatter_add" => &[
            (SCATTER_VJP_DTYPES, Scatter, BOTH),
            (SCATTER_FORWARD_ONLY_DTYPES, Scatter, FORWARD),
        ],
        _ => &[],
    };

    domains.iter().flat_map(move |&(dtypes, operands, modes)| {
        dtypes.iter().flat_map(move |&dtype| {
            modes.iter().map(move |&mode| Requirement {
                operation,
                dtype,
                operands,
                mode,
            })
        })
    })
}

pub(super) fn require_coverage<'a>(
    rows: impl Fn() -> &'a [LedgerRow],
    facts: &CatalogFacts,
) -> Result<(), ValidationError> {
    require_coverage_with(rows, facts, |operation| seed_cases_for(operation, false))
}

fn require_coverage_with<'a>(
    rows: impl Fn() -> &'a [LedgerRow],
    facts: &CatalogFacts,
    mut generate: impl FnMut(&str) -> Result<Vec<SeedCase>, ValidationError>,
) -> Result<(), ValidationError> {
    let mut findings = Vec::new();

    for &operation in OPERATIONS {
        let Some(fact) = facts.operation(operation) else {
            findings.push(format!("{operation} cpu: operation is not registered"));
            continue;
        };

        let cases = match generate(operation) {
            Ok(cases) => cases,
            Err(error) => {
                findings.push(format!("{operation} cpu: seed generation failed: {error}"));
                continue;
            }
        };
        for requirement in requirements(operation) {
            let reason = if requirement.mode == Mode::Vjp
                && !(fact.derivative_rule && fact.derivative_edges)
            {
                "candidate has no derivative registration or edges"
            } else if cases.iter().any(|case| requirement.matches(case, &rows)) {
                continue;
            } else {
                "no matching supported row and generated seed witness"
            };

            findings.push(format!(
                "{operation} cpu {} ({}): {reason}",
                requirement.mode.as_str(),
                requirement.operands.description(requirement.dtype),
            ));
        }
    }

    if findings.is_empty() {
        return Ok(());
    }
    Err(ValidationError::setup(format!(
        "required operand-dtype coverage is incomplete:\n{}",
        findings.join("\n")
    )))
}
