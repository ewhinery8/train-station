//! Typed native parity and exact dyadic oracles for the optimizer arithmetic families.

mod fixtures;
#[cfg(test)]
mod tests;

use crate::correctness::shipping::{FORWARD_CHECKS, VJP_CHECKS};
use crate::correctness::{EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote, SeedCase};
use crate::{OperationContract, ValidationOperation};
pub(in crate::correctness) use fixtures::{Scenario, same, same_gradients};

pub(in crate::correctness) const FAMILIES: &[&str] = &["lerp", "addcmul", "addcdiv"];
const FLOATS: &[&str] = &["f64", "f16", "bf16", "c64", "c128"];
const INTEGERS: &[&str] = &["i8", "u8", "i16", "i32", "i64"];

fn contract(family: &str, dtype: &str) -> OperationContract {
    use crate::contract::{AddcdivValidation, AddcmulValidation, LerpValidation};
    let contract = match family {
        "lerp" => LerpValidation::contract(),
        "addcmul" => AddcmulValidation::contract(),
        "addcdiv" => AddcdivValidation::contract(),
        _ => unreachable!("typed optimizer family"),
    };

    let dtypes: &'static [&'static str] = match dtype {
        "f64" => &["f64"],
        "f16" => &["f16"],
        "bf16" => &["bf16"],
        "c64" => &["c64"],
        "c128" => &["c128"],
        "i8" => &["i8"],
        "u8" => &["u8"],
        "i16" => &["i16"],
        "i32" => &["i32"],
        "i64" => &["i64"],
        _ => unreachable!("typed optimizer dtype"),
    };

    contract.dtypes(dtypes)
}

pub(in crate::correctness) fn scenarios(family: &str) -> Vec<Scenario> {
    let family = *FAMILIES
        .iter()
        .find(|&&name| name == family)
        .expect("typed optimizer family");
    let mut scenarios = Vec::new();

    for &dtype in FLOATS
        .iter()
        .chain(if family == "addcmul" { INTEGERS } else { &[] })
    {
        for layout in ["domain", "empty", "scalar", "packed", "team"] {
            scenarios.push(Scenario {
                family,
                dtype,
                layout,
                gradient: false,
            });

            if FLOATS.contains(&dtype) {
                scenarios.push(Scenario {
                    family,
                    dtype,
                    layout,
                    gradient: true,
                });
            }
        }

        scenarios.push(Scenario {
            family,
            dtype,
            layout: "special",
            gradient: false,
        });
    }

    scenarios
}

impl Scenario {
    pub(in crate::correctness) fn name(self) -> String {
        if self.layout == "domain" {
            "domain".into()
        } else {
            format!("typed_optimizer_{}_{}", self.dtype, self.layout)
        }
    }

    pub(in crate::correctness) fn path(self) -> String {
        format!("{}_cpu_scalar", self.family)
    }

    pub(in crate::correctness) fn row(self) -> LedgerRow {
        LedgerRow::new_typed(
            (
                self.family,
                u32::from(self.gradient),
                &self.path(),
                &self.name(),
                self.dtype,
            ),
            if self.native_lerp_path_conflict() {
                ObligationKind::WorkspaceDivergence
            } else {
                ObligationKind::SupportedDomain
            },
            (
                if self.native_lerp_path_conflict() {
                    ReferenceNote::NormalizedOracle
                } else {
                    ReferenceNote::Available
                },
                if self.gradient {
                    VJP_CHECKS
                } else {
                    FORWARD_CHECKS
                },
            ),
        )
    }

    pub(in crate::correctness) fn case(self) -> SeedCase {
        let row = self.row();
        SeedCase {
            case_id: format!(
                "{}-typed-{}-{}-{}",
                self.family,
                self.dtype,
                self.layout,
                u8::from(self.gradient)
            ),
            family: self.family.into(),
            path: self.path(),
            contract: contract(self.family, self.dtype),
            fixture: self.fixture(),
            attributes: Vec::new(),
            scenario: self.name(),
            obligation_ids: vec![row.id().into()],
            derivative_order: u32::from(self.gradient),
            expected_error: false,
            expected_error_kind: None,
            seed: None,
            seed_wide: None,
            force_path: None,
            checks: row.checks().to_vec(),
            equivalence: if self.native_lerp_path_conflict() {
                EquivalenceKind::WorkspaceDivergence.as_str()
            } else {
                EquivalenceKind::Direct.as_str()
            },
            gap: false,
        }
    }
}

pub(in crate::correctness) fn cases(family: &str) -> Vec<SeedCase> {
    scenarios(family).into_iter().map(Scenario::case).collect()
}

pub(in crate::correctness) fn routes(case: &SeedCase) -> bool {
    FAMILIES.contains(&case.family.as_str())
        && (case.scenario == "domain" || case.scenario.starts_with("typed_optimizer_"))
}

pub(in crate::correctness) fn scenario_for(case: &SeedCase) -> Option<Scenario> {
    if !routes(case) {
        return None;
    }

    let dtype = case.fixture.bases().first()?.dtype();
    scenarios(&case.family).into_iter().find(|scenario| {
        scenario.dtype == dtype
            && scenario.name() == case.scenario
            && u32::from(scenario.gradient) == case.derivative_order
    })
}

pub(in crate::correctness) fn seed_for(case: &SeedCase) -> Option<crate::worker::EncodedTensor> {
    scenario_for(case)
        .filter(|scenario| scenario.gradient)
        .map(Scenario::seed)
}

/// The original 35 `domain` rows stay owned by the three existing ledger modules.
pub(in crate::correctness) fn additional_ledger_rows() -> Vec<LedgerRow> {
    FAMILIES
        .iter()
        .flat_map(|family| scenarios(family))
        .filter(|scenario| scenario.layout != "domain")
        .map(Scenario::row)
        .collect()
}
