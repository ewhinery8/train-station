//! Shipped scalar-overload obligations with independent dyadic forward and seeded VJP fixtures.

mod fixtures;
#[cfg(test)]
mod tests;

use crate::correctness::{
    CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote, SeedCase,
};
use crate::{OperationContract, ValidationOperation};
pub(in crate::correctness) use fixtures::{ScalarClass, Scenario, same};

pub(in crate::correctness) const FAMILIES: &[&str] = &[
    "add_scalar",
    "sub_scalar",
    "mul_scalar",
    "div_scalar",
    "remainder_scalar",
    "fmod_scalar",
];
const DTYPES: &[&str] = &[
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128", "f16", "bf16",
    "f32", "f64", "c64", "c128",
];
const DIFFERENTIABLE: &[&str] = &["f16", "bf16", "f32", "f64", "c64", "c128"];
const FORWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::CanonicalInvariance,
];
const INDEPENDENT: &[CheckKind] = &[CheckKind::AccuracyOracle, CheckKind::CanonicalInvariance];
const BACKWARD: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
    CheckKind::CanonicalInvariance,
];

pub(in crate::correctness) fn contract(family: &str) -> OperationContract {
    use crate::contract::{
        AddScalarValidation, DivScalarValidation, FmodScalarValidation, MulScalarValidation,
        RemainderScalarValidation, SubScalarValidation,
    };

    match family {
        "add_scalar" => AddScalarValidation::contract(),
        "sub_scalar" => SubScalarValidation::contract(),
        "mul_scalar" => MulScalarValidation::contract(),
        "div_scalar" => DivScalarValidation::contract(),
        "remainder_scalar" => RemainderScalarValidation::contract(),
        "fmod_scalar" => FmodScalarValidation::contract(),
        _ => unreachable!("scalar family"),
    }
}

pub(in crate::correctness) fn scenarios(family: &str) -> Vec<Scenario> {
    let family = *FAMILIES
        .iter()
        .find(|&&name| name == family)
        .expect("scalar family");

    let mut scenarios = Vec::new();
    for &dtype in DTYPES {
        for layout in [
            "empty",
            "scalar",
            "tail",
            "offset",
            "transposed",
            "expanded",
        ] {
            scenarios.push(Scenario {
                family,
                dtype,
                layout,
                gradient: false,
                scalar_class: ScalarClass::Float,
            });
        }

        if DIFFERENTIABLE.contains(&dtype) {
            scenarios.push(Scenario {
                family,
                dtype,
                layout: "nonfinite",
                gradient: false,
                scalar_class: ScalarClass::Float,
            });

            if !matches!(family, "remainder_scalar" | "fmod_scalar")
                && matches!(dtype, "f64" | "c128")
            {
                scenarios.push(Scenario {
                    family,
                    dtype,
                    layout: "scalar_precision",
                    gradient: false,
                    scalar_class: ScalarClass::Float,
                });
            }

            if !matches!(dtype, "c64" | "c128")
                || !matches!(family, "remainder_scalar" | "fmod_scalar")
            {
                for layout in ["empty", "tail"] {
                    scenarios.push(Scenario {
                        family,
                        dtype,
                        layout,
                        gradient: true,
                        scalar_class: ScalarClass::Float,
                    });
                }
            }
        }
    }

    for scalar_class in [ScalarClass::Int, ScalarClass::Bool] {
        for dtype in ["i64", "u8", "f32", "f64"] {
            for layout in ["empty", "scalar", "tail"] {
                scenarios.push(Scenario {
                    family,
                    dtype,
                    layout,
                    gradient: false,
                    scalar_class,
                });
            }

            if DIFFERENTIABLE.contains(&dtype)
                && !(scalar_class == ScalarClass::Bool && family == "sub_scalar")
            {
                for layout in ["empty", "tail"] {
                    scenarios.push(Scenario {
                        family,
                        dtype,
                        layout,
                        gradient: true,
                        scalar_class,
                    });
                }
            }
        }
    }

    scenarios
}

impl Scenario {
    pub(in crate::correctness) fn name(self) -> String {
        let name = format!(
            "scalar_rhs_{}_{}_{}",
            self.dtype,
            self.layout,
            u8::from(self.gradient)
        );
        match self.scalar_class {
            ScalarClass::Float => name,
            ScalarClass::Int => format!("{name}_int"),
            ScalarClass::Bool => format!("{name}_bool"),
        }
    }

    pub(in crate::correctness) fn row(self) -> LedgerRow {
        let error = self.error().is_some();
        let reference = self.has_reference();

        let checks = if error {
            &[CheckKind::ExpectedError][..]
        } else if self.gradient {
            BACKWARD
        } else if reference {
            FORWARD
        } else {
            INDEPENDENT
        };

        LedgerRow::new_typed(
            (
                self.family,
                u32::from(self.gradient),
                &self.path(),
                &self.name(),
                self.dtype,
            ),
            if reference && !error {
                ObligationKind::SupportedDomain
            } else {
                ObligationKind::ReferenceGap
            },
            (
                if reference {
                    ReferenceNote::Available
                } else {
                    ReferenceNote::Unavailable
                },
                checks,
            ),
        )
    }
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    FAMILIES
        .iter()
        .flat_map(|family| scenarios(family).into_iter().map(Scenario::row))
        .collect()
}

pub(in crate::correctness) fn cases(family: &str) -> Vec<SeedCase> {
    scenarios(family)
        .into_iter()
        .map(|scenario| {
            let row = scenario.row();

            SeedCase {
                case_id: format!("{}-{}", scenario.family, scenario.name()),
                family: scenario.family.into(),
                path: scenario.path(),
                contract: contract(family),
                fixture: scenario.fixture(),
                attributes: scenario.attributes(),
                scenario: scenario.name(),
                obligation_ids: vec![row.id().into()],
                derivative_order: u32::from(scenario.gradient),
                expected_error: scenario.error().is_some(),
                expected_error_kind: scenario.error(),
                seed: None,
                seed_wide: None,
                force_path: None,
                checks: row.checks().to_vec(),
                equivalence: if scenario.has_reference() {
                    EquivalenceKind::Direct.as_str()
                } else {
                    EquivalenceKind::NativeContractOnly.as_str()
                },
                gap: false,
            }
        })
        .collect()
}
