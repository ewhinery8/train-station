//! Exact typed selection fixtures beside the established F32 layout/team matrix.

use train_station::ErrorKind;

use crate::contract::{GatherValidation, IndexSelectValidation, ValidationOperation};
use crate::correctness::cases::SeedCase;
use crate::correctness::cases::copy_public::codec::{edge_bytes, encode};
use crate::correctness::{CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::fixture::width_of_name;
use crate::worker::EncodedTensor;
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

#[cfg(test)]
mod tests;

pub(in crate::correctness) const DTYPES: &[&str] = &[
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128", "f16", "bf16",
    "f32", "f64", "c64", "c128",
];
const DIFFERENTIABLE: &[&str] = &["f16", "bf16", "f32", "f64", "c64", "c128"];
const FORWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::CanonicalInvariance,
    CheckKind::Dispatch,
];
const BACKWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
    CheckKind::CanonicalInvariance,
    CheckKind::Dispatch,
];
const INDEPENDENT: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::AccuracyOracle,
    CheckKind::CanonicalInvariance,
    CheckKind::Dispatch,
];
const HALF_DIV: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
    CheckKind::CanonicalInvariance,
    CheckKind::Dispatch,
];

#[derive(Clone, Debug)]
pub(in crate::correctness) struct SelectionScenario {
    pub name: String,
    pub family: &'static str,
    pub dtype: &'static str,
    pub index_dtype: &'static str,
    pub layout: &'static str,
    pub gradient: bool,
}

impl SelectionScenario {
    #[inline]
    pub fn path(&self) -> &'static str {
        if self.family == "gather" {
            "gather_cpu"
        } else {
            "index_select_cpu"
        }
    }

    pub fn has_reference(&self) -> bool {
        crate::contract::libtorch_gaps::libtorch_answers(self.family, self.dtype)
    }

    pub fn half_divergence(&self) -> bool {
        self.layout == "round_once"
    }

    pub fn error(&self) -> Option<ErrorKind> {
        match self.layout {
            "negative" => Some(ErrorKind::Index),
            "bool_index" | "u8_index" => Some(ErrorKind::Dtype),
            _ => None,
        }
    }

    pub fn indices(&self) -> Vec<i64> {
        match self.layout {
            "empty" => vec![],
            "singleton" => vec![0],
            "negative" => vec![0, -1, 2],
            "round_once" => vec![0, 0, 0],
            _ => (0..19).map(|index| ((index * 7 + 3) % 17) as i64).collect(),
        }
    }

    pub fn source_count(&self) -> usize {
        if self.layout == "singleton" { 1 } else { 17 }
    }

    pub fn fixture(&self) -> Fixture {
        let count = self.source_count();
        let mut bytes = if self.layout == "edges" {
            edge_bytes(self.dtype, count)
        } else {
            (0..count)
                .flat_map(|index| {
                    encode(
                        self.dtype,
                        (
                            (index % 5) as f64
                                + 0.5
                                + if matches!(self.dtype, "f64" | "c128") {
                                    2.0f64.powi(-40)
                                } else {
                                    0.0
                                },
                            if self.dtype.starts_with('c') {
                                -0.5
                            } else {
                                0.0
                            },
                        ),
                    )
                })
                .collect()
        };

        if self.layout == "edges" && self.dtype.starts_with('c') {
            let width = width_of_name(self.dtype);
            let real = bytes.clone();
            for index in 0..count {
                bytes[index * width + width / 2..(index + 1) * width].copy_from_slice(
                    &real[((index + 2) % count) * width..((index + 2) % count) * width + width / 2],
                );
            }
        }

        let index_dtype = match self.layout {
            "bool_index" => "bool",
            "u8_index" => "u8",
            _ => self.index_dtype,
        };
        let indices = self.indices();
        let index_bytes = indices
            .iter()
            .flat_map(|&index| match index_dtype {
                "i32" => (index as i32).to_le_bytes().to_vec(),
                "i64" => index.to_le_bytes().to_vec(),
                _ => vec![(index != 0) as u8],
            })
            .collect();

        let bases = vec![
            StorageBase::typed("source", self.dtype, (vec![count], bytes)),
            StorageBase::typed("index", index_dtype, (vec![indices.len()], index_bytes)),
        ];

        let tensors = bases
            .iter()
            .map(|base| {
                FixtureTensor::new(
                    base.id(),
                    TensorLayout {
                        shape: base.shape().to_vec(),
                        byte_strides: vec![width_of_name(base.dtype()) as isize],
                        byte_offset: 0,
                    },
                    TensorIdentity {
                        base_id: base.id().into(),
                        leaf_id: (base.id() == "source" && self.gradient)
                            .then(|| "source_leaf".into()),
                        view_recipe: ViewRecipe::Identity,
                    },
                )
            })
            .collect();

        Fixture::new(bases, tensors)
    }

    pub fn seed_values(&self) -> Vec<(f64, f64)> {
        if self.half_divergence() {
            let large = if self.dtype == "f16" { 2048.0 } else { 256.0 };
            return vec![(large, 0.0), (1.0, 0.0), (-large, 0.0)];
        }

        let wide = matches!(self.dtype, "f64" | "c128");
        (0..self.indices().len())
            .map(|index| {
                let real = [0.5, -2.0, 1.25, 7.0, -0.5, 8.0][index % 6]
                    + if wide { 2.0f64.powi(-40) } else { 0.0 };
                (
                    real,
                    if self.dtype.starts_with('c') {
                        -0.5 * real
                    } else {
                        0.0
                    },
                )
            })
            .collect()
    }

    pub fn seed(&self) -> EncodedTensor {
        let dtype = if matches!(self.dtype, "f16" | "bf16") {
            "f32"
        } else {
            self.dtype
        };

        EncodedTensor::new(
            vec![self.indices().len() as u64],
            self.seed_values()
                .into_iter()
                .flat_map(|value| encode(dtype, value))
                .collect(),
        )
    }

    pub fn row(&self) -> LedgerRow {
        let (kind, reference, checks) = if self.error().is_some() {
            (
                if self.has_reference() {
                    ObligationKind::SupportedDomain
                } else {
                    ObligationKind::ReferenceGap
                },
                if self.has_reference() {
                    ReferenceNote::Available
                } else {
                    ReferenceNote::Unavailable
                },
                &[CheckKind::ExpectedError][..],
            )
        } else if !self.has_reference() {
            (
                ObligationKind::ReferenceGap,
                ReferenceNote::Unavailable,
                INDEPENDENT,
            )
        } else if self.half_divergence() {
            (
                ObligationKind::WorkspaceDivergence,
                ReferenceNote::Available,
                HALF_DIV,
            )
        } else {
            (
                ObligationKind::SupportedDomain,
                ReferenceNote::Available,
                if self.gradient { BACKWARD } else { FORWARD },
            )
        };

        LedgerRow::new_typed(
            (
                self.family,
                u32::from(self.gradient),
                self.path(),
                &self.name,
                self.dtype,
            ),
            kind,
            (reference, checks),
        )
    }
}

pub(in crate::correctness) fn scenarios(family: &str) -> Vec<SelectionScenario> {
    let Some(family) = ["gather", "index_select"]
        .into_iter()
        .find(|&name| name == family)
    else {
        return Vec::new();
    };

    let mut scenarios = Vec::new();
    for &dtype in DTYPES {
        for index_dtype in ["i32", "i64"] {
            for layout in [
                "empty",
                "singleton",
                "tail",
                "edges",
                "negative",
                "bool_index",
                "u8_index",
            ] {
                scenarios.push(SelectionScenario {
                    name: format!("typed_selection_{dtype}_{index_dtype}_{layout}_0"),
                    family,
                    dtype,
                    index_dtype,
                    layout,
                    gradient: false,
                });
            }

            if DIFFERENTIABLE.contains(&dtype) {
                for layout in ["empty", "singleton", "duplicates"] {
                    scenarios.push(SelectionScenario {
                        name: format!("typed_selection_{dtype}_{index_dtype}_{layout}_1"),
                        family,
                        dtype,
                        index_dtype,
                        layout,
                        gradient: true,
                    });
                }

                if family == "index_select" && matches!(dtype, "f16" | "bf16") {
                    scenarios.push(SelectionScenario {
                        name: format!("typed_selection_{dtype}_{index_dtype}_round_once_1"),
                        family,
                        dtype,
                        index_dtype,
                        layout: "round_once",
                        gradient: true,
                    });
                }
            }
        }
    }

    scenarios
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    ["gather", "index_select"]
        .into_iter()
        .flat_map(|family| scenarios(family).into_iter().map(|scenario| scenario.row()))
        .collect()
}

pub(in crate::correctness) fn cases(family: &str) -> Vec<SeedCase> {
    scenarios(family)
        .into_iter()
        .map(|scenario| {
            let row = scenario.row();

            SeedCase {
                case_id: format!("{}-{}", scenario.family, scenario.name),
                family: scenario.family.into(),
                path: scenario.path().into(),
                contract: if family == "gather" {
                    GatherValidation::contract()
                } else {
                    IndexSelectValidation::contract()
                },
                fixture: scenario.fixture(),
                attributes: 0i64.to_le_bytes().to_vec(),
                scenario: scenario.name.clone(),
                obligation_ids: vec![row.id().into()],
                derivative_order: u32::from(scenario.gradient),
                expected_error: scenario.error().is_some(),
                expected_error_kind: scenario.error(),
                seed: None,
                seed_wide: None,
                force_path: None,
                checks: row.checks().to_vec(),
                equivalence: if scenario.half_divergence() {
                    EquivalenceKind::WorkspaceDivergence.as_str()
                } else {
                    EquivalenceKind::Direct.as_str()
                },
                gap: false,
            }
        })
        .collect()
}
