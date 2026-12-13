//! Typed where fixtures retain selected encodings and exercise requested broadcast adjoints.

use crate::contract::{ValidationOperation, WhereCondValidation};
use crate::correctness::cases::SeedCase;
use crate::correctness::cases::copy_public::codec::{edge_bytes, encode};
use crate::correctness::{CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::fixture::width_of_name;
use crate::worker::{EncodedTensor, GradSlot};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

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
];
const BACKWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
    CheckKind::CanonicalInvariance,
];
const INDEPENDENT: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::AccuracyOracle,
    CheckKind::CanonicalInvariance,
];

#[derive(Clone, Debug)]
pub(in crate::correctness) struct WhereScenario {
    pub dtype: &'static str,
    pub layout: &'static str,
    pub gradient: bool,
}

impl WhereScenario {
    pub fn name(&self) -> String {
        format!(
            "typed_where_{}_{}_{}",
            self.dtype,
            self.layout,
            u32::from(self.gradient)
        )
    }

    pub fn has_reference(&self) -> bool {
        crate::contract::libtorch_gaps::libtorch_answers("where_cond", self.dtype)
    }

    pub fn count(&self) -> usize {
        match self.layout {
            "empty" => 0,
            "singleton" => 1,
            "team" => 131_073,
            "broadcast" | "demand_taken" | "demand_other" => 6,
            _ => 19,
        }
    }

    pub fn broadcast(&self) -> bool {
        matches!(self.layout, "broadcast" | "demand_taken" | "demand_other")
    }

    pub fn requested(&self, branch: usize) -> bool {
        branch != 1
            && self.gradient
            && !matches!(
                (self.layout, branch),
                ("demand_taken", 2) | ("demand_other", 0)
            )
    }

    pub fn shape(&self, branch: usize) -> Vec<usize> {
        if self.broadcast() {
            match branch {
                0 => vec![2, 1],
                _ => vec![1, 3],
            }
        } else {
            vec![self.count()]
        }
    }

    pub fn output_shape(&self) -> Vec<u64> {
        if self.broadcast() {
            vec![2, 3]
        } else {
            vec![self.count() as u64]
        }
    }

    pub fn selected(&self, index: usize) -> bool {
        let index = if self.broadcast() { index % 3 } else { index };
        index % 3 != 1
    }

    pub fn fixture(&self) -> Fixture {
        let bases: Vec<_> = ["taken", "condition", "other"]
            .into_iter()
            .enumerate()
            .map(|(branch, id)| {
                let shape = self.shape(branch);
                let count = shape.iter().product();
                let dtype = if branch == 1 { "bool" } else { self.dtype };
                let bytes = if branch == 1 {
                    (0..count).map(|index| u8::from(index % 3 != 1)).collect()
                } else if self.layout == "edges" {
                    let mut bytes = edge_bytes(dtype, count);
                    if branch == 2 && count > 1 {
                        bytes.rotate_left(width_of_name(dtype));
                    }
                    bytes
                } else {
                    (0..count)
                        .flat_map(|index| {
                            encode(
                                dtype,
                                (
                                    (index % 4 + branch + 1) as f64,
                                    if dtype.starts_with('c') { -0.5 } else { 0.0 },
                                ),
                            )
                        })
                        .collect()
                };

                StorageBase::typed(id, dtype, (shape, bytes))
            })
            .collect();

        let tensors = bases
            .iter()
            .enumerate()
            .map(|(branch, base)| {
                let shape = self.shape(branch);
                let width = width_of_name(base.dtype()) as isize;
                let strides = if shape.len() == 2 {
                    vec![shape[1] as isize * width, width]
                } else {
                    vec![width]
                };

                FixtureTensor::new(
                    base.id(),
                    TensorLayout {
                        shape,
                        byte_strides: strides,
                        byte_offset: 0,
                    },
                    TensorIdentity {
                        base_id: base.id().into(),
                        leaf_id: self
                            .requested(branch)
                            .then(|| format!("{}_leaf", base.id())),
                        view_recipe: ViewRecipe::Identity,
                    },
                )
            })
            .collect();

        Fixture::new(bases, tensors)
    }

    pub fn seed_values(&self) -> Vec<(f64, f64)> {
        (0..self.count())
            .map(|index| {
                let real = [0.5, -2.0, 1.25, 4.0, -0.5, 2.0][index % 6];
                (
                    real,
                    if self.dtype.starts_with('c') {
                        -real * 0.5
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
            self.output_shape(),
            self.seed_values()
                .into_iter()
                .flat_map(|value| encode(dtype, value))
                .collect(),
        )
    }

    pub fn expected_output(&self) -> EncodedTensor {
        let fixture = self.fixture();
        let width = width_of_name(self.dtype);
        let bytes = (0..self.count())
            .flat_map(|index| {
                let taken = self.selected(index);
                let branch = if taken { 0 } else { 2 };
                let source = if self.broadcast() {
                    if taken { index / 3 } else { index % 3 }
                } else {
                    index
                };

                fixture.bases()[branch].bytes()[source * width..(source + 1) * width]
                    .iter()
                    .copied()
            })
            .collect();

        EncodedTensor::new(self.output_shape(), bytes)
    }

    // Binary-fraction seeds sum exactly in both F32 and F64, so the source-map oracle
    // is independent of the candidate reduction tree and half conversion.
    pub fn expected_grads(&self) -> Vec<GradSlot> {
        [0, 1, 2]
            .into_iter()
            .map(|branch| {
                if branch == 1 || !self.requested(branch) {
                    return GradSlot::Unused;
                }

                let shape = self.shape(branch);
                let mut values = vec![(0.0, 0.0); shape.iter().product()];

                for (index, seed) in self.seed_values().into_iter().enumerate() {
                    if self.selected(index) == (branch == 0) {
                        let source = if self.broadcast() {
                            if branch == 0 { index / 3 } else { index % 3 }
                        } else {
                            index
                        };
                        values[source].0 += seed.0;
                        values[source].1 += seed.1;
                    }
                }

                GradSlot::Defined(EncodedTensor::new(
                    shape.into_iter().map(|extent| extent as u64).collect(),
                    values
                        .into_iter()
                        .flat_map(|value| encode(self.dtype, value))
                        .collect(),
                ))
            })
            .collect()
    }

    pub fn rows(&self) -> Vec<LedgerRow> {
        (0..=u32::from(self.gradient))
            .map(|order| {
                let checks = if !self.has_reference() {
                    INDEPENDENT
                } else if order == 0 {
                    FORWARD
                } else {
                    &[
                        CheckKind::Vjp,
                        CheckKind::GradientState,
                        CheckKind::GradientOracle,
                        CheckKind::CanonicalInvariance,
                    ]
                };

                LedgerRow::new_typed(
                    (
                        "where_cond",
                        order,
                        "where_cond_cpu_scalar",
                        &self.name(),
                        self.dtype,
                    ),
                    if self.has_reference() {
                        ObligationKind::SupportedDomain
                    } else {
                        ObligationKind::ReferenceGap
                    },
                    (
                        if self.has_reference() {
                            ReferenceNote::Available
                        } else {
                            ReferenceNote::NormalizedOracle
                        },
                        checks,
                    ),
                )
            })
            .collect()
    }
}

pub(in crate::correctness) fn scenarios() -> Vec<WhereScenario> {
    let mut scenarios = Vec::new();
    for &dtype in DTYPES {
        for layout in ["empty", "singleton", "tail", "edges", "broadcast", "team"] {
            scenarios.push(WhereScenario {
                dtype,
                layout,
                gradient: false,
            });
        }
        if DIFFERENTIABLE.contains(&dtype) {
            for layout in [
                "empty",
                "singleton",
                "tail",
                "broadcast",
                "demand_taken",
                "demand_other",
                "team",
            ] {
                scenarios.push(WhereScenario {
                    dtype,
                    layout,
                    gradient: true,
                });
            }
        }
    }

    scenarios
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    scenarios()
        .into_iter()
        .flat_map(|scenario| scenario.rows())
        .collect()
}

pub(in crate::correctness) fn cases() -> Vec<SeedCase> {
    scenarios()
        .into_iter()
        .map(|scenario| {
            let rows = scenario.rows();

            SeedCase {
                case_id: format!("where_cond-{}", scenario.name()),
                family: "where_cond".into(),
                path: "where_cond_cpu_scalar".into(),
                contract: WhereCondValidation::contract(),
                fixture: scenario.fixture(),
                attributes: Vec::new(),
                scenario: scenario.name(),
                obligation_ids: rows.iter().map(|row| row.id().into()).collect(),
                derivative_order: u32::from(scenario.gradient),
                expected_error: false,
                expected_error_kind: None,
                seed: None,
                seed_wide: None,
                force_path: None,
                checks: if scenario.gradient {
                    BACKWARD
                } else if scenario.has_reference() {
                    FORWARD
                } else {
                    INDEPENDENT
                }
                .to_vec(),
                equivalence: EquivalenceKind::Direct.as_str(),
                gap: false,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests;
