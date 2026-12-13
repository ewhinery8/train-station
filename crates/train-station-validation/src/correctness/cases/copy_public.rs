//! Destination-aware snapshot copy fixtures; expectations use literal encodings and index maps.

use crate::contract::{CopyValidation, ValidationOperation};
use crate::correctness::cases::SeedCase;
use crate::correctness::{CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::fixture::width_of_name;
use crate::worker::{EncodedTensor, GradSlot};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

pub(in crate::correctness) mod codec;
use codec::{edge_bytes, encode, values};

#[cfg(test)]
mod tests;

pub(in crate::correctness) const FAMILY: &str = "copy_public";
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
const BACKWARD: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
    CheckKind::CanonicalInvariance,
];

#[derive(Clone, Debug)]
pub(in crate::correctness) struct CopyScenario {
    pub name: String,
    pub source: &'static str,
    pub target: &'static str,
    pub layout: &'static str,
    pub gradient: bool,
}

impl CopyScenario {
    fn new(pair: (&'static str, &'static str), layout: &'static str, gradient: bool) -> Self {
        let (source, target) = pair;
        Self {
            name: format!(
                "public_copy_{source}_{target}_{layout}_{}",
                u8::from(gradient)
            ),
            source,
            target,
            layout,
            gradient,
        }
    }

    pub fn has_reference(&self) -> bool {
        ![self.source, self.target]
            .iter()
            .any(|dtype| matches!(*dtype, "i128" | "u128"))
    }

    pub fn fixture(&self) -> Fixture {
        let width = width_of_name(self.source);
        let (base_shape, shape, strides, offset, recipe) = match self.layout {
            "empty" => (
                vec![0, 3],
                vec![0, 3],
                vec![3 * width as isize, width as isize],
                0,
                ViewRecipe::Identity,
            ),
            "singleton" => (vec![], vec![], vec![], 0, ViewRecipe::Identity),
            "offset" => (
                vec![7],
                vec![6],
                vec![width as isize],
                width,
                ViewRecipe::Slice {
                    dim: 0,
                    start: 1,
                    end: 7,
                },
            ),
            "transposed" => (
                vec![3, 2],
                vec![2, 3],
                vec![width as isize, 2 * width as isize],
                0,
                ViewRecipe::Transpose { dim0: 0, dim1: 1 },
            ),
            "broadcast" => (
                vec![1, 3],
                vec![1, 3],
                vec![3 * width as isize, width as isize],
                0,
                ViewRecipe::Identity,
            ),
            "zero_stride" => (
                vec![1, 3],
                vec![2, 3],
                vec![0, width as isize],
                0,
                ViewRecipe::Expand { shape: vec![2, 3] },
            ),
            _ => (
                vec![17],
                vec![17],
                vec![width as isize],
                0,
                ViewRecipe::Identity,
            ),
        };

        let count = base_shape.iter().product();
        let source = if self.layout == "edges" {
            edge_bytes(self.source, count)
        } else {
            values(self.source, count, 0.75)
        };

        let destination_shape = self.output_shape();
        let destination_count: usize = destination_shape.iter().product();
        let destination_width = width_of_name(self.target);
        let mut destination_strides = vec![destination_width as isize; destination_shape.len()];
        let mut stride = destination_width as isize;

        for (axis, &extent) in destination_shape.iter().enumerate().rev() {
            destination_strides[axis] = stride;
            stride *= extent as isize;
        }

        let destination = StorageBase::typed(
            "destination",
            self.target,
            (
                destination_shape.clone(),
                vec![0; destination_count * destination_width],
            ),
        );
        let source_base = StorageBase::typed("source", self.source, (base_shape, source));
        let dest_tensor = FixtureTensor::new(
            "destination",
            TensorLayout {
                shape: destination_shape,
                byte_strides: destination_strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "destination".into(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        );
        let source_tensor = FixtureTensor::new(
            "source",
            TensorLayout {
                shape,
                byte_strides: strides,
                byte_offset: offset,
            },
            TensorIdentity {
                base_id: "source".into(),
                leaf_id: self.gradient.then(|| "source_leaf".into()),
                view_recipe: recipe,
            },
        );

        Fixture::new(
            vec![destination, source_base],
            vec![dest_tensor, source_tensor],
        )
    }

    pub fn output_shape(&self) -> Vec<usize> {
        match self.layout {
            "empty" => vec![0, 3],
            "singleton" => vec![],
            "broadcast" | "zero_stride" | "transposed" => vec![2, 3],
            "offset" => vec![6],
            _ => vec![17],
        }
    }

    pub fn expected(&self) -> EncodedTensor {
        let fixture = self.fixture();
        let source = fixture.bases()[1].bytes();
        let width = width_of_name(self.source);
        let count = self.output_shape().iter().product();
        let bytes = (0..count)
            .flat_map(|index| {
                let source_index = match self.layout {
                    "broadcast" | "zero_stride" => index % 3,
                    "offset" => index + 1,
                    "transposed" => (index % 3) * 2 + index / 3,
                    _ => index,
                };

                if self.source == self.target {
                    source[source_index * width..(source_index + 1) * width].to_vec()
                } else {
                    let real = if self.source == "bool" {
                        f64::from(source_index % 3 != 0)
                    } else if DIFFERENTIABLE.contains(&self.source) {
                        (source_index % 3) as f64 + 0.75
                    } else {
                        (source_index % 3) as f64
                    };
                    let imaginary = if self.source.starts_with('c') {
                        0.5
                    } else {
                        0.0
                    };

                    encode(self.target, (real, imaginary))
                }
            })
            .collect();

        EncodedTensor::new(
            self.output_shape()
                .into_iter()
                .map(|extent| extent as u64)
                .collect(),
            bytes,
        )
    }

    pub fn seed(&self) -> EncodedTensor {
        let count = self.output_shape().iter().product();
        // Half cotangents use the existing F32 wire form; both workers convert to the output dtype.
        let wire_dtype = if matches!(self.target, "f16" | "bf16") {
            "f32"
        } else {
            self.target
        };

        let bytes = (0..count)
            .flat_map(|index| {
                encode(
                    wire_dtype,
                    (
                        SEED[index % 6],
                        if self.target.starts_with('c') {
                            IMAGINARY[index % 6]
                        } else {
                            0.0
                        },
                    ),
                )
            })
            .collect();

        EncodedTensor::new(
            self.output_shape()
                .into_iter()
                .map(|extent| extent as u64)
                .collect(),
            bytes,
        )
    }

    pub fn expected_grads(&self) -> Vec<GradSlot> {
        let shape = if self.layout == "broadcast" {
            vec![1, 3]
        } else {
            self.output_shape()
        };

        let count = shape.iter().product();
        let bytes = (0..count)
            .flat_map(|index| {
                let (mut real, mut imaginary) = (SEED[index % 6], IMAGINARY[index % 6]);

                if self.layout == "broadcast" {
                    real += SEED[index + 3];
                    imaginary += IMAGINARY[index + 3];
                }
                if !self.target.starts_with('c') {
                    imaginary = 0.0;
                }
                encode(self.source, (real, imaginary))
            })
            .collect();

        vec![
            GradSlot::Unused,
            GradSlot::Defined(EncodedTensor::new(
                shape.into_iter().map(|extent| extent as u64).collect(),
                bytes,
            )),
        ]
    }
}

const SEED: [f64; 6] = [1.0, 2.0, 3.0, -1.0, 0.5, -2.0];
const IMAGINARY: [f64; 6] = [0.5, -1.0, 2.0, 1.5, 0.5, -1.0];

pub(in crate::correctness) fn scenarios() -> Vec<CopyScenario> {
    let mut scenarios = Vec::new();
    for &dtype in DTYPES {
        for layout in [
            "empty",
            "singleton",
            "edges",
            "offset",
            "transposed",
            "broadcast",
            "zero_stride",
        ] {
            scenarios.push(CopyScenario::new((dtype, dtype), layout, false));
        }

        for &target in DTYPES {
            if target != dtype {
                scenarios.push(CopyScenario::new((dtype, target), "broadcast", false));
            }
        }
    }

    for &source in DIFFERENTIABLE {
        for &target in DIFFERENTIABLE {
            for layout in ["tail", "broadcast"] {
                scenarios.push(CopyScenario::new((source, target), layout, true));
            }
        }
    }

    scenarios
}

fn row(scenario: &CopyScenario) -> LedgerRow {
    let checks = match (scenario.gradient, scenario.has_reference()) {
        (false, true) => FORWARD,
        (true, true) => BACKWARD,
        (false, false) => &[CheckKind::AccuracyOracle, CheckKind::CanonicalInvariance],
        (true, false) => &[CheckKind::GradientState, CheckKind::GradientOracle],
    };

    LedgerRow::new_typed(
        (
            FAMILY,
            u32::from(scenario.gradient),
            "snapshot_copy",
            &scenario.name,
            scenario.target,
        ),
        if scenario.has_reference() {
            ObligationKind::SupportedDomain
        } else {
            ObligationKind::ReferenceGap
        },
        (
            if scenario.has_reference() {
                ReferenceNote::Available
            } else {
                ReferenceNote::Unavailable
            },
            checks,
        ),
    )
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    scenarios().iter().map(row).collect()
}

pub(in crate::correctness) fn cases() -> Vec<SeedCase> {
    scenarios()
        .into_iter()
        .map(|scenario| {
            let row = row(&scenario);

            SeedCase {
                case_id: scenario.name.clone(),
                family: FAMILY.into(),
                path: "snapshot_copy".into(),
                contract: CopyValidation::contract(),
                fixture: scenario.fixture(),
                attributes: Vec::new(),
                scenario: scenario.name,
                obligation_ids: vec![row.id().into()],
                derivative_order: u32::from(scenario.gradient),
                expected_error: false,
                expected_error_kind: None,
                seed: None,
                seed_wide: None,
                force_path: None,
                checks: row.checks().to_vec(),
                equivalence: EquivalenceKind::Functional.as_str(),
                gap: false,
            }
        })
        .collect()
}
