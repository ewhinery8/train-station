//! Typed split/select/identity cotangents beside the existing F32 join matrix.

use crate::contract::{CompactValidation, ConcatenateValidation, StackValidation};
use crate::correctness::cases::SeedCase;
use crate::correctness::cases::copy_public::codec::encode;
use crate::correctness::{CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::fixture::width_of_name;
use crate::worker::{EncodedTensor, GradSlot};
use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationOperation,
    ViewRecipe,
};

#[cfg(test)]
mod tests;

const DTYPES: &[&str] = &["f64", "f16", "bf16", "c64", "c128"];
const FAMILIES: &[&str] = &["stack_host", "concatenate_host", "compact_host"];
const CHECKS: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
    CheckKind::CanonicalInvariance,
    CheckKind::Dispatch,
];
const MIXED_DTYPES: &[(&str, &str, &str)] = &[
    ("f16", "bf16", "f32"),
    ("bf16", "f16", "f32"),
    ("f32", "f64", "f64"),
    ("f64", "c64", "c128"),
    ("c64", "f64", "c128"),
    ("c128", "f32", "c128"),
];
const SEED: [f64; 6] = [0.5, -2.0, 1.25, 7.0, -0.5, 8.0];

#[derive(Clone, Debug)]
pub(in crate::correctness) struct JoinScenario {
    pub name: String,
    pub family: &'static str,
    pub dtype: &'static str,
    pub count: usize,
    other_dtype: &'static str,
    output_dtype: &'static str,
    matrix: Option<(usize, usize)>,
}

impl JoinScenario {
    #[inline]
    pub fn path(&self) -> &'static str {
        match self.family {
            "stack_host" => "stack_cpu",
            "concatenate_host" => "concatenate_cpu",
            _ => "compact_cpu",
        }
    }

    fn input_counts(&self) -> Vec<usize> {
        match self.family {
            "stack_host" => vec![self.count, self.count],
            "concatenate_host" => vec![
                self.count,
                if self.matrix.is_some() { self.count } else { 1 },
            ],
            _ => vec![self.count],
        }
    }

    pub fn shape(&self) -> Vec<u64> {
        if let Some((rows, columns)) = self.matrix {
            return match self.family {
                "stack_host" => vec![2, rows as u64, columns as u64],
                "concatenate_host" => vec![rows as u64, (columns * 2) as u64],
                _ => vec![rows as u64, columns as u64],
            };
        }
        match self.family {
            "stack_host" => vec![self.count as u64, 2],
            "concatenate_host" => vec![(self.count + 1) as u64],
            _ => vec![self.count as u64],
        }
    }

    pub fn attributes(&self) -> Vec<u8> {
        if self.family == "compact_host" {
            Vec::new()
        } else {
            (if self.matrix.is_some() && self.family == "stack_host" {
                0i64
            } else {
                -1i64
            })
            .to_le_bytes()
            .to_vec()
        }
    }

    pub fn fixture(&self) -> Fixture {
        let mut bases = Vec::new();
        let mut tensors = Vec::new();

        for (ordinal, count) in self.input_counts().into_iter().enumerate() {
            let dtype = if ordinal == 0 {
                self.dtype
            } else {
                self.other_dtype
            };
            let name = format!("piece{ordinal}");
            let bytes = (0..count)
                .flat_map(|index| encode(dtype, input_value(dtype, index, ordinal)))
                .collect();
            let (base_shape, shape, strides, recipe) = if let Some((rows, columns)) = self.matrix {
                (
                    vec![columns, rows],
                    vec![rows, columns],
                    vec![
                        width_of_name(dtype) as isize,
                        (rows * width_of_name(dtype)) as isize,
                    ],
                    ViewRecipe::Transpose { dim0: 0, dim1: 1 },
                )
            } else {
                (
                    vec![count],
                    vec![count],
                    vec![width_of_name(dtype) as isize],
                    ViewRecipe::Identity,
                )
            };

            bases.push(StorageBase::typed(&name, dtype, (base_shape, bytes)));
            tensors.push(FixtureTensor::new(
                &name,
                TensorLayout {
                    shape,
                    byte_strides: strides,
                    byte_offset: 0,
                },
                TensorIdentity {
                    base_id: name.clone(),
                    leaf_id: (ordinal == 0).then(|| "requested-piece".into()),
                    view_recipe: recipe,
                },
            ));
        }

        Fixture::new(bases, tensors)
    }

    fn output_index(&self, ordinal: usize, index: usize) -> usize {
        match (self.family, self.matrix) {
            ("stack_host", Some(_)) => ordinal * self.count + index,
            ("stack_host", None) => 2 * index + ordinal,
            ("concatenate_host", Some((_, columns))) => {
                index / columns * columns * 2 + ordinal * columns + index % columns
            }
            ("concatenate_host", None) => ordinal * self.count + index,
            _ => index,
        }
    }

    pub fn expected_output(&self) -> EncodedTensor {
        let width = width_of_name(self.output_dtype);
        let count = self.shape().iter().product::<u64>() as usize;
        let mut bytes = vec![0; count * width];

        for (ordinal, count) in self.input_counts().into_iter().enumerate() {
            let dtype = if ordinal == 0 {
                self.dtype
            } else {
                self.other_dtype
            };

            for index in 0..count {
                let stored = self.matrix.map_or(index, |(rows, columns)| {
                    index % columns * rows + index / columns
                });
                let output = self.output_index(ordinal, index) * width;
                bytes[output..output + width].copy_from_slice(&encode(
                    self.output_dtype,
                    input_value(dtype, stored, ordinal),
                ));
            }
        }

        EncodedTensor::new(self.shape(), bytes)
    }

    fn seed_element(&self, index: usize, dtype: &str) -> Vec<u8> {
        let value = SEED[index % SEED.len()];
        encode(
            dtype,
            (
                value,
                if self.output_dtype.starts_with('c') {
                    -0.5 * value
                } else {
                    0.0
                },
            ),
        )
    }

    pub fn seed(&self) -> EncodedTensor {
        let dtype = if matches!(self.output_dtype, "f16" | "bf16") {
            "f32"
        } else {
            self.output_dtype
        };
        let count = self.shape().iter().product::<u64>() as usize;

        EncodedTensor::new(
            self.shape(),
            (0..count)
                .flat_map(|index| self.seed_element(index, dtype))
                .collect(),
        )
    }

    pub fn expected_grads(&self) -> Vec<GradSlot> {
        let bytes = (0..self.count)
            .flat_map(|stored| {
                let logical = self.matrix.map_or(stored, |(rows, columns)| {
                    stored % rows * columns + stored / rows
                });
                self.seed_element(self.output_index(0, logical), self.dtype)
            })
            .collect();

        let mut gradients = vec![GradSlot::Defined(EncodedTensor::new(
            self.matrix.map_or_else(
                || vec![self.count as u64],
                |(rows, columns)| vec![columns as u64, rows as u64],
            ),
            bytes,
        ))];

        if self.family != "compact_host" {
            gradients.push(GradSlot::Unused);
        }

        gradients
    }

    fn row(&self) -> LedgerRow {
        LedgerRow::new_typed(
            (self.family, 1, self.path(), &self.name, self.dtype),
            ObligationKind::SupportedDomain,
            (ReferenceNote::Available, CHECKS),
        )
    }
}

pub(in crate::correctness) fn scenarios(family: &str) -> Vec<JoinScenario> {
    FAMILIES
        .iter()
        .filter(|&&name| name == family)
        .flat_map(|&family| {
            let homogeneous = DTYPES.iter().flat_map(move |&dtype| {
                [0, 1, 17].map(|count| JoinScenario {
                    name: format!("typed_join_{dtype}_{count}"),
                    family,
                    dtype,
                    count,
                    other_dtype: dtype,
                    output_dtype: dtype,
                    matrix: None,
                })
            });

            let mixed = MIXED_DTYPES
                .iter()
                .filter(move |_| family != "compact_host")
                .flat_map(move |&(dtype, other_dtype, output_dtype)| {
                    [0, 1, 17].map(|count| JoinScenario {
                        name: format!("typed_join_{dtype}_{other_dtype}_{count}"),
                        family,
                        dtype,
                        count,
                        other_dtype,
                        output_dtype,
                        matrix: None,
                    })
                });

            let tiled = DTYPES.iter().flat_map(move |&dtype| {
                [(5, 17), (257, 513)].map(|(rows, columns)| JoinScenario {
                    name: format!("typed_join_{dtype}_transpose_{rows}_{columns}"),
                    family,
                    dtype,
                    count: rows * columns,
                    other_dtype: dtype,
                    output_dtype: dtype,
                    matrix: Some((rows, columns)),
                })
            });

            homogeneous.chain(mixed).chain(tiled)
        })
        .collect()
}

fn input_value(dtype: &str, index: usize, ordinal: usize) -> (f64, f64) {
    (
        (index % 5 + 8 * ordinal) as f64 + 0.5,
        if dtype.starts_with('c') { -0.5 } else { 0.0 },
    )
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    FAMILIES
        .iter()
        .flat_map(|family| scenarios(family).into_iter().map(|scenario| scenario.row()))
        .collect()
}

pub(in crate::correctness) fn cases(family: &str) -> Vec<SeedCase> {
    scenarios(family)
        .into_iter()
        .map(|scenario| {
            let row = scenario.row();
            let contract = match scenario.family {
                "stack_host" => StackValidation::contract(),
                "concatenate_host" => ConcatenateValidation::contract(),
                _ => CompactValidation::contract(),
            };

            SeedCase {
                case_id: format!("{}-{}", scenario.family, scenario.name),
                family: scenario.family.into(),
                path: scenario.path().into(),
                contract,
                fixture: scenario.fixture(),
                attributes: scenario.attributes(),
                scenario: scenario.name,
                obligation_ids: vec![row.id().into()],
                derivative_order: 1,
                expected_error: false,
                expected_error_kind: None,
                seed: None,
                seed_wide: None,
                force_path: None,
                checks: CHECKS.to_vec(),
                equivalence: EquivalenceKind::Direct.as_str(),
                gap: false,
            }
        })
        .collect()
}
