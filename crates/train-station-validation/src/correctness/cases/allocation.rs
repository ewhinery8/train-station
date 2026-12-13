//! Detached allocation helpers: raw empty payloads are never compared or exported.
//! Output stays contiguous rather than PyTorch's default preserve-format layout.

use train_station::ops::FillScalar;
use train_station::{Tensor, TensorOptions};

use crate::contract::ConstructionWords;
use crate::correctness::cases::SeedCase;
use crate::correctness::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::fixture::FixtureDtype;
use crate::worker::EncodedTensor;
use crate::{
    Fixture, FixtureTensor, OperationContract, StorageBase, TensorIdentity, TensorLayout,
    ValidationError, ViewRecipe,
};

pub(crate) const FAMILIES: &[&str] = &[
    "empty",
    "empty_like",
    "zeros_like",
    "ones_like",
    "full_like",
];
const DTYPES: &[&str] = &[
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128", "f16", "bf16",
    "f32", "f64", "c64", "c128",
];
const CHECKS: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::CanonicalInvariance,
];

/// Shape codes: scalar, empty, singleton, tail, transposed, offset and expanded source.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct AllocationScenario {
    pub family: &'static str,
    pub dtype: &'static str,
    shape_code: u64,
    specimen: u64,
}

impl AllocationScenario {
    pub(crate) fn decode(family: &'static str, bytes: &[u8]) -> Result<Self, ValidationError> {
        let ConstructionWords([shape_code, code, specimen, first, second, third]) =
            ConstructionWords::decode(bytes)?;
        let dtype = DTYPES
            .iter()
            .copied()
            .find(|name| u64::from(FixtureDtype::named(name).unwrap().code) == code)
            .ok_or_else(|| ValidationError::setup("allocation dtype code"))?;

        if !FAMILIES.contains(&family)
            || shape_code > 6
            || specimen > 2
            || [first, second, third] != [0; 3]
            || (family != "full_like" && specimen != 0)
        {
            return Err(ValidationError::setup("allocation attributes"));
        }

        Ok(Self {
            family,
            dtype,
            shape_code,
            specimen,
        })
    }

    pub(crate) fn name(self) -> String {
        format!(
            "allocation_{}_{}_{}_{}",
            self.family, self.dtype, self.shape_code, self.specimen
        )
    }

    pub(crate) fn attributes(self) -> Vec<u8> {
        ConstructionWords([
            self.shape_code,
            u64::from(FixtureDtype::named(self.dtype).unwrap().code),
            self.specimen,
            0,
            0,
            0,
        ])
        .encode()
    }

    pub(crate) fn shape(self) -> Vec<usize> {
        match self.shape_code {
            0 => vec![],
            1 => vec![0],
            2 => vec![1],
            4 | 6 => vec![17, 2],
            _ => vec![17],
        }
    }

    pub(crate) fn fixture(self) -> Fixture {
        if self.family == "empty" {
            return Fixture::new(vec![], vec![]);
        }

        let width = crate::fixture::width_of_name(self.dtype);
        let (base_shape, strides, offset, recipe) = match self.shape_code {
            4 => (
                vec![2, 17],
                vec![width as isize, (17 * width) as isize],
                0,
                ViewRecipe::Transpose { dim0: 0, dim1: 1 },
            ),
            5 => (
                vec![18],
                vec![width as isize],
                width,
                ViewRecipe::Slice {
                    dim: 0,
                    start: 1,
                    end: 18,
                },
            ),
            6 => (
                vec![1, 2],
                vec![0, width as isize],
                0,
                ViewRecipe::Expand { shape: vec![17, 2] },
            ),
            _ => {
                let shape = self.shape();
                let strides = if shape.is_empty() {
                    vec![]
                } else {
                    vec![width as isize]
                };
                (shape, strides, 0, ViewRecipe::Identity)
            }
        };

        let count: usize = base_shape.iter().product();
        Fixture::new(
            vec![StorageBase::typed(
                "template",
                self.dtype,
                (base_shape, vec![0; count * width]),
            )],
            vec![FixtureTensor::new(
                "template",
                TensorLayout {
                    shape: self.shape(),
                    byte_strides: strides,
                    byte_offset: offset,
                },
                TensorIdentity {
                    base_id: "template".into(),
                    leaf_id: matches!(self.dtype, "f16" | "bf16" | "f32" | "f64" | "c64" | "c128")
                        .then(|| "template_leaf".into()),
                    view_recipe: recipe,
                },
            )],
        )
    }

    pub(crate) fn expected(self) -> EncodedTensor {
        let count: usize = self.shape().iter().product();
        let element = if self.family == "zeros_like" {
            vec![0; crate::fixture::width_of_name(self.dtype)]
        } else {
            crate::correctness::construction::constant_specimen(self.dtype, self.specimen).1
        };

        EncodedTensor::new(
            self.shape().into_iter().map(|value| value as u64).collect(),
            element.repeat(count),
        )
    }

    pub(crate) fn has_reference(self) -> bool {
        !matches!(self.dtype, "i128" | "u128")
    }

    pub(crate) fn candidate(self, inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let dtype = DTYPES
            .iter()
            .copied()
            .find(|&name| name == self.dtype)
            .unwrap();

        let descriptor =
            crate::contract::RangeKind::from_code(FixtureDtype::named(dtype).unwrap().code)
                .map(|kind| kind.dtype())
                .unwrap_or(match dtype {
                    "bool" => &train_station::BOOL_DTYPE,
                    "c64" => &train_station::C64_DTYPE,
                    _ => &train_station::C128_DTYPE,
                });

        let mut output = match (self.family, inputs) {
            ("empty", []) => Tensor::empty_with(&self.shape(), TensorOptions::new(descriptor)),
            (family, [source])
                if source.dtype() == descriptor && source.shape() == self.shape() =>
            {
                match family {
                    "empty_like" => source.empty_like(),
                    "zeros_like" => source.zeros_like(),
                    "ones_like" => source.ones_like(),
                    "full_like" => source.full_like(
                        crate::correctness::construction::constant_specimen(
                            self.dtype,
                            self.specimen,
                        )
                        .0,
                    ),
                    _ => return Err(ValidationError::setup("allocation family")),
                }
            }
            _ => {
                return Err(ValidationError::setup(
                    "allocation inputs differ from attributes",
                ));
            }
        }
        .map_err(crate::contract::operation_error)?;

        let device_matches = if let Some(source) = inputs.first() {
            output.device() == source.device()
        } else {
            let runtime =
                train_station::default_runtime().map_err(crate::contract::operation_error)?;
            runtime.default_device().or_else(|| runtime.cpu_device()) == Some(output.device())
        };

        if !device_matches
            || output.shape() != self.shape()
            || output.dtype() != descriptor
            || !output.layout().is_contiguous()
        {
            return Err(ValidationError::setup("allocation metadata or detachment"));
        }

        if self.family.starts_with("empty") {
            // Verify complete overwrite before any typed read; unspecified empty bytes have no oracle.
            output
                .fill_(FillScalar::from(1u8))
                .map_err(crate::contract::operation_error)?;
        }

        Ok(vec![output])
    }

    pub(crate) fn row(self) -> LedgerRow {
        LedgerRow::new_typed(
            (self.family, 0, "allocation_cpu", &self.name(), self.dtype),
            if self.has_reference() {
                ObligationKind::SupportedDomain
            } else {
                ObligationKind::ReferenceGap
            },
            (
                if self.has_reference() {
                    ReferenceNote::Available
                } else {
                    ReferenceNote::Unavailable
                },
                CHECKS,
            ),
        )
    }

    pub(crate) fn case(self) -> SeedCase {
        let row = self.row();

        SeedCase {
            case_id: self.name(),
            family: self.family.into(),
            path: row.path().into(),
            contract: contract(self.family),
            fixture: self.fixture(),
            attributes: self.attributes(),
            scenario: self.name(),
            obligation_ids: vec![row.id().into()],
            derivative_order: 0,
            expected_error: false,
            expected_error_kind: None,
            seed: None,
            seed_wide: None,
            force_path: None,
            checks: CHECKS.to_vec(),
            equivalence: crate::correctness::EquivalenceKind::Functional.as_str(),
            gap: false,
        }
    }
}

pub(crate) fn scenarios() -> Vec<AllocationScenario> {
    DTYPES
        .iter()
        .flat_map(|&dtype| {
            FAMILIES.iter().flat_map(move |&family| {
                (0..7).flat_map(move |shape_code| {
                    (0..if family == "full_like" { 3 } else { 1 }).map(move |specimen| {
                        AllocationScenario {
                            family,
                            dtype,
                            shape_code,
                            specimen,
                        }
                    })
                })
            })
        })
        .collect()
}

pub(crate) fn contract(family: &'static str) -> OperationContract {
    OperationContract::new(family, "allocation-1.0.0")
        .reference(match family {
            "empty" => "torch.empty.memory_format@2.14.0",
            "empty_like" => "torch.empty_like@2.14.0",
            "zeros_like" => "torch.zeros_like@2.14.0",
            "ones_like" => "torch.ones_like@2.14.0",
            _ => "torch.full_like@2.14.0",
        })
        .shape_grammar("detached_contiguous_like_or_explicit_shape")
        .output_arity(1)
        .dtypes(DTYPES)
        .devices(&["cpu"])
        .derivative_order(0)
        .failure(train_station::operation::FailureBehavior::ContentTotal)
        .numerics(train_station::operation::Numerics::STRICT)
}
