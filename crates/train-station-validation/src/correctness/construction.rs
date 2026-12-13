//! Zero-input construction coverage and independent structural/distribution oracles.
use crate::Fixture;
use crate::contract::ConstructionWords;
use crate::fixture::FixtureDtype;
use crate::worker::{CaseRequest, EncodedTensor, WorkerOutcome};
pub fn request(operation: &str, n: u64, workers: u32) -> CaseRequest {
    let (version, first, second, third) = match operation {
        "arange" => ("1.0.0", (-7i64) as u64, (n as i64 - 7) as u64, 1),
        "linspace" => (
            "1.0.0",
            u64::from((-1.0f32).to_bits()),
            u64::from(1.0f32.to_bits()),
            0,
        ),
        "uniform" | "normal" => ("splitmix-substreams-v1", 0, u64::from(1.0f32.to_bits()), 0),
        "randint" => ("splitmix-substreams-v1", (-7i64) as u64, 6, 0),
        "randperm" => ("splitmix-substreams-v1", 0, 0, 0),
        _ => unreachable!(),
    };

    CaseRequest::new(
        format!("construction-{operation}-{n}-w{workers}"),
        (operation, version),
        (
            ConstructionWords([n, 23, 7, first, second, third]).encode(),
            Fixture::new(vec![], vec![]).encode().unwrap(),
        ),
    )
}

pub fn judge(operation: &str, n: usize, outcome: &WorkerOutcome) -> bool {
    let outputs = match outcome {
        WorkerOutcome::Checked { outputs, .. } | WorkerOutcome::Outputs(outputs) => outputs,
        _ => return false,
    };

    if outputs.len() != 1 || outputs[0].shape() != [n as u64] {
        return false;
    }

    let output = &outputs[0];
    if matches!(operation, "arange" | "randint" | "randperm") {
        if output.bytes().len() != n * 8 {
            return false;
        }

        let values: Vec<i64> = output
            .bytes()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&bytes| i64::from_le_bytes(bytes))
            .collect();

        match operation {
            "arange" => values
                .iter()
                .enumerate()
                .all(|(index, &value)| value == index as i64 - 7),
            "randint" => values.iter().all(|&value| (-7..6).contains(&value)),
            "randperm" => {
                let mut sorted = values;
                sorted.sort_unstable();
                sorted
                    .iter()
                    .enumerate()
                    .all(|(index, &value)| value == index as i64)
            }
            _ => false,
        }
    } else {
        if output.bytes().len() != n * 4 {
            return false;
        }

        let values: Vec<f64> = output
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&bytes| f64::from(f32::from_le_bytes(bytes)))
            .collect();

        if operation == "linspace" {
            values.iter().enumerate().all(|(index, &value)| {
                (value
                    - if n <= 1 {
                        -1.0
                    } else {
                        -1.0 + 2.0 * index as f64 / (n - 1) as f64
                    })
                .abs()
                    <= 1e-6
            })
        } else {
            if !values.iter().all(|&value| {
                value.is_finite() && (operation != "uniform" || (0.0..1.0).contains(&value))
            }) {
                return false;
            }
            if n < 65536 {
                return true;
            }

            let mean = values.iter().sum::<f64>() / n as f64;
            let variance = values
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f64>()
                / n as f64;

            if operation == "uniform" {
                (mean - 0.5).abs() < 0.01 && (variance - 1.0 / 12.0).abs() < 0.01
            } else {
                mean.abs() < 0.025 && (variance - 1.0).abs() < 0.04
            }
        }
    }
}

pub(crate) const FAMILIES: &[&str] = &[
    "arange", "linspace", "uniform", "normal", "randint", "randperm",
];
const CHECKS: &[super::CheckKind] = &[
    super::CheckKind::ForwardStructure,
    super::CheckKind::ForwardValues,
    super::CheckKind::AccuracyOracle,
];
fn contract(family: &str) -> crate::OperationContract {
    use crate::contract::{
        ArangeValidation, LinspaceValidation, NormalValidation, RandintValidation,
        RandpermValidation, UniformValidation, ValidationOperation,
    };

    match family {
        "arange" => ArangeValidation::contract(),
        "linspace" => LinspaceValidation::contract(),
        "uniform" => UniformValidation::contract(),
        "normal" => NormalValidation::contract(),
        "randint" => RandintValidation::contract(),
        "randperm" => RandpermValidation::contract(),
        _ => unreachable!("construction family"),
    }
}

pub(super) fn cases(family: &str) -> Result<Vec<super::SeedCase>, crate::ValidationError> {
    let fixture = Fixture::new(vec![], vec![]);
    Ok([0, 1, 3, 17, 65537]
        .into_iter()
        .map(|count| {
            let request = request(family, count, 1);
            super::cases::order_case(
                contract(family),
                (
                    family,
                    &format!("{family}_cpu"),
                    &format!("construction_{count}"),
                ),
                super::cases::OrderSpec {
                    fixture: &fixture,
                    attributes: request.attributes().to_vec(),
                    derivative_order: 0,
                    seed: None,
                    expected_error: false,
                    checks: CHECKS,
                    equivalence: crate::correctness::EquivalenceKind::NativeContractOnly,
                },
            )
        })
        .collect())
}

pub(super) fn ledger_rows() -> Vec<super::LedgerRow> {
    let constants = constant_scenarios();
    FAMILIES
        .iter()
        .flat_map(|family| {
            cases(family)
                .expect("fixed construction cases")
                .into_iter()
                .map(|case| {
                    super::LedgerRow::new_typed(
                        (
                            &case.family,
                            0,
                            &case.path,
                            &case.scenario,
                            super::cases_catalog::family_dtype(&case.family),
                        ),
                        super::ObligationKind::SupportedDomain,
                        (super::ReferenceNote::Available, CHECKS),
                    )
                })
        })
        .chain(constants.iter().map(ConstantScenario::row))
        .chain(
            crate::correctness::allocation_scenarios()
                .into_iter()
                .map(|scenario| scenario.row()),
        )
        .collect()
}

#[cfg(test)]
mod tests;

/// Typed constants use `ConstructionWords([count, dtype_code, specimen, 0, 0, 0])` and version
/// `typed-1.0.0`. Specimen 0 is one, 1 is an extreme/signed zero, and 2 is an integer two/NaN.
/// The destination fixture of `fill` carries the optional gradient leaf; constructors have none.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ConstantScenario {
    pub family: &'static str,
    pub dtype: &'static str,
    pub count: usize,
    pub specimen: u64,
    pub gradient: bool,
}

impl ConstantScenario {
    pub fn name(&self) -> String {
        format!(
            "typed_{}_{}_{}_{}_{}",
            self.family,
            self.dtype,
            self.count,
            self.specimen,
            u8::from(self.gradient)
        )
    }

    pub fn attributes(&self) -> Vec<u8> {
        let code = u64::from(FixtureDtype::named(self.dtype).unwrap().code);
        ConstructionWords([self.count as u64, code, self.specimen, 0, 0, 0]).encode()
    }

    pub fn fixture(&self) -> Fixture {
        if self.family != "fill" {
            return Fixture::new(vec![], vec![]);
        }

        let width = crate::fixture::width_of_name(self.dtype);
        Fixture::new(
            vec![crate::StorageBase::typed(
                "destination",
                self.dtype,
                (vec![self.count], vec![0; self.count * width]),
            )],
            vec![crate::FixtureTensor::new(
                "destination",
                crate::TensorLayout {
                    shape: vec![self.count],
                    byte_strides: vec![width as isize],
                    byte_offset: 0,
                },
                crate::TensorIdentity {
                    base_id: "destination".into(),
                    leaf_id: self.gradient.then(|| "destination_leaf".into()),
                    view_recipe: crate::ViewRecipe::Identity,
                },
            )],
        )
    }

    pub fn has_reference(&self) -> bool {
        !matches!(self.dtype, "i128" | "u128")
    }

    pub fn scalar(&self) -> train_station::ops::FillScalar {
        constant_specimen(self.dtype, self.specimen).0
    }

    pub fn expected(&self) -> EncodedTensor {
        let (_, element) = constant_specimen(self.dtype, self.specimen);
        EncodedTensor::new(vec![self.count as u64], element.repeat(self.count))
    }

    pub fn seed(&self) -> EncodedTensor {
        let bytes = (0..self.count)
            .flat_map(|index| {
                let real = [0.5f64, -3.0, 7.0][index % 3];
                match self.dtype {
                    "f64" => real.to_le_bytes().to_vec(),
                    "c64" => [(real as f32).to_le_bytes(), (-real as f32).to_le_bytes()].concat(),
                    "c128" => [real.to_le_bytes(), (-real).to_le_bytes()].concat(),
                    _ => (real as f32).to_le_bytes().to_vec(),
                }
            })
            .collect();

        EncodedTensor::new(vec![self.count as u64], bytes)
    }

    pub fn expected_gradient(&self) -> EncodedTensor {
        EncodedTensor::new(
            vec![self.count as u64],
            vec![0; self.count * crate::fixture::width_of_name(self.dtype)],
        )
    }

    pub fn judge(&self, output: &EncodedTensor) -> bool {
        output == &self.expected()
    }

    pub fn row(&self) -> super::LedgerRow {
        use super::CheckKind::{
            AccuracyOracle, CanonicalInvariance, ForwardStructure, ForwardValues, GradientOracle,
            GradientState, Vjp,
        };
        use super::{LedgerRow, ObligationKind, ReferenceNote};

        let checks: &'static [super::CheckKind] = if self.gradient {
            &[Vjp, GradientState, GradientOracle, CanonicalInvariance]
        } else {
            &[
                ForwardStructure,
                ForwardValues,
                AccuracyOracle,
                CanonicalInvariance,
            ]
        };

        LedgerRow::new_typed(
            (
                self.family,
                u32::from(self.gradient),
                "typed_constant_cpu",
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
                    ReferenceNote::Unavailable
                },
                checks,
            ),
        )
    }
}

pub(crate) fn constant_scenarios() -> Vec<ConstantScenario> {
    let mut scenarios = Vec::new();

    for &dtype in CONSTANT_DTYPES {
        for family in ["ones", "full", "fill"] {
            for count in [0, 1, 17] {
                for specimen in 0..if family == "ones" { 1 } else { 3 } {
                    scenarios.push(ConstantScenario {
                        family,
                        dtype,
                        count,
                        specimen,
                        gradient: false,
                    });
                }

                if family == "fill"
                    && matches!(dtype, "f16" | "bf16" | "f32" | "f64" | "c64" | "c128")
                {
                    scenarios.push(ConstantScenario {
                        family,
                        dtype,
                        count,
                        specimen: 0,
                        gradient: true,
                    });
                }
            }
        }
    }

    scenarios
}

pub(crate) fn constant_contract(family: &'static str) -> crate::OperationContract {
    crate::OperationContract::new(family, "typed-1.0.0")
        .reference(match family {
            "ones" => "torch.ones@2.14.0",
            "full" => "torch.full@2.14.0",
            _ => "torch.Tensor.fill_.native@2.14.0",
        })
        .shape_grammar("constant_vector")
        .output_arity(1)
        .dtypes(CONSTANT_DTYPES)
        .devices(&["cpu"])
        .derivative_order(u32::from(family == "fill"))
        .failure(train_station::operation::FailureBehavior::ContentTotal)
        .numerics(train_station::operation::Numerics::STRICT)
}

const CONSTANT_DTYPES: &[&str] = &[
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128", "f16", "bf16",
    "f32", "f64", "c64", "c128",
];

/// Literal expectations are independent of `FillScalar::encode` and tensor casts.
pub(crate) fn constant_specimen(
    dtype: &str,
    specimen: u64,
) -> (train_station::ops::FillScalar, Vec<u8>) {
    use train_station::C128;
    use train_station::ops::FillScalar;

    if !matches!(dtype, "f16" | "bf16" | "f32" | "f64" | "c64" | "c128") {
        let width = crate::fixture::width_of_name(dtype);
        let bits = match specimen {
            0 => 1,
            2 => 2,
            _ if dtype.starts_with('i') => 1u128 << (width * 8 - 1),
            _ => u128::MAX >> (128 - width * 8),
        };

        let scalar = if dtype.starts_with('i') && specimen == 1 {
            FillScalar::from(if width == 16 {
                i128::MIN
            } else {
                -(1i128 << (width * 8 - 1))
            })
        } else {
            FillScalar::from(bits)
        };

        return if dtype == "bool" {
            (
                FillScalar::from(specimen != 1),
                vec![u8::from(specimen != 1)],
            )
        } else {
            (scalar, bits.to_le_bytes()[..width].to_vec())
        };
    }

    let real = match specimen {
        0 => 1.0f64,
        1 => -0.0,
        _ => f64::from_bits(0x7ff8_0000_0000_0000),
    };

    let imaginary = if dtype.starts_with('c') && specimen == 1 {
        -2.5
    } else {
        0.0
    };

    let scalar = if dtype.starts_with('c') {
        FillScalar::from(C128::new(real, imaginary))
    } else {
        FillScalar::from(real)
    };

    let bytes = match dtype {
        "f16" => [0x3c00u16, 0x8000, 0x7e00][specimen as usize]
            .to_le_bytes()
            .to_vec(),
        "bf16" => [0x3f80u16, 0x8000, 0x7fc0][specimen as usize]
            .to_le_bytes()
            .to_vec(),
        "f32" => [0x3f80_0000u32, 0x8000_0000, 0x7fc0_0000][specimen as usize]
            .to_le_bytes()
            .to_vec(),
        "f64" => real.to_le_bytes().to_vec(),
        "c64" => [
            (real as f32).to_le_bytes(),
            (imaginary as f32).to_le_bytes(),
        ]
        .concat(),
        _ => [real.to_le_bytes(), imaginary.to_le_bytes()].concat(),
    };

    (scalar, bytes)
}
