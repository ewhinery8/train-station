//! Exact, source-bound fixtures for the parity row obligation identities.

use crate::contract::{OperationContract, ValidationOperation};
use crate::correctness::cases::SeedCase;
use crate::correctness::parity_rows::{FORWARD, GRADIENT, row};
use crate::correctness::{CheckKind, EquivalenceKind};
#[cfg(test)]
use crate::worker::WorkerOutcome;
use crate::worker::{EncodedTensor, GradSlot};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

#[derive(Clone, Debug)]
pub(super) struct Values {
    pub shape: Vec<usize>,
    pub values: Vec<(f64, f64)>,
}

impl Values {
    pub fn new(shape: &[usize], values: &[(f64, f64)]) -> Self {
        Self {
            shape: shape.to_vec(),
            values: values.to_vec(),
        }
    }

    pub fn encoded(&self, dtype: &str) -> EncodedTensor {
        let bytes = self
            .values
            .iter()
            .flat_map(|&(real, imaginary)| match dtype {
                "f32" => (real as f32).to_le_bytes().to_vec(),
                "f64" => real.to_le_bytes().to_vec(),
                "c64" => [
                    (real as f32).to_le_bytes(),
                    (imaginary as f32).to_le_bytes(),
                ]
                .concat(),
                "c128" => [real.to_le_bytes(), imaginary.to_le_bytes()].concat(),
                "i8" => (real as i8).to_le_bytes().to_vec(),
                "u8" => (real as u8).to_le_bytes().to_vec(),
                "i16" => (real as i16).to_le_bytes().to_vec(),
                "i32" => (real as i32).to_le_bytes().to_vec(),
                "i64" => (real as i64).to_le_bytes().to_vec(),
                _ => unreachable!("parity row input/output dtype"),
            })
            .collect();

        EncodedTensor::new(
            self.shape.iter().map(|&extent| extent as u64).collect(),
            bytes,
        )
    }
}

#[derive(Clone, Debug)]
pub(super) struct Scenario {
    pub fixture_name: &'static str,
    pub family: &'static str,
    pub dtype: &'static str,
    pub output_dtype: &'static str,
    pub inputs: Vec<Values>,
    pub attributes: Vec<u8>,
    pub output: Values,
    pub seed: Values,
    pub gradients: Vec<Values>,
    pub gradient: bool,
}

impl Scenario {
    pub(super) fn native_refusal(&self) -> Option<&'static str> {
        if self.fixture_name != "shape_dilation" || !matches!(self.family, "conv1d" | "conv2d") {
            return None;
        }

        // v2.14.0 NaiveDilatedConvolution.cpp dispatches floating types and Long only.
        match self.dtype {
            "i8" => Some("'Char'"),
            "u8" => Some("'Byte'"),
            "i16" => Some("'Short'"),
            "i32" => Some("'Int'"),
            _ => None,
        }
    }

    pub(super) fn accepts_native_refusal(&self, message: &str) -> bool {
        self.native_refusal().is_some_and(|dtype| {
            message.contains("slow_conv_dilated<>")
                && message.contains("not implemented")
                && message.contains(dtype)
        })
    }

    pub fn fixture(&self) -> Fixture {
        if let Some(fixture) = super::fixtures::shape_fixture(self) {
            return fixture;
        }
        packed_fixture(&self.inputs, self.dtype, self.gradient)
    }

    #[cfg(test)]
    pub fn seed_tensor(&self) -> train_station::Tensor {
        packed_fixture(std::slice::from_ref(&self.seed), self.output_dtype, false)
            .import()
            .unwrap()
            .remove(0)
    }

    pub fn kernel(&self) -> String {
        if self.dtype == "f64" {
            format!("{}_f64_cpu", self.family)
        } else if self.dtype.starts_with('c') {
            format!("{}_complex_cpu", self.family)
        } else {
            format!("{}_int_cpu", self.family)
        }
    }

    pub fn seed(&self) -> EncodedTensor {
        self.seed.encoded(self.output_dtype)
    }

    pub fn expected(&self) -> EncodedTensor {
        self.output.encoded(self.output_dtype)
    }

    pub fn expected_gradients(&self) -> Vec<GradSlot> {
        self.gradients
            .iter()
            .map(|values| GradSlot::Defined(values.encoded(self.dtype)))
            .collect()
    }

    pub fn accepts_gradients(&self, gradients: &[GradSlot]) -> bool {
        if self.family != "norm" || self.dtype != "c128" {
            return gradients == self.expected_gradients();
        }

        let [GradSlot::Defined(actual)] = gradients else {
            return false;
        };

        let expected = self.gradients[0].encoded(self.dtype);
        if actual.shape() != expected.shape() || actual.bytes().len() != expected.bytes().len() {
            return false;
        }

        if expected.bytes().is_empty() {
            return true;
        }

        // A complex Euclidean norm is the Euclidean norm of its real coordinates.
        // Reuse the owning DD norm enclosure, including its staged division budget.
        let mut values = self.inputs[0].values.as_slice();
        let mut actual_bytes = actual.bytes();

        if self.fixture_name == "n10_offset" {
            let extent = self.inputs[0].shape[1];
            let padding = extent * 16;
            if actual_bytes[..padding]
                .iter()
                .chain(&actual_bytes[actual_bytes.len() - padding..])
                .any(|&byte| byte != 0)
            {
                return false;
            }
            actual_bytes = &actual_bytes[padding..actual_bytes.len() - padding];
            values = &values[extent..values.len() - extent];
        }

        let mut seed: Vec<_> = self.seed.values.iter().map(|value| value.0).collect();
        if self.fixture_name == "n10_expanded" {
            // These dyadic rows share one stored value, so the independent linear VJP
            // combines their exact seeds before scoring the stored leaf.
            seed = vec![seed.iter().sum()];
        }

        let shape = vec![seed.len(), values.len() * 2 / seed.len()];
        let operands = [crate::correctness::oracle::WideOperand {
            shape,
            values: values
                .iter()
                .flat_map(|&(real, imaginary)| [real, imaginary])
                .collect(),
            wide: true,
        }];

        let attributes =
            train_station::NormOptions::new(2.0, Some(vec![1].into_boxed_slice()), false).encode();
        let targets =
            crate::correctness::oracle::vjp_targets_with("norm_f64", &operands, &seed, &attributes)
                .expect("norm coordinate targets");

        crate::correctness::oracle::score_targets(&targets[0].targets, actual_bytes, false).status
            == crate::correctness::oracle::OracleStatus::Pass
    }

    #[cfg(test)]
    pub fn accepts(&self, outcome: &WorkerOutcome) -> bool {
        match outcome {
            WorkerOutcome::Outputs(outputs) if !self.gradient => outputs == &[self.expected()],
            WorkerOutcome::Checked { outputs, grads, .. } => {
                outputs == &[self.expected()] && (!self.gradient || self.accepts_gradients(grads))
            }
            _ => false,
        }
    }

    pub fn case(&self) -> SeedCase {
        let order = u32::from(self.gradient);
        let refusal = self.native_refusal().is_some();

        let row = if refusal {
            super::dilation_row((self.family, self.dtype))
        } else {
            row(
                (self.family, self.dtype),
                (order, if self.gradient { GRADIENT } else { FORWARD }),
            )
        };

        let mut checks = row.checks().to_vec();
        if !refusal {
            checks.push(if self.gradient {
                CheckKind::GradientOracle
            } else {
                CheckKind::AccuracyOracle
            });
            checks.push(CheckKind::CanonicalInvariance);
            checks.push(CheckKind::Dispatch);
        }

        SeedCase {
            case_id: format!(
                "{}-s17_90-{}-{order}-{}",
                self.family, self.dtype, self.fixture_name
            ),
            family: self.family.into(),
            path: row.path().into(),
            contract: contract(self.family).dtypes(domain(self.dtype)),
            fixture: self.fixture(),
            attributes: self.attributes.clone(),
            scenario: row.scenario().into(),
            obligation_ids: vec![row.id().into()],
            derivative_order: order,
            expected_error: false,
            expected_error_kind: None,
            seed: None,
            seed_wide: None,
            force_path: None,
            checks,
            equivalence: if refusal {
                EquivalenceKind::NativeContractOnly
            } else {
                EquivalenceKind::Direct
            }
            .as_str(),
            gap: false,
        }
    }
}

fn packed_fixture(inputs: &[Values], dtype: &str, gradient: bool) -> Fixture {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();

    for (ordinal, values) in inputs.iter().enumerate() {
        let name = format!("parity_input_{ordinal}");
        let bytes = values.encoded(dtype).bytes().to_vec();
        let width = crate::fixture::FixtureDtype::named(dtype).unwrap().width;

        let mut step = width as isize;
        let mut strides = vec![0; values.shape.len()];

        for axis in (0..values.shape.len()).rev() {
            strides[axis] = step;
            step *= values.shape[axis] as isize;
        }

        bases.push(StorageBase::typed(
            &name,
            dtype,
            (values.shape.clone(), bytes),
        ));
        tensors.push(FixtureTensor::new(
            &name,
            TensorLayout {
                shape: values.shape.clone(),
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.clone(),
                leaf_id: gradient.then_some(name.clone()),
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }

    Fixture::new(bases, tensors)
}

fn domain(dtype: &str) -> &'static [&'static str] {
    match dtype {
        "f64" => &["f64"],
        "c64" => &["c64"],
        "c128" => &["c128"],
        "i8" => &["i8"],
        "u8" => &["u8"],
        "i16" => &["i16"],
        "i32" => &["i32"],
        "i64" => &["i64"],
        _ => unreachable!("parity row input domain"),
    }
}

fn contract(family: &str) -> OperationContract {
    use crate::contract::{
        BmmValidation, Conv1dValidation, Conv2dValidation, LinearValidation, LogAddExpValidation,
        LogSumExpValidation, MeanValidation, NormValidation, ProductValidation, StdValidation,
        SumDimsValidation, VarValidation,
    };

    match family {
        "mean" => MeanValidation::contract(),
        "product" => ProductValidation::contract(),
        "sum_dims" => SumDimsValidation::contract(),
        "logaddexp" => LogAddExpValidation::contract(),
        "logsumexp" => LogSumExpValidation::contract(),
        "var" => VarValidation::contract(),
        "std" => StdValidation::contract(),
        "norm" => NormValidation::contract(),
        "bmm" => BmmValidation::contract(),
        "linear" => LinearValidation::contract(),
        "conv1d" => Conv1dValidation::contract(),
        "conv2d" => Conv2dValidation::contract(),
        _ => unreachable!("parity row family"),
    }
}
