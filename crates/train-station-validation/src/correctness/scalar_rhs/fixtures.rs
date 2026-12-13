//! Literal dyadic inputs, independent cast rounding, and scalar arithmetic expectations.

use train_station::ErrorKind;
use train_station::tensor::ScalarRhs;

use crate::correctness::operand_view::Read;
use crate::correctness::oracle::ForceConfig;
use crate::correctness::oracle::int_cast::{Mode, numeric, verdict};
use crate::correctness::oracle::int_cast_c128::C128Target;
use crate::correctness::oracle::int_cast_f16::numeric_or_half;
use crate::fixture::width_of_name;
use crate::worker::{EncodedTensor, GradSlot};
use crate::{Fixture, StorageBase};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::correctness) enum ScalarClass {
    Float,
    Int,
    Bool,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::correctness) struct Scenario {
    pub family: &'static str,
    pub dtype: &'static str,
    pub layout: &'static str,
    pub gradient: bool,
    pub scalar_class: ScalarClass,
}

fn encode_real(dtype: &str, value: f64) -> Vec<u8> {
    if let Some(target) = C128Target::ALL
        .into_iter()
        .find(|target| target.name() == dtype)
    {
        return target.convert(&[value.to_le_bytes(), 0.0f64.to_le_bytes()].concat());
    }

    verdict(
        numeric("f64"),
        numeric_or_half(dtype),
        Mode::Truncate,
        &value.to_le_bytes(),
    )
    .expect("fixture conversion")
}

fn encode(dtype: &str, value: (f64, f64)) -> Vec<u8> {
    match dtype {
        "c64" => [encode_real("f32", value.0), encode_real("f32", value.1)].concat(),
        "c128" => [value.0.to_le_bytes(), value.1.to_le_bytes()].concat(),
        _ => encode_real(dtype, value.0),
    }
}

impl Scenario {
    pub(in crate::correctness) fn scalar(self) -> f64 {
        if self.scalar_class == ScalarClass::Bool {
            1.0
        } else if self.layout == "scalar_precision" {
            1.0 + 2.0f64.powi(-40)
        } else {
            2.0
        }
    }

    pub(in crate::correctness) fn typed_scalar(self) -> ScalarRhs {
        match self.scalar_class {
            ScalarClass::Float => ScalarRhs::F64(self.scalar().to_bits()),
            ScalarClass::Int => ScalarRhs::Int(2),
            ScalarClass::Bool => ScalarRhs::Bool(true),
        }
    }

    pub(in crate::correctness) fn attributes(self) -> Vec<u8> {
        match self.typed_scalar() {
            ScalarRhs::F64(bits) => bits.to_le_bytes().to_vec(),
            ScalarRhs::Int(value) => [value.to_le_bytes().as_slice(), &[1]].concat(),
            ScalarRhs::Bool(value) => vec![u8::from(value), 2],
            _ => unreachable!("real scalar fixtures"),
        }
    }

    pub(in crate::correctness) fn result_dtype(self) -> &'static str {
        if self.scalar_class != ScalarClass::Float && self.family != "div_scalar" {
            return self.dtype;
        }

        if super::DIFFERENTIABLE.contains(&self.dtype) {
            self.dtype
        } else {
            "f32"
        }
    }

    pub(in crate::correctness) fn error(self) -> Option<ErrorKind> {
        ((self.dtype.starts_with('c') && matches!(self.family, "remainder_scalar" | "fmod_scalar"))
            || (self.family == "sub_scalar"
                && (self.dtype == "bool" || self.scalar_class == ScalarClass::Bool)))
            .then_some(ErrorKind::Dtype)
    }

    pub(in crate::correctness) fn has_reference(self) -> bool {
        self.error().is_some()
            || !crate::contract::libtorch_scalar_refuses(
                self.family,
                (self.dtype, self.typed_scalar()),
                self.gradient,
            )
    }

    pub(in crate::correctness) fn path(self) -> String {
        let wide = if matches!(self.result_dtype(), "f64" | "c128") {
            "_f64"
        } else {
            ""
        };
        format!("{}{wide}_cpu_scalar", self.family)
    }

    fn geometry(self) -> (Vec<usize>, Read) {
        match self.layout {
            "empty" => (vec![0], Read::Identity),
            "scalar" => (vec![], Read::Identity),
            "offset" => (vec![17], Read::Offset(3)),
            "transposed" => (vec![3, 5], Read::Transposed),
            "expanded" => (vec![1, 3], Read::Expanded(vec![4, 3])),
            _ => (vec![17], Read::Identity),
        }
    }

    pub(in crate::correctness) fn shape(self) -> Vec<usize> {
        let (shape, read) = self.geometry();
        read.view_shape(&shape)
    }

    fn own_values(self) -> Vec<(f64, f64)> {
        let (shape, _) = self.geometry();
        (0..shape.iter().product())
            .map(|index| {
                if self.layout == "nonfinite" {
                    let value = [-0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0.0][index % 5];
                    return if self.dtype.starts_with('c') {
                        (
                            if value.is_finite() { value } else { f64::NAN },
                            if value.is_finite() { 0.0 } else { f64::NAN },
                        )
                    } else {
                        (value, 0.0)
                    };
                }

                if self.dtype == "bool" {
                    return ((index % 2) as f64, 0.0);
                }

                if !super::DIFFERENTIABLE.contains(&self.dtype) {
                    return ((index % 9) as f64, 0.0);
                }

                let real = (index % 9) as f64 * 0.5 - 2.0;
                (
                    real,
                    if self.dtype.starts_with('c') {
                        0.5
                    } else {
                        0.0
                    },
                )
            })
            .collect()
    }

    pub(in crate::correctness) fn fixture(self) -> Fixture {
        let (shape, read) = self.geometry();
        let values = self.own_values();
        let base_values = read.arranged((&shape, &values), (7.0, 0.0));

        let base = StorageBase::typed(
            "input",
            self.dtype,
            (
                read.base_shape(&shape),
                base_values
                    .into_iter()
                    .flat_map(|value| encode(self.dtype, value))
                    .collect(),
            ),
        );

        let tensor = read.tensor(
            (&shape, width_of_name(self.dtype)),
            ("input", "input", self.gradient.then(|| "input_leaf".into())),
        );

        Fixture::new(vec![base], vec![tensor])
    }

    fn expected_value(self, (real, imaginary): (f64, f64)) -> (f64, f64) {
        let scalar = self.scalar();
        match self.family {
            "add_scalar" => (real + scalar, imaginary + 0.0),
            "sub_scalar" => (real - scalar, imaginary + 0.0),
            "mul_scalar" => (real * scalar, imaginary * scalar),
            "div_scalar" => {
                let quotient = (real / scalar, imaginary / scalar);

                if !self.dtype.starts_with('c') {
                    return quotient;
                }

                let ratio = 0.0 / scalar;
                (
                    if real == 0.0 {
                        (real + imaginary * ratio) / scalar
                    } else {
                        quotient.0
                    },
                    if imaginary == 0.0 {
                        (imaginary - real * ratio) / scalar
                    } else {
                        quotient.1
                    },
                )
            }
            "fmod_scalar" => (real % scalar, 0.0),
            "remainder_scalar" => {
                let value = real % scalar;
                (
                    if value != 0.0 && value.is_sign_negative() {
                        value + scalar
                    } else {
                        value
                    },
                    0.0,
                )
            }
            _ => unreachable!("scalar family"),
        }
    }

    pub(in crate::correctness) fn expected(self) -> EncodedTensor {
        let (shape, read) = self.geometry();
        let values = read.logical(&shape, &self.own_values());

        EncodedTensor::new(
            self.shape()
                .into_iter()
                .map(|extent| extent as u64)
                .collect(),
            values
                .into_iter()
                .flat_map(|value| {
                    if self.scalar_class != ScalarClass::Float
                        && matches!(self.result_dtype(), "i64" | "u8")
                    {
                        let left = value.0 as i64;
                        let right = self.scalar() as i64;

                        let result = match self.family {
                            "add_scalar" => left.wrapping_add(right),
                            "sub_scalar" => left.wrapping_sub(right),
                            "mul_scalar" => left.wrapping_mul(right),
                            "remainder_scalar" | "fmod_scalar" => left % right,
                            _ => unreachable!("integer result"),
                        };

                        return if self.dtype == "u8" {
                            vec![result as u8]
                        } else {
                            result.to_le_bytes().to_vec()
                        };
                    }

                    encode(self.result_dtype(), self.expected_value(value))
                })
                .collect(),
        )
    }

    fn seeds(self) -> Vec<(f64, f64)> {
        (0..self.shape().iter().product())
            .map(|index| {
                let value = [0.5, -1.0, 2.0, -0.25][index % 4];

                (
                    value,
                    if self.dtype.starts_with('c') {
                        value * -0.5
                    } else {
                        0.0
                    },
                )
            })
            .collect()
    }

    pub(in crate::correctness) fn seed(self) -> EncodedTensor {
        let dtype = if matches!(self.dtype, "f16" | "bf16") {
            "f32"
        } else {
            self.result_dtype()
        };

        EncodedTensor::new(
            self.shape()
                .into_iter()
                .map(|extent| extent as u64)
                .collect(),
            self.seeds()
                .into_iter()
                .flat_map(|value| encode(dtype, value))
                .collect(),
        )
    }

    pub(in crate::correctness) fn gradients(self) -> Vec<GradSlot> {
        let values = self
            .seeds()
            .into_iter()
            .map(|(real, imaginary)| match self.family {
                "mul_scalar" => (real * self.scalar(), imaginary * self.scalar()),
                "div_scalar" => (real / self.scalar(), imaginary / self.scalar()),
                _ => (real, imaginary),
            });

        vec![GradSlot::Defined(EncodedTensor::new(
            self.shape()
                .into_iter()
                .map(|extent| extent as u64)
                .collect(),
            values.flat_map(|value| encode(self.dtype, value)).collect(),
        ))]
    }

    pub(in crate::correctness) fn configs(self) -> Vec<ForceConfig> {
        if !super::DIFFERENTIABLE.contains(&self.result_dtype()) {
            return vec![ForceConfig::path(&self.path(), "1.0.0", true)];
        }

        let prefix = self.path().trim_end_matches("_scalar").to_string();
        let host = train_station::runtime::CpuFeatures::detect();

        [
            ("scalar", true),
            ("sse", host.sse2()),
            ("avx2", host.avx2() && host.fma()),
            ("avx512", host.avx512f()),
        ]
        .into_iter()
        .map(|(suffix, available)| {
            ForceConfig::path(&format!("{prefix}_{suffix}"), "1.0.0", available)
        })
        .collect()
    }
}

/// The scalar fixtures have exact dyadic arithmetic. Only NaN sign/payload is unspecified.
pub(in crate::correctness) fn same(
    dtype: &str,
    actual: &EncodedTensor,
    expected: &EncodedTensor,
) -> bool {
    if actual.shape() != expected.shape() || actual.bytes().len() != expected.bytes().len() {
        return false;
    }

    let component = match dtype {
        "c64" => "f32",
        "c128" => "f64",
        _ => dtype,
    };
    let width = width_of_name(component);

    actual
        .bytes()
        .chunks_exact(width)
        .zip(expected.bytes().chunks_exact(width))
        .all(|(left, right)| {
            left == right || {
                let nan = |bytes: &[u8]| match component {
                    "f16" => u16::from_le_bytes(bytes.try_into().unwrap()) & 0x7fff > 0x7c00,
                    "bf16" => u16::from_le_bytes(bytes.try_into().unwrap()) & 0x7fff > 0x7f80,
                    "f32" => f32::from_le_bytes(bytes.try_into().unwrap()).is_nan(),
                    "f64" => f64::from_le_bytes(bytes.try_into().unwrap()).is_nan(),
                    _ => false,
                };

                nan(left) && nan(right)
            }
        })
}
