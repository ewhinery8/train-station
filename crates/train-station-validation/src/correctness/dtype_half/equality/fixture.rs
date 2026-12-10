//! Operands and fixture construction for the independent comparison expectations.

use super::{Comparison, Scenario, decode, encode};
use crate::correctness::oracle::int_cast::{Class, FloatFormat, Mode, Numeric, numeric, verdict};
use crate::correctness::oracle::{broadcast_shape, for_each_broadcast};
use crate::fixture::FixtureDtype;
use crate::worker::EncodedTensor;
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

#[derive(Clone, Debug)]
pub(in crate::correctness::dtype_half) struct Operand {
    pub(in crate::correctness::dtype_half) dtype: &'static str,
    pub(in crate::correctness::dtype_half) shape: Vec<usize>,
    pub(in crate::correctness::dtype_half) bytes: Vec<u8>,
}

impl Operand {
    pub(in crate::correctness::dtype_half) fn new(
        dtype: &'static str,
        shape: &[usize],
        values: &[f64],
    ) -> Self {
        let count = shape.iter().product::<usize>();
        let bytes = (0..count)
            .flat_map(|index| encoding(dtype, values[index % values.len()]))
            .collect();

        Self {
            dtype,
            shape: shape.to_vec(),
            bytes,
        }
    }

    /// The elements converted to `common`; `native` reproduces the F32 detour of wide integers.
    pub(in crate::correctness::dtype_half) fn values(
        &self,
        common: &'static str,
        native: bool,
    ) -> Vec<f64> {
        let width = FixtureDtype::named(self.dtype).unwrap().width;
        self.bytes
            .chunks_exact(width)
            .map(|bytes| {
                if is_float(self.dtype) {
                    let value = number(self.dtype, bytes);
                    let value = if native && matches!(common, "f16" | "bf16") {
                        f64::from(value as f32)
                    } else {
                        value
                    };
                    number(common, &encoding(common, value))
                } else {
                    if native && matches!(common, "f16" | "bf16") {
                        let single =
                            verdict(numeric(self.dtype), numeric("f32"), Mode::Truncate, bytes)
                                .unwrap();
                        return number(common, &encoding(common, number("f32", &single)));
                    }

                    let target = match common {
                        "f16" => Numeric {
                            name: "f16",
                            class: Class::Float(FloatFormat {
                                precision: 11,
                                exponent_bits: 5,
                            }),
                        },
                        "bf16" => Numeric {
                            name: "bf16",
                            class: Class::Float(FloatFormat {
                                precision: 8,
                                exponent_bits: 8,
                            }),
                        },
                        _ => *numeric(common),
                    };

                    let converted =
                        verdict(numeric(self.dtype), &target, Mode::Truncate, bytes).unwrap();
                    number(common, &converted)
                }
            })
            .collect()
    }
}

pub(in crate::correctness::dtype_half) fn encoding(dtype: &str, value: f64) -> Vec<u8> {
    match dtype {
        "f16" | "bf16" => encode(value, dtype == "bf16").to_le_bytes().to_vec(),
        "f32" => (value as f32).to_le_bytes().to_vec(),
        "f64" => value.to_le_bytes().to_vec(),
        "bool" => vec![u8::from(value != 0.0)],
        integer => {
            let width = FixtureDtype::named(integer).unwrap().width;
            (value as i128).to_le_bytes()[..width].to_vec()
        }
    }
}

pub(in crate::correctness::dtype_half) fn number(dtype: &str, bytes: &[u8]) -> f64 {
    match dtype {
        "f16" | "bf16" => decode(
            u16::from_le_bytes(bytes.try_into().unwrap()),
            dtype == "bf16",
        ),
        "f32" => f64::from(f32::from_le_bytes(bytes.try_into().unwrap())),
        "f64" => f64::from_le_bytes(bytes.try_into().unwrap()),
        "bool" => f64::from(bytes[0]),
        _ => unreachable!("only a converted floating value is decoded"),
    }
}

pub(in crate::correctness::dtype_half) fn is_float(dtype: &str) -> bool {
    matches!(dtype, "f16" | "bf16" | "f32" | "f64")
}

/// The pinned result-category/rank rules; the incumbent additionally promotes an integral/half
/// pair to F32 except when a dimensioned half outranks a rank-zero integral operand.
pub(in crate::correctness::dtype_half) fn common(
    left: &Operand,
    right: &Operand,
    incumbent: bool,
) -> &'static str {
    let dimensioned = if left.shape.is_empty() { right } else { left };
    if left.shape.is_empty() != right.shape.is_empty() && is_float(dimensioned.dtype) {
        return dimensioned.dtype;
    }
    if left.dtype == right.dtype {
        return left.dtype;
    }
    if left.dtype == "f64" || right.dtype == "f64" {
        return "f64";
    }
    if left.dtype == "f32" || right.dtype == "f32" {
        return "f32";
    }
    if is_float(left.dtype) && is_float(right.dtype) {
        return "f32";
    }
    if incumbent {
        "f32"
    } else if is_float(left.dtype) {
        left.dtype
    } else {
        right.dtype
    }
}

fn expected(
    comparison: Comparison,
    left: &Operand,
    right: &Operand,
    configuration: (&'static str, bool),
) -> EncodedTensor {
    let (dtype, native) = configuration;
    let shapes = [left.shape.clone(), right.shape.clone()];
    let shape = broadcast_shape(&shapes);
    let (left_values, right_values) = (left.values(dtype, native), right.values(dtype, native));
    let mut bytes = Vec::new();

    for_each_broadcast(&shapes, |_, first, second| {
        bytes.push(u8::from(
            comparison.holds(left_values[first], right_values[second]),
        ));
    });

    EncodedTensor::new(shape.iter().map(|&dim| dim as u64).collect(), bytes)
}

fn descriptor(name: &str, operand: &Operand) -> FixtureTensor {
    let width = FixtureDtype::named(operand.dtype).unwrap().width as isize;
    let mut strides = vec![width; operand.shape.len()];
    let mut stride = width;
    for axis in (0..operand.shape.len()).rev() {
        strides[axis] = stride;
        stride *= operand.shape[axis] as isize;
    }

    FixtureTensor::new(
        name,
        TensorLayout {
            shape: operand.shape.clone(),
            byte_strides: strides,
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: name.to_string(),
            leaf_id: None,
            view_recipe: ViewRecipe::Identity,
        },
    )
}

/// The two contiguous operands as the `left` and `right` tensors of one fixture.
pub(in crate::correctness::dtype_half) fn pair_fixture(left: &Operand, right: &Operand) -> Fixture {
    Fixture::new(
        [("left", left), ("right", right)]
            .into_iter()
            .map(|(name, operand)| {
                StorageBase::typed(
                    name,
                    operand.dtype,
                    (operand.shape.clone(), operand.bytes.clone()),
                )
            })
            .collect(),
        vec![descriptor("left", left), descriptor("right", right)],
    )
}

pub(super) fn scenario(
    comparison: Comparison,
    name: String,
    left: Operand,
    right: Operand,
) -> Scenario {
    let dtype = common(&left, &right, false);
    let mathematical = expected(comparison, &left, &right, (dtype, false));
    let native = (![left.dtype, right.dtype]
        .iter()
        .any(|dtype| matches!(*dtype, "i128" | "u128")))
    .then(|| expected(comparison, &left, &right, (dtype, true)));

    let dtype = common(&left, &right, true);
    let incumbent = (!matches!(dtype, "f16" | "bf16"))
        .then(|| expected(comparison, &left, &right, (dtype, false)));
    let accepted_common = dtype;
    let fixture = pair_fixture(&left, &right);

    Scenario {
        comparison,
        name,
        common: accepted_common,
        fixture,
        native,
        mathematical,
        incumbent,
    }
}
