//! Exact finite protocol controls, appended before the owner's performance pass.

use train_station::{Bf16, F16, ReduceOptions};

use crate::worker::{CaseRequest, EncodedTensor, RunKind, TimingScope};
use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationError, ViewRecipe,
};

use super::super::scopes::WorkItem;

pub(super) fn operation(row: &[&'static str]) -> &'static str {
    match row[0] {
        name if name.starts_with("complex-packed") => "matmul",
        name if name.starts_with("typed-cross-entropy") => "cross_entropy",
        name if name.starts_with("typed-layer_norm") => "layer_norm",
        name if name.starts_with("typed-rms_norm") || name.starts_with("complex-rms") => "rms_norm",
        name if name.starts_with("integer-min_dim") => "min_dim",
        name if name.starts_with("integer-max_dim") => "max_dim",
        name if name.starts_with("integer-min_all") => "min_all",
        name if name.starts_with("integer-max_all") => "max_all",
        _ => row[5]
            .strip_prefix("validate:")
            .expect("tensor selector")
            .split(';')
            .next()
            .expect("operation"),
    }
}

pub(super) fn request(
    row: &[&'static str],
    dtype: &str,
    scope: TimingScope,
) -> Result<CaseRequest, ValidationError> {
    let operation = operation(row);
    let tracked = scope == TimingScope::ForwardBackward;
    let fixture = materialize(operation, geometry(operation, dtype, tracked), dtype);

    let mut request = CaseRequest::new(
        "promotion-smoke-v1",
        (operation, "1.0.0"),
        (attributes(operation), fixture.encode()?),
    );

    if tracked {
        let bytes: Vec<u8> = (0..64)
            .flat_map(|index| word(dtype, (index % 7 - 3) as f64 / 8.0))
            .collect();
        request = request
            .with_run_kind(RunKind::Vjp)
            .with_seed(EncodedTensor::new(vec![8, 8], bytes));
    }

    Ok(request)
}

#[derive(Debug)]
struct PromotionInput<'a> {
    name: &'static str,
    shape: Vec<usize>,
    dtype: &'a str,
    tracked: bool,
}

fn geometry<'a>(operation: &str, dtype: &'a str, tracked: bool) -> Vec<PromotionInput<'a>> {
    let operands = match operation {
        "matmul" | "matmul_int" => {
            vec![
                ("left", vec![8, 8], dtype, tracked),
                ("right", vec![8, 8], dtype, tracked),
            ]
        }
        "bmm_int" => {
            vec![
                ("left", vec![4, 8, 8], dtype, false),
                ("right", vec![4, 8, 8], dtype, false),
            ]
        }
        "linear_int" => {
            vec![
                ("left", vec![4, 8], dtype, false),
                ("right", vec![8, 8], dtype, false),
            ]
        }
        "layer_norm" | "rms_norm" => vec![("input", vec![4, 33], dtype, false)],
        "cross_entropy" => {
            // A single class yields exact zero on every dtype, while the U8
            // target makes F32 use the typed leaf instead of its legacy path.
            vec![
                ("input", vec![4, 1], dtype, false),
                ("target", vec![4], "u8", false),
            ]
        }
        "maximum_int" | "minimum_int" => {
            vec![
                ("left", vec![132], dtype, false),
                ("right", vec![132], dtype, false),
            ]
        }
        "min_int" | "max_int" | "argmin_int" | "argmax_int" | "min_dim" | "max_dim" | "min_all"
        | "max_all" => vec![("input", vec![4, 33], dtype, false)],
        _ => vec![("input", vec![132], dtype, false)],
    };

    operands
        .into_iter()
        .map(|(name, shape, dtype, tracked)| PromotionInput {
            name,
            shape,
            dtype,
            tracked,
        })
        .collect()
}

fn attributes(operation: &str) -> Vec<u8> {
    match operation {
        "layer_norm" | "rms_norm" => {
            crate::contract::NormalizationWords([1, 0, 1e-5f64.to_bits()]).encode()
        }
        "cross_entropy" => crate::contract::CrossEntropyWords([1, (-100i64) as u64, 0]).encode(),
        "min_int" | "max_int" | "argmin_int" | "argmax_int" | "min_dim" | "max_dim" => {
            ReduceOptions::new([1], false).encode()
        }
        "clamp_int" => [0f64, 3f64]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect(),
        _ => Vec::new(),
    }
}

fn materialize(operation: &str, operands: Vec<PromotionInput<'_>>, dtype: &str) -> Fixture {
    let zero = matches!(operation, "cross_entropy" | "layer_norm" | "rms_norm");
    let mut bases = Vec::new();
    let mut tensors = Vec::new();

    for PromotionInput {
        name,
        shape,
        dtype: element_dtype,
        tracked: leaf,
    } in operands
    {
        let width = crate::fixture::width_of_name(element_dtype);

        let bytes: Vec<u8> = (0..shape.iter().product::<usize>())
            .flat_map(|index| {
                word(
                    element_dtype,
                    if zero {
                        0.0
                    } else if dtype.starts_with('c') {
                        (index as i32 % 17 - 8) as f64 / 8.0
                    } else {
                        (index % 4) as f64
                    },
                )
            })
            .collect();

        let mut stride = width;
        let mut byte_strides = vec![0; shape.len()];
        for axis in (0..shape.len()).rev() {
            byte_strides[axis] = stride as isize;
            stride *= shape[axis];
        }

        bases.push(StorageBase::typed(
            name,
            element_dtype,
            (shape.clone(), bytes),
        ));
        tensors.push(FixtureTensor::new(
            name,
            TensorLayout {
                shape,
                byte_strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.into(),
                leaf_id: leaf.then(|| name.into()),
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }

    let outputs = if matches!(operation, "min_dim" | "max_dim") {
        vec![0, 1]
    } else {
        vec![0]
    };

    Fixture::new(bases, tensors).with_output_ordinals(outputs)
}

fn word(dtype: &str, value: f64) -> Vec<u8> {
    match dtype {
        "f32" => (value as f32).to_le_bytes().to_vec(),
        "f64" => value.to_le_bytes().to_vec(),
        "f16" => F16::from_f32(value as f32).to_bits().to_le_bytes().to_vec(),
        "bf16" => Bf16::from_f32(value as f32)
            .to_bits()
            .to_le_bytes()
            .to_vec(),
        "c64" => [value as f32, value as f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
        "c128" => [value, value]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect(),
        "bool" => vec![u8::from(value != 0.0)],
        _ => {
            let width = crate::fixture::width_of_name(dtype);
            (value as i128).to_le_bytes()[..width].to_vec()
        }
    }
}

pub(super) fn shapes(item: &mut WorkItem, request: &CaseRequest) -> Result<(), ValidationError> {
    let fixture = Fixture::decode(request.fixture())?;

    for (index, tensor) in fixture.tensors().iter().take(2).enumerate() {
        let mut dimensions = [1u32; 3];
        for (axis, extent) in tensor.shape().iter().enumerate() {
            dimensions[axis] = *extent as u32;
        }

        if index == 0 {
            item.rank_a = tensor.shape().len() as u8;
            item.dims_a = dimensions;
        } else {
            item.rank_b = tensor.shape().len() as u8;
            item.dims_b = dimensions;
        }
    }

    Ok(())
}
