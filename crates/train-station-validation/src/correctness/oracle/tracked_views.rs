//! Typed view oracle: logical coordinate maps gather encoded values and fold cotangents.
//!
//! No production Tensor arithmetic or conversion participates in the expected result.

use crate::Fixture;
use crate::correctness::dtype_half;
use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::oracle::{eval_compose, eval_index};
use crate::fixture::width_of_name;
use crate::worker::{EncodedTensor, GradSlot};

/// The output's logical shape and which input element supplies each output position.
pub(in crate::correctness) fn positions(
    family: &str,
    shape: &[usize],
    attributes: &[u8],
) -> Option<(Vec<usize>, Vec<usize>)> {
    let inputs = vec![(0..shape_numel(shape)).map(|index| index as f64).collect()];
    let shapes = [shape.to_vec()];

    let (output_shape, markers) = match family {
        "select" => (
            eval_compose::select_shape(shape, attributes)?,
            eval_compose::select_values(&inputs, &shapes, attributes)?,
        ),
        "index" => (
            eval_index::index_shape(shape, attributes)?,
            eval_index::index_values(&inputs, &shapes, attributes)?,
        ),
        "unfold" => {
            let word = |offset| {
                Some(i64::from_le_bytes(
                    attributes.get(offset..offset + 8)?.try_into().ok()?,
                ))
            };

            let (output_shape, _) = eval_compose::unfold_shape(
                shape,
                (
                    word(0)?,
                    usize::try_from(word(8)?).ok()?,
                    usize::try_from(word(16)?).ok()?,
                ),
            )?;

            (
                output_shape,
                eval_compose::unfold_values(&inputs, &shapes, attributes)?,
            )
        }
        _ => return None,
    };

    Some((
        output_shape,
        markers
            .values
            .into_iter()
            .map(|index| index as usize)
            .collect(),
    ))
}

fn storage_positions(fixture: &Fixture, logical: &[usize]) -> Vec<usize> {
    let tensor = &fixture.tensors()[0];
    let width = width_of_name(fixture.bases()[0].dtype()) as isize;

    logical
        .iter()
        .map(|&position| {
            let mut remaining = position;
            let mut offset = tensor.byte_offset() as isize;

            for (&extent, &stride) in tensor.shape().iter().zip(tensor.byte_strides()).rev() {
                offset += (remaining % extent) as isize * stride;
                remaining /= extent;
            }

            (offset / width) as usize
        })
        .collect()
}

pub(in crate::correctness) fn output(
    fixture: &Fixture,
    family: &str,
    attributes: &[u8],
) -> EncodedTensor {
    let (shape, logical) =
        positions(family, fixture.tensors()[0].shape(), attributes).expect("valid view oracle");

    let base = &fixture.bases()[0];
    let width = width_of_name(base.dtype());

    EncodedTensor::new(
        shape.into_iter().map(|extent| extent as u64).collect(),
        storage_positions(fixture, &logical)
            .into_iter()
            .flat_map(|position| {
                base.bytes()[position * width..(position + 1) * width]
                    .iter()
                    .copied()
            })
            .collect(),
    )
}

pub(in crate::correctness) fn gradients(
    fixture: &Fixture,
    family: &str,
    body: (&[u8], &EncodedTensor),
) -> Vec<GradSlot> {
    let (attributes, seed) = body;

    let (_, logical) =
        positions(family, fixture.tensors()[0].shape(), attributes).expect("valid view oracle");
    let positions = storage_positions(fixture, &logical);

    let base = &fixture.bases()[0];
    let dtype = base.dtype();
    let width = width_of_name(dtype);
    let count = shape_numel(base.shape());
    let mut contributions = vec![Vec::new(); count];

    for (seed_index, parent) in positions.into_iter().enumerate() {
        contributions[parent].push(seed_index);
    }

    let seed_width = if matches!(dtype, "f16" | "bf16") {
        4
    } else {
        width
    };
    let seed_elements: Vec<_> = seed.bytes().chunks_exact(seed_width).collect();

    let overlapping = family == "unfold"
        && i64::from_le_bytes(attributes[8..16].try_into().unwrap())
            > i64::from_le_bytes(attributes[16..24].try_into().unwrap());

    let bytes = contributions
        .into_iter()
        .flat_map(|indices| {
            if indices.is_empty() {
                return vec![0; width];
            }

            if indices.len() == 1 && !overlapping {
                return if matches!(dtype, "f16" | "bf16") {
                    encode_gradient(dtype, decode_seed(dtype, seed_elements[indices[0]]))
                } else {
                    seed_elements[indices[0]].to_vec()
                };
            }

            let mut total = (0.0, 0.0);
            for index in indices {
                let sample = decode_seed(dtype, seed_elements[index]);
                total = if matches!(dtype, "f16" | "bf16") {
                    // Overlap follows the stable native scalar_t +=, including the +0 add.
                    let bits = dtype_half::encode(total.0 + sample.0, dtype == "bf16");
                    (dtype_half::decode(bits, dtype == "bf16"), 0.0)
                } else if dtype == "c64" {
                    (
                        f64::from((total.0 + sample.0) as f32),
                        f64::from((total.1 + sample.1) as f32),
                    )
                } else {
                    (total.0 + sample.0, total.1 + sample.1)
                };
            }

            encode_gradient(dtype, total)
        })
        .collect();

    vec![GradSlot::Defined(EncodedTensor::new(
        base.shape().iter().map(|&extent| extent as u64).collect(),
        bytes,
    ))]
}

fn decode_seed(dtype: &str, bytes: &[u8]) -> (f64, f64) {
    match dtype {
        "f16" | "bf16" => {
            let widened = f64::from(f32::from_le_bytes(bytes.try_into().unwrap()));
            let bits = dtype_half::encode(widened, dtype == "bf16");
            (dtype_half::decode(bits, dtype == "bf16"), 0.0)
        }
        "f64" => (f64::from_le_bytes(bytes.try_into().unwrap()), 0.0),
        "c64" => (
            f64::from(f32::from_le_bytes(bytes[..4].try_into().unwrap())),
            f64::from(f32::from_le_bytes(bytes[4..].try_into().unwrap())),
        ),
        "c128" => (
            f64::from_le_bytes(bytes[..8].try_into().unwrap()),
            f64::from_le_bytes(bytes[8..].try_into().unwrap()),
        ),
        _ => unreachable!("typed differentiable view"),
    }
}

fn encode_gradient(dtype: &str, (real, imaginary): (f64, f64)) -> Vec<u8> {
    match dtype {
        "f16" | "bf16" => dtype_half::encode(real, dtype == "bf16")
            .to_le_bytes()
            .to_vec(),
        "f64" => real.to_le_bytes().to_vec(),
        "c64" => [
            (real as f32).to_le_bytes(),
            (imaginary as f32).to_le_bytes(),
        ]
        .concat(),
        "c128" => [real.to_le_bytes(), imaginary.to_le_bytes()].concat(),
        _ => unreachable!("typed differentiable view"),
    }
}
