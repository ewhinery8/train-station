//! Independent half moment oracle for dyadic fixtures. Finite sums are certified in DD;
//! individual F32 arithmetic boundaries and the single half publication remain explicit.

use train_station::VarOptions;

use crate::Fixture;
use crate::correctness::dtype_half::{decode, encode};
use crate::correctness::oracle::DoubleDouble;
use crate::correctness::oracle::eval_reduce::{gather, place, plan_of};
use crate::worker::EncodedTensor;

fn exact_sum(values: &[f32]) -> f32 {
    if values.iter().any(|value| !value.is_finite()) {
        return values.iter().copied().sum();
    }

    values
        .iter()
        .fold(DoubleDouble::zero(), |sum, &value| {
            sum.add_f64(f64::from(value))
        })
        .value() as f32
}

fn packed(values: &[f32], shape: &[usize], brain: bool) -> EncodedTensor {
    EncodedTensor::new(
        shape.iter().map(|&extent| extent as u64).collect(),
        values
            .iter()
            .flat_map(|&value| encode(f64::from(value), brain).to_le_bytes())
            .collect(),
    )
}

fn indices(tensor: &crate::FixtureTensor) -> Vec<usize> {
    (0..tensor.shape().iter().product())
        .map(|mut linear| {
            let mut byte = tensor.byte_offset() as isize;
            for (&extent, &stride) in tensor.shape().iter().zip(tensor.byte_strides()).rev() {
                byte += (linear % extent) as isize * stride;
                linear /= extent;
            }
            byte as usize / 2
        })
        .collect()
}

pub(in crate::correctness) fn expected(
    family: &str,
    fixture: &Fixture,
    options: &VarOptions,
    brain: bool,
) -> (EncodedTensor, Vec<EncodedTensor>, Vec<f32>) {
    let tensor = &fixture.tensors()[0];
    let base = &fixture.bases()[0];
    let positions = indices(tensor);

    let storage: Vec<_> = base
        .bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word| decode(u16::from_le_bytes(*word), brain))
        .collect();

    let values: Vec<_> = positions.iter().map(|&index| storage[index]).collect();
    let shape = tensor.shape();

    let plan = plan_of(shape, &options.encode()[8..]);
    let mut output_shape = Vec::new();
    let reduced: Vec<_> = if options.dims().is_empty() {
        (0..shape.len()).collect()
    } else {
        options
            .dims()
            .iter()
            .map(|&dim| dim.rem_euclid(shape.len().max(1) as isize) as usize)
            .collect()
    };

    for (axis, &extent) in shape.iter().enumerate() {
        if !reduced.contains(&axis) {
            output_shape.push(extent);
        } else if options.keepdim() {
            output_shape.push(1);
        }
    }

    let seed: Vec<_> = (0..plan.output_count)
        .map(|row| [-0.5, 1.5, 0.0][row % 3])
        .collect();
    let mut outputs = Vec::new();
    let mut logical_gradients = vec![0.0f32; values.len()];

    for (row, &scale) in seed.iter().enumerate() {
        let lane: Vec<_> = gather(&values, shape, &plan, row)
            .iter()
            .map(|&value| value as f32)
            .collect();
        let mean = exact_sum(&lane) / lane.len() as f32;
        let squares: Vec<_> = lane
            .iter()
            .map(|&value| {
                let delta = value - mean;
                delta * delta
            })
            .collect();
        let variance = exact_sum(&squares) / lane.len().saturating_sub(options.correction()) as f32;
        let result = if family == "std" {
            variance.sqrt()
        } else {
            variance
        };
        outputs.push(result);
        let saved = decode(encode(f64::from(result), brain), brain) as f32;
        let gradient_seed = if family == "var" {
            scale
        } else if saved == 0.0 {
            0.0
        } else {
            scale / (saved * 2.0)
        };

        let dof = lane.len() as f64 - options.correction() as f64;

        for (step, &value) in lane.iter().enumerate() {
            let gradient = if (shape.is_empty() || options.dims().is_empty()) && dof <= 0.0 {
                gradient_seed
                    * if value == mean {
                        f32::NAN
                    } else {
                        f32::INFINITY
                    }
            } else {
                (2.0 / dof) as f32 * gradient_seed * (value - mean)
            };
            logical_gradients[place(shape, &plan, row, step)] = gradient;
        }
    }

    let mut contributions = vec![Vec::new(); storage.len()];
    for (&position, &gradient) in positions.iter().zip(&logical_gradients) {
        contributions[position].push(decode(encode(f64::from(gradient), brain), brain) as f32);
    }

    let gradient: Vec<_> = contributions
        .iter()
        .map(|parts| match parts.as_slice() {
            [] => 0.0,
            [single] => *single,
            _ => exact_sum(parts),
        })
        .collect();

    (
        packed(&outputs, &output_shape, brain),
        vec![packed(&gradient, base.shape(), brain)],
        seed,
    )
}
