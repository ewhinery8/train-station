//! Half logsumexp reference, independent of the canonical tree and lane kernels.
//!
//! Fixtures use equal finite logits with optional -Inf masks. Their exponential sum
//! is an exactly representable integer, so every F32 tree gives the same sum.

use train_station::ReduceOptions;

use crate::Fixture;
use crate::correctness::dtype_half::{decode, encode};
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::eval_reduce::{gather, place, plan_of};
use crate::correctness::oracle::pow_base_model::real_log;
use crate::worker::EncodedTensor;

fn packed(values: &[f32], shape: &[usize], brain: bool) -> EncodedTensor {
    EncodedTensor::new(
        shape.iter().map(|&extent| extent as u64).collect(),
        values
            .iter()
            .flat_map(|&value| encode(f64::from(value), brain).to_le_bytes())
            .collect(),
    )
}

fn normalizer(lane: &[f64]) -> f32 {
    if lane.iter().any(|value| value.is_nan()) {
        return f32::NAN;
    }

    let maximum = lane.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if maximum.is_infinite() {
        return maximum as f32;
    }

    assert!(
        lane.iter()
            .all(|&value| value == maximum || value == f64::NEG_INFINITY)
    );

    let count = lane.iter().filter(|&&value| value == maximum).count();
    assert!(
        count <= 16_777_216,
        "logsumexp fixture integer sum must be exact in F32"
    );

    let logarithm = real_log(count as f64).value() as f32;
    (maximum as f32) + logarithm
}

pub(in crate::correctness) fn expected(
    fixture: &Fixture,
    options: &ReduceOptions,
    brain: bool,
) -> (EncodedTensor, Vec<EncodedTensor>, Vec<f32>) {
    let tensor = &fixture.tensors()[0];
    let base = &fixture.bases()[0];
    let shape = tensor.shape();
    let positions: Vec<_> = (0..shape.iter().product())
        .map(|mut index| {
            let mut byte = tensor.byte_offset() as isize;
            for (&extent, &stride) in shape.iter().zip(tensor.byte_strides()).rev() {
                byte += (index % extent) as isize * stride;
                index /= extent;
            }
            byte as usize / 2
        })
        .collect();
    let storage: Vec<_> = base
        .bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|bytes| decode(u16::from_le_bytes(*bytes), brain))
        .collect();
    let values: Vec<_> = positions
        .iter()
        .map(|&position| storage[position])
        .collect();

    let plan = plan_of(shape, &options.encode());

    let reduced: Vec<_> = if options.dims().is_empty() {
        (0..shape.len()).collect()
    } else {
        options
            .dims()
            .iter()
            .map(|&dim| dim.rem_euclid(shape.len().max(1) as isize) as usize)
            .collect()
    };

    let output_shape: Vec<_> = shape
        .iter()
        .enumerate()
        .filter_map(|(axis, &extent)| {
            if reduced.contains(&axis) {
                options.keepdim().then_some(1)
            } else {
                Some(extent)
            }
        })
        .collect();

    let seed: Vec<_> = (0..plan.output_count)
        .map(|index| [-0.5, 2.0, 0.0][index % 3])
        .collect();

    let mut outputs = Vec::new();
    let mut gradients = vec![Vec::new(); storage.len()];

    for (row, &scale) in seed.iter().enumerate() {
        let lane = gather(&values, shape, &plan, row);
        let output = normalizer(&lane);
        outputs.push(output);

        let saved = decode(encode(f64::from(output), brain), brain) as f32;
        for (step, &value) in lane.iter().enumerate() {
            let delta = (value as f32) - saved;
            let exponential = f64::from(delta).exp() as f32;
            let gradient = decode(encode(f64::from(scale * exponential), brain), brain) as f32;
            let logical = place(shape, &plan, row, step);
            gradients[positions[logical]].push(gradient);
        }
    }

    let gradients: Vec<_> = gradients
        .iter()
        .map(|parts| match parts.as_slice() {
            [] => 0.0,
            [single] => *single,
            _ if parts.iter().any(|value| value.is_nan()) => f32::NAN,
            _ => parts
                .iter()
                .fold(DoubleDouble::zero(), |sum, &value| {
                    sum.add_f64(f64::from(value))
                })
                .value() as f32,
        })
        .collect();

    (
        packed(&outputs, &output_shape, brain),
        vec![packed(&gradients, base.shape(), brain)],
        seed,
    )
}
