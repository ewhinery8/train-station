//! Half row oracle with exact count normalizers, DD dot products and explicit F32 boundaries.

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

fn probabilities(lane: &[f64], logarithmic: bool) -> Vec<f32> {
    let maximum = lane.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if maximum.is_infinite() || lane.iter().any(|value| value.is_nan()) {
        return vec![f32::NAN; lane.len()];
    }
    assert!(
        lane.iter()
            .all(|&value| value == maximum || value == f64::NEG_INFINITY)
    );

    let count = lane.iter().filter(|&&value| value == maximum).count();
    assert!(
        count <= 16_777_216,
        "fixture counts must sum exactly in F32"
    );

    let logarithm = real_log(count as f64).value() as f32;
    lane.iter()
        .map(|&value| {
            if logarithmic {
                (value as f32) - (maximum as f32) - logarithm
            } else if value == f64::NEG_INFINITY {
                0.0
            } else {
                1.0 / count as f32
            }
        })
        .collect()
}

fn exact_sum(values: &[f32]) -> f32 {
    if values.iter().any(|value| value.is_nan()) {
        return f32::NAN;
    }

    let mut total = DoubleDouble::zero();
    let mut absolute = 0.0;
    let mut quantum = f64::INFINITY;

    for &value in values {
        assert!(
            value.is_finite(),
            "finite seed and saved probability fixture"
        );
        total = total.add_f64(f64::from(value));
        absolute += f64::from(value).abs();
        if value != 0.0 {
            let bits = value.abs().to_bits();
            let exponent = ((bits >> 23) & 0xff) as i32;
            let significand = (bits & 0x7fffff) | if exponent == 0 { 0 } else { 1 << 23 };
            let power = if exponent == 0 { -149 } else { exponent - 150 };
            quantum = quantum.min(2.0f64.powi(power + significand.trailing_zeros() as i32));
        }
    }

    // Every subset sum is an integer multiple of quantum with at most 24 significant bits.
    assert!(
        absolute / quantum <= 16_777_216.0,
        "fixture dot must be exact for every F32 tree"
    );
    total.value() as f32
}

pub(in crate::correctness) fn expected(
    fixture: &Fixture,
    (axis, logarithmic): (i64, bool),
    brain: bool,
) -> (EncodedTensor, Vec<EncodedTensor>, Vec<f32>) {
    let tensor = &fixture.tensors()[0];
    let base = &fixture.bases()[0];
    let shape = tensor.shape();

    if shape.contains(&0) {
        return (
            packed(&[], shape, brain),
            vec![packed(
                &vec![0.0; base.bytes().len() / 2],
                base.shape(),
                brain,
            )],
            Vec::new(),
        );
    }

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

    let options = if shape.is_empty() {
        ReduceOptions::new([], false)
    } else {
        ReduceOptions::new([axis as isize], false)
    };

    let plan = plan_of(shape, &options.encode());

    let seed: Vec<_> = (0..values.len())
        .map(|index| [-0.5, 2.0, 0.0][index % 3])
        .collect();
    let seed_wide: Vec<_> = seed.iter().map(|&value| f64::from(value)).collect();
    let round = |value: f32| decode(encode(f64::from(value), brain), brain) as f32;

    let mut outputs = vec![0.0; values.len()];
    let mut gradients = vec![Vec::new(); storage.len()];

    for row in 0..plan.output_count {
        let lane = gather(&values, shape, &plan, row);
        let seeds = gather(&seed_wide, shape, &plan, row);
        let saved: Vec<_> = probabilities(&lane, logarithmic)
            .into_iter()
            .map(round)
            .collect();

        let terms: Vec<_> = saved
            .iter()
            .zip(&seeds)
            .map(|(&value, &scale)| {
                if logarithmic {
                    scale as f32
                } else {
                    value * scale as f32
                }
            })
            .collect();
        let total = exact_sum(&terms);

        for (step, (&value, &scale)) in saved.iter().zip(&seeds).enumerate() {
            let logical = place(shape, &plan, row, step);
            outputs[logical] = value;
            let gradient = if logarithmic {
                scale as f32 - (f64::from(value).exp() as f32) * total
            } else {
                value * (scale as f32 - total)
            };
            gradients[positions[logical]].push(round(gradient));
        }
    }

    let gradients: Vec<_> = gradients
        .iter()
        .map(|parts| {
            if let [single] = parts.as_slice() {
                *single
            } else if parts.iter().any(|value| value.is_nan()) {
                f32::NAN
            } else {
                exact_sum(parts)
            }
        })
        .collect();

    (
        packed(&outputs, shape, brain),
        vec![packed(&gradients, base.shape(), brain)],
        seed,
    )
}
