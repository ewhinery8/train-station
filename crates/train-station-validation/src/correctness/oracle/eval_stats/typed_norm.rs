//! Half norm reference for exact dyadic sums, with every F32 and half boundary explicit.

use train_station::NormOptions;

use crate::Fixture;
use crate::correctness::dtype_half::{decode, encode};
use crate::correctness::oracle::ddouble::DoubleDouble;
use crate::correctness::oracle::eval_reduce::{gather, place, plan_of};
use crate::correctness::oracle::pow_base_model::real_pow_enclosure;
use crate::worker::EncodedTensor;

fn power(base: f32, exponent: f32) -> f32 {
    let endpoints = real_pow_enclosure(f64::from(base), f64::from(exponent));
    let values = endpoints.map(|value| value as f32);
    assert!(
        values[0].to_bits() == values[1].to_bits() || values.iter().all(|value| value.is_nan()),
        "norm fixture power straddles an F32 rounding boundary"
    );
    values[0]
}

fn exact_sum(values: &[f32]) -> f32 {
    if values.iter().any(|value| value.is_nan()) {
        return f32::NAN;
    }
    if values.contains(&f32::INFINITY) {
        return f32::INFINITY;
    }

    let total = values.iter().fold(DoubleDouble::zero(), |sum, &value| {
        sum.add_f64(f64::from(value))
    });

    let quantum = values
        .iter()
        .copied()
        .filter(|value| *value != 0.0)
        .map(|value| {
            assert!(value > 0.0, "norm power terms are nonnegative");
            let bits = value.to_bits();
            let exponent = ((bits >> 23) & 0xff) as i32;
            let significand = (bits & 0x7fffff) | if exponent == 0 { 0 } else { 1 << 23 };
            let power = if exponent == 0 { -149 } else { exponent - 150 };
            2.0f64.powi(power + significand.trailing_zeros() as i32)
        })
        .fold(f64::INFINITY, f64::min);

    // Every term is an integer multiple of quantum. At most 24 significant bits in
    // the nonnegative total proves every subset sum exact in F32, for any tree.
    assert!(
        total.value() / quantum <= 16_777_216.0,
        "norm fixture partial sums must be exact in F32"
    );

    total.value() as f32
}

fn norm(values: &[f32], order: f32) -> f32 {
    if order == 0.0 {
        return values.iter().filter(|value| **value != 0.0).count() as f32;
    }
    if values.len() == 1 {
        return values[0].abs();
    }
    if values.iter().any(|value| value.is_nan()) {
        return f32::NAN;
    }
    if order.is_infinite() {
        return values.iter().map(|value| value.abs()).fold(
            if order > 0.0 { 0.0 } else { f32::INFINITY },
            |left, right| {
                if order > 0.0 {
                    left.max(right)
                } else {
                    left.min(right)
                }
            },
        );
    }

    let powers: Vec<_> = values
        .iter()
        .map(|value| {
            if order == 2.0 {
                (f64::from(*value) * f64::from(*value)) as f32
            } else {
                power(value.abs(), order)
            }
        })
        .collect();
    let total = exact_sum(&powers);
    if order == 2.0 {
        total.sqrt()
    } else {
        power(total, (1.0 / f64::from(order)) as f32)
    }
}

fn gradient(values: &[f32], seed: f32, (order, norm): (f32, f32)) -> Vec<f32> {
    let sign = |value: f32| {
        if value > 0.0 {
            1.0
        } else if value < 0.0 {
            -1.0
        } else {
            0.0
        }
    };

    if order == 0.0 {
        return vec![0.0; values.len()];
    }
    let tied = |value: f32| value.abs() == norm || value.is_nan();
    let count = values.iter().filter(|value| tied(**value)).count() as f32;

    values
        .iter()
        .map(|&value| {
            if order == 1.0 {
                sign(value) * seed
            } else if order == 2.0 {
                seed * if norm == 0.0 { 0.0 } else { value / norm }
            } else if order.is_infinite() {
                sign(value) * ((seed / count) * f32::from(u8::from(tied(value))))
            } else if order < 1.0 {
                let magnitude = if value == 0.0 {
                    0.0
                } else {
                    power(value.abs(), order - 1.0)
                };
                sign(value) * magnitude * seed * power(norm, 1.0 - order)
            } else {
                let factor = if norm == 0.0 {
                    0.0
                } else {
                    seed / power(norm, order - 1.0)
                };
                if order < 2.0 {
                    sign(value) * power(value.abs(), order - 1.0) * factor
                } else {
                    value * power(value.abs(), order - 2.0) * factor
                }
            }
        })
        .collect()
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

pub(in crate::correctness) fn expected(
    fixture: &Fixture,
    options: &NormOptions,
    brain: bool,
) -> (EncodedTensor, Vec<EncodedTensor>, Vec<f32>) {
    let tensor = &fixture.tensors()[0];
    let base = &fixture.bases()[0];
    let shape = tensor.shape();

    let positions: Vec<_> = (0..shape.iter().product())
        .map(|mut linear| {
            let mut byte = tensor.byte_offset() as isize;
            for (&extent, &stride) in shape.iter().zip(tensor.byte_strides()).rev() {
                byte += (linear % extent) as isize * stride;
                linear /= extent;
            }
            byte as usize / 2
        })
        .collect();

    let storage: Vec<_> = base
        .bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word| decode(u16::from_le_bytes(*word), brain))
        .collect();

    let values: Vec<_> = positions.iter().map(|&index| storage[index]).collect();
    let plan = plan_of(shape, &options.encode()[4..]);

    let reduced: Vec<_> = match options.dims().filter(|dims| !dims.is_empty()) {
        Some(dims) => dims
            .iter()
            .map(|&dim| dim.rem_euclid(shape.len().max(1) as isize) as usize)
            .collect(),
        None => (0..shape.len()).collect(),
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
        .map(|row| [-0.5, 1.5, 0.0][row % 3])
        .collect();

    let mut outputs = Vec::new();
    let mut logical_gradients = vec![0.0; values.len()];

    for (row, &scale) in seed.iter().enumerate() {
        let lane: Vec<_> = gather(&values, shape, &plan, row)
            .iter()
            .map(|&value| value as f32)
            .collect();
        let output = norm(&lane, options.p());
        outputs.push(output);
        let saved = decode(encode(f64::from(output), brain), brain) as f32;

        for (step, derivative) in gradient(&lane, scale, (options.p(), saved))
            .into_iter()
            .enumerate()
        {
            logical_gradients[place(shape, &plan, row, step)] = derivative;
        }
    }

    let mut contributions = vec![Vec::new(); storage.len()];
    for (&position, &derivative) in positions.iter().zip(&logical_gradients) {
        contributions[position].push(decode(encode(f64::from(derivative), brain), brain) as f32);
    }

    let gradients: Vec<_> = contributions
        .iter()
        .map(|parts| match parts.as_slice() {
            [] => 0.0,
            [single] => *single,
            _ => {
                if parts.iter().any(|value| value.is_nan()) {
                    f32::NAN
                } else {
                    parts
                        .iter()
                        .fold(DoubleDouble::zero(), |sum, &value| {
                            sum.add_f64(f64::from(value))
                        })
                        .value() as f32
                }
            }
        })
        .collect();

    (
        packed(&outputs, &output_shape, brain),
        vec![packed(&gradients, base.shape(), brain)],
        seed,
    )
}
