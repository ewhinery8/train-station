//! Independent prefix and polynomial-Jacobian oracle for the typed scan dyadic fixtures.
//!
//! Finite VJP fixtures have exact dyadic prefixes and derivatives; double-double arithmetic
//! certifies their representation. IEEE/overflow/underflow forward fixtures instead follow
//! the declared F64/F32 carry arithmetic, with a single narrowing at each publication.

use crate::correctness::dtype_half::{decode, encode};
use crate::correctness::oracle::{DoubleDouble, extrema};
use crate::correctness::{CheckStatus, ComparisonOutcome, SeedCase};
use crate::worker::{EncodedTensor, GradSlot};
use crate::{Fixture, FixtureTensor, ValidationError};

pub(in crate::correctness) use extrema::encode_values;

pub(in crate::correctness) fn family(family: &str) -> Option<(&str, &str)> {
    let (base, dtype) = family.rsplit_once('_')?;
    (matches!(base, "cumsum" | "cumprod") && matches!(dtype, "f64" | "f16" | "bf16"))
        .then_some((base, dtype))
}

pub(in crate::correctness) fn width(dtype: &str) -> usize {
    if dtype == "f64" { 8 } else { 2 }
}

fn value(bytes: &[u8], dtype: &str) -> f64 {
    if dtype == "f64" {
        f64::from_le_bytes(bytes.try_into().expect("F64 element"))
    } else {
        decode(
            u16::from_le_bytes(bytes.try_into().expect("half element")),
            dtype == "bf16",
        )
    }
}

fn rounded(value: f64, dtype: &str) -> f64 {
    if dtype == "f64" {
        value
    } else {
        decode(encode(value, dtype == "bf16"), dtype == "bf16")
    }
}

fn byte_index(tensor: &FixtureTensor, mut linear: usize) -> usize {
    let mut byte = tensor.byte_offset() as isize;
    for (&extent, &stride) in tensor.shape().iter().zip(tensor.byte_strides()).rev() {
        byte += (linear % extent) as isize * stride;
        linear /= extent;
    }
    byte as usize
}

fn input(fixture: &Fixture) -> (&FixtureTensor, Vec<f64>, &str) {
    let tensor = &fixture.tensors()[0];
    let base = fixture
        .bases()
        .iter()
        .find(|base| base.id() == tensor.base_id())
        .expect("scan base");

    let dtype = base.dtype();
    let values = (0..tensor.shape().iter().product())
        .map(|index| {
            let byte = byte_index(tensor, index);
            value(&base.bytes()[byte..byte + width(dtype)], dtype)
        })
        .collect();

    (tensor, values, dtype)
}

fn axis(shape: &[usize], dim: i64) -> usize {
    if shape.is_empty() {
        0
    } else {
        dim.rem_euclid(shape.len() as i64) as usize
    }
}

fn index(shape: &[usize], axis: usize, row: usize, step: usize) -> usize {
    let inner: usize = shape.get(axis + 1..).unwrap_or(&[]).iter().product();
    let extent = shape.get(axis).copied().unwrap_or(1);
    (row / inner) * extent * inner + step * inner + row % inner
}

fn prefix(base: &str, lane: &[f64], dtype: &str) -> f64 {
    // Recompute every prefix independently rather than reusing the kernel's carry or output.
    lane.iter().fold(
        if base == "cumsum" { 0.0 } else { 1.0 },
        |carry, &sample| {
            let result = if base == "cumsum" {
                carry + sample
            } else {
                carry * sample
            };
            if dtype == "f64" {
                result
            } else {
                f64::from(result as f32)
            }
        },
    )
}

fn exact_prefix(base: &str, lane: &[f64], dtype: &str) -> Result<f64, ValidationError> {
    let exact = lane.iter().fold(
        if base == "cumsum" {
            DoubleDouble::zero()
        } else {
            DoubleDouble::from_f64(1.0)
        },
        |carry, &sample| {
            if base == "cumsum" {
                carry.add_f64(sample)
            } else {
                carry.mul(DoubleDouble::from_f64(sample))
            }
        },
    );

    if exact.lo() != 0.0
        || !exact.hi().is_finite()
        || (dtype != "f64" && f64::from(exact.value() as f32) != exact.value())
    {
        return Err(ValidationError::setup(
            "typed scan prefix fixture needs a certified non-dyadic bound",
        ));
    }

    let result = exact.value();

    Ok(if result == 0.0 && base == "cumprod" {
        if lane
            .iter()
            .filter(|sample| sample.is_sign_negative())
            .count()
            .is_multiple_of(2)
        {
            0.0
        } else {
            -0.0
        }
    } else {
        result
    })
}

/// Signs follow each prefix so the no-zero cumprod VJP has non-cancelling weighted terms.
/// The scales remain nonuniform and signed, while every finite arithmetic step is dyadic.
pub(in crate::correctness) fn dyadic_seeds(base: &str, fixture: &Fixture, dim: i64) -> Vec<f64> {
    let (tensor, values, dtype) = input(fixture);
    let axis = axis(tensor.shape(), dim);
    let extent = tensor.shape().get(axis).copied().unwrap_or(1);
    let mut seed = vec![0.0; values.len()];

    for row in 0..values.len() / extent.max(1) {
        let lane: Vec<_> = (0..extent)
            .map(|step| values[index(tensor.shape(), axis, row, step)])
            .collect();

        for step in 0..extent {
            let scale = if base == "cumprod" {
                [0.25_f64, 0.5, 1.0][step % 3].copysign(prefix(base, &lane[..=step], dtype))
            } else {
                [-0.25, 0.5, 1.0][step % 3]
            };
            seed[index(tensor.shape(), axis, row, step)] = scale;
        }
    }

    seed
}

pub(in crate::correctness) fn expected(
    case: &SeedCase,
) -> Result<(EncodedTensor, Vec<GradSlot>), ValidationError> {
    let (base, dtype) = family(&case.family).expect("typed scan family");
    let (tensor, values, _) = input(&case.fixture);
    let dim = i64::from_le_bytes(case.attributes.as_slice().try_into().expect("scan axis"));
    let axis = axis(tensor.shape(), dim);
    let extent = tensor.shape().get(axis).copied().unwrap_or(1);
    let mut output = vec![0.0; values.len()];
    let storage = case
        .fixture
        .bases()
        .iter()
        .find(|base| base.id() == tensor.base_id())
        .expect("scan base");
    let mut gradient = vec![0u8; storage.bytes().len()];

    for row in 0..values.len() / extent.max(1) {
        let lane: Vec<_> = (0..extent)
            .map(|step| values[index(tensor.shape(), axis, row, step)])
            .collect();

        for step in 0..extent {
            let at = index(tensor.shape(), axis, row, step);
            let modeled = matches!(
                case.scenario.as_str(),
                "scalar"
                    | "signed_zero"
                    | "subnormal"
                    | "overflow"
                    | "underflow"
                    | "carry_recovery"
                    | "nan_inf"
            );

            output[at] = if tensor.shape().is_empty() {
                lane[0]
            } else {
                rounded(
                    if modeled {
                        prefix(base, &lane[..=step], dtype)
                    } else {
                        exact_prefix(base, &lane[..=step], dtype)?
                    },
                    dtype,
                )
            };

            if let Some(seed) = &case.seed_wide {
                let scales: Vec<_> = (0..extent)
                    .map(|position| {
                        rounded(seed[index(tensor.shape(), axis, row, position)], dtype)
                    })
                    .collect();
                let result = if extent == 1 {
                    scales[step]
                } else {
                    jacobian(base, &lane, &scales, step)?
                };
                let offset = byte_index(tensor, at);
                gradient[offset..offset + width(dtype)]
                    .copy_from_slice(&encode_values(&[result], dtype));
            }
        }
    }

    let output = EncodedTensor::new(
        tensor.shape().iter().map(|&dim| dim as u64).collect(),
        encode_values(&output, dtype),
    );

    let grads = if case.derivative_order == 1 {
        vec![GradSlot::Defined(EncodedTensor::new(
            storage.shape().iter().map(|&dim| dim as u64).collect(),
            gradient,
        ))]
    } else {
        vec![GradSlot::Unused]
    };

    Ok((output, grads))
}

fn jacobian(
    base: &str,
    lane: &[f64],
    seed: &[f64],
    position: usize,
) -> Result<f64, ValidationError> {
    let first_zero = lane
        .iter()
        .position(|&sample| sample == 0.0)
        .unwrap_or(lane.len());

    if base == "cumprod" && position > first_zero {
        return Ok(0.0);
    }

    let mut total = DoubleDouble::zero();
    for (prefix, &scale) in seed.iter().enumerate().skip(position) {
        let derivative = if base == "cumsum" {
            DoubleDouble::from_f64(1.0)
        } else {
            lane[..=prefix]
                .iter()
                .enumerate()
                .filter(|(at, _)| *at != position)
                .fold(DoubleDouble::from_f64(1.0), |product, (_, &sample)| {
                    product.mul(DoubleDouble::from_f64(sample))
                })
        };
        total = total.add(derivative.scale(scale));
    }

    if total.lo() != 0.0 || !total.hi().is_finite() {
        return Err(ValidationError::setup(
            "typed scan fixture needs a certified non-dyadic bound",
        ));
    }

    // Before the first zero, the exact quotient's zero sign follows the divisor.
    let result = total.value();

    Ok(if result == 0.0 && base == "cumprod" {
        let sign = if position < first_zero {
            lane[position]
        } else {
            prefix(base, &lane[..first_zero], "f64")
        };
        0.0f64.copysign(sign)
    } else {
        result
    })
}

pub(in crate::correctness) fn compare(
    actual: &[EncodedTensor],
    expected: &[EncodedTensor],
    dtype: &str,
) -> ComparisonOutcome {
    let mut outcome = extrema::compare(actual, expected, dtype);

    if outcome.status() != CheckStatus::Pass {
        outcome.reason = Some("typed scan value, IEEE class or sign mismatch".into());
    }

    outcome
}

pub(in crate::correctness) fn compare_gradients(
    actual: &[GradSlot],
    expected: &[GradSlot],
    dtype: &str,
) -> ComparisonOutcome {
    let mut outcome = extrema::compare_gradients(actual, expected, dtype);

    if outcome.status() != CheckStatus::Pass {
        outcome.reason = Some("typed scan seeded gradient value, sign or slot mismatch".into());
    }

    outcome
}

#[cfg(test)]
mod tests;
