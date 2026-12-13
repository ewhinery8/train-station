//! Exact selection and divide-then-mask expectations, independent of the extrema kernels.

use train_station::ReduceOptions;

use crate::correctness::dtype_half::{decode, encode};
use crate::correctness::oracle::eval_reduce::{gather, place, plan_of};
use crate::correctness::{CheckStatus, ComparisonOutcome, SeedCase};
use crate::worker::{EncodedTensor, GradSlot};
use crate::{Fixture, FixtureTensor, StorageBase, ValidationError};

mod native_full;
pub(in crate::correctness) use native_full::{full_zero_divergence, native_full_outputs};
mod native_lanes;
pub(in crate::correctness) use native_lanes::{lane_zero_divergence, native_lane_outputs};

/// The operation and stored dtype of a typed extrema family. The overload families
/// (`min_dim`, `max_dim`, `min_all`, `max_all`) name F32 without a suffix; every family may
/// carry an `_f64`, `_f16` or `_bf16` suffix.
pub(in crate::correctness) fn family(family: &str) -> Option<(&str, &str)> {
    const OPERATIONS: [&str; 8] = [
        "min", "max", "argmin", "argmax", "min_dim", "max_dim", "min_all", "max_all",
    ];
    if let Some((operation, dtype)) = family.rsplit_once('_')
        && OPERATIONS.contains(&operation)
        && matches!(dtype, "f64" | "f16" | "bf16")
    {
        return Some((operation, dtype));
    }

    matches!(family, "min_dim" | "max_dim" | "min_all" | "max_all").then_some((family, "f32"))
}

/// How an operation's cotangent reaches its input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Gradient {
    /// `amin`/`amax`: divide by the ties, then multiply by the equality mask.
    Mask,
    /// `min(dim)`/`max(dim)`: the seed lands on the first winner alone.
    Scatter,
    /// `min()`/`max()`: the seed is shared over equal values (every NaN when the result is
    /// NaN); every other element is exactly +0.
    Share,
}

fn gradient_of(operation: &str) -> Gradient {
    match operation {
        "min_dim" | "max_dim" => Gradient::Scatter,
        "min_all" | "max_all" => Gradient::Share,
        _ => Gradient::Mask,
    }
}

pub(in crate::correctness) fn encode_values(values: &[f64], dtype: &str) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&value| encode_value(value, dtype))
        .collect()
}

fn encode_value(value: f64, dtype: &str) -> Vec<u8> {
    match dtype {
        "f64" => value.to_le_bytes().to_vec(),
        "f32" => (value as f32).to_le_bytes().to_vec(),
        _ => encode(value, dtype == "bf16").to_le_bytes().to_vec(),
    }
}

fn value(bytes: &[u8], dtype: &str) -> f64 {
    match dtype {
        "f64" => f64::from_le_bytes(bytes.try_into().expect("F64 element")),
        "f32" => f64::from(f32::from_le_bytes(bytes.try_into().expect("F32 element"))),
        _ => decode(
            u16::from_le_bytes(bytes.try_into().expect("half element")),
            dtype == "bf16",
        ),
    }
}

fn width(dtype: &str) -> usize {
    match dtype {
        "f64" | "i64" => 8,
        "f32" => 4,
        _ => 2,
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

fn operand(fixture: &Fixture) -> Result<(&FixtureTensor, &StorageBase), ValidationError> {
    let tensor = fixture
        .tensors()
        .first()
        .ok_or_else(|| ValidationError::setup("extrema input missing"))?;
    let base = fixture
        .bases()
        .iter()
        .find(|base| base.id() == tensor.base_id())
        .ok_or_else(|| ValidationError::setup("extrema storage missing"))?;

    Ok((tensor, base))
}

/// The first output only: the value of every single-output operation.
#[cfg(test)]
pub(in crate::correctness) fn expected(
    case: &SeedCase,
) -> Result<(EncodedTensor, Vec<GradSlot>), ValidationError> {
    let (mut outputs, grads) = expected_outputs(case)?;

    Ok((outputs.swap_remove(0), grads))
}

/// Every forward output (values, then the I64 indices of a paired call) and the gradient slots.
pub(in crate::correctness) fn expected_outputs(
    case: &SeedCase,
) -> Result<(Vec<EncodedTensor>, Vec<GradSlot>), ValidationError> {
    let (operation, dtype) = family(&case.family).expect("typed extrema family");
    let (tensor, base) = operand(&case.fixture)?;
    let count = tensor.shape().iter().product();
    let element_width = width(dtype);

    let values: Vec<_> = (0..count)
        .map(|index| {
            let byte = byte_index(tensor, index);
            value(&base.bytes()[byte..byte + element_width], dtype)
        })
        .collect();

    let plan = plan_of(tensor.shape(), &case.attributes);
    let options = if case.attributes.is_empty() {
        ReduceOptions::all()
    } else {
        ReduceOptions::decode(&case.attributes)
            .map_err(|error| ValidationError::setup(error.to_string()))?
    };

    let reduced = |axis: usize| {
        options.dims().is_empty()
            || options.dims().iter().any(|&dim| {
                let rank = tensor.shape().len() as isize;
                (if dim < 0 { dim + rank } else { dim }) as usize == axis
            })
    };

    let shape: Vec<_> = tensor
        .shape()
        .iter()
        .enumerate()
        .filter_map(|(axis, &extent)| {
            if reduced(axis) {
                options.keepdim().then_some(1)
            } else {
                Some(extent as u64)
            }
        })
        .collect();

    let indexed = operation.starts_with("arg");
    let paired = matches!(operation, "min_dim" | "max_dim");
    let minimum = matches!(operation, "min" | "argmin" | "min_dim" | "min_all");
    let rule = gradient_of(operation);
    let (mut output, mut indices) = (Vec::new(), Vec::new());
    let mut gradient = vec![0u8; base.bytes().len()];

    for row in 0..plan.output_count {
        let lane = gather(&values, tensor.shape(), &plan, row);
        let mut winner = 0;

        for index in 1..lane.len() {
            if !lane[winner].is_nan()
                && (lane[index].is_nan()
                    || if minimum {
                        lane[index] < lane[winner]
                    } else {
                        lane[index] > lane[winner]
                    })
            {
                winner = index;
            }
        }

        if indexed {
            output.extend_from_slice(&(winner as i64).to_le_bytes());
        } else {
            output.extend_from_slice(&encode_value(lane[winner], dtype));
        }

        if paired {
            indices.extend_from_slice(&(winner as i64).to_le_bytes());
        }

        if let Some(seed) = &case.seed_wide {
            let scale = value(&encode_value(seed[row], dtype), dtype);
            let divide = |ties: usize| {
                if dtype == "f64" {
                    scale / ties as f64
                } else {
                    f64::from(scale as f32 / ties as f32)
                }
            };

            let selected = lane[winner];
            // A full reduction ties every NaN with a NaN result; elsewhere equality decides.
            let matches = |sample: f64| {
                if rule == Gradient::Share && selected.is_nan() {
                    sample.is_nan()
                } else {
                    sample == selected
                }
            };

            let share = divide(lane.iter().filter(|&&sample| matches(sample)).count());

            for (step, &sample) in lane.iter().enumerate() {
                let result = match rule {
                    Gradient::Mask => share * if sample == selected { 1.0 } else { 0.0 },
                    Gradient::Scatter => {
                        if step == winner {
                            scale
                        } else {
                            0.0
                        }
                    }
                    Gradient::Share => {
                        if matches(sample) {
                            share
                        } else {
                            0.0
                        }
                    }
                };

                let logical = place(tensor.shape(), &plan, row, step);
                let byte = byte_index(tensor, logical);
                gradient[byte..byte + element_width].copy_from_slice(&encode_value(result, dtype));
            }
        }
    }

    let grads = if tensor.leaf_id().is_some() && !indexed {
        vec![GradSlot::Defined(EncodedTensor::new(
            base.shape().iter().map(|&dim| dim as u64).collect(),
            gradient,
        ))]
    } else {
        vec![GradSlot::Unused]
    };
    let mut outputs = vec![EncodedTensor::new(shape.clone(), output)];
    if paired {
        outputs.push(EncodedTensor::new(shape, indices));
    }

    Ok((outputs, grads))
}

pub(in crate::correctness) fn compare(
    actual: &[EncodedTensor],
    expected: &[EncodedTensor],
    dtype: &str,
) -> ComparisonOutcome {
    let dtypes = vec![dtype; actual.len()];

    compare_outputs(actual, expected, &dtypes)
}

/// As [`compare`] with the stored dtype of each output (values, then `i64` indices).
pub(in crate::correctness) fn compare_outputs(
    actual: &[EncodedTensor],
    expected: &[EncodedTensor],
    dtypes: &[&str],
) -> ComparisonOutcome {
    let structure = crate::correctness::compare_structure(actual, expected);
    if structure.status() != CheckStatus::Pass {
        return structure;
    }

    let mismatch = actual
        .iter()
        .zip(expected)
        .zip(dtypes)
        .any(|((actual, expected), &dtype)| {
            actual
                .bytes()
                .chunks_exact(width(dtype))
                .zip(expected.bytes().chunks_exact(width(dtype)))
                .any(|(left, right)| {
                    left != right
                        && (dtype == "i64"
                            || !(value(left, dtype).is_nan() && value(right, dtype).is_nan()))
                })
        });

    ComparisonOutcome {
        status: if mismatch {
            CheckStatus::Fail
        } else {
            CheckStatus::Pass
        },
        reason: mismatch.then(|| "extrema exact value, class, sign or index mismatch".into()),
        metrics: None,
    }
}

pub(in crate::correctness) fn compare_gradients(
    actual: &[GradSlot],
    expected: &[GradSlot],
    dtype: &str,
) -> ComparisonOutcome {
    let mismatch = actual.len() != expected.len()
        || actual
            .iter()
            .zip(expected)
            .any(|(actual, expected)| match (actual, expected) {
                (GradSlot::Unused, GradSlot::Unused) => false,
                (GradSlot::Defined(actual), GradSlot::Defined(expected)) => {
                    compare(
                        std::slice::from_ref(actual),
                        std::slice::from_ref(expected),
                        dtype,
                    )
                    .status()
                        != CheckStatus::Pass
                }
                _ => true,
            });

    ComparisonOutcome {
        status: if mismatch {
            CheckStatus::Fail
        } else {
            CheckStatus::Pass
        },
        reason: mismatch.then(|| "extrema gradient value or slot mismatch".into()),
        metrics: None,
    }
}

#[cfg(test)]
mod tests;
