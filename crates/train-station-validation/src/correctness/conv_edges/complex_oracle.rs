//! Independent real-coordinate contractions and RMS derivatives; never calls a core kernel.
use super::complex_cases::{decode, encode, width};
use crate::contract::{ConvWords, NormalizationWords};
use crate::correctness::SeedCase;
use crate::correctness::oracle::{
    DoubleDouble, OracleValues, SignedZeroRule, convolution_gradients, evaluate_forward_f64,
};
use crate::worker::{EncodedTensor, GradSlot};
use crate::{FixtureTensor, StorageBase, ValidationError, ViewRecipe};

type Pair = (f64, f64);

pub(super) struct Targets {
    pub shape: Vec<u64>,
    pub output: OracleValues,
    pub gradients: Vec<OracleValues>,
}

fn product(left: Pair, right: Pair) -> Pair {
    (
        left.0 * right.0 - left.1 * right.1,
        left.0 * right.1 + left.1 * right.0,
    )
}
fn conjugate(value: Pair) -> Pair {
    (value.0, -value.1)
}
fn subtract(left: Pair, right: Pair) -> Pair {
    (left.0 - right.0, left.1 - right.1)
}
fn scale(value: Pair, divisor: f64) -> Pair {
    (value.0 / divisor, value.1 / divisor)
}

pub(super) fn logical(base: &StorageBase, tensor: &FixtureTensor) -> Vec<Pair> {
    let values = decode(base.dtype(), base.bytes());
    (0..tensor.shape().iter().product())
        .map(|mut index| {
            let mut offset = tensor.byte_offset() as isize;
            for axis in (0..tensor.shape().len()).rev() {
                offset += (index % tensor.shape()[axis]) as isize * tensor.byte_strides()[axis];
                index /= tensor.shape()[axis];
            }
            let element = offset as usize / width(base.dtype()) * 2;
            (values[element], values[element + 1])
        })
        .collect()
}

pub(super) fn targets(case: &SeedCase) -> Result<Targets, ValidationError> {
    let inputs: Vec<Vec<Pair>> = case
        .fixture
        .tensors()
        .iter()
        .map(|tensor| {
            logical(
                case.fixture
                    .bases()
                    .iter()
                    .find(|base| base.id() == tensor.base_id())
                    .expect("fixture base"),
                tensor,
            )
        })
        .collect();

    let shapes: Vec<_> = case
        .fixture
        .tensors()
        .iter()
        .map(|tensor| tensor.shape().to_vec())
        .collect();

    // The seed is rounded at its actual storage boundary before evaluating any derivative.
    let dtype = case.fixture.bases()[0].dtype();
    let seed_values = decode(
        dtype,
        &encode(dtype, case.seed_wide.as_deref().unwrap_or_default()),
    );
    let seed: Vec<_> = seed_values
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| (pair[0], pair[1]))
        .collect();

    if case.family == "rms_norm" {
        return rms(case, &inputs, &seed);
    }

    convolution(
        case,
        &Inputs {
            values: inputs,
            shapes,
        },
        &seed,
    )
}

#[derive(Debug)]
struct Inputs {
    values: Vec<Vec<Pair>>,
    shapes: Vec<Vec<usize>>,
}

fn convolution(case: &SeedCase, data: &Inputs, seed: &[Pair]) -> Result<Targets, ValidationError> {
    let inputs = &data.values;
    let shapes = &data.shapes;

    let projected = |input_imaginary: bool, weight_imaginary: bool, bias: Option<bool>| {
        inputs
            .iter()
            .enumerate()
            .map(|(ordinal, values)| {
                values
                    .iter()
                    .map(|&(real, imaginary)| match ordinal {
                        0 => {
                            if input_imaginary {
                                imaginary
                            } else {
                                real
                            }
                        }
                        1 => {
                            if weight_imaginary {
                                imaginary
                            } else {
                                real
                            }
                        }
                        _ => bias.map_or(0.0, |imag| if imag { imaginary } else { real }),
                    })
                    .collect()
            })
            .collect::<Vec<Vec<f64>>>()
    };

    let real = projected(false, false, Some(false));
    let imaginary = projected(true, true, None);
    let cross_left = projected(false, true, Some(true));
    let cross_right = projected(true, false, None);

    let forward = |inputs: &[Vec<f64>]| {
        evaluate_forward_f64(&case.family, inputs, shapes, &case.attributes)
            .ok_or_else(|| ValidationError::setup("complex convolution oracle geometry"))
    };

    let real_output = combine(&forward(&real)?, &forward(&imaginary)?, -1.0);
    let imaginary_output = combine(&forward(&cross_left)?, &forward(&cross_right)?, 1.0);
    let mut output = interleave(&real_output, &imaginary_output);

    if case.scenario.ends_with("_padded_inf_weight") {
        // Native reconstruction multiplies the nonfinite imaginary chain by i;
        // its zero real factor propagates NaN into both components.
        output.values.fill(f64::NAN);
    }

    let mut gradients = Vec::new();
    if case.derivative_order != 0 {
        let seed_real: Vec<_> = seed.iter().map(|value| value.0).collect();
        let seed_imaginary: Vec<_> = seed.iter().map(|value| value.1).collect();

        let gradient = |inputs: &[Vec<f64>], seed: &[f64]| {
            convolution_gradients(&case.family, inputs, shapes, &case.attributes, seed)
                .ok_or_else(|| ValidationError::setup("complex convolution adjoint geometry"))
        };
        let rr = gradient(&real, &seed_real)?;
        let ii = gradient(&imaginary, &seed_imaginary)?;
        let ri = gradient(&real, &seed_imaginary)?;
        let ir = gradient(&imaginary, &seed_real)?;

        for ordinal in 0..inputs.len() {
            gradients.push(if ordinal == 2 {
                interleave(&rr[ordinal], &ii[ordinal])
            } else {
                interleave(
                    &combine(&rr[ordinal], &ii[ordinal], 1.0),
                    &combine(&ri[ordinal], &ir[ordinal], -1.0),
                )
            });
        }
    }

    Ok(Targets {
        shape: convolution_shape(case, shapes)?,
        output,
        gradients,
    })
}

fn combine(left: &OracleValues, right: &OracleValues, sign: f64) -> OracleValues {
    let mut output = left.clone();

    for index in 0..output.values.len() {
        output.values[index] = DoubleDouble::from_f64(left.values[index])
            .add_f64(sign * right.values[index])
            .value();
        output.abs_sums[index] = left.abs_sums[index] + right.abs_sums[index];

        // Covers the native three-convolution decomposition, operand additions and reconstruction,
        // as well as the candidate's two component FMA chains. Fixed before observing either result.
        output.depths[index] = 8 * (left.depths[index].max(right.depths[index]) + 4);
        output.uncertainty[index] = left.uncertainty[index]
            + right.uncertainty[index]
            + 4.0 * f64::EPSILON * output.abs_sums[index];
    }

    output
}

fn interleave(real: &OracleValues, imaginary: &OracleValues) -> OracleValues {
    let mut output = real.clone();
    output.values = real
        .values
        .iter()
        .zip(&imaginary.values)
        .flat_map(|(&real, &imaginary)| [real, imaginary])
        .collect();
    output.abs_sums = real
        .abs_sums
        .iter()
        .zip(&imaginary.abs_sums)
        .flat_map(|(&real, &imaginary)| [real + imaginary; 2])
        .collect();
    output.depths = real
        .depths
        .iter()
        .zip(&imaginary.depths)
        .flat_map(|(&real, &imaginary)| [real.max(imaginary); 2])
        .collect();
    output.uncertainty = real
        .uncertainty
        .iter()
        .zip(&imaginary.uncertainty)
        .flat_map(|(&real, &imaginary)| [real + imaginary; 2])
        .collect();

    output
}

fn convolution_shape(case: &SeedCase, shapes: &[Vec<usize>]) -> Result<Vec<u64>, ValidationError> {
    let words = ConvWords::decode(&case.attributes)?.0;
    let dimensions = shapes[1].len() - 2;
    let mut shape = shapes[0].clone();
    let channel = shape.len() - dimensions - 1;
    shape[channel] = if shape[channel] == 0 { 0 } else { shapes[1][0] };

    for axis in 0..dimensions {
        let index = channel + 1 + axis;
        let extent = (shapes[1][2 + axis] - 1) * words[4 + axis] as usize + 1;

        if words[7] != 1 {
            let padding = if words[7] == 2 {
                0
            } else {
                words[2 + axis] as usize
            };
            shape[index] = (shape[index] + 2 * padding - extent) / words[axis] as usize + 1;
        }
    }

    Ok(shape.into_iter().map(|extent| extent as u64).collect())
}

fn values(values: &[Pair], scale: f64, depth: usize) -> OracleValues {
    let values: Vec<_> = values
        .iter()
        .flat_map(|&(real, imaginary)| [real, imaginary])
        .collect();
    let magnitudes: Vec<_> = values.iter().map(|value| value.abs() + scale).collect();

    OracleValues {
        uncertainty: magnitudes
            .iter()
            .map(|value| 32.0 * f64::EPSILON * value)
            .collect(),
        depths: vec![depth as u64; values.len()],
        abs_sums: magnitudes,
        values,
        exactness: "independent-complex-rms-real-coordinates",
        signed_zeros: SignedZeroRule::Ignore,
        bool_bytes: None,
    }
}

fn inverse_root(value: Pair) -> Pair {
    let magnitude = value.0.hypot(value.1);
    let root = if value.0 >= 0.0 {
        let real = (0.5 * (magnitude + value.0)).sqrt();
        (real, value.1 / (2.0 * real))
    } else {
        let imaginary = (0.5 * (magnitude - value.0)).sqrt();
        (
            value.1.abs() / (2.0 * imaginary),
            imaginary.copysign(value.1),
        )
    };

    let denominator = root.0 * root.0 + root.1 * root.1;
    (root.0 / denominator, -root.1 / denominator)
}

fn sum(values: impl Iterator<Item = Pair>) -> Pair {
    let (real, imaginary) = values.fold(
        (DoubleDouble::zero(), DoubleDouble::zero()),
        |(real, imaginary), value| (real.add_f64(value.0), imaginary.add_f64(value.1)),
    );
    (real.value(), imaginary.value())
}

fn rms(case: &SeedCase, inputs: &[Vec<Pair>], seed: &[Pair]) -> Result<Targets, ValidationError> {
    let shape = case.fixture.tensors()[0].shape();
    let words = NormalizationWords::decode(&case.attributes)?.0;
    let extent: usize = shape[shape.len() - words[0] as usize..].iter().product();
    let rows = if inputs[0].is_empty() {
        0
    } else {
        inputs[0].len() / extent
    };

    let mut output = Vec::new();
    let mut input_gradient = Vec::new();
    let mut weight_terms = vec![Vec::new(); if inputs.len() == 2 { extent } else { 0 }];
    let mut magnitude: f64 = 0.0;

    for row in 0..rows {
        let input = &inputs[0][row * extent..(row + 1) * extent];

        let (real, imaginary) = input.iter().fold(
            (DoubleDouble::zero(), DoubleDouble::zero()),
            |(real, imaginary), &(x, y)| {
                (
                    real.add_product(x, x).add_product(-y, y),
                    imaginary.add_product(2.0 * x, y),
                )
            },
        );

        let inverse = inverse_root((
            real.value() / extent as f64 + f64::from_bits(words[2]),
            imaginary.value() / extent as f64,
        ));
        let normalized: Vec<_> = input.iter().map(|&value| product(value, inverse)).collect();

        output.extend(normalized.iter().enumerate().map(|(index, &value)| {
            if inputs.len() == 2 {
                product(value, inputs[1][index])
            } else {
                value
            }
        }));

        magnitude = magnitude.max(inverse.0.abs() + inverse.1.abs());
        if case.derivative_order == 0 {
            continue;
        }

        let weighted: Vec<_> = (0..extent)
            .map(|index| {
                let gradient = seed[row * extent + index];
                if inputs.len() == 2 {
                    product(gradient, conjugate(inputs[1][index]))
                } else {
                    gradient
                }
            })
            .collect();

        let dot = sum(input
            .iter()
            .zip(&weighted)
            .map(|(&value, &gradient)| product(conjugate(value), gradient)));

        let inverse = conjugate(inverse);
        let correction = scale(
            product(dot, product(product(inverse, inverse), inverse)),
            extent as f64,
        );

        input_gradient.extend(input.iter().zip(&weighted).map(|(&value, &gradient)| {
            subtract(
                product(gradient, inverse),
                product(conjugate(value), correction),
            )
        }));

        for (index, terms) in weight_terms.iter_mut().enumerate() {
            terms.push(product(
                seed[row * extent + index],
                conjugate(normalized[index]),
            ));
        }
    }

    let mut gradients = Vec::new();
    if case.derivative_order != 0 {
        gradients.push(values(&input_gradient, magnitude, 64 * (extent + 1)));
        if inputs.len() == 2 {
            let gradient: Vec<_> = weight_terms
                .into_iter()
                .map(|terms| sum(terms.into_iter()))
                .collect();
            gradients.push(values(&gradient, magnitude, 64 * (rows + extent + 1)));
        }
    }

    Ok(Targets {
        shape: shape.iter().map(|&extent| extent as u64).collect(),
        output: values(&output, magnitude, 64 * (extent + 1)),
        gradients,
    })
}

pub(super) fn accepts(dtype: &str, actual: &EncodedTensor, expected: &OracleValues) -> bool {
    if actual.bytes().len() != expected.values.len() * width(dtype) / 2 {
        return false;
    }

    let actual = decode(dtype, actual.bytes());
    let unit = if dtype == "c64" {
        f64::from(f32::EPSILON) / 2.0
    } else {
        f64::EPSILON / 2.0
    };
    let minimum = if dtype == "c64" {
        f64::from(f32::from_bits(1))
    } else {
        f64::from_bits(1)
    };

    actual.iter().enumerate().all(|(index, &value)| {
        let target = expected.values[index];
        if target.is_nan() {
            return value.is_nan();
        }

        if target.is_infinite() {
            return value == target;
        }
        if !value.is_finite() {
            return false;
        }

        let error = expected.depths[index] as f64 * unit;
        error < 1.0
            && (value - target).abs()
                <= error / (1.0 - error) * expected.abs_sums[index]
                    + expected.uncertainty[index]
                    + expected.depths[index] as f64 * minimum
    })
}

pub(super) fn gradients_accept(case: &SeedCase, actual: &[GradSlot], targets: &Targets) -> bool {
    actual.len() == case.fixture.tensors().len()
        && actual.iter().enumerate().all(|(ordinal, slot)| {
            let tensor = &case.fixture.tensors()[ordinal];
            match (tensor.leaf_id(), slot) {
                (None, GradSlot::Unused) => true,
                (Some(_), GradSlot::Defined(actual)) => {
                    let base = case
                        .fixture
                        .bases()
                        .iter()
                        .find(|base| base.id() == tensor.base_id())
                        .expect("fixture base");

                    let source = &targets.gradients[ordinal];

                    let mut target = values(
                        &vec![(0.0, 0.0); base.bytes().len() / width(base.dtype())],
                        0.0,
                        0,
                    );

                    for mut index in 0..source.values.len() / 2 {
                        let source_index = index * 2;
                        let mut offset = tensor.byte_offset() as isize;

                        for axis in (0..tensor.shape().len()).rev() {
                            offset += (index % tensor.shape()[axis]) as isize
                                * tensor.byte_strides()[axis];
                            index /= tensor.shape()[axis];
                        }

                        let dest = offset as usize / width(base.dtype()) * 2;
                        for component in 0..2 {
                            if matches!(tensor.view_recipe(), ViewRecipe::Expand { .. }) {
                                let lane = dest + component;
                                let incoming = source_index + component;
                                let addition_bound = f64::EPSILON
                                    * (target.values[lane].abs() + source.values[incoming].abs());
                                target.values[lane] += source.values[incoming];
                                target.abs_sums[lane] += source.abs_sums[incoming];
                                target.depths[lane] =
                                    target.depths[lane].max(source.depths[incoming]) + 1;
                                target.uncertainty[lane] +=
                                    source.uncertainty[incoming] + addition_bound;
                                continue;
                            }

                            target.values[dest + component] =
                                source.values[source_index + component];
                            target.abs_sums[dest + component] =
                                source.abs_sums[source_index + component];
                            target.depths[dest + component] =
                                source.depths[source_index + component];
                            target.uncertainty[dest + component] =
                                source.uncertainty[source_index + component];
                        }
                    }

                    actual.shape()
                        == base
                            .shape()
                            .iter()
                            .map(|&extent| extent as u64)
                            .collect::<Vec<_>>()
                        && accepts(base.dtype(), actual, &target)
                }
                _ => false,
            }
        })
}
