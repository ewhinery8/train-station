//! Double-double edge sums and dtype-scaled contraction bounds, independent of CPU packs.
use super::dtypes::{decode, width};
use crate::correctness::SeedCase;
use crate::correctness::oracle::{OracleValues, convolution_gradients, evaluate_forward_f64};
use crate::worker::{EncodedTensor, GradSlot};
use crate::{FixtureTensor, StorageBase, ValidationError};

mod native_staging;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(super) use tests::patterns as large_k_patterns;

pub(super) fn logical(base: &StorageBase, tensor: &FixtureTensor) -> Vec<f64> {
    let storage = decode(base.dtype(), base.bytes());
    (0..tensor.shape().iter().product())
        .map(|mut index| {
            let mut offset = tensor.byte_offset() as isize;
            for axis in (0..tensor.shape().len()).rev() {
                offset += (index % tensor.shape()[axis]) as isize * tensor.byte_strides()[axis];
                index /= tensor.shape()[axis];
            }
            storage[offset as usize / width(base.dtype())]
        })
        .collect()
}

pub(super) struct Targets {
    pub output: OracleValues,
    pub gradients: Vec<OracleValues>,
    pub output_shape: Vec<u64>,
}

pub(super) fn targets(case: &SeedCase) -> Result<Targets, ValidationError> {
    let inputs: Vec<_> = case
        .fixture
        .tensors()
        .iter()
        .map(|tensor| {
            let base = case
                .fixture
                .bases()
                .iter()
                .find(|base| base.id() == tensor.base_id())
                .expect("fixture base");
            logical(base, tensor)
        })
        .collect();

    let shapes: Vec<_> = case
        .fixture
        .tensors()
        .iter()
        .map(|tensor| tensor.shape().to_vec())
        .collect();

    let mut output = evaluate_forward_f64(&case.family, &inputs, &shapes, &case.attributes)
        .ok_or_else(|| ValidationError::setup("typed convolution forward oracle geometry"))?;
    if case.scenario.ends_with("_point_special") {
        // This fixture is exactly x * 1 + 0: a general contraction bound must
        // not excuse flushing a representable subnormal to zero.
        output.exactness = "typed-convolution-exact-storage";
    }

    let dtype = crate::correctness::conv::dtype(case);
    let seed = if dtype == "f64" {
        case.seed_wide.clone().unwrap_or_default()
    } else {
        let values: Vec<_> = case
            .seed
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(|&value| f64::from(value))
            .collect();
        decode(dtype, &super::dtypes::encode(dtype, &values))
    };

    let gradients = if case.derivative_order == 0 {
        Vec::new()
    } else {
        convolution_gradients(&case.family, &inputs, &shapes, &case.attributes, &seed)
            .ok_or_else(|| ValidationError::setup("typed convolution adjoint oracle geometry"))?
    };

    // Shape is checked independently of the candidate's result bytes.
    let words = crate::contract::ConvWords::decode(&case.attributes)?.0;
    let dimensions = shapes[1].len() - 2;
    let mut output_shape = shapes[0].clone();
    let channel = output_shape.len() - dimensions - 1;
    output_shape[channel] = if shapes[0][channel] == 0 {
        0
    } else {
        shapes[1][0]
    };

    for axis in 0..dimensions {
        let index = channel + 1 + axis;
        let extent = (shapes[1][2 + axis] - 1) * words[4 + axis] as usize + 1;
        output_shape[index] = if words[7] == 1 {
            output_shape[index]
        } else {
            let pad = if words[7] == 2 {
                0
            } else {
                words[2 + axis] as usize
            };
            (output_shape[index] + 2 * pad - extent) / words[axis] as usize + 1
        };
    }

    Ok(Targets {
        output,
        gradients,
        output_shape: output_shape
            .into_iter()
            .map(|extent| extent as u64)
            .collect(),
    })
}

/// The error budget includes accumulation, oracle enclosure, gradual underflow,
/// and one final storage rounding. It is fixed before observing either worker.
pub(super) fn accepts(dtype: &str, actual: &EncodedTensor, target: &OracleValues) -> bool {
    let bytes = width(dtype);
    if actual.bytes().len() != target.values.len() * bytes {
        return false;
    }

    let observed = decode(dtype, actual.bytes());
    let unit = if dtype == "f64" {
        f64::EPSILON / 2.0
    } else {
        f64::from(f32::EPSILON) / 2.0
    };

    let (rounding, minimum) = match dtype {
        "f64" => (0.0, f64::from_bits(1)),
        "f16" => (2f64.powi(-11), 2f64.powi(-24)),
        _ => (2f64.powi(-8), 2f64.powi(-133)),
    };

    observed.iter().enumerate().all(|(index, &value)| {
        let expected = target.values[index];
        if expected.is_nan() {
            return value.is_nan();
        }
        if expected.is_infinite() {
            return value == expected;
        }
        if !value.is_finite() {
            // Finite mathematical values may round to a storage infinity.
            let limit = if dtype == "f16" {
                65520.0
            } else if dtype == "bf16" {
                f64::from(f32::from_bits(0x7f7f8000))
            } else {
                f64::MAX
            };
            return dtype != "f64"
                && expected.abs() >= limit
                && value == f64::INFINITY.copysign(expected);
        }
        if target.exactness == "typed-convolution-exact-storage" {
            return value == expected;
        }

        let depth = target.depths[index] as f64;
        let product = depth * unit;
        if product >= 1.0 {
            return false;
        }

        let arithmetic = product / (1.0 - product) * target.abs_sums[index];
        let accumulator_minimum = if dtype == "f64" {
            minimum
        } else {
            f64::from(f32::from_bits(1))
        };
        let underflow =
            depth * 0.5 * accumulator_minimum + if dtype == "f64" { 0.0 } else { minimum * 0.5 };
        let bound = arithmetic
            + target.uncertainty[index]
            + rounding * (expected.abs() + arithmetic)
            + underflow;

        (value - expected).abs() <= bound
    })
}

fn scatter(case: &SeedCase, ordinal: usize, target: &OracleValues) -> OracleValues {
    let tensor = &case.fixture.tensors()[ordinal];
    let base = case
        .fixture
        .bases()
        .iter()
        .find(|base| base.id() == tensor.base_id())
        .expect("fixture base");
    let len = base.bytes().len() / width(base.dtype());

    let mut result = OracleValues {
        values: vec![0.0; len],
        abs_sums: vec![0.0; len],
        depths: vec![0; len],
        uncertainty: vec![0.0; len],
        exactness: target.exactness,
        signed_zeros: target.signed_zeros,
        bool_bytes: None,
    };

    for mut index in 0..target.values.len() {
        let source = index;
        let mut offset = tensor.byte_offset() as isize;
        for axis in (0..tensor.shape().len()).rev() {
            offset += (index % tensor.shape()[axis]) as isize * tensor.byte_strides()[axis];
            index /= tensor.shape()[axis];
        }

        let dest = offset as usize / width(base.dtype());
        result.values[dest] = target.values[source];
        result.abs_sums[dest] = target.abs_sums[source];
        result.depths[dest] = target.depths[source];
        result.uncertainty[dest] = target.uncertainty[source];
    }

    result
}

pub(super) fn gradients_accept(case: &SeedCase, gradients: &[GradSlot], targets: &Targets) -> bool {
    gradients.len() == case.fixture.tensors().len()
        && gradients.iter().enumerate().all(|(ordinal, slot)| {
            let tensor = &case.fixture.tensors()[ordinal];
            match (tensor.leaf_id(), slot) {
                (None, GradSlot::Unused) => true,
                (Some(_), GradSlot::Defined(actual)) => {
                    let target = scatter(case, ordinal, &targets.gradients[ordinal]);
                    let base = case
                        .fixture
                        .bases()
                        .iter()
                        .find(|base| base.id() == tensor.base_id())
                        .expect("fixture base");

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

/// Actual same-logical-operand native input-adjoint path conflicts only.
pub(in crate::correctness) fn native_layout_divergence(case: &SeedCase) -> bool {
    native_staging::interpretation(case) == Some(native_staging::Interpretation::LayoutDivergence)
}

/// Every source-bound native interpretation, including stable expected-result corrections.
pub(in crate::correctness) fn native_expected_normalization(case: &SeedCase) -> bool {
    native_staging::interpretation(case).is_some()
}

pub(super) fn native_gradients_accept(
    case: &SeedCase,
    gradients: &[GradSlot],
    targets: &Targets,
) -> bool {
    native_staging::accepts(case, gradients, targets)
}

#[cfg(test)]
pub(super) fn native_forms(case: &SeedCase, ordinal: usize) -> Option<[Vec<f64>; 2]> {
    native_staging::test_forms(case, ordinal)
}
