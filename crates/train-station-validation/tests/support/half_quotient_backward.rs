//! Frozen finite rounded-division backward fixtures and build-specific expectations.
//! No clock or process is executed here. Current and historical candidates stay detached.

use train_station_validation::worker::{
    CaseRequest, EncodedTensor, RunKind, TimingScope, TimingTicket,
};
use train_station_validation::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe,
};

use super::{
    Extent, Operand, Pattern, Spec, decode, descriptor, encode, half_expectation, is_float,
    ticket_shape,
};

#[cfg(test)]
#[path = "half_quotient_backward_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "half_quotient_backward_fault_tests.rs"]
mod fault_tests;

/// The derivative/promotion capability of one identified endpoint.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum BackwardBuild {
    Detached,
    PreSwitch,
    Corrected,
    Native,
}

/// A completed publication or the exact detached refusal, never a matched sample.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum BackwardOutcome {
    Refused,
    Published { bytes: u64 },
}

/// The current backward error, including its transactional state promise.
pub(super) fn detached_refusal(error: &train_station_validation::ValidationError) -> bool {
    error.kind() == train_station_validation::ValidationErrorKind::Operation
        && error.operation_kind() == Some(train_station::ErrorKind::Gradient)
        && error.message() == "backward requires a tracked tensor"
        && error.mutation_atomic()
}

/// The immutable output, ones seed and requested input-shaped positive-zero cotangents.
#[derive(Clone, Debug)]
pub(super) struct Backward {
    pub(super) request: CaseRequest,
    pub(super) seeded: CaseRequest,
    pub(super) output_dtype: String,
    pub(super) output: EncodedTensor,
    /// Effective ones after the timing engine casts its F32 seed to the output dtype.
    pub(super) seed: EncodedTensor,
    pub(super) gradients: [Option<EncodedTensor>; 2],
    pub(super) operand_dtypes: [String; 2],
    pub(super) historical: Option<EncodedTensor>,
    published_bytes: u64,
}

impl Backward {
    /// Completed output and requested-gradient bytes, cached when the row is constructed.
    #[inline]
    pub(super) const fn published_bytes(&self) -> u64 {
        self.published_bytes
    }

    /// Historical promotion affects the forward output but never supplies a backward sample.
    #[inline]
    pub(super) fn forward(&self, build: BackwardBuild) -> (&str, &EncodedTensor) {
        if let (BackwardBuild::PreSwitch, Some(output)) = (build, &self.historical) {
            ("f32", output)
        } else {
            (&self.output_dtype, &self.output)
        }
    }

    #[inline]
    pub(super) const fn outcome(&self, build: BackwardBuild) -> BackwardOutcome {
        match build {
            BackwardBuild::Detached | BackwardBuild::PreSwitch => BackwardOutcome::Refused,
            BackwardBuild::Corrected | BackwardBuild::Native => BackwardOutcome::Published {
                bytes: self.published_bytes,
            },
        }
    }
}

/// Nonzero value panel, separate from every existing forward byte. Integral zeros after
/// conversion become one; Bool is true even in the dividend role.
fn operand(spec: &Spec, role: usize, count: usize) -> (Vec<u8>, Vec<f64>) {
    let operand = spec.operands[role];
    let elements = operand.shape(count).iter().product();
    let mut bytes = Vec::new();
    let mut values = Vec::new();
    for position in 0..elements {
        let index = if operand.extent == Extent::Vector {
            position
        } else {
            super::SCALAR_INDEX[role]
        };
        let value = if operand.dtype == "bool" {
            1.0
        } else if role == 1 && operand.extent != Extent::Vector && is_float(operand.dtype) {
            if spec.pattern == Pattern::Varied {
                0.7
            } else {
                -0.1
            }
        } else {
            super::value(spec.pattern, role, index)
        };
        let encoded = encode(operand.dtype, value);
        let encoded = if decode(operand.dtype, &encoded) == 0.0 {
            encode(
                operand.dtype,
                if is_float(operand.dtype) { 0.25 } else { 1.0 },
            )
        } else {
            encoded
        };
        values.push(decode(operand.dtype, &encoded));
        bytes.extend(encoded);
    }
    (bytes, values)
}

/// Existing half pairing families, both orders and both finite patterns. Every floating
/// tracking subset is emitted later; an integer/Bool slot can never be tracked.
pub(super) fn specs() -> Vec<Spec> {
    let mut pairs = Vec::new();
    for half in ["f16", "bf16"] {
        let vector = Operand::new(half, Extent::Vector);
        for extent in [Extent::Vector, Extent::Single, Extent::RankZero] {
            let other = Operand::new(half, extent);
            pairs.push((half, [vector, other]));
            if extent != Extent::Vector {
                pairs.push((half, [other, vector]));
            }
        }
        let other_half = if half == "f16" { "bf16" } else { "f16" };
        for dtype in [other_half, "f32", "f64", "i32", "bool"] {
            let other = Operand::new(dtype, Extent::RankZero);
            pairs.extend([(half, [vector, other]), (half, [other, vector])]);
        }
        for dtype in ["i32", "bool"] {
            let integral = Operand::new(dtype, Extent::Vector);
            let scalar = Operand::new(half, Extent::RankZero);
            pairs.extend([(half, [integral, scalar]), (half, [scalar, integral])]);
        }
    }
    pairs
        .into_iter()
        .flat_map(|(half, operands)| {
            [Pattern::Varied, Pattern::Mixed].map(|pattern| Spec {
                half,
                operands,
                pattern,
            })
        })
        .collect()
}

fn broadcast(shapes: &[Vec<usize>; 2]) -> Vec<usize> {
    let rank = shapes[0].len().max(shapes[1].len());
    let mut output = vec![1; rank];
    for shape in shapes {
        for (axis, &extent) in shape.iter().enumerate() {
            output[rank - shape.len() + axis] = output[rank - shape.len() + axis].max(extent);
        }
    }
    output
}

/// Complete a generated request's immutable seed/gradient census, without running either endpoint.
fn complete(
    request: CaseRequest,
    (output_dtype, output): (&str, EncodedTensor),
    historical: Option<EncodedTensor>,
) -> Backward {
    let fixture = Fixture::decode(request.fixture()).unwrap();
    let tracking = request.timing().unwrap().tracking();
    let elements = output.shape().iter().product::<u64>() as usize;
    let operand_dtypes = [0, 1].map(|slot| fixture.bases()[slot].dtype().to_owned());
    let gradients = [0, 1].map(|slot| {
        (tracking & (1 << slot) != 0).then(|| {
            let shape = fixture.tensors()[slot].shape();
            EncodedTensor::new(
                shape.iter().map(|&dim| dim as u64).collect(),
                vec![0; shape.iter().product::<usize>() * width(&operand_dtypes[slot])],
            )
        })
    });
    let seed = EncodedTensor::new(
        output.shape().to_vec(),
        (0..elements)
            .flat_map(|_| encode(output_dtype, 1.0))
            .collect(),
    );
    let tensors = fixture
        .tensors()
        .iter()
        .enumerate()
        .map(|(slot, tensor)| {
            FixtureTensor::new(
                tensor.name(),
                TensorLayout {
                    shape: tensor.shape().to_vec(),
                    byte_strides: tensor.byte_strides().to_vec(),
                    byte_offset: 0,
                },
                TensorIdentity {
                    base_id: tensor.base_id().into(),
                    leaf_id: (tracking & (1 << slot) != 0).then(|| format!("leaf{slot}")),
                    view_recipe: ViewRecipe::Identity,
                },
            )
        })
        .collect();
    let seeded = CaseRequest::new(
        format!("{}-seeded", request.case_id()),
        ("div_trunc", "1.0.0"),
        (
            vec![],
            Fixture::new(fixture.bases().to_vec(), tensors)
                .encode()
                .unwrap(),
        ),
    )
    .with_run_kind(RunKind::Vjp)
    .with_seed(if output_dtype == "f64" {
        // The untimed wire decodes eight bytes per element as F64; only half outputs cast
        // the F32 wire form. Preserve the already output-dtyped F64 ones.
        seed.clone()
    } else {
        EncodedTensor::new(
            output.shape().to_vec(),
            (0..elements).flat_map(|_| 1.0f32.to_le_bytes()).collect(),
        )
    });
    let published_bytes = (output.bytes().len()
        + gradients
            .iter()
            .flatten()
            .map(|tensor| tensor.bytes().len())
            .sum::<usize>()) as u64;
    Backward {
        request,
        seeded,
        output_dtype: output_dtype.into(),
        output,
        seed,
        gradients,
        operand_dtypes,
        historical,
        published_bytes,
    }
}

fn width(dtype: &str) -> usize {
    match dtype {
        "f16" | "bf16" => 2,
        "f64" => 8,
        "bool" => 1,
        _ => 4,
    }
}

fn half_row(spec: &Spec, (count, workers, tracking): (usize, u32, u8)) -> Backward {
    let data = [operand(spec, 0, count), operand(spec, 1, count)];
    let values = [data[0].1.clone(), data[1].1.clone()];
    let output = half_expectation(spec.half, &values, spec.rounding());
    let historical = match super::incumbent_expectation(spec, &values) {
        train_station_validation::correctness::half_quotient::Incumbent::Float32(output) => {
            Some(output)
        }
        _ => None,
    };
    let bases = [0, 1]
        .map(|slot| {
            StorageBase::typed(
                if slot == 0 { "left" } else { "right" },
                spec.operands[slot].dtype,
                (spec.operands[slot].shape(count), data[slot].0.clone()),
            )
        })
        .to_vec();
    let fixture = Fixture::new(
        bases,
        vec![
            descriptor("left", spec.operands[0], count),
            descriptor("right", spec.operands[1], count),
        ],
    )
    .encode()
    .unwrap();
    let request = CaseRequest::new(
        format!(
            "div_trunc-bwd-{}-{}-{}-{:?}-n{count}-t{tracking}-w{workers}",
            spec.half,
            spec.operands[0].label(),
            spec.operands[1].label(),
            spec.pattern
        ),
        ("div_trunc", "1.0.0"),
        (vec![], fixture),
    )
    .with_timing(
        TimingTicket::new(TimingScope::ForwardBackward, 128, workers)
            .with_tracking(tracking)
            .with_warmup(8)
            .with_shape(
                ticket_shape(spec.operands[0], count),
                ticket_shape(spec.operands[1], count),
            ),
    );
    complete(request, (spec.half, output), historical)
}

pub(super) fn half_rows() -> Vec<Backward> {
    let mut rows = Vec::new();
    for spec in specs() {
        let allowed = spec
            .operands
            .iter()
            .enumerate()
            .fold(0, |mask, (slot, operand)| {
                mask | (u8::from(is_float(operand.dtype)) << slot)
            });
        for count in [17, 65_537] {
            for tracking in (1..=3).filter(|mask| mask & !allowed == 0) {
                for workers in [1, 4] {
                    rows.push(half_row(&spec, (count, workers, tracking)));
                }
            }
        }
    }
    rows
}

pub(super) fn plain_rows() -> Vec<Backward> {
    train_station_validation::benchmark::div_trunc_backward_literal_requests(128, 8)
        .into_iter()
        .map(|request| {
            let fixture = Fixture::decode(request.fixture()).unwrap();
            let dtype = fixture.bases()[0].dtype();
            let shapes = [0, 1].map(|slot| fixture.tensors()[slot].shape().to_vec());
            let shape = broadcast(&shapes);
            let elements = shape.iter().product();
            let mut bytes = Vec::new();
            for position in 0..elements {
                let mut coordinates = vec![0; shape.len()];
                let mut remaining = position;
                for axis in (0..shape.len()).rev() {
                    coordinates[axis] = remaining % shape[axis];
                    remaining /= shape[axis];
                }
                let values = [0, 1].map(|slot| {
                    let tensor = &fixture.tensors()[slot];
                    let offset: usize = tensor
                        .shape()
                        .iter()
                        .zip(tensor.byte_strides())
                        .enumerate()
                        .map(|(axis, (&extent, &stride))| {
                            if extent == 1 {
                                0
                            } else {
                                coordinates[shape.len() - tensor.shape().len() + axis]
                                    * stride as usize
                            }
                        })
                        .sum();
                    decode(dtype, &fixture.bases()[slot].bytes()[offset..])
                });
                let quotient = if dtype == "f64" {
                    (values[0] / values[1]).trunc()
                } else {
                    f64::from((values[0] as f32 / values[1] as f32).trunc())
                };
                bytes.extend(encode(dtype, quotient));
            }
            let output = EncodedTensor::new(shape.iter().map(|&dim| dim as u64).collect(), bytes);
            let dtype = dtype.to_owned();
            complete(request, (&dtype, output), None)
        })
        .collect()
}
