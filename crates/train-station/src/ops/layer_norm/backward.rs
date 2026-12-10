//! Requested F64/half VJPs. Saves retain the input storage and unrounded statistics;
//! homogeneous half layer-norm adjoints round saved statistics and parameter-row contributions
//! to half. Mixed affine statistics and parameter reductions stay in F32.
//! Layer-norm input derivatives preserve the pinned F32 coefficient chain. Half RMS
//! input VJPs preserve the pinned composite's reverse-operation rounding near cancellation.

use crate::dtype::{Bf16, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE};
use crate::execution::Value;
use crate::gradtrack::{InputGradient, RequestedInputs, RequestedVjp, SavedOrigin, SavedValue};
use crate::ops::layer_norm::storage::{Float, Output, Storage};
use crate::ops::layer_norm::vector::{reduce_mapped, reduce_pair};
use crate::ops::shared::adjoint::schedule::{RowWork, checkout_for, for_rows, publish_checked};
use crate::ops::shared::canonical::CanonicalFloat;
use crate::ops::shared::normalization::{Normalization, NormalizationKind};
use crate::ops::shared::span::ReadSpan;
use crate::{ErrorKind, Tensor, TensorError};

pub(crate) fn requested(
    attributes: &Normalization,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let seed = request.cotangents().first().ok_or_else(|| {
        TensorError::new(ErrorKind::Gradient, "normalization cotangent is missing")
    })?;
    let dtype = seed.dtype().identity();

    if dtype == F32_DTYPE.identity() {
        return crate::ops::shared::normalization::backward::requested(attributes, request);
    }
    if dtype == F64_DTYPE.identity() {
        return run::<f64, f64>(attributes, request);
    }

    // A requested affine operand supplies its dtype even when only its layout is saved.
    let float_affine = request
        .saved(SavedOrigin::input(1))
        .or_else(|| request.saved(SavedOrigin::input(2)))
        .is_some_and(|affine| affine.dtype() == F32_DTYPE.identity());
    if float_affine && !attributes.weight {
        let prefix = &seed.shape()[..seed.rank() - attributes.shape.as_slice().len()];
        if !prefix.contains(&0) {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "mixed CPU layer_norm backward requires F32 weight when bias is F32",
            ));
        }
    }

    if dtype == F16_DTYPE.identity() {
        if float_affine {
            run::<F16, f32>(attributes, request)
        } else {
            run::<F16, F16>(attributes, request)
        }
    } else if float_affine {
        run::<Bf16, f32>(attributes, request)
    } else {
        run::<Bf16, Bf16>(attributes, request)
    }
}

pub(crate) fn legacy(
    attributes: &Normalization,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    if cotangents
        .first()
        .is_some_and(|seed| seed.dtype().identity() == F32_DTYPE.identity())
    {
        return crate::ops::shared::normalization::backward::legacy(attributes, saved, cotangents);
    }

    let ordinals = [0, 1, 2];
    let count = 1 + usize::from(attributes.weight) + usize::from(attributes.bias);
    let request = RequestedVjp::new(
        RequestedInputs::from_ordinals(&ordinals[..count]),
        saved,
        cotangents,
    );

    Ok(requested(attributes, request)?
        .into_iter()
        .map(|gradient| gradient.gradient)
        .collect())
}

#[derive(Clone, Copy)]
struct Inputs<'a, E: Storage, A: Storage<Float = E::Float>> {
    seed: ReadSpan<'a, E>,
    input: Option<ReadSpan<'a, E>>,
    weight: Option<ReadSpan<'a, A>>,
    statistics: Option<ReadSpan<'a, f64>>,
    features: crate::CpuFeatures,
}

impl<E: Storage, A: Storage<Float = E::Float>> Inputs<'_, E, A> {
    #[inline]
    fn statistics(self, row: usize) -> (E::Float, E::Float) {
        let statistics = self.statistics.expect("normalized demand saved statistics");
        (
            E::Float::from_f64(statistics.get(2 * row)),
            E::Float::from_f64(statistics.get(2 * row + 1)),
        )
    }
}

fn run<E: Storage, A: Storage<Float = E::Float>>(
    attributes: &Normalization,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let seed = &request.cotangents()[0];
    let normalized =
        request.demand().contains(0) || (attributes.weight && request.demand().contains(1));

    let find = |origin| {
        request
            .saved(origin)
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "normalization save is missing"))?
            .tensor()
    };
    let input = normalized
        .then(|| find(SavedOrigin::input(0)))
        .transpose()?;
    let weight = (attributes.weight && request.demand().contains(0))
        .then(|| find(SavedOrigin::input(1)))
        .transpose()?;
    let statistics = normalized
        .then(|| find(SavedOrigin::output(1)))
        .transpose()?;

    let seed_lease = Value::realize(seed.value())?;
    let input_lease = input
        .as_ref()
        .map(|tensor| Value::realize(tensor.value()))
        .transpose()?;
    let weight_lease = weight
        .as_ref()
        .map(|tensor| Value::realize(tensor.value()))
        .transpose()?;
    let statistics_lease = statistics
        .as_ref()
        .map(|tensor| Value::realize(tensor.value()))
        .transpose()?;

    let inputs = Inputs::<E, A> {
        seed: ReadSpan::new(seed_lease.as_ptr(), seed.layout()),
        input: input
            .as_ref()
            .zip(input_lease.as_ref())
            .map(|(tensor, lease)| ReadSpan::new(lease.as_ptr(), tensor.layout())),
        weight: weight
            .as_ref()
            .zip(weight_lease.as_ref())
            .map(|(tensor, lease)| ReadSpan::new(lease.as_ptr(), tensor.layout())),
        statistics: statistics
            .as_ref()
            .zip(statistics_lease.as_ref())
            .map(|(tensor, lease)| ReadSpan::new(lease.as_ptr(), tensor.layout())),
        features: seed.value().runtime().cpu_features(),
    };

    write_gradients(attributes, request, inputs)
}

fn write_gradients<E: Storage, A: Storage<Float = E::Float>>(
    attributes: &Normalization,
    request: RequestedVjp<'_>,
    inputs: Inputs<'_, E, A>,
) -> Result<Vec<InputGradient>, TensorError> {
    let seed = &request.cotangents()[0];
    let runtime = seed.value().runtime();

    let rows = if seed.numel() == 0 {
        0
    } else {
        seed.numel() / attributes.extent
    };

    let mut gradients = Vec::with_capacity(request.demand().len());
    for ordinal in request.demand().ordinals() {
        let shape = if ordinal == 0 {
            seed.shape()
        } else {
            attributes.shape.as_slice()
        };

        let mut checked = if ordinal == 0 || size_of::<A>() == size_of::<E>() {
            checkout_for::<E>(runtime, shape, seed.value().dtype())?
        } else {
            let dtype = runtime
                .catalog()
                .lookup_dtype(A::descriptor().identity())
                .expect("affine dtype was registered by the forward runtime");
            checkout_for::<A>(runtime, shape, dtype)?
        };
        let output = Output(checked.allocation.as_mut_ptr());

        for_rows(
            RowWork {
                runtime,
                jobs: if ordinal == 0 {
                    rows
                } else {
                    attributes.extent
                },
                elements: seed.numel(),
                bytes: (seed.numel() as u64)
                    .saturating_mul((4 * size_of::<E>() + 2 * size_of::<A>()) as u64),
                flops_per_element: 16,
                kernel_name: "normalization_vjp_cpu_typed",
            },
            |job| {
                if ordinal == 0 {
                    input_row(attributes, inputs, (job, output));
                } else if attributes.kind == NormalizationKind::Layer && size_of::<A>() == 2 {
                    let total = reduce_mapped(inputs.features, rows, |row| {
                        let flat = row * attributes.extent + job;
                        let seed = inputs.seed.get(flat).expand();
                        let value = if attributes.weight && ordinal == 1 {
                            let (mean, inverse) = inputs.statistics(row);
                            let mean = E::compress(mean).expand();
                            let inverse = E::compress(inverse).expand();
                            let input = inputs
                                .input
                                .expect("weight demand saved input")
                                .get(flat)
                                .expand();
                            let shift = (E::Float::from_f64(-1.0) * inverse) * mean;
                            seed * (inverse * input + shift)
                        } else {
                            seed
                        };
                        E::compress(value).expand()
                    });

                    output.store::<A>(job, total);
                } else {
                    let total = reduce_mapped(inputs.features, rows, |row| {
                        let flat = row * attributes.extent + job;
                        let seed = inputs.seed.get(flat).expand();
                        if attributes.weight && ordinal == 1 {
                            let (mean, inverse) = inputs.statistics(row);
                            let value = inputs
                                .input
                                .expect("weight demand saved input")
                                .get(flat)
                                .expand();
                            seed * ((value - mean) * inverse)
                        } else {
                            seed
                        }
                    });

                    output.store::<A>(job, total);
                }
            },
        )?;

        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient: publish_checked(runtime, checked),
        });
    }

    Ok(gradients)
}

fn input_row<E: Storage, A: Storage<Float = E::Float>>(
    attributes: &Normalization,
    inputs: Inputs<'_, E, A>,
    (row, output): (usize, Output),
) {
    if attributes.kind == NormalizationKind::Layer && size_of::<E>() == 2 {
        layer_half_row(attributes, inputs, (row, output));
        return;
    }

    let extent = attributes.extent;
    let count = E::Float::from_f64(extent as f64);
    let (mean, inverse) = inputs.statistics(row);
    let source = inputs.input.expect("input demand saved input");
    let one = E::Float::from_f64(1.0);

    let weighted = |index| {
        inputs.seed.get(row * extent + index).expand()
            * inputs
                .weight
                .map(|weight| weight.get(index).expand())
                .unwrap_or(one)
    };
    let unit = |index| (source.get(row * extent + index).expand() - mean) * inverse;

    if attributes.kind == NormalizationKind::Rms && size_of::<E>() == 2 {
        let total = reduce_mapped(inputs.features, extent, |index| {
            weighted(index) * source.get(row * extent + index).expand()
        });

        let inverse_cube = (inverse * inverse) * inverse;
        let correction = (E::Float::from_f64(-0.5) * total * inverse_cube) / count;
        let two = E::Float::from_f64(2.0);

        for index in 0..extent {
            let input = source.get(row * extent + index).expand();
            let value = weighted(index) * inverse + correction * (two * input);
            output.store::<E>(row * extent + index, value);
        }

        return;
    }

    let (total_seed, total_product) = reduce_pair(inputs.features, extent, |index| {
        let seed = weighted(index);
        (seed, seed * unit(index))
    });

    let average = if attributes.kind == NormalizationKind::Layer {
        total_seed / count
    } else {
        E::Float::ZERO
    };
    let average_product = total_product / count;

    for index in 0..extent {
        let value = (weighted(index) - average - unit(index) * average_product) * inverse;
        output.store::<E>(row * extent + index, value);
    }
}

fn layer_half_row<E: Storage, A: Storage<Float = E::Float>>(
    attributes: &Normalization,
    inputs: Inputs<'_, E, A>,
    (row, output): (usize, Output),
) {
    let extent = attributes.extent;
    let source = inputs.input.expect("input demand saved input");
    let (mean, inverse) = inputs.statistics(row);
    let mean = A::compress(mean).expand();
    let inverse = A::compress(inverse).expand();
    let one = E::Float::from_f64(1.0);
    let negative = E::Float::from_f64(-1.0);
    let scale = one / E::Float::from_f64(extent as f64);

    let weight = |index| {
        inputs
            .weight
            .map(|weight| weight.get(index).expand())
            .unwrap_or(one)
    };

    let (product, total) = reduce_pair(inputs.features, extent, |index| {
        let flat = row * extent + index;
        let seed = inputs.seed.get(flat).expand();
        let input = source.get(flat).expand();
        let weight = weight(index);
        let weighted = seed * weight;
        let product = if size_of::<A>() == size_of::<E>() {
            seed * input * weight
        } else {
            input * weighted
        };
        (product, weighted)
    });

    let correction = ((((total * mean - product) * inverse) * inverse) * inverse) * scale;
    let constant = (negative * correction) * mean - (total * inverse) * scale;

    for index in 0..extent {
        let flat = row * extent + index;
        let seed = inputs.seed.get(flat).expand();
        let value =
            ((inverse * seed) * weight(index) + correction * source.get(flat).expand()) + constant;
        output.store::<E>(flat, value);
    }
}
