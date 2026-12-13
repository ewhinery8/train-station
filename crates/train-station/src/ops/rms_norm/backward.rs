//! Native complex saves: input, requested weight, and the complex inverse root.

use super::kernels::complex::{Output, is_complex};
use crate::TensorError;
use crate::dtype::{C64, C128, Complex};
use crate::execution::Value;
use crate::gradtrack::{InputGradient, RequestedVjp, SavedOrigin};
use crate::ops::{
    shared::adjoint::schedule::{RowWork, checkout_for, for_rows, publish_checked},
    shared::normalization::Normalization,
    shared::span::ReadSpan,
};

pub(super) fn requested(
    attributes: &Normalization,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let dtype = request.cotangents()[0].dtype().identity();
    if !is_complex(dtype) {
        return crate::ops::layer_norm::backward::requested(attributes, request);
    }

    if dtype == crate::C64_DTYPE.identity() {
        run::<C64>(attributes, request)
    } else {
        run::<C128>(attributes, request)
    }
}

fn run<C: Split>(
    attributes: &Normalization,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let seed = &request.cotangents()[0];
    let find = |origin| {
        request
            .saved(origin)
            .expect("RMS demand retained its operand")
            .tensor()
    };

    let input = find(SavedOrigin::input(0))?;
    let statistics = find(SavedOrigin::output(1))?;
    let weight = (attributes.weight && request.demand().contains(0))
        .then(|| find(SavedOrigin::input(1)))
        .transpose()?;

    let seed_lease = Value::realize(seed.value())?;
    let input_lease = Value::realize(input.value())?;
    let statistics_lease = Value::realize(statistics.value())?;
    let weight_lease = weight
        .as_ref()
        .map(|tensor| Value::realize(tensor.value()))
        .transpose()?;

    let inputs = Inputs::<C> {
        seed: ReadSpan::new(seed_lease.as_ptr(), seed.layout()),
        input: ReadSpan::new(input_lease.as_ptr(), input.layout()),
        inverse: ReadSpan::new(statistics_lease.as_ptr(), statistics.layout()),
        weight: weight
            .as_ref()
            .zip(weight_lease.as_ref())
            .map(|(tensor, lease)| ReadSpan::new(lease.as_ptr(), tensor.layout())),
        features: seed.value().runtime().cpu_features(),
    };

    write(attributes, request, inputs)
}

#[derive(Clone, Copy)]
struct Inputs<'a, C: Complex> {
    seed: ReadSpan<'a, C>,
    input: ReadSpan<'a, C>,
    inverse: ReadSpan<'a, C>,
    weight: Option<ReadSpan<'a, C>>,
    features: crate::runtime::CpuFeatures,
}

fn write<C: Split>(
    attributes: &Normalization,
    request: RequestedVjp<'_>,
    inputs: Inputs<'_, C>,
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
        let mut checked = checkout_for::<C>(runtime, shape, seed.value().dtype())?;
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
                bytes: (seed.numel() as u64).saturating_mul(6 * size_of::<C>() as u64),
                flops_per_element: 48,
                kernel_name: "rms_norm_vjp_complex_cpu_scalar",
            },
            |job| {
                if ordinal == 0 {
                    input_row(attributes, inputs, (job, output));
                } else {
                    let total = row_sum(inputs.features, rows, |row| {
                        let index = row * attributes.extent + job;
                        inputs.seed.get(index)
                            * (inputs.input.get(index) * inputs.inverse.get(row)).conj()
                    });
                    output.store(job, total);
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

fn input_row<C: Split>(
    attributes: &Normalization,
    inputs: Inputs<'_, C>,
    (row, output): (usize, Output),
) {
    let extent = attributes.extent;
    let inverse = inputs.inverse.get(row).conj();

    let weighted = |index| {
        let seed = inputs.seed.get(row * extent + index);
        inputs
            .weight
            .map_or(seed, |weight| seed * weight.get(index).conj())
    };

    let total = row_sum(inputs.features, extent, |index| {
        weighted(index) * inputs.input.get(row * extent + index).conj()
    });
    let correction = (total * ((inverse * inverse) * inverse)).div_real(extent as f64);

    for index in 0..extent {
        output.store(
            row * extent + index,
            weighted(index) * inverse - inputs.input.get(row * extent + index).conj() * correction,
        );
    }
}

/// Real and imaginary parts use the real canonical tree. Complex addition is componentwise.
trait Split: Complex<Real: crate::ops::layer_norm::vector::VectorFloat> {
    fn split(self) -> (Self::Real, Self::Real);
    fn join(parts: (Self::Real, Self::Real)) -> Self;
}

impl Split for C64 {
    #[inline(always)]
    fn split(self) -> (f32, f32) {
        (self.re, self.im)
    }

    #[inline(always)]
    fn join((re, im): (f32, f32)) -> Self {
        Self::new(re, im)
    }
}

impl Split for C128 {
    #[inline(always)]
    fn split(self) -> (f64, f64) {
        (self.re, self.im)
    }

    #[inline(always)]
    fn join((re, im): (f64, f64)) -> Self {
        Self::new(re, im)
    }
}

fn row_sum<C: Split>(
    features: crate::runtime::CpuFeatures,
    count: usize,
    mut load: impl FnMut(usize) -> C,
) -> C {
    C::join(crate::ops::layer_norm::vector::reduce_pair(
        features,
        count,
        |index| load(index).split(),
    ))
}
