//! Requested normalization VJPs, writing final cotangents into checked leases.

use crate::execution::Value;
use crate::gradtrack::{InputGradient, RequestedInputs, RequestedVjp, SavedOrigin, SavedValue};
use crate::ops::layer_norm::vector::{reduce_mapped, reduce_pair};
use crate::ops::shared::adjoint::schedule::{checkout_f32, publish_checked};
use crate::ops::shared::normalization::cpu::{canonical_nan, normalize};
use crate::ops::shared::normalization::{Normalization, NormalizationKind};
use crate::ops::shared::row_walk::SyncOut;
use crate::ops::shared::span::ReadSpan;
use crate::{CpuFeatures, ErrorKind, Runtime, Tensor, TensorError};

#[derive(Clone, Copy)]
struct Statistics(*const f64);
// SAFETY: the realized immutable F64 statistics allocation outlives the joined readers.
unsafe impl Send for Statistics {}
// SAFETY: every access reads an initialized pair produced by the forward kernel.
unsafe impl Sync for Statistics {}

impl Statistics {
    #[inline]
    fn get(self, row: usize) -> (f64, f64) {
        // SAFETY: row is within the captured `[rows,2]` F64 output.
        unsafe { (self.0.add(row * 2).read(), self.0.add(row * 2 + 1).read()) }
    }
}

#[derive(Clone, Copy)]
struct Inputs<'a> {
    seed: ReadSpan<'a, f32>,
    input: Option<ReadSpan<'a, f32>>,
    weight: Option<ReadSpan<'a, f32>>,
    statistics: Option<Statistics>,
    features: CpuFeatures,
}

pub(crate) fn requested(
    attributes: &Normalization,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let seed = request.cotangents().first().ok_or_else(|| {
        TensorError::new(ErrorKind::Gradient, "normalization cotangent is missing")
    })?;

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
        .map(|input| Value::realize(input.value()))
        .transpose()?;
    let weight_lease = weight
        .as_ref()
        .map(|weight| Value::realize(weight.value()))
        .transpose()?;
    let statistics_lease = statistics
        .as_ref()
        .map(|statistics| Value::realize(statistics.value()))
        .transpose()?;
    let runtime = seed.value().runtime();
    let inputs = Inputs {
        seed: ReadSpan::new(seed_lease.as_ptr(), seed.layout()),
        input: input
            .as_ref()
            .zip(input_lease.as_ref())
            .map(|(input, lease)| ReadSpan::new(lease.as_ptr(), input.layout())),
        weight: weight
            .as_ref()
            .zip(weight_lease.as_ref())
            .map(|(weight, lease)| ReadSpan::new(lease.as_ptr(), weight.layout())),
        statistics: statistics_lease
            .as_ref()
            .map(|lease| Statistics(lease.as_ptr().cast())),
        features: runtime.cpu_features(),
    };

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

        let mut checked = checkout_f32(runtime, shape, seed.value().dtype())?;
        let output = SyncOut::new(checked.allocation.as_mut_ptr());

        let jobs = if ordinal == 0 {
            rows
        } else {
            attributes.extent
        };

        run_rows(runtime, (jobs, seed.numel()), |job| {
            if ordinal == 0 {
                input_row(attributes, inputs, (job, output));
            } else {
                let total = reduce_mapped(inputs.features, rows, |row| {
                    let index = row * attributes.extent + job;
                    let seed = f64::from(inputs.seed.get(index));
                    if attributes.weight && ordinal == 1 {
                        let (mean, rstd) = inputs
                            .statistics
                            .expect("normalized parameter demand saved statistics")
                            .get(row);
                        let value = inputs
                            .input
                            .expect("normalized parameter demand saved input")
                            .get(index);
                        seed * f64::from(normalize(value, mean, rstd))
                    } else {
                        seed
                    }
                });

                output.store(0, job, canonical_nan(total as f32));
            }
        })?;

        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient: publish_checked(runtime, checked),
        });
    }

    Ok(gradients)
}

pub(crate) fn legacy(
    attributes: &Normalization,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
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

fn input_row(attributes: &Normalization, inputs: Inputs<'_>, (row, output): (usize, SyncOut)) {
    let extent = attributes.extent;

    if extent == 0 {
        return;
    }

    let (mean, rstd) = inputs
        .statistics
        .expect("input demand saved statistics")
        .get(row);
    let source = inputs.input.expect("input demand saved source");

    let (total_seed, total_product) = reduce_pair(inputs.features, extent, |index| {
        let flat = row * extent + index;
        let seed = f64::from(inputs.seed.get(flat));
        let weighted = seed
            * inputs
                .weight
                .map(|weight| f64::from(weight.get(index)))
                .unwrap_or(1.0);
        let unit = (f64::from(source.get(flat)) - mean) * rstd;
        (weighted, weighted * unit)
    });

    let average = if attributes.kind == NormalizationKind::Layer {
        total_seed / extent as f64
    } else {
        0.0
    };
    let average_product = total_product / extent as f64;

    for index in 0..extent {
        let flat = row * extent + index;
        let weighted = f64::from(inputs.seed.get(flat))
            * inputs
                .weight
                .map(|weight| f64::from(weight.get(index)))
                .unwrap_or(1.0);
        let unit = (f64::from(source.get(flat)) - mean) * rstd;
        let result = (weighted - average - unit * average_product) * rstd;
        output.store(0, flat, canonical_nan(result as f32));
    }
}

fn run_rows(
    runtime: &Runtime,
    (jobs, elements): (usize, usize),
    body: impl Fn(usize) + Sync,
) -> Result<(), TensorError> {
    crate::ops::shared::adjoint::schedule::for_rows(
        crate::ops::shared::adjoint::schedule::RowWork {
            runtime,
            jobs,
            elements,
            bytes: (elements as u64).saturating_mul(32),
            flops_per_element: 16,
            kernel_name: "normalization_vjp_cpu_scalar",
        },
        body,
    )
}
