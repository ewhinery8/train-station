//! Requested normalization VJPs, writing final cotangents into checked leases.

use crate::execution::Value;
use crate::gradtrack::{InputGradient, RequestedInputs, RequestedVjp, SavedOrigin, SavedValue};
use crate::layout::Layout;
use crate::ops::layer_norm::vector::reduce_mapped;
use crate::ops::shared::adjoint::schedule::{checkout_f32, publish_checked};
use crate::ops::shared::canonical::{BLOCK_F64, LeafKind};
use crate::ops::shared::normalization::cpu::canonical_nan;
use crate::ops::shared::normalization::vjp_rows::{
    ColumnJob, InputRow, Seed, Statistics, TILE, column_job, column_total, input_row,
};
use crate::ops::shared::normalization::{Normalization, NormalizationKind};
use crate::ops::shared::row_walk::SyncOut;
use crate::ops::shared::span::ReadSpan;
use crate::{ErrorKind, Runtime, Tensor, TensorError};

/// The operand itself when its elements are packed, otherwise one packed copy: the adjoint
/// rows read every operand through a unit-stride pointer.
fn packed(tensor: &Tensor) -> Result<Tensor, TensorError> {
    if tensor.layout().is_contiguous() {
        Ok(tensor.clone())
    } else {
        tensor.detach().contiguous()
    }
}

/// Every logical element is the same stored value (an expanded scalar, as a reduction's
/// cotangent is).
fn is_uniform(layout: &Layout) -> bool {
    !layout.is_contiguous()
        && layout.numel() != 0
        && layout
            .shape()
            .iter()
            .zip(layout.byte_strides())
            .all(|(&size, &stride)| size == 1 || stride == 0)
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
            .and_then(|tensor| packed(&tensor))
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
    let uniform = is_uniform(seed.layout());
    let dense_seed = if uniform { seed.clone() } else { packed(seed)? };

    let seed_lease = Value::realize(dense_seed.value())?;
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

    let base = |tensor: &Tensor, pointer: *const u8| {
        ReadSpan::<f32>::new(pointer, tensor.layout()).pointer_at(0)
    };
    let seed_span = ReadSpan::<f32>::new(seed_lease.as_ptr(), dense_seed.layout());
    let operands = Operands {
        seed: if uniform {
            Seed::Uniform(seed_span.get(0))
        } else {
            Seed::Packed(seed_span.pointer_at(0))
        },
        input: input
            .as_ref()
            .zip(input_lease.as_ref())
            .map(|(input, lease)| base(input, lease.as_ptr())),
        weight: weight
            .as_ref()
            .zip(weight_lease.as_ref())
            .map(|(weight, lease)| base(weight, lease.as_ptr())),
        statistics: statistics.as_ref().zip(statistics_lease.as_ref()).map(
            |(statistics, lease)| {
                Statistics(ReadSpan::<f64>::new(lease.as_ptr(), statistics.layout()).pointer_at(0))
            },
        ),
        rows: if seed.numel() == 0 {
            0
        } else {
            seed.numel() / attributes.extent
        },
    };

    gradients(attributes, (seed, request.demand()), operands)
}

/// Writes each demanded gradient into its own checked lease. The caller keeps the operand
/// leases realized for the whole call.
fn gradients(
    attributes: &Normalization,
    (seed, demand): (&Tensor, RequestedInputs<'_>),
    operands: Operands,
) -> Result<Vec<InputGradient>, TensorError> {
    let runtime = seed.value().runtime();
    let mut gradients = Vec::with_capacity(demand.len());
    for ordinal in demand.ordinals() {
        let shape = if ordinal == 0 {
            seed.shape()
        } else {
            attributes.shape.as_slice()
        };

        let mut checked = checkout_f32(runtime, shape, seed.value().dtype())?;
        let destination = checked.allocation.as_mut_ptr();

        if ordinal == 0 {
            input_gradient(attributes, runtime, (operands, destination.cast()))?;
        } else {
            let weighted = attributes.weight && ordinal == 1;
            parameter_gradient(attributes, runtime, (operands, weighted, destination))?;
        }

        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient: publish_checked(runtime, checked),
        });
    }

    Ok(gradients)
}

/// Packed operand bases shared by every gradient of one call.
#[derive(Clone, Copy)]
struct Operands {
    seed: Seed,
    input: Option<*const f32>,
    weight: Option<*const f32>,
    statistics: Option<Statistics>,
    rows: usize,
}

fn input_gradient(
    attributes: &Normalization,
    runtime: &Runtime,
    (operands, destination): (Operands, *mut f32),
) -> Result<(), TensorError> {
    let extent = attributes.extent;
    if extent == 0 || operands.rows == 0 {
        return Ok(());
    }

    let row = InputRow {
        seed: operands.seed,
        source: operands.input.expect("input demand saved source"),
        weight: operands.weight,
        destination,
        statistics: operands.statistics.expect("input demand saved statistics"),
        extent,
        row: 0,
        layer: attributes.kind == NormalizationKind::Layer,
        kind: LeafKind::from_features(runtime.cpu_features()),
    };

    run_rows(runtime, (operands.rows, operands.rows * extent), |job| {
        // SAFETY: the realized packed leases cover `rows * extent` elements, row `job` of the
        // checked destination is exclusive, and the runtime's features admit this leaf.
        unsafe { input_row(row.at(job)) }
    })
}

/// Column sums over the rows: the seed (bias) or the seed times the normalized input (weight).
fn parameter_gradient(
    attributes: &Normalization,
    runtime: &Runtime,
    (operands, weighted, destination): (Operands, bool, *mut u8),
) -> Result<(), TensorError> {
    let (rows, extent) = (operands.rows, attributes.extent);
    let output = SyncOut::new(destination);
    let features = runtime.cpu_features();
    let source = weighted.then(|| {
        (
            operands
                .input
                .expect("normalized parameter demand saved input"),
            operands
                .statistics
                .expect("normalized parameter demand saved statistics"),
        )
    });

    if let (Seed::Uniform(seed), None) = (operands.seed, source) {
        // Every column sums the same broadcast value over the rows.
        let total = reduce_mapped(features, rows, |_| f64::from(seed));
        for column in 0..extent {
            output.store(0, column, canonical_nan(total as f32));
        }

        return Ok(());
    }

    let blocks = rows.div_ceil(BLOCK_F64);
    let mut partial = vec![0.0f64; blocks * extent];
    let job = ColumnJob {
        seed: operands.seed,
        source,
        partial: partial.as_mut_ptr(),
        rows,
        extent,
        job: 0,
        kind: LeafKind::from_features(features),
    };

    run_rows(
        runtime,
        (blocks * extent.div_ceil(TILE), rows * extent),
        |index| {
            // SAFETY: the realized packed leases cover `rows * extent` elements, each job owns
            // its tile of one partial row, and the runtime's features admit this leaf.
            unsafe { column_job(job.at(index)) }
        },
    )?;

    for column in 0..extent {
        // SAFETY: the joined jobs initialized every `[blocks, extent]` partial sum.
        let total = unsafe { column_total(partial.as_ptr(), (blocks, extent), column) };
        output.store(0, column, total);
    }

    Ok(())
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
