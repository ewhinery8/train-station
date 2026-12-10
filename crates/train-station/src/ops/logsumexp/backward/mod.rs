//! `seed * exp(input - published output)`, using the saved primal dtype.
//!
//! PyTorch 2.14 `FunctionsManual.cpp::logsumexp_backward` consumes the published
//! result. Half arithmetic widens to F32 and rounds once when writing the VJP.

use crate::dtype::{BF16_DTYPE, Bf16, F16, F16_DTYPE, F32_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::gradtrack::{
    InputGradient, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin, SavedValue,
};
use crate::ops::logsumexp::kernels::typed::{Output, Source, Storage};
use crate::ops::shared::adjoint::pointwise::preferred_isa;
use crate::ops::shared::adjoint::schedule::{RowWork, checkout_for, for_rows, publish_checked};
use crate::ops::shared::reduction::family::first_cotangent;
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::ops::shared::span::ReadSpan;
use crate::tensor::Tensor;
pub(super) mod gradient;

pub(super) fn logsumexp_vjp(
    options: &ReduceOptions,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let seed = first_cotangent(cotangents, "logsumexp")?;
    let input = saved_at(saved, SavedOrigin::input(0), "logsumexp input is missing")?;
    let output = saved_at(saved, SavedOrigin::output(0), "logsumexp output is missing")?;
    Ok(vec![gradient((&input, &output), seed, options)?])
}

fn gradient(
    primals: (&Tensor, &Tensor),
    seed: &Tensor,
    options: &ReduceOptions,
) -> Result<Tensor, TensorError> {
    let dtype = primals.0.dtype().identity();
    if crate::ops::shared::complex::dtype(dtype).is_some() {
        return super::kernels::complex::vjp(options, (primals.0, primals.1, seed));
    }

    let grad = if dtype == F32_DTYPE.identity() {
        backward::<f32>(primals, seed, options)?
    } else if dtype == F16_DTYPE.identity() {
        backward::<F16>(primals, seed, options)?
    } else if dtype == BF16_DTYPE.identity() {
        backward::<Bf16>(primals, seed, options)?
    } else {
        backward::<f64>(primals, seed, options)?
    };
    Ok(grad)
}

fn backward<S: Storage>(
    (input, output): (&Tensor, &Tensor),
    seed: &Tensor,
    options: &ReduceOptions,
) -> Result<Tensor, TensorError> {
    let plan = Reduction::prepare(input.shape(), options)?;
    let input_lease = Value::realize(input.value())?;
    let output_lease = Value::realize(output.value())?;
    let seed_lease = Value::realize(seed.value())?;
    let runtime = input.value().runtime();
    let mut checked = checkout_for::<S>(runtime, input.shape(), input.value().dtype())?;

    let source = Source::<S>::new(input_lease.as_ptr(), input.layout(), &plan);
    let result = ReadSpan::<S>::new(output_lease.as_ptr(), output.layout());
    let seed_span = ReadSpan::<S>::new(seed_lease.as_ptr(), seed.layout());
    let destination = Output::<S>::new(checked.allocation.as_mut_ptr(), 0);

    let rows = plan.output_count();
    let extent = plan.reduced_extent();
    let shape = input.shape();
    let reduced = plan.reduced();
    let kept = plan.kept();
    let isa = preferred_isa(runtime);
    let width = size_of::<S>() as u64;
    let visited = (rows as u64).saturating_mul(extent as u64);

    for_rows(
        RowWork {
            runtime,
            jobs: rows,
            elements: rows.saturating_mul(extent),
            bytes: visited
                .saturating_mul(width)
                .saturating_mul(2)
                .saturating_add((rows as u64).saturating_mul(width).saturating_mul(2)),
            flops_per_element: 16,
            kernel_name: "logsumexp_vjp_cpu_scalar",
        },
        |row| {
            self::gradient::scatter(self::gradient::Row {
                source: &source,
                destination: &destination,
                shape,
                reduced,
                kept,
                extent,
                isa,
                row,
                scale: seed_span.get(row).widen(),
                published: result.get(row).widen(),
            });
        },
    )?;

    drop(seed_lease);
    drop(output_lease);
    drop(input_lease);

    Ok(publish_checked(runtime, checked))
}

fn saved_at(
    saved: &[SavedValue],
    origin: SavedOrigin,
    message: &'static str,
) -> Result<Tensor, TensorError> {
    saved
        .iter()
        .find(|value| value.origin() == origin)
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, message))?
        .tensor()
}

pub(super) fn requested_save(
    _: &ReduceOptions,
    demand: RequestedInputs<'_>,
    _: SavedOrigin,
) -> SaveKind {
    if demand.contains(0) {
        SaveKind::Tensor
    } else {
        SaveKind::None
    }
}

pub(super) fn requested_vjp(
    options: &ReduceOptions,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    if !request.demand().contains(0) {
        return Ok(Vec::new());
    }

    let seed = first_cotangent(request.cotangents(), "logsumexp")?;
    let input = request
        .saved(SavedOrigin::input(0))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "logsumexp input is missing"))?
        .tensor()?;
    let output = request
        .saved(SavedOrigin::output(0))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "logsumexp output is missing"))?
        .tensor()?;

    Ok(vec![InputGradient {
        input_ordinal: 0,
        gradient: gradient((&input, &output), seed, options)?,
    }])
}
