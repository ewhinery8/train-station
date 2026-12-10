//! Seeded vector-norm VJP into one output lease.

use crate::dtype::{Bf16, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::gradtrack::{InputGradient, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin};
use crate::ops::shared::adjoint::pointwise::preferred_isa;
use crate::ops::shared::adjoint::schedule::{checkout_for, publish_checked};
use crate::ops::shared::lane_ops::canonical_mul;
use crate::ops::shared::reduction::Reduction;
use crate::ops::shared::reduction::family::first_cotangent;
use crate::ops::shared::row_walk::{RowSource, logical_index};
use crate::tensor::Tensor;

use super::NormOptions;
use super::element::{NormFloat, NormStorage};
use super::row::{NormOutput, NormRow, read_layout};
pub(super) mod vjp_lanes;

pub(super) fn save(_: &NormOptions, demand: RequestedInputs<'_>, _: SavedOrigin) -> SaveKind {
    if demand.contains(0) {
        SaveKind::Tensor
    } else {
        SaveKind::None
    }
}

pub(super) fn requested(
    options: &NormOptions,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    if !request.demand().contains(0) {
        return Ok(Vec::new());
    }

    if let Some(dtype) = options.dtype() {
        let attributes =
            crate::ops::sum::kernels::dtyped::Request::new(&options.reduce(), dtype, options.p());
        let saved = [SavedOrigin::input(0), SavedOrigin::output(0)]
            .into_iter()
            .map(|origin| {
                request
                    .saved(origin)
                    .expect("norm save is declared")
                    .snapshot(origin)
            })
            .collect::<Vec<_>>();
        return crate::ops::sum::backward::dtype::vjp::<{ crate::ops::sum::kernels::dtyped::NORM }>(
            &attributes,
            &saved,
            request.cotangents(),
        )
        .map(|gradients| {
            gradients
                .into_iter()
                .map(|gradient| InputGradient {
                    input_ordinal: 0,
                    gradient,
                })
                .collect()
        });
    }

    let input = request
        .saved(SavedOrigin::input(0))
        .expect("norm input save is declared")
        .tensor()?;
    let output = request
        .saved(SavedOrigin::output(0))
        .expect("norm output save is declared")
        .tensor()?;
    let seed = first_cotangent(request.cotangents(), "norm")?;

    Ok(dispatch(options, (&input, &output), seed)?
        .into_iter()
        .map(|gradient| InputGradient {
            input_ordinal: 0,
            gradient,
        })
        .collect())
}

pub(super) fn norm_vjp(
    options: &NormOptions,
    saved: &[crate::gradtrack::SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let seed = first_cotangent(cotangents, "norm")?;
    let input = saved_tensor(saved, SavedOrigin::input(0), "norm input is missing")?;
    let output = saved_tensor(saved, SavedOrigin::output(0), "norm output is missing")?;

    dispatch(options, (&input, &output), seed)
}

fn dispatch(
    options: &NormOptions,
    (input, output): (&Tensor, &Tensor),
    seed: &Tensor,
) -> Result<Vec<Tensor>, TensorError> {
    let dtype = input.dtype().identity();

    if crate::ops::shared::complex::dtype(dtype).is_some() {
        return super::kernels::complex::gradient(options, (input, output, seed))
            .map(|gradient| vec![gradient]);
    }

    if dtype == F64_DTYPE.identity() {
        compute::<f64>(options, (input, output), seed)
    } else if dtype == F16_DTYPE.identity() {
        compute::<F16>(options, (input, output), seed)
    } else if dtype == F32_DTYPE.identity() {
        compute::<f32>(options, (input, output), seed)
    } else {
        compute::<Bf16>(options, (input, output), seed)
    }
}

fn compute<S: NormStorage>(
    options: &NormOptions,
    (input, output): (&Tensor, &Tensor),
    seed: &Tensor,
) -> Result<Vec<Tensor>, TensorError> {
    let plan = Reduction::prepare(input.shape(), &options.reduce())?;
    let input_lease = Value::realize(input.value())?;
    let seed_lease = Value::realize(seed.value())?;
    let output_lease = Value::realize(output.value())?;
    let runtime = input.value().runtime();
    let isa = preferred_isa(runtime);
    let mut checked = checkout_for::<S>(runtime, input.shape(), input.value().dtype())?;

    if plan.output_count() > 0 && plan.reduced_extent() > 0 {
        let source = RowSource {
            ptr: input_lease.as_ptr(),
            layout: input.layout(),
            plan: &plan,
        };
        let destination = NormOutput::new(checked.allocation.as_mut_ptr());

        for row in 0..plan.output_count() {
            let norm = read_layout::<S>(output_lease.as_ptr(), output.layout(), row);
            let grad = read_layout::<S>(seed_lease.as_ptr(), seed.layout(), row);
            let lane = RowLane {
                source: NormRow::<S>::new(source, row),
                plan: &plan,
                shape: input.shape(),
                destination,
                row,
            };
            fill_row(options.p(), &lane, (norm, grad), isa);
        }
    }

    drop(output_lease);
    drop(seed_lease);
    drop(input_lease);

    Ok(vec![publish_checked(runtime, checked)])
}

fn saved_tensor(
    saved: &[crate::gradtrack::SavedValue],
    origin: SavedOrigin,
    message: &'static str,
) -> Result<Tensor, TensorError> {
    saved
        .iter()
        .find(|value| value.origin() == origin)
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, message))?
        .tensor()
}

/// One output row of the input gradient, written at each lane's logical index.
struct RowLane<'a, S: NormStorage> {
    source: NormRow<'a, S>,
    plan: &'a Reduction,
    shape: &'a [usize],
    destination: NormOutput,
    row: usize,
}

/// LibTorch `norm_backward` per lane, at the published norm and the row seed.
///
/// Row constants are hoisted; each lane keeps the reference's operation order,
/// so an infinite or NaN norm, seed or lane reaches the same IEEE result
/// (`[1, Inf]` at `p = 2` is `[0, NaN]`). `p = 0` has no derivative: LibTorch
/// publishes no gradient, which accumulates as zero.
#[allow(clippy::min_ident_chars, clippy::too_many_arguments)]
fn fill_row<S: NormStorage>(
    order: f32,
    lane: &RowLane<'_, S>,
    values: (S::Accumulator, S::Accumulator),
    isa: Option<crate::ops::shared::simd::Isa>,
) {
    let (norm, grad) = values;

    let base = logical_index(
        lane.shape,
        lane.plan.reduced(),
        lane.plan.kept(),
        lane.row,
        0,
    );

    if self::vjp_lanes::try_fill(
        &lane.source,
        lane.destination,
        base,
        self::vjp_lanes::Algebraic { order, norm, grad },
        isa,
    ) {
        return;
    }

    fill_loaded(
        (order, lane.plan.reduced_extent()),
        (norm, grad),
        (
            |step| lane.source.read(step),
            |step, value| {
                let index = logical_index(
                    lane.shape,
                    lane.plan.reduced(),
                    lane.plan.kept(),
                    lane.row,
                    step,
                );
                lane.destination.store::<S>((0, index), value);
            },
        ),
    );
}

/// Applies the norm derivative to a row loader without materializing converted inputs.
#[allow(clippy::min_ident_chars)]
pub(crate) fn fill_loaded<F: NormFloat>(
    (order, extent): (f32, usize),
    (norm, grad): (F, F),
    (mut load, mut store): (impl FnMut(usize) -> F, impl FnMut(usize, F)),
) {
    macro_rules! fill {
        ($map:expr) => {
            fill_elements(extent, (&mut load, &mut store), $map)
        };
    }

    let p = F::order(order);
    let zero = F::ZERO;
    let one = F::ONE;

    if order == 0.0 {
        fill!(|_| zero);
    } else if order == 1.0 {
        fill!(|value| value.sign_zero() * grad);
    } else if order == 2.0 {
        // The packed lanes' NaN repair (`vjp_lanes`): the multiply's canonical NaN.
        fill!(|value| canonical_mul(grad, if norm == zero { zero } else { value / norm }));
    } else if order.is_infinite() {
        let tied = |value: F| value.abs() == norm || value.is_nan();
        let share = grad / F::count((0..extent).filter(|&index| tied(load(index))).count());
        fill!(|value| value.sign_zero() * (share * if tied(value) { one } else { zero }));
    } else if order < 1.0 {
        let root = norm.pow(one - p);
        fill!(|value| {
            let magnitude = if value == zero {
                zero
            } else {
                value.abs().pow(p - one)
            };
            value.sign_zero() * magnitude * grad * root
        });
    } else {
        let factor = if norm == zero {
            zero
        } else {
            grad / norm.pow(p - one)
        };
        if order < 2.0 {
            fill!(|value| value.sign_zero() * value.abs().pow(p - one) * factor);
        } else {
            fill!(|value| value * value.abs().pow(p - F::order(2.0)) * factor);
        }
    }
}

fn fill_elements<F: NormFloat>(
    extent: usize,
    (load, store): (&mut impl FnMut(usize) -> F, &mut impl FnMut(usize, F)),
    map: impl Fn(F) -> F,
) {
    for index in 0..extent {
        store(index, map(load(index)));
    }
}
