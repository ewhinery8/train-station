//! Direct final-lease logits cotangent, with native ignored-row class behavior.

use super::{CrossEntropyOptions, Geometry, LossReduction};
use crate::execution::Value;
use crate::gradtrack::{InputGradient, RequestedVjp, SavedOrigin, SavedValue};
use crate::ops::layer_norm::vector::reduce_mapped;
use crate::ops::shared::adjoint::schedule::{
    RowWork, checkout_dense, checkout_f32, for_rows, publish_checked, zero_dense,
};
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::ops::shared::math::exp::exp_lanes;
use crate::ops::shared::row_walk::SyncOut;
use crate::ops::shared::span::ReadSpan;
use crate::{ErrorKind, Tensor, TensorError};
pub(super) mod probability;
pub(super) mod typed_backward;

pub(super) fn requested(
    options: &CrossEntropyOptions,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    if request.demand().is_empty() {
        return Ok(Vec::new());
    }

    let find = |origin| {
        request
            .saved(origin)
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "cross_entropy save is missing"))?
            .tensor()
    };
    let source = find(SavedOrigin::input(0))?;
    let mut gradients = Vec::with_capacity(request.demand().len());

    if request.demand().contains(0) {
        let target = find(SavedOrigin::input(1))?;
        let statistics = find(SavedOrigin::output(1))?;
        let weight = request
            .saved(SavedOrigin::input(2))
            .map(SavedValue::tensor)
            .transpose()?;
        let seed = request.cotangents().first().ok_or_else(|| {
            TensorError::new(ErrorKind::Gradient, "cross_entropy cotangent is missing")
        })?;

        gradients.push(InputGradient {
            input_ordinal: 0,
            gradient: gradient(
                *options,
                seed,
                (&source, &target, &statistics, weight.as_ref()),
            )?,
        });
    }

    gradients.extend(self::probability::requested(*options, request, &source)?);

    Ok(gradients)
}

pub(super) fn run(
    options: CrossEntropyOptions,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let find = |origin| {
        saved
            .iter()
            .find(|saved| saved.origin() == origin)
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "cross_entropy save is missing"))?
            .tensor()
    };

    let source = find(SavedOrigin::input(0))?;
    let target = find(SavedOrigin::input(1))?;
    let statistics = find(SavedOrigin::output(1))?;
    let weight = saved
        .iter()
        .find(|saved| saved.origin() == SavedOrigin::input(2))
        .map(SavedValue::tensor)
        .transpose()?;
    let seed = cotangents.first().ok_or_else(|| {
        TensorError::new(ErrorKind::Gradient, "cross_entropy cotangent is missing")
    })?;
    let logits_gradient = gradient(
        options,
        seed,
        (&source, &target, &statistics, weight.as_ref()),
    )?;

    if source.dtype().identity() == target.dtype().identity() {
        let mut gradients = vec![logits_gradient];
        gradients.extend(
            self::probability::gradients(
                options,
                seed,
                (&source, Some(&target), weight.as_ref()),
                (true, weight.is_some()),
            )?
            .into_iter()
            .map(|input| input.gradient),
        );
        return Ok(gradients);
    }

    // Legacy callbacks return placeholders for the non-differentiable index operands.
    let mut gradients = vec![logits_gradient, zeros_like(&target)?];
    if let Some(weight) = &weight {
        gradients.push(zeros_like(weight)?);
    }

    Ok(gradients)
}

fn zeros_like(operand: &Tensor) -> Result<Tensor, TensorError> {
    let runtime = operand.value().runtime();
    let mut zeros = checkout_dense(runtime, operand.shape(), operand.value().dtype())?;
    zero_dense(
        zeros.allocation.as_mut_ptr().cast::<u8>(),
        operand.numel() * operand.layout().element_stride(),
    );
    Ok(publish_checked(runtime, zeros))
}

fn gradient(
    options: CrossEntropyOptions,
    seed: &Tensor,
    (source, target, statistics, weight): (&Tensor, &Tensor, &Tensor, Option<&Tensor>),
) -> Result<Tensor, TensorError> {
    if source.dtype().identity() != crate::F32_DTYPE.identity()
        || target.dtype().identity() != crate::I64_DTYPE.identity()
        || weight.is_some()
    {
        return self::typed_backward::gradient(options, seed, (source, target, statistics, weight));
    }

    let source_lease = Value::realize(source.value())?;
    let target_lease = Value::realize(target.value())?;
    // Forward realization validates every target before any gradient allocation/publication.
    let statistics_lease = Value::realize(statistics.value())?;
    let seed_lease = Value::realize(seed.value())?;
    let source_read = ReadSpan::<f32>::new(source_lease.as_ptr(), source.layout());
    let target_read = ReadSpan::<i64>::new(target_lease.as_ptr(), target.layout());
    let statistics_read = ReadSpan::<f32>::new(statistics_lease.as_ptr(), statistics.layout());
    let seed_read = ReadSpan::<f32>::new(seed_lease.as_ptr(), seed.layout());

    let geometry = Geometry::bound(source.shape(), target.numel());
    let valid = if options.reduction() == LossReduction::Mean {
        (0..geometry.rows)
            .filter(|&row| target_read.get(row) != options.ignore_index())
            .count()
    } else {
        1
    };

    let runtime = source.value().runtime();
    let features = runtime.cpu_features();
    let mut checked = checkout_f32(runtime, source.shape(), source.value().dtype())?;
    let output = SyncOut::new(checked.allocation.as_mut_ptr());
    let (alpha, beta) = options.coefficients(geometry.classes);
    let bytes = (source.numel() as u64)
        .saturating_mul(8)
        .saturating_add((geometry.rows as u64).saturating_mul(28));

    for_rows(
        RowWork {
            runtime,
            jobs: geometry.rows,
            elements: source.numel(),
            bytes,
            flops_per_element: 8,
            kernel_name: "cross_entropy_vjp_cpu_scalar",
        },
        |row| {
            let target = target_read.get(row);
            let maximum = statistics_read.get(row * 2);
            let ignored = target == options.ignore_index();

            if ignored || !maximum.is_finite() {
                let value = if maximum.is_finite() { 0.0 } else { f32::NAN };
                for class in 0..geometry.classes {
                    output.store(0, geometry.index(row, class), value);
                }

                return;
            }

            let denominator = statistics_read.get(row * 2 + 1);
            let seed = seed_read.get(if options.reduction() == LossReduction::None {
                row
            } else {
                0
            });
            let scale = if options.reduction() == LossReduction::Mean {
                (f64::from(seed) / valid as f64) as f32
            } else {
                seed
            };

            if !seed.is_finite() || seed == 0.0 || scale == 0.0 {
                let contribution =
                    source_cotangent(options, (seed, valid), (target as usize, alpha, beta));
                let total = source_total(features, geometry.classes, &contribution);
                let shift = denominator.ln();

                for class in 0..geometry.classes {
                    let index = geometry.index(row, class);
                    let log_probability = source_read.get(index) - maximum - shift;
                    output.store(
                        0,
                        index,
                        contribution(class) - exponential(log_probability) * total,
                    );
                }

                return;
            }

            let mut recovery = None;
            let mut shift = None;

            for class in 0..geometry.classes {
                let index = geometry.index(row, class);
                let input = source_read.get(index);
                let probability = exponential(input - maximum) / denominator;
                let smoothed_target = if class == target as usize {
                    alpha + beta
                } else {
                    beta
                };
                let direct = (probability - smoothed_target) * scale;
                let value = if direct == 0.0 {
                    let (contribution, total) = recovery.get_or_insert_with(|| {
                        let contribution = source_cotangent(
                            options,
                            (seed, valid),
                            (target as usize, alpha, beta),
                        );
                        let total = source_total(features, geometry.classes, &contribution);
                        (contribution, total)
                    });

                    if total.is_finite() {
                        let shift = *shift.get_or_insert_with(|| denominator.ln());
                        let ordered =
                            contribution(class) - exponential(input - maximum - shift) * *total;
                        if ordered == 0.0 { ordered } else { direct }
                    } else {
                        direct
                    }
                } else {
                    direct
                };
                output.store(0, index, value);
            }
        },
    )?;

    Ok(publish_checked(runtime, checked))
}

// Reuse the exact exceptional-path rounding when recovering an IEEE zero sign.
fn source_cotangent(
    options: CrossEntropyOptions,
    (seed, valid): (f32, usize),
    (target, alpha, beta): (usize, f32, f32),
) -> impl Fn(usize) -> f32 {
    let smoothed = options.label_smoothing() > 0.0;
    let average = |value: f32| {
        if options.reduction() == LossReduction::Mean {
            (f64::from(value) / valid as f64) as f32
        } else {
            value
        }
    };
    let nll = average(if smoothed { seed * alpha } else { seed });
    let smooth = if smoothed { average(seed * beta) } else { 0.0 };

    move |class| {
        let nll = if class == target { -nll } else { 0.0 };
        if smoothed { nll + -smooth } else { nll }
    }
}

fn source_total(
    features: crate::CpuFeatures,
    classes: usize,
    contribution: impl Fn(usize) -> f32,
) -> f32 {
    // Native log-softmax's vec::reduce_all preserves the sole cotangent's
    // sign. Its size-one identity has no positive-zero initialization add.
    if classes == 1 {
        return contribution(0);
    }
    reduce_mapped(features, classes, contribution)
}

#[inline]
fn exponential(value: f32) -> f32 {
    let mut result = 0.0;
    // SAFETY: the scalar lane stores to one exclusive initialized F32 slot.
    unsafe { exp_lanes(F32x1::splat(value)).store(&mut result) };
    result
}
