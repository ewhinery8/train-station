//! Direct final-lease logits cotangent, with native ignored-row class behavior.

use super::{CrossEntropyOptions, Geometry, LossReduction};
use crate::execution::Value;
use crate::gradtrack::{InputGradient, RequestedVjp, SavedOrigin, SavedValue};
use crate::ops::{
    layer_norm::vector::{VectorFloat, reduce_mapped},
    shared::adjoint::pointwise::preferred_isa,
    shared::adjoint::schedule::{
        RowWork, checkout_dense, checkout_f32, for_rows, publish_checked, zero_dense,
    },
    shared::lanes::{F32x1, Lanes},
    shared::math::exp::exp_lanes,
    shared::row_walk::SyncOut,
    shared::simd::Isa,
    shared::span::ReadSpan,
};
use crate::{ErrorKind, Tensor, TensorError};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) mod direct_rows;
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
    let mut checked = checkout_f32(runtime, source.shape(), source.value().dtype())?;
    let rows = Rows {
        options,
        geometry,
        source: source_read,
        targets: target_read,
        statistics: statistics_read,
        seed: seed_read,
        output: SyncOut::new(checked.allocation.as_mut_ptr()),
        valid,
        coefficients: options.coefficients(geometry.classes),
        features: runtime.cpu_features(),
        packed: source_read
            .is_packed()
            .then(|| preferred_isa(runtime))
            .flatten(),
    };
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
        |row| rows.row(row),
    )?;

    Ok(publish_checked(runtime, checked))
}

/// Everything one F32 class-index row reads; rows write disjoint output rows.
#[derive(Clone, Copy)]
struct Rows<'a> {
    options: CrossEntropyOptions,
    geometry: Geometry,
    source: ReadSpan<'a, f32>,
    targets: ReadSpan<'a, i64>,
    statistics: ReadSpan<'a, f32>,
    seed: ReadSpan<'a, f32>,
    output: SyncOut,
    valid: usize,
    coefficients: (f32, f32),
    features: crate::runtime::CpuFeatures,
    /// The ISA for packed logits, whose rows run in vector lanes.
    packed: Option<Isa>,
}

/// One finite row with a finite nonzero scale.
#[derive(Clone, Copy)]
struct Direct {
    target: usize,
    maximum: f32,
    denominator: f32,
    seed: f32,
    scale: f32,
}

impl Rows<'_> {
    fn row(&self, row: usize) {
        let Self {
            options,
            geometry,
            output,
            valid,
            ..
        } = *self;
        let (alpha, beta) = self.coefficients;
        let target = self.targets.get(row);
        let maximum = self.statistics.get(row * 2);
        let ignored = target == options.ignore_index();

        if ignored || !maximum.is_finite() {
            let value = if maximum.is_finite() { 0.0 } else { f32::NAN };
            for class in 0..geometry.classes {
                output.store(0, geometry.index(row, class), value);
            }

            return;
        }

        let denominator = self.statistics.get(row * 2 + 1);
        let seed = self
            .seed
            .get(if options.reduction() == LossReduction::None {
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
            let total = source_total(self.features, geometry.classes, &contribution);
            let shift = denominator.ln();

            for class in 0..geometry.classes {
                let index = geometry.index(row, class);
                let log_probability = self.source.get(index) - maximum - shift;
                output.store(
                    0,
                    index,
                    contribution(class) - exponential(log_probability) * total,
                );
            }

            return;
        }

        self.direct(
            row,
            Direct {
                target: target as usize,
                maximum,
                denominator,
                seed,
                scale,
            },
        );
    }

    /// Probability minus smoothed one-hot target, scaled by the row seed. An exact zero
    /// recovers its IEEE sign from the ordered form, matching the native rounding.
    fn direct(&self, row: usize, work: Direct) {
        let Self {
            options,
            geometry,
            output,
            valid,
            ..
        } = *self;
        let (alpha, beta) = self.coefficients;
        let Direct {
            target,
            maximum,
            denominator,
            seed,
            scale,
        } = work;

        let mut recovery = None;
        let mut shift = None;
        // One class of this row, with the sign of an exact zero recovered.
        let mut exact = |class: usize| -> f32 {
            let input = self.source.get(geometry.index(row, class));
            let probability = exponential(input - maximum) / denominator;
            let smoothed_target = if class == target { alpha + beta } else { beta };
            let direct = (probability - smoothed_target) * scale;
            if direct != 0.0 {
                return direct;
            }

            let (contribution, total) = recovery.get_or_insert_with(|| {
                let contribution = source_cotangent(options, (seed, valid), (target, alpha, beta));
                let total = source_total(self.features, geometry.classes, &contribution);
                (contribution, total)
            });

            if total.is_finite() {
                let shift = *shift.get_or_insert_with(|| denominator.ln());
                let ordered = contribution(class) - exponential(input - maximum - shift) * *total;
                if ordered == 0.0 { ordered } else { direct }
            } else {
                direct
            }
        };

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Some(isa) = self.packed {
            self.vector_row((isa, row, work), &mut exact);
            output.store(0, geometry.index(row, target), exact(target));

            return;
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let _ = self.packed;

        for class in 0..geometry.classes {
            output.store(0, geometry.index(row, class), exact(class));
        }
    }

    /// Every class of one direct row as a non-target class, in vector lanes. `exact` gives the
    /// final value of one class. Classes a spatial stride apart pass through packed blocks;
    /// each class is independent, so the block size leaves the result unchanged.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn vector_row<F: FnMut(usize) -> f32>(
        &self,
        (isa, row, work): (Isa, usize, Direct),
        exact: &mut F,
    ) {
        use std::mem::MaybeUninit;

        let geometry = self.geometry;
        let lanes = |source, destination, classes| self::direct_rows::DirectRow {
            source,
            destination,
            classes,
            maximum: work.maximum,
            denominator: work.denominator,
            beta: self.coefficients.1,
            scale: work.scale,
        };
        let origin = geometry.index(row, 0);

        if geometry.spatial == 1 {
            let source = self.source.pointer_at(origin);
            let row = lanes(source, self.output.pointer_at(origin), geometry.classes);
            // SAFETY: the packed logits and the dense output hold this whole row, the row is
            // exclusive to this job, and the runtime's features admit `isa`.
            unsafe { self::direct_rows::apply(isa, row, exact) };

            return;
        }

        let mut logits = [MaybeUninit::<f32>::uninit(); STAGE];
        let mut values = [MaybeUninit::<f32>::uninit(); STAGE];
        for start in (0..geometry.classes).step_by(STAGE) {
            let count = (geometry.classes - start).min(STAGE);
            let index = |class: usize| origin + (start + class) * geometry.spatial;
            for (class, logit) in logits[..count].iter_mut().enumerate() {
                logit.write(self.source.get(index(class)));
            }

            let block = lanes(logits.as_ptr().cast(), values.as_mut_ptr().cast(), count);
            // SAFETY: the first `count` staged logits are initialized, the value block holds
            // `count` exclusive slots, and the runtime's features admit `isa`.
            unsafe { self::direct_rows::apply(isa, block, &mut |class| exact(start + class)) };
            for (class, value) in values[..count].iter().enumerate() {
                // SAFETY: the lanes wrote the first `count` staged values.
                let value = unsafe { value.assume_init() };
                self.output.store(0, index(class), value);
            }
        }
    }
}

/// Classes one strided row stages per vector pass.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const STAGE: usize = 256;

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

fn source_total<F: VectorFloat>(
    features: crate::runtime::CpuFeatures,
    classes: usize,
    contribution: impl Fn(usize) -> F,
) -> F {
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
