//! F32 (weights and extra targets), F64 and widened-half losses on live rows, with two
//! accumulator values per target. Packed force schedules share softmax's max-sum leaf;
//! all half publication stages and the NLL cascade remain outside that leaf.

use std::ops::Add;

use crate::dtype::{Bf16, F16, F64_DTYPE};
use crate::kernel::{KernelCall, KernelOutcome};
use crate::ops::shared::canonical::{CanonicalFloat, reduce_blocks};
use crate::ops::shared::row_walk::for_output_rows;
use crate::ops::shared::simd::Isa;
use crate::ops::shared::span::ReadSpan;
use crate::{F32_DTYPE, TensorError};

use super::cpu::validate_targets;
use super::half_staging;
use super::typed_float::{Float, Output, Storage, sum, sum_mapped};
use super::typed_row::Rows;
use super::typed_vector::vector_normalizer;
use crate::ops::cross_entropy::operand::{ClassWeights, Targets};
use crate::ops::cross_entropy::{CrossEntropyOptions, Geometry, LossReduction};

pub(in crate::ops::cross_entropy) fn run(
    options: CrossEntropyOptions,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    match call.inputs()[0].spec().dtype {
        dtype if dtype == F32_DTYPE.identity() => forward::<f32>(options, isa, call),
        dtype if dtype == F64_DTYPE.identity() => forward::<f64>(options, isa, call),
        dtype if dtype == crate::F16_DTYPE.identity() => forward::<F16>(options, isa, call),
        _ => forward::<Bf16>(options, isa, call),
    }
}

fn forward<S: Storage>(
    options: CrossEntropyOptions,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let rows = call.outputs()[1].spec().shape()[0];
    let source = Rows::<S>::new(call.inputs()[0].as_ptr(), call.inputs()[0].spec().layout);
    let targets = Targets::<S>::bind(
        call.inputs()[1].as_ptr(),
        call.inputs()[1].spec().layout,
        call.inputs()[1].spec().dtype,
    );
    let weights = ClassWeights::<S>::bind(
        call.inputs()
            .get(2)
            .map(|weight| (weight.as_ptr(), weight.spec().layout)),
    );

    let staged = half_staging::serves(targets, weights);
    let probability_staged = size_of::<S>() == 2 && targets.is_probability();
    let shape = call.inputs()[0].spec().layout.shape();
    let geometry = Geometry::bound(shape, rows);

    // The validation count is the unweighted mean divisor; a second scan would repeat it.
    let index_rows = if let Targets::Index(indices) = targets {
        Some(validate_targets(
            |row| indices.get(row),
            geometry,
            options.ignore_index(),
        )?)
    } else {
        None
    };

    let output = Output::<S>::new(call.outputs()[0].as_mut_ptr());
    let statistics = Output::<S::Float>::new(call.outputs()[1].as_mut_ptr());
    let host = call.cpu_features().preferred_isa();

    for_output_rows(call, geometry.rows, |row| {
        let source = source.row(row);
        let load = |class| source.get(class);
        let mut normalizer = if targets.is_ignored(row, options.ignore_index()) {
            Normalizer {
                maximum: maximum(geometry.classes, load),
                denominator: S::Float::ZERO,
            }
        } else if let Some((maximum, denominator)) = source.statistics(geometry.classes, isa) {
            Normalizer {
                maximum,
                denominator,
            }
        } else if let Some(normalizer) = vector_normalizer(host, source, geometry.classes) {
            normalizer
        } else {
            normalizer(geometry.classes, load)
        };

        if staged {
            normalizer.denominator = half_staging::rounded::<S>(normalizer.denominator);
        }
        statistics.store(row * 2, normalizer.maximum);
        // Half probability losses save the F32 log-normalizer for the fused products and VJP.
        let shift = probability_staged.then(|| normalizer.denominator.ln());
        statistics.store(row * 2 + 1, shift.unwrap_or(normalizer.denominator));

        if options.reduction() == LossReduction::None {
            let loss = loss(
                options,
                (targets, weights, row),
                (normalizer, load, geometry.classes, shift),
            );
            output.store(
                row,
                S::narrow(combine((options, targets, geometry.classes), loss, staged)),
            );
        }
    })?;

    if probability_staged && options.reduction() != LossReduction::None {
        output.store(
            0,
            S::narrow(probability_sum::<S>(
                options,
                call,
                (geometry, weights, statistics),
            )),
        );
        return Ok(KernelOutcome::Ready);
    }

    if options.reduction() != LossReduction::None {
        let row_loss = |row| {
            let normalizer = Normalizer {
                maximum: statistics.get(row * 2),
                denominator: statistics.get(row * 2 + 1),
            };
            let source = source.row(row);
            loss(
                options,
                (targets, weights, row),
                (
                    normalizer,
                    |class| source.get(class),
                    geometry.classes,
                    None,
                ),
            )
        };

        // Reduce each loss term before combining, preserving the smoothing contract.
        let mut total = if staged {
            let (nll, smooth) = half_staging::losses::<S>(geometry.rows, |row| {
                (!targets.is_ignored(row, options.ignore_index())).then(|| row_loss(row))
            });
            LossPair(nll, smooth)
        } else {
            sum_mapped::<S::Float, LossPair<S::Float>>(geometry.rows, |row| {
                let (nll, smooth) = row_loss(row);
                LossPair(nll, smooth)
            })
        };

        if options.reduction() == LossReduction::Mean {
            let divisor = match index_rows {
                Some(rows) if !weights.is_present() => rows as f64,
                _ => targets.mean_divisor(weights, (options.ignore_index(), geometry)),
            };
            total = if staged {
                LossPair(
                    half_staging::rounded::<S>(average(
                        // NLL divides by its stored half total-weight scalar.
                        total.0,
                        half_staging::rounded::<S>(S::Float::from_f64(divisor)).to_f64(),
                    )),
                    half_staging::rounded::<S>(total.1 / S::Float::from_f64(divisor)),
                )
            } else {
                LossPair(average(total.0, divisor), average(total.1, divisor))
            };
        }

        output.store(
            0,
            S::narrow(combine(
                (options, targets, geometry.classes),
                (total.0, total.1),
                staged,
            )),
        );
    }

    Ok(KernelOutcome::Ready)
}

#[derive(Clone, Copy)]
struct LossPair<F>(F, F);
impl<F: Float> CanonicalFloat for LossPair<F> {
    const ZERO: Self = Self(F::ZERO, F::ZERO);
}
impl<F: Float> Add for LossPair<F> {
    type Output = Self;
    #[inline]
    fn add(self, right: Self) -> Self {
        Self(self.0 + right.0, self.1 + right.1)
    }
}

#[inline]
pub(in crate::ops::cross_entropy) fn average<F: Float>(value: F, divisor: f64) -> F {
    F::from_f64(value.to_f64() / divisor)
}

#[inline]
pub(in crate::ops::cross_entropy) fn coefficients<F: Float>(
    options: CrossEntropyOptions,
    classes: usize,
) -> (F, F) {
    let smoothing = options.label_smoothing();
    if smoothing > 0.0 {
        (
            F::from_f64(1.0 - smoothing),
            F::from_f64(smoothing / classes as f64),
        )
    } else {
        (F::from_f64(1.0), F::ZERO)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Normalizer<F> {
    pub(super) maximum: F,
    pub(super) denominator: F,
}
impl<F: Float> CanonicalFloat for Normalizer<F> {
    const ZERO: Self = Self {
        maximum: F::NEG_INFINITY,
        denominator: F::ZERO,
    };
}
impl<F: Float> Add for Normalizer<F> {
    type Output = Self;
    fn add(self, right: Self) -> Self {
        let maximum = first_maximum(self.maximum, right.maximum);
        let denominator = if maximum == F::NEG_INFINITY {
            F::ZERO
        } else {
            self.denominator * (self.maximum - maximum).exp()
                + right.denominator * (right.maximum - maximum).exp()
        };
        Self {
            maximum,
            denominator,
        }
    }
}
fn first_maximum<F: Float>(left: F, right: F) -> F {
    if left.is_nan() || (left >= right && !right.is_nan()) {
        left
    } else {
        right
    }
}
pub(super) fn maximum<F: Float>(count: usize, load: impl Fn(usize) -> F) -> F {
    (0..count).map(load).fold(F::NEG_INFINITY, first_maximum)
}
fn normalizer<F: Float>(count: usize, load: impl Fn(usize) -> F) -> Normalizer<F> {
    reduce_blocks((0, count.div_ceil(F::BLOCK)), |block| {
        let start = block * F::BLOCK;
        let length = (count - start).min(F::BLOCK);
        let maximum = maximum(length, |index| load(start + index));
        let denominator = if maximum == F::NEG_INFINITY {
            F::ZERO
        } else {
            sum(length, |index| (load(start + index) - maximum).exp())
        };

        Normalizer {
            maximum,
            denominator,
        }
    })
}
fn loss<S: Storage>(
    options: CrossEntropyOptions,
    (targets, weights, row): (Targets<'_, S>, ClassWeights<'_, S>, usize),
    (normalizer, load, classes, shift): (
        Normalizer<S::Float>,
        impl Fn(usize) -> S::Float,
        usize,
        Option<S::Float>,
    ),
) -> (S::Float, S::Float) {
    let ignore_index = options.ignore_index();
    if targets.is_ignored(row, ignore_index) {
        return (S::Float::ZERO, S::Float::ZERO);
    }
    // An empty class axis sums no terms. PyTorch's reduction of that axis is zero.
    if classes == 0 {
        return (S::Float::ZERO, S::Float::ZERO);
    }
    if !normalizer.maximum.is_finite() {
        return (S::Float::NAN, S::Float::NAN);
    }

    let staged = half_staging::serves(targets, weights);
    let probability_staged = size_of::<S>() == 2 && targets.is_probability();
    let shift = shift.unwrap_or_else(|| normalizer.denominator.ln());
    let shift = if staged {
        half_staging::rounded::<S>(shift)
    } else {
        shift
    };
    let log_probability = |class| {
        let value = load(class) - normalizer.maximum - shift;
        if staged || probability_staged {
            half_staging::rounded::<S>(value)
        } else {
            value
        }
    };
    let smoothed = options.label_smoothing() > 0.0;

    match targets {
        Targets::Index(indices) if !weights.is_present() => {
            // Keep the incumbent expression: a multiply by one is not a no-op for NaN payloads.
            let target = indices.get(row) as usize;
            let smooth = if smoothed {
                -sum(classes, log_probability)
            } else {
                S::Float::ZERO
            };
            let smooth = if staged {
                half_staging::rounded::<S>(smooth)
            } else {
                smooth
            };
            (-log_probability(target), smooth)
        }
        Targets::Index(indices) => {
            let target = indices.get(row) as usize;
            let smooth = if smoothed {
                -sum(classes, |class| weights.get(class) * log_probability(class))
            } else {
                S::Float::ZERO
            };
            (-(weights.get(target) * log_probability(target)), smooth)
        }
        Targets::Probability(probabilities) => {
            // Smoothing moves the target toward uniform before the class weight applies.
            let (alpha, beta) = coefficients::<S::Float>(options, classes);
            let probabilities = probabilities.row(row);
            let total = sum(classes, |class| {
                if probability_staged {
                    return probability_product::<S>(
                        log_probability(class),
                        (
                            probabilities.get(class),
                            weights.is_present().then(|| weights.get(class)),
                        ),
                        smoothed.then_some((alpha, beta)),
                    );
                }
                let probability = if smoothed {
                    probabilities.get(class) * alpha + beta
                } else {
                    probabilities.get(class)
                };
                let product = log_probability(class) * probability;
                if weights.is_present() {
                    product * weights.get(class)
                } else {
                    product
                }
            });
            (-total, S::Float::ZERO)
        }
    }
}

fn probability_product<S: Storage>(
    logarithm: S::Float,
    (target, weight): (S::Float, Option<S::Float>),
    smoothing: Option<(S::Float, S::Float)>,
) -> S::Float {
    let target = match smoothing {
        Some((alpha, beta)) => {
            half_staging::rounded::<S>(half_staging::rounded::<S>(target * alpha) + beta)
        }
        None => target,
    };
    let product = half_staging::rounded::<S>(logarithm * target);
    match weight {
        Some(weight) => half_staging::rounded::<S>(product * weight),
        None => product,
    }
}

fn probability_sum<S: Storage>(
    options: CrossEntropyOptions,
    call: &KernelCall<'_>,
    (geometry, weights, statistics): (Geometry, ClassWeights<'_, S>, Output<S::Float>),
) -> S::Float {
    let source = ReadSpan::<S>::new(call.inputs()[0].as_ptr(), call.inputs()[0].spec().layout);
    let targets = ReadSpan::<S>::new(call.inputs()[1].as_ptr(), call.inputs()[1].spec().layout);
    let coefficients = coefficients::<S::Float>(options, geometry.classes);
    let smoothing = (options.label_smoothing() > 0.0).then_some(coefficients);

    let total = sum(call.inputs()[0].spec().layout.numel(), |index| {
        let class = index / geometry.spatial % geometry.classes;
        let row = index / (geometry.spatial * geometry.classes) * geometry.spatial
            + index % geometry.spatial;
        let logarithm = half_staging::rounded::<S>(
            source.get(index).widen() - statistics.get(2 * row) - statistics.get(2 * row + 1),
        );
        probability_product::<S>(
            logarithm,
            (
                targets.get(index).widen(),
                weights.is_present().then(|| weights.get(class)),
            ),
            smoothing,
        )
    });

    let loss = -half_staging::rounded::<S>(total);
    if options.reduction() == LossReduction::Mean {
        let divisor = if geometry.rows == 0 || geometry.classes == 0 {
            S::Float::NAN
        } else {
            S::Float::from_f64(geometry.rows as f64)
        };
        loss / divisor
    } else {
        loss
    }
}

fn combine<S: Storage>(
    terms: (CrossEntropyOptions, Targets<'_, S>, usize),
    loss: (S::Float, S::Float),
    staged: bool,
) -> S::Float {
    let (options, targets, classes) = terms;
    if options.label_smoothing() > 0.0 && !targets.is_probability() {
        let (alpha, beta) = coefficients::<S::Float>(options, classes);
        if staged {
            half_staging::combine::<S>(loss, (alpha, beta))
        } else {
            alpha * loss.0 + beta * loss.1
        }
    } else {
        loss.0
    }
}
