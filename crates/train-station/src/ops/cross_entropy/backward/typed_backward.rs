//! Typed final-lease VJP, retaining the probability composite's half publication boundaries.
//!
//! Class weights and probability targets use the log-softmax backward ordering
//! (`cotangent - exp(log_probability) * total`); the unweighted class-index rows keep their
//! direct form.

use crate::dtype::{Bf16, F16, F64_DTYPE};
use crate::execution::Value;
use crate::ops::{
    shared::adjoint::pointwise::preferred_isa,
    shared::adjoint::schedule::{RowWork, checkout_for, for_rows, publish_checked},
    shared::canonical::CanonicalFloat,
    shared::simd::Isa,
    shared::span::ReadSpan,
};
use crate::{F32_DTYPE, Tensor, TensorError};

use crate::ops::{
    cross_entropy::kernels::half_staging,
    cross_entropy::kernels::typed::{average, coefficients},
    cross_entropy::kernels::typed_float::{Float, Output, Storage},
    cross_entropy::kernels::typed_row::{Row, Rows},
    cross_entropy::operand::{ClassWeights, Targets},
    cross_entropy::{CrossEntropyOptions, Geometry, LossReduction},
};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::direct_rows::exponentials;
use super::source_total;

/// Saved logits, targets, row statistics and the optional class weight.
pub(in crate::ops::cross_entropy) type Saved<'a> =
    (&'a Tensor, &'a Tensor, &'a Tensor, Option<&'a Tensor>);

pub(in crate::ops::cross_entropy) fn gradient(
    options: CrossEntropyOptions,
    seed: &Tensor,
    saved: Saved<'_>,
) -> Result<Tensor, TensorError> {
    let dtype = saved.0.dtype().identity();
    if dtype == F32_DTYPE.identity() {
        run::<f32>(options, seed, saved)
    } else if dtype == F64_DTYPE.identity() {
        run::<f64>(options, seed, saved)
    } else if dtype == crate::F16_DTYPE.identity() {
        run::<F16>(options, seed, saved)
    } else {
        run::<Bf16>(options, seed, saved)
    }
}

/// Everything one row needs; rows are independent and write disjoint outputs.
struct Context<'a, S: Storage> {
    options: CrossEntropyOptions,
    geometry: Geometry,
    source: Rows<'a, S>,
    targets: Targets<'a, S>,
    weights: ClassWeights<'a, S>,
    statistics: ReadSpan<'a, S::Float>,
    seed: ReadSpan<'a, S>,
    output: Output<S>,
    divisor: f64,
    alpha: S::Float,
    beta: S::Float,
    features: crate::runtime::CpuFeatures,
    isa: Option<Isa>,
}

fn run<S: Storage>(
    options: CrossEntropyOptions,
    seed: &Tensor,
    (source, target, statistics, weight): Saved<'_>,
) -> Result<Tensor, TensorError> {
    let source_lease = Value::realize(source.value())?;
    let target_lease = Value::realize(target.value())?;
    // Realization validates every index before gradient allocation or publication.
    let statistics_lease = Value::realize(statistics.value())?;
    let seed_lease = Value::realize(seed.value())?;
    let weight_lease = weight
        .map(|weight| Value::realize(weight.value()))
        .transpose()?;
    let runtime = source.value().runtime();
    let mut checked = checkout_for::<S>(runtime, source.shape(), source.value().dtype())?;

    let geometry = Geometry::bound(source.shape(), statistics.shape()[0]);
    let (alpha, beta) = coefficients::<S::Float>(options, geometry.classes);
    let targets = Targets::<S>::bind(
        target_lease.as_ptr(),
        target.layout(),
        target.dtype().identity(),
    );
    let weights = ClassWeights::<S>::bind(
        weight
            .zip(weight_lease.as_ref())
            .map(|(weight, lease)| (lease.as_ptr(), weight.layout())),
    );
    let divisor = if options.reduction() == LossReduction::Mean {
        targets.mean_divisor(weights, (options.ignore_index(), geometry))
    } else {
        1.0
    };

    let context = Context {
        options,
        geometry,
        source: Rows::<S>::new(source_lease.as_ptr(), source.layout()),
        targets,
        weights,
        statistics: ReadSpan::new(statistics_lease.as_ptr(), statistics.layout()),
        seed: ReadSpan::new(seed_lease.as_ptr(), seed.layout()),
        output: Output::<S>::new(checked.allocation.as_mut_ptr()),
        divisor,
        alpha,
        beta,
        features: runtime.cpu_features(),
        isa: preferred_isa(runtime),
    };

    for_rows(
        RowWork {
            runtime,
            jobs: geometry.rows,
            elements: source.numel(),
            bytes: (source.numel() as u64)
                .saturating_mul(2 * size_of::<S>() as u64)
                .saturating_add(
                    (geometry.rows as u64).saturating_mul(
                        8 + 2 * size_of::<S::Float>() as u64 + size_of::<S>() as u64,
                    ),
                ),
            flops_per_element: 8,
            kernel_name: "cross_entropy_vjp_cpu_scalar",
        },
        |row| context.row(row),
    )?;

    Ok(publish_checked(runtime, checked))
}

/// One finite row of the log-softmax backward.
struct OrderedRow<'data, 'cot, S: Storage> {
    source: Row<S>,
    maximum: S::Float,
    denominator: S::Float,
    cotangent: &'cot Cotangent<'data, S>,
}

/// One finite unweighted class-index row of the direct backward.
struct DirectRow<'data, 'cot, S: Storage> {
    source: Row<S>,
    target: usize,
    maximum: S::Float,
    denominator: S::Float,
    scale: S::Float,
    cotangent: &'cot Cotangent<'data, S>,
}

impl<S: Storage> Context<'_, S> {
    fn row(&self, row: usize) {
        let source = self.source.row(row);
        let maximum = self.statistics.get(row * 2);

        if self.targets.is_ignored(row, self.options.ignore_index()) || !maximum.is_finite() {
            let value = if maximum.is_finite() {
                S::Float::ZERO
            } else {
                S::Float::NAN
            };
            for class in 0..self.geometry.classes {
                self.output
                    .store(self.geometry.index(row, class), S::narrow(value));
            }
            return;
        }

        let denominator = self.statistics.get(row * 2 + 1);
        let seed = self
            .seed
            .get(if self.options.reduction() == LossReduction::None {
                row
            } else {
                0
            })
            .widen();

        if half_staging::serves(self.targets, self.weights) {
            self.half_index(row, (source, seed));
            return;
        }

        let scale = if self.options.reduction() == LossReduction::Mean {
            average(seed, self.divisor)
        } else {
            seed
        };
        let cotangent = Cotangent::new(self, row, seed);
        let statistics = (maximum, denominator);

        match self.targets {
            Targets::Index(indices)
                if !self.weights.is_present()
                    && seed.is_finite()
                    && seed != S::Float::ZERO
                    && scale != S::Float::ZERO =>
            {
                let target = indices.get(row) as usize;
                self.direct(
                    row,
                    DirectRow {
                        source,
                        target,
                        maximum: statistics.0,
                        denominator: statistics.1,
                        scale,
                        cotangent: &cotangent,
                    },
                )
            }
            _ => self.ordered(
                row,
                OrderedRow {
                    source,
                    maximum: statistics.0,
                    denominator: statistics.1,
                    cotangent: &cotangent,
                },
            ),
        }
    }

    fn half_index(&self, row: usize, (source, seed): (Row<S>, S::Float)) {
        let Targets::Index(indices) = self.targets else {
            unreachable!("half class-index row");
        };
        let target = indices.get(row) as usize;
        let mut nll = if self.options.label_smoothing() > 0.0 {
            half_staging::rounded::<S>(seed * self.alpha)
        } else {
            seed
        };
        let mut smooth = if self.options.label_smoothing() > 0.0 {
            half_staging::rounded::<S>(seed * self.beta)
        } else {
            S::Float::ZERO
        };

        if self.options.reduction() == LossReduction::Mean {
            let divisor = half_staging::rounded::<S>(S::Float::from_f64(self.divisor));
            nll = half_staging::rounded::<S>(nll / divisor);
            // Smoothing divides by an I64 scalar in F32 opmath, without NLL's
            // stored half total-weight boundary.
            smooth = half_staging::rounded::<S>(smooth / S::Float::from_f64(self.divisor));
        }

        let cotangent = |class| {
            let value = if class == target {
                -nll
            } else {
                S::Float::ZERO
            };
            if self.options.label_smoothing() > 0.0 {
                half_staging::rounded::<S>(value - smooth)
            } else {
                value
            }
        };
        let total = source_total(self.features, self.geometry.classes, cotangent);
        let maximum = self.statistics.get(row * 2);
        let shift = half_staging::rounded::<S>(self.statistics.get(row * 2 + 1).ln());

        for class in 0..self.geometry.classes {
            let logged = half_staging::rounded::<S>(source.get(class) - maximum - shift);
            let value = cotangent(class) - logged.exp() * total;
            self.output
                .store(self.geometry.index(row, class), S::narrow(value));
        }
    }

    /// Log-softmax backward: the cotangent minus the probability times the cotangent total.
    fn ordered(&self, row: usize, work: OrderedRow<'_, '_, S>) {
        let OrderedRow {
            source,
            maximum,
            denominator,
            cotangent,
        } = work;

        let total = source_total(self.features, self.geometry.classes, |class| {
            cotangent.get(class)
        });
        let shift = if size_of::<S>() == 2 && self.targets.is_probability() {
            denominator
        } else {
            denominator.ln()
        };

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let (Some(isa), Some(packed), 4) = (self.isa, source.packed(), size_of::<S>()) {
            let origin = self.geometry.index(row, 0);
            let pointers = (packed.cast(), self.output.pointer_at(origin).cast());
            let offsets = (maximum.to_f64() as f32, shift.to_f64() as f32);
            // SAFETY: four-byte storage is F32; the packed logits and the dense output hold
            // this whole row, exclusive to this job, and the runtime's features admit `isa`.
            unsafe { exponentials(isa, (pointers, self.geometry.classes, offsets)) };
            for class in 0..self.geometry.classes {
                let probability = self.output.get(origin + class).widen();
                let value = cotangent.get(class) - probability * total;
                self.output.store(origin + class, S::narrow(value));
            }
            return;
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let _ = self.isa;

        for class in 0..self.geometry.classes {
            let log_probability = source.get(class) - maximum - shift;
            let log_probability = if size_of::<S>() == 2 && self.targets.is_probability() {
                half_staging::rounded::<S>(log_probability)
            } else {
                log_probability
            };
            let value = cotangent.get(class) - log_probability.exp() * total;
            self.output
                .store(self.geometry.index(row, class), S::narrow(value));
        }
    }

    /// Probability minus smoothed one-hot target, scaled by the row seed. An exact zero
    /// recovers its IEEE sign from the ordered form, matching the native rounding.
    fn direct(&self, row: usize, work: DirectRow<'_, '_, S>) {
        let DirectRow {
            source,
            target,
            maximum,
            denominator,
            scale,
            cotangent,
        } = work;

        let mut recovery = None;
        let mut shift = None;
        for class in 0..self.geometry.classes {
            let input = source.get(class);
            let probability = (input - maximum).exp() / denominator;
            let smoothed_target = if class == target {
                self.alpha + self.beta
            } else {
                self.beta
            };
            let direct = (probability - smoothed_target) * scale;
            let value = if direct == S::Float::ZERO {
                let total = *recovery.get_or_insert_with(|| {
                    source_total(self.features, self.geometry.classes, |class| {
                        cotangent.get(class)
                    })
                });
                if total.is_finite() {
                    let shift = *shift.get_or_insert_with(|| denominator.ln());
                    let ordered = cotangent.get(class) - (input - maximum - shift).exp() * total;
                    if ordered == S::Float::ZERO {
                        ordered
                    } else {
                        direct
                    }
                } else {
                    direct
                }
            } else {
                direct
            };

            self.output
                .store(self.geometry.index(row, class), S::narrow(value));
        }
    }
}

/// Cotangent of one row's log-probabilities, before the softmax correction.
enum Cotangent<'a, S: Storage> {
    Index {
        weights: ClassWeights<'a, S>,
        target: usize,
        nll: S::Float,
        smooth: Option<S::Float>,
    },
    Probability {
        weights: ClassWeights<'a, S>,
        probabilities: Row<S>,
        seed: S::Float,
        smoothing: Option<(S::Float, S::Float)>,
        staged: bool,
    },
}

impl<'a, S: Storage> Cotangent<'a, S> {
    fn new(context: &Context<'a, S>, row: usize, seed: S::Float) -> Self {
        let options = context.options;
        let smoothed = options.label_smoothing() > 0.0;
        let average = |value| {
            if options.reduction() == LossReduction::Mean {
                average(value, context.divisor)
            } else {
                value
            }
        };

        match context.targets {
            Targets::Index(indices) => Self::Index {
                weights: context.weights,
                target: indices.get(row) as usize,
                nll: average(if smoothed { seed * context.alpha } else { seed }),
                smooth: smoothed.then(|| average(seed * context.beta)),
            },
            Targets::Probability(probabilities) => Self::Probability {
                weights: context.weights,
                probabilities: probabilities.row(row),
                seed: if size_of::<S>() == 2 {
                    half_staging::rounded::<S>(average(seed))
                } else {
                    average(seed)
                },
                smoothing: smoothed.then_some((context.alpha, context.beta)),
                staged: size_of::<S>() == 2,
            },
        }
    }

    fn get(&self, class: usize) -> S::Float {
        match self {
            Self::Index {
                weights,
                target,
                nll,
                smooth,
            } => index_cotangent(*weights, class, (*target, *nll, *smooth)),
            Self::Probability {
                weights,
                probabilities,
                seed,
                smoothing,
                staged,
            } => {
                if *staged {
                    let probability = match smoothing {
                        Some((alpha, beta)) => half_staging::rounded::<S>(
                            half_staging::rounded::<S>(probabilities.get(class) * *alpha) + *beta,
                        ),
                        None => probabilities.get(class),
                    };
                    let factor = if weights.is_present() {
                        half_staging::rounded::<S>(-*seed * weights.get(class))
                    } else {
                        -*seed
                    };
                    return half_staging::rounded::<S>(factor * probability);
                }

                let probability = probabilities.get(class);
                let probability = match smoothing {
                    Some((alpha, beta)) => probability * *alpha + *beta,
                    None => probability,
                };
                let weighted = if weights.is_present() {
                    *seed * weights.get(class)
                } else {
                    *seed
                };

                -(weighted * probability)
            }
        }
    }
}

fn index_cotangent<S: Storage>(
    weights: ClassWeights<'_, S>,
    class: usize,
    (target, nll, smooth): (usize, S::Float, Option<S::Float>),
) -> S::Float {
    if !weights.is_present() {
        let nll = if class == target {
            -nll
        } else {
            S::Float::ZERO
        };
        return match smooth {
            Some(smooth) => nll + -smooth,
            None => nll,
        };
    }

    let target_term = if class == target {
        -(weights.get(class) * nll)
    } else {
        S::Float::ZERO
    };

    match smooth {
        Some(smooth) => target_term + -(weights.get(class) * smooth),
        None => target_term,
    }
}
