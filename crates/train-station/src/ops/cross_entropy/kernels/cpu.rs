//! Canonical normalizers and class-index losses without a log-softmax tensor.

use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, IsaLane, Kernel, KernelCall,
    KernelOutcome, KernelSignature, LiveSpan, cap_workers, elementwise_candidates,
    signature_access,
};
use crate::ops::cross_entropy::operand::{row_count, violation};
use crate::ops::cross_entropy::row::{ClassRows, packed_isa};
use crate::ops::cross_entropy::{
    CrossEntropyOptions, Geometry, IDENTITY, LossReduction, shapes_match,
};
use crate::ops::shared::canonical::{BLOCK, CanonicalFloat, LANES, reduce_blocks, strided_block};
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::row_walk::{SyncOut, for_output_rows};
use crate::ops::shared::simd::Isa;
use crate::ops::shared::span::ReadSpan;
use crate::{
    CPU_DEVICE, DtypeIdentity, ErrorKind, F32_DTYPE, I64_DTYPE, RuntimeBuilder, TensorError,
};

#[derive(Clone, Copy)]
pub(in crate::ops::cross_entropy) struct Statistics(pub(in crate::ops::cross_entropy) *mut f32);
// SAFETY: joined rows own disjoint output pairs; post-join readers observe initialized pairs.
unsafe impl Send for Statistics {}
// SAFETY: writes are row-disjoint and reading begins after the joined statistics phase.
unsafe impl Sync for Statistics {}

impl Statistics {
    #[inline]
    pub(in crate::ops::cross_entropy) fn get(self, row: usize) -> (f32, f32) {
        // SAFETY: each row is an initialized pair of the admitted statistics output.
        unsafe { (self.0.add(row * 2).read(), self.0.add(row * 2 + 1).read()) }
    }

    fn set(self, row: usize, (maximum, sum): (f32, f32)) {
        // SAFETY: this row owns both F32 output slots, and no reader runs until join.
        unsafe {
            self.0.add(row * 2).write(maximum);
            self.0.add(row * 2 + 1).write(sum);
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct CrossEntropyKernel(Option<Isa>);

macro_rules! cross_entropy_kernel {
    ($name:ident, $isa:expr, $description:literal) => {
        #[doc = $description]
        #[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
        pub struct $name;

        // SAFETY: the shared implementation validates the complete signature and host ISA.
        unsafe impl Kernel for $name {
            type Attributes = CrossEntropyOptions;

            fn supports(&self, options: &Self::Attributes, signature: KernelSignature<'_>) -> bool {
                CrossEntropyKernel($isa).supports(options, signature)
            }

            fn configurations(
                &self,
                options: &Self::Attributes,
                query: ConfigurationQuery<'_>,
            ) -> ConfigurationSet {
                CrossEntropyKernel($isa).configurations(options, query)
            }

            fn run(
                &self,
                options: &Self::Attributes,
                call: KernelCall<'_>,
            ) -> Result<KernelOutcome, TensorError> {
                CrossEntropyKernel($isa).run(options, call)
            }
        }
    };
}

cross_entropy_kernel!(
    CrossEntropyCpuScalarKernel,
    None,
    "Scalar floating class-index cross entropy."
);
cross_entropy_kernel!(
    CrossEntropyCpuSseKernel,
    Some(Isa::Sse),
    "SSE2 floating cross entropy with packed typed normalizers."
);
cross_entropy_kernel!(
    CrossEntropyCpuAvx2Kernel,
    Some(Isa::Avx2),
    "AVX2/FMA floating cross entropy with packed typed normalizers."
);
cross_entropy_kernel!(
    CrossEntropyCpuAvx512Kernel,
    Some(Isa::Avx512),
    "AVX-512 floating cross entropy with packed typed normalizers."
);

// SAFETY: supports checks complete floating logits, class-index or probability targets, the
// optional class weight and dense exclusive outputs;
// target indices are validated before workers access any class-dependent address.
unsafe impl Kernel for CrossEntropyKernel {
    type Attributes = CrossEntropyOptions;
    fn supports(&self, options: &CrossEntropyOptions, signature: KernelSignature<'_>) -> bool {
        let inputs = signature.inputs;
        let outputs = signature.outputs;
        if violation(options, inputs).is_some() || outputs.len() != 2 {
            return false;
        }

        let statistics = crate::ops::cross_entropy::statistics_dtype(inputs[0].dtype);
        let loss_shape_matches = if options.reduction() == LossReduction::None {
            shapes_match(inputs[0].shape(), outputs[0].shape())
        } else {
            outputs[0].shape().is_empty()
        };

        outputs.iter().all(|spec| {
            spec.device == CPU_DEVICE
                && spec.layout.is_contiguous()
                && spec.layout.byte_offset() == 0
        }) && outputs[0].dtype == inputs[0].dtype
            && outputs[0].layout.element_stride() == inputs[0].layout.element_stride()
            && outputs[1].dtype == statistics.identity()
            && outputs[1].layout.element_stride() == statistics.element_stride()
            && Isa::optional_available(self.0)
            && row_count(inputs[0].shape()).is_some_and(|rows| outputs[1].shape() == [rows, 2])
            && loss_shape_matches
    }

    fn configurations(
        &self,
        options: &CrossEntropyOptions,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        let signature = query.signature();
        let geometry =
            Geometry::bound(signature.inputs[0].shape(), signature.outputs[1].shape()[0]);
        let (logical_bytes, cache_bytes, _) = signature_access(signature);
        let count = signature.inputs[0].layout.numel();
        let storage_bytes = signature.inputs[0].layout.element_stride() as u16;
        let legacy = uses_packed_rows(
            signature.inputs[0].dtype,
            signature.inputs[1].dtype,
            signature.inputs.len(),
        );
        let input = signature.inputs[0];
        let isa = self.0.filter(|_| {
            input.layout.byte_strides()[usize::from(input.rank() > 1)]
                == input.layout.element_stride() as isize
        });
        let dtype_bytes = if !legacy && isa.is_some() {
            storage_bytes.max(4)
        } else {
            storage_bytes
        };

        let spec = ElementwiseSpec {
            isa: isa.map_or(IsaLane::Scalar, Isa::lane),
            span: if isa.is_some() {
                LiveSpan::ContiguousInner
            } else {
                LiveSpan::Packed
            },
            numel: count.max(geometry.rows),
            worker_limit: cap_workers(query)
                .min(geometry.rows.min(u32::MAX as usize) as u32)
                .max(1),
            flops_per_element: 12,
            logical_bytes,
            issued_bytes: (count as u64)
                .saturating_mul(if options.label_smoothing() > 0.0 {
                    3 * u64::from(storage_bytes)
                } else {
                    2 * u64::from(storage_bytes)
                })
                .saturating_add((geometry.rows as u64).saturating_mul(48)),
            cache_bytes,
            dtype_bytes,
            proposal: query.proposal(),
        };
        let candidates = elementwise_candidates(spec);

        if legacy || self.0.is_none() {
            return candidates;
        }
        // Preserve the existing force-by-kernel scalar behavior. The new vector body
        // requires its named schedule until the performance owner promotes it.
        let mut result = elementwise_candidates(ElementwiseSpec {
            isa: IsaLane::Scalar,
            span: LiveSpan::Packed,
            dtype_bytes: storage_bytes,
            ..spec
        });

        if isa.is_some()
            && matches!(
                query.proposal().mode,
                crate::kernel::ConfigurationMode::Seed
            )
        {
            for candidate in candidates
                .as_slice()
                .iter()
                .filter(|candidate| {
                    candidate.workers() == 1
                        && candidate.tail() == crate::kernel::TailStrategy::ScalarCleanup
                })
                .take(1)
            {
                let _ = result.push(candidate.force_alias("typed-vector-serial"));
            }
        }

        result
    }

    fn run(
        &self,
        options: &CrossEntropyOptions,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        if !uses_packed_rows(
            call.inputs()[0].spec().dtype,
            call.inputs()[1].spec().dtype,
            call.inputs().len(),
        ) {
            let isa = call
                .configuration()
                .filter(|configuration| configuration.isa() != IsaLane::Scalar)
                .and(self.0);
            return super::typed::run(*options, isa, &mut call);
        }

        let source = ClassRows::new(call.inputs()[0].as_ptr(), call.inputs()[0].spec().layout);
        let isa = packed_isa(call.inputs()[0].spec().layout, self.0);
        let target =
            ReadSpan::<i64>::new(call.inputs()[1].as_ptr(), call.inputs()[1].spec().layout);
        let geometry = Geometry::bound(
            call.inputs()[0].spec().layout.shape(),
            call.inputs()[1].spec().layout.numel(),
        );
        let valid = validate_targets(|row| target.get(row), geometry, options.ignore_index())?;
        let output = SyncOut::new(call.outputs()[0].as_mut_ptr());
        let statistics = Statistics(call.outputs()[1].as_mut_ptr().cast());
        let coefficients = options.coefficients(geometry.classes);
        let smoothed = options.label_smoothing() > 0.0;

        for_output_rows(&call, geometry.rows, |row| {
            let classes = source.row(row);
            let ignored = target.get(row) == options.ignore_index();

            if ignored {
                // Only the normalizability class is needed by the ignored-row VJP.
                let mut maximum = f32::NEG_INFINITY;
                for class in 0..geometry.classes {
                    let value = classes.get(class);
                    if value.is_nan() {
                        maximum = f32::NAN;
                        break;
                    }
                    if value > maximum {
                        maximum = value;
                    }
                }
                statistics.set(row, (maximum, 0.0));
            } else {
                let normalizer = classes.normalizer(isa);
                statistics.set(row, (normalizer.max, normalizer.sum));
            }

            if options.reduction() == LossReduction::None {
                let loss = row_loss(
                    (source, target),
                    (statistics, geometry),
                    (row, smoothed, options.ignore_index()),
                );
                output.store(0, row, combine(loss, coefficients, smoothed));
            }
        })?;

        if options.reduction() != LossReduction::None {
            let total = reduce_blocks((0, geometry.rows.div_ceil(BLOCK)), |block| {
                let mut lanes = [LossPair::ZERO; LANES];
                let start = block * BLOCK;
                for row in start..geometry.rows.min(start + BLOCK) {
                    let loss = row_loss(
                        (source, target),
                        (statistics, geometry),
                        (row, smoothed, options.ignore_index()),
                    );
                    let lane = (row - start) % LANES;
                    lanes[lane] = lanes[lane] + loss;
                }

                let mut width = LANES / 2;
                while width > 0 {
                    for lane in 0..width {
                        lanes[lane] = lanes[lane] + lanes[lane + width];
                    }
                    width /= 2;
                }

                lanes[0]
            });

            let total = if options.reduction() == LossReduction::Mean {
                LossPair(
                    (f64::from(total.0) / valid as f64) as f32,
                    (f64::from(total.1) / valid as f64) as f32,
                )
            } else {
                total
            };

            output.store(0, 0, combine(total, coefficients, smoothed));
        }

        Ok(KernelOutcome::Ready)
    }
}

/// The packed F32 row kernels serve unweighted class-index losses over I64 targets; every
/// other operand combination runs on the typed rows.
fn uses_packed_rows(logits: DtypeIdentity, target: DtypeIdentity, operands: usize) -> bool {
    logits == F32_DTYPE.identity() && target == I64_DTYPE.identity() && operands == 2
}

pub(in crate::ops::cross_entropy) fn validate_targets(
    target: impl Fn(usize) -> i64,
    geometry: Geometry,
    ignore_index: i64,
) -> Result<usize, TensorError> {
    let mut valid = 0;
    for row in 0..geometry.rows {
        let class = target(row);
        if class == ignore_index {
            continue;
        }
        if class < 0 || class as u64 >= geometry.classes as u64 {
            return Err(TensorError::new(
                ErrorKind::Index,
                format!("cross_entropy target {class} is outside the class range at index {row}"),
            ));
        }
        valid += 1;
    }

    Ok(valid)
}

#[derive(Clone, Copy)]
struct LossPair(f32, f32);
impl std::ops::Add for LossPair {
    type Output = Self;
    #[inline]
    fn add(self, right: Self) -> Self {
        Self(self.0 + right.0, self.1 + right.1)
    }
}

impl CanonicalFloat for LossPair {
    const ZERO: Self = Self(0.0, 0.0);
}

fn row_loss(
    (source, target): (ClassRows<'_>, ReadSpan<'_, i64>),
    (statistics, geometry): (Statistics, Geometry),
    (row, smoothed, ignore_index): (usize, bool, i64),
) -> LossPair {
    let target = target.get(row);
    if target == ignore_index {
        return LossPair::ZERO;
    }

    let (maximum, sum) = statistics.get(row);
    let source = source.row(row);
    let shift = sum.ln();
    let nll = -log_probability(source.get(target as usize), maximum, shift);
    let smooth = if smoothed {
        -reduce_blocks((0, geometry.classes.div_ceil(BLOCK)), |block| {
            strided_block(geometry.classes, block, |class| {
                log_probability(source.get(class), maximum, shift)
            })
        })
    } else {
        0.0
    };

    LossPair(nll, smooth)
}

#[inline]
fn log_probability(value: f32, maximum: f32, shift: f32) -> f32 {
    if maximum.is_finite() {
        value - maximum - shift
    } else {
        f32::NAN
    }
}

#[inline]
fn combine(loss: LossPair, (alpha, beta): (f32, f32), smoothed: bool) -> f32 {
    if smoothed {
        alpha * loss.0 + beta * loss.1
    } else {
        loss.0
    }
}

pub(in crate::ops::cross_entropy) fn install(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    for (name, isa) in [
        ("cross_entropy_cpu_scalar", None),
        ("cross_entropy_cpu_avx512", Some(Isa::Avx512)),
        ("cross_entropy_cpu_avx2", Some(Isa::Avx2)),
        ("cross_entropy_cpu_sse", Some(Isa::Sse)),
    ] {
        register_cpu_kernel(
            builder,
            IDENTITY,
            (name, "1.0.0"),
            (isa, PrioritySlot::F32),
            CrossEntropyKernel(isa),
        )?;
    }

    Ok(())
}
