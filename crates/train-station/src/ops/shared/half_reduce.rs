//! Half-source adapter for the existing canonical F32 reduction bodies.
//!
//! Loads widen to F32 with no conversion tensor. The canonical tree is unchanged.
//! The published value is that F32 total, or one rounding back to the source half.

use crate::dtype::{BF16_DTYPE, Bf16, Dtype, DtypeIdentity, F16, F16_DTYPE, F32_DTYPE, Half};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{KernelCall, KernelSignature};
use crate::layout::Layout;
use crate::operation::{InferredOutputs, TensorSpec};
use crate::ops::{
    shared::canonical::{
        BLOCK, block_spans, combine_planned, reduce_blocks, spans_cover, strided_block,
    },
    shared::rank_slots::Slots,
    shared::reduction::{ReduceOptions, Reduction},
};
use crate::runtime::CPU_DEVICE;
use crate::tensor::Tensor;

#[inline]
pub(crate) fn is_half(identity: DtypeIdentity) -> bool {
    identity == F16_DTYPE.identity() || identity == BF16_DTYPE.identity()
}

/// Default result of a half reduction: the same half, after the F32 tree.
#[inline]
pub(crate) fn result_dtype(input: DtypeIdentity) -> Option<&'static Dtype> {
    if input == F16_DTYPE.identity() {
        Some(&F16_DTYPE)
    } else if input == BF16_DTYPE.identity() {
        Some(&BF16_DTYPE)
    } else {
        None
    }
}

/// Half CPU reduction whose output is the source half or the explicit F32 total.
#[allow(clippy::too_many_arguments)] // Input, axes, result dtype, and the operation name.
pub(crate) fn infer_output(
    input: &TensorSpec<&Layout>,
    options: &ReduceOptions,
    dtype: &'static Dtype,
    name: &str,
) -> Result<InferredOutputs, TensorError> {
    if input.device != CPU_DEVICE {
        return Err(TensorError::new(
            ErrorKind::Device,
            format!("{name} requires cpu"),
        ));
    }

    let plan = Reduction::prepare(input.shape(), options)?;
    let layout = Layout::from_shape(plan.output_shape(), dtype.element_stride())?;

    Ok(InferredOutputs::one(TensorSpec::new(
        dtype.identity(),
        layout,
        CPU_DEVICE,
    )))
}

/// Widen a half cotangent so the broadcast and scale run in F32. Other seeds stay put.
pub(crate) fn widened_seed(seed: &Tensor) -> Result<Option<Tensor>, TensorError> {
    if is_half(seed.dtype().identity()) {
        Ok(Some(seed.cast(&F32_DTYPE)?))
    } else {
        Ok(None)
    }
}

pub(crate) fn supports(options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
    let ([input], [output]) = (signature.inputs, signature.outputs) else {
        return false;
    };

    let wide = output.dtype == F32_DTYPE.identity() && output.layout.element_stride() == 4;
    let narrow = output.dtype == input.dtype && output.layout.element_stride() == 2;

    is_half(input.dtype)
        && input.layout.element_stride() == 2
        && input.device == CPU_DEVICE
        && output.device == CPU_DEVICE
        && (wide || narrow)
        && output.layout.is_contiguous()
        && output.layout.byte_offset() == 0
        && Reduction::prepare(input.shape(), options)
            .is_ok_and(|plan| plan.output_shape() == output.shape())
}

/// `MODE` of [`execute`]: the sum of the elements.
pub(crate) const SUM: u8 = 0;
/// `MODE` of [`execute`]: the product of the elements.
pub(crate) const PRODUCT: u8 = 1;
/// `MODE` of [`execute`]: the sum divided by the reduced extent.
pub(crate) const MEAN: u8 = 2;

/// `MODE` is [`SUM`], [`PRODUCT`] or [`MEAN`]. Source widening does not allocate a conversion tensor.
pub(crate) fn execute<const MODE: u8>(
    call: &mut KernelCall<'_>,
    options: &ReduceOptions,
) -> Result<(), TensorError> {
    if call.inputs()[0].spec().dtype == F16_DTYPE.identity() {
        run::<F16, MODE>(
            call,
            &Reduction::prepare(call.inputs()[0].spec().shape(), options)?,
            finish::<MODE>,
        )
    } else {
        run::<Bf16, MODE>(
            call,
            &Reduction::prepare(call.inputs()[0].spec().shape(), options)?,
            finish::<MODE>,
        )
    }
}

fn finish<const MODE: u8>(total: f32, extent: usize) -> f32 {
    if MODE == MEAN {
        // An empty reduced domain is NaN, the same publication as the default mean.
        if extent == 0 {
            f32::NAN
        } else {
            (f64::from(total) / extent as f64) as f32
        }
    } else {
        total
    }
}

pub(crate) fn rows(
    call: &mut KernelCall<'_>,
    plan: &Reduction,
    finish: fn(f32, usize) -> f32,
) -> Result<(), TensorError> {
    if call.inputs()[0].spec().dtype == F16_DTYPE.identity() {
        run::<F16, 0>(call, plan, finish)
    } else {
        run::<Bf16, 0>(call, plan, finish)
    }
}

struct Job<'a> {
    source: *const u8,
    output: *mut u8,
    narrow: bool,
    layout: &'a crate::tensor::Layout,
    plan: &'a Reduction,
}
// SAFETY: the input lease lives through run_ranked and is immutable.
unsafe impl Send for Job<'_> {}
// SAFETY: ranks own disjoint output rows or explicitly disjoint partial slots.
unsafe impl Sync for Job<'_> {}
impl Job<'_> {
    fn store<H: Half>(&self, row: usize, value: f32) {
        // SAFETY: this rank owns one packed output slot. `narrow` selects the half
        // encoding supports admitted; otherwise the slot is F32.
        unsafe {
            if self.narrow {
                self.output.cast::<H>().add(row).write(H::narrow(value));
            } else {
                self.output.cast::<f32>().add(row).write(value);
            }
        }
    }

    fn part<H: Half, const MODE: u8>(&self, row: usize, range: (usize, usize)) -> f32 {
        let extent = self.plan.reduced_extent();
        let packed = self.plan.packed_suffix(self.layout);
        let axes = self.plan.reduced();
        let start = range.0 * BLOCK;

        let mut coordinates = crate::ops::shared::small::Small::<usize, 8>::filled(
            if packed { 0 } else { axes.len() },
            0,
        );
        let mut remaining = start;
        if !packed {
            for (slot, &axis) in axes.iter().enumerate().rev() {
                let dimension = self.layout.shape()[axis].max(1);
                coordinates.as_mut_slice()[slot] = remaining % dimension;
                remaining /= dimension;
            }
        }

        let mut offset = self.plan.element_offset(self.layout, (row, start));

        let mut load = |_index| {
            // SAFETY: the canonical loader visits consecutive initialized elements of this row.
            let value = unsafe { self.source.add(offset).cast::<H>().read_unaligned() }.widen();

            if packed {
                offset += 2;
            } else {
                for (slot, &axis) in axes.iter().enumerate().rev() {
                    let coordinate = &mut coordinates.as_mut_slice()[slot];
                    if *coordinate + 1 < self.layout.shape()[axis] {
                        *coordinate += 1;
                        offset = offset.wrapping_add_signed(self.layout.byte_strides()[axis]);
                        break;
                    }
                    offset = offset.wrapping_sub_signed(
                        *coordinate as isize * self.layout.byte_strides()[axis],
                    );
                    *coordinate = 0;
                }
            }

            value
        };

        if MODE == PRODUCT {
            crate::ops::product::tree::product_blocks(extent, range, &mut load)
        } else {
            reduce_blocks(range, |block| strided_block(extent, block, &mut load))
        }
    }
}

fn run<H: Half, const MODE: u8>(
    call: &mut KernelCall<'_>,
    plan: &Reduction,
    finish: fn(f32, usize) -> f32,
) -> Result<(), TensorError> {
    let narrow = call.outputs()[0].spec().dtype != F32_DTYPE.identity();
    let output = call.outputs()[0].as_mut_ptr();
    let input = call.inputs()[0];

    let job = Job {
        source: input.as_ptr(),
        output,
        narrow,
        layout: input.spec().layout,
        plan,
    };

    let extent = plan.reduced_extent();
    let blocks = extent.div_ceil(BLOCK);
    let workers = call
        .configuration()
        .map_or(1, |config| config.workers().max(1));
    let chunk = call
        .configuration()
        .map_or(0, |config| u32::from(config.tile_k()));

    if plan.output_count() >= workers as usize {
        return call.run_ranked(workers as usize, |rank| {
            for row in rank * plan.output_count() / workers as usize
                ..(rank + 1) * plan.output_count() / workers as usize
            {
                job.store::<H>(row, finish(job.part::<H, MODE>(row, (0, blocks)), extent));
            }
        });
    }

    let team = if spans_cover(blocks, workers, chunk) {
        workers
    } else {
        1
    };
    let (spans, count) = block_spans(blocks, team, chunk);

    for row in 0..plan.output_count() {
        let mut partials = [(0, 0, if MODE == PRODUCT { 1.0 } else { 0.0 }); 4];
        let slots = Slots::new(partials.as_mut_ptr());
        call.run_ranked(count, |rank| {
            let span = spans[rank];
            slots.write(
                rank,
                (
                    span.lo,
                    span.hi,
                    job.part::<H, MODE>(row, (span.lo, span.hi)),
                ),
            );
        })?;

        let total = if MODE == PRODUCT {
            crate::ops::product::tree::combine_product(blocks, &partials[..count])
        } else {
            combine_planned(blocks, &partials[..count])
        };
        job.store::<H>(row, finish(total, extent));
    }

    Ok(())
}
