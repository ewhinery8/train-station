//! Separately rounded Add blocks feeding canonical softmax statistics.

use std::mem::MaybeUninit;

use crate::kernel::{IsaLane, KernelCall, partition_contiguous};
use crate::ops::shared::axis_rows::{ReducedAxis, along, row_origin};
use crate::ops::shared::canonical::BLOCK;
use crate::ops::shared::canonical::maxsum::{MaxSum, packed_max_sum, reduce_range};
use crate::ops::shared::drivers::packed_binary_tile;
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::ops::shared::math::exp::exp_lanes;
use crate::ops::shared::simd::Isa;
use crate::{Layout, TensorError};

/// The two existing, separately rounded row formulas.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Kind {
    Softmax,
    LogSoftmax,
}

impl Kind {
    #[inline]
    pub(crate) const fn identity(self) -> &'static str {
        match self {
            Self::Softmax => "structured_add_softmax",
            Self::LogSoftmax => "structured_add_log_softmax",
        }
    }
}

/// Immutable broadcast maps and axis facts established at plan binding.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Region<'a> {
    pub mappings: &'a [Layout; 2],
    pub operands: [usize; 2],
    pub axis: ReducedAxis,
    pub kind: Kind,
}

pub(crate) fn run(
    call: &mut KernelCall<'_>,
    region: Region<'_>,
    projected: [Option<usize>; 2],
) -> Result<(), TensorError> {
    if region.axis.extent == 0 || region.axis.rows == 0 {
        return Ok(());
    }

    let configuration = call.configuration().expect("structured row configuration");
    let sources = region
        .operands
        .map(|operand| call.inputs()[operand].as_ptr());
    let destinations = projected.map(|ordinal| {
        ordinal.map_or(std::ptr::null_mut(), |ordinal| {
            call.outputs()[ordinal].as_mut_ptr()
        })
    });
    let output_layouts =
        projected.map(|ordinal| ordinal.map(|ordinal| call.outputs()[ordinal].spec().layout));

    let job = Job {
        region,
        sources,
        destinations,
        output_layouts,
        isa: configuration.isa(),
    };

    let workers = configuration.workers() as usize;
    call.run_ranked(workers, |rank| {
        let (start, end) = partition_contiguous(region.axis.rows, rank, workers);
        for row in start..end {
            match region.kind {
                Kind::Softmax => job.row::<false>(row),
                Kind::LogSoftmax => job.row::<true>(row),
            }
        }
    })
}

struct Job<'a> {
    region: Region<'a>,
    sources: [*const u8; 2],
    destinations: [*mut u8; 2],
    output_layouts: [Option<&'a Layout>; 2],
    isa: IsaLane,
}
// SAFETY: immutable source leases survive the joined invocation; each rank owns
// disjoint logical rows of both exclusive outputs, including signed input maps.
unsafe impl Sync for Job<'_> {}

impl Job<'_> {
    fn row<const LOG: bool>(&self, row: usize) {
        let axis = self.region.axis;
        let isa = match self.isa {
            IsaLane::Sse => Some(Isa::Sse),
            IsaLane::Avx2 => Some(Isa::Avx2),
            IsaLane::Avx512 => Some(Isa::Avx512),
            _ => None,
        };

        let inputs = std::array::from_fn(|operand| {
            let layout = &self.region.mappings[operand];
            Span {
                pointer: self.sources[operand],
                origin: row_origin(
                    layout.shape(),
                    layout.byte_strides(),
                    layout.byte_offset(),
                    axis.axis,
                    row,
                ),
                stride: layout.byte_strides().get(axis.axis).copied().unwrap_or(0),
            }
        });

        let outputs = std::array::from_fn::<_, 2, _>(|stage| {
            self.output_layouts[stage].map(|layout| Span {
                pointer: self.destinations[stage],
                origin: row_origin(
                    layout.shape(),
                    layout.byte_strides(),
                    layout.byte_offset(),
                    axis.axis,
                    row,
                ),
                stride: layout.byte_strides().get(axis.axis).copied().unwrap_or(0),
            })
        });

        let mut block = Block {
            values: [MaybeUninit::uninit(); BLOCK],
            gathered: [[MaybeUninit::uninit(); BLOCK]; 2],
        };

        let normalizer = reduce_range(0, axis.extent.div_ceil(BLOCK), |ordinal| {
            let start = ordinal * BLOCK;
            let count = (axis.extent - start).min(BLOCK);
            block.fill(inputs, (start, count, self.isa));

            if let Some(output) = outputs[0] {
                for index in 0..count {
                    output.write(start + index, block.read(index));
                }
            }

            // SAFETY: fill initialized count packed F32 values in this invocation's block;
            // the structured configuration has the same runtime ISA guards as Add.
            unsafe { packed_max_sum(block.values.as_ptr().cast(), count, isa) }
        });

        self.write_row::<LOG>(inputs, outputs, &mut block, normalizer, isa);
    }

    #[allow(clippy::too_many_arguments)]
    fn write_row<const LOG: bool>(
        &self,
        inputs: [Span; 2],
        outputs: [Option<Span>; 2],
        block: &mut Block,
        normalizer: MaxSum,
        isa: Option<Isa>,
    ) {
        let Some(output) = outputs[1] else {
            return;
        };

        let shift = if LOG { normalizer.sum.ln() } else { 0.0 };
        for start in (0..self.region.axis.extent).step_by(BLOCK) {
            let count = (self.region.axis.extent - start).min(BLOCK);

            if outputs[0].is_none() {
                block.fill(inputs, (start, count, self.isa));
            }

            if output.stride == 4 && outputs[0].is_none_or(|retained| retained.stride == 4) {
                let source = outputs[0].map_or_else(
                    || block.values.as_ptr().cast::<f32>(),
                    |retained| {
                        retained
                            .pointer
                            .wrapping_add(along(retained.origin, 4, start))
                            .cast::<f32>()
                    },
                );

                let destination = output
                    .pointer
                    .cast_mut()
                    .wrapping_add(along(output.origin, 4, start))
                    .cast::<f32>();

                // SAFETY: the retained Add row or filled scratch covers count initialized
                // F32s; the final projection is fresh and exclusive, and isa is bound above.
                unsafe {
                    super::row::normalize::<LOG>(
                        isa,
                        (source, destination),
                        count,
                        normalizer,
                        shift,
                    );
                }

                continue;
            }

            for index in 0..count {
                let value = outputs[0].map_or_else(
                    || block.read(index),
                    |retained| retained.read(start + index),
                );
                let result = if LOG {
                    if normalizer.max.is_finite() {
                        value - normalizer.max - shift
                    } else {
                        f32::NAN
                    }
                } else {
                    exponential(value - normalizer.max) / normalizer.sum
                };
                output.write(start + index, result);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Span {
    pointer: *const u8,
    origin: usize,
    stride: isize,
}

impl Span {
    #[inline]
    fn read(self, index: usize) -> f32 {
        // SAFETY: row binding and the block extent prove an initialized logical F32.
        unsafe {
            self.pointer
                .add(along(self.origin, self.stride, index))
                .cast::<f32>()
                .read_unaligned()
        }
    }

    #[inline]
    fn write(self, index: usize, value: f32) {
        // SAFETY: this rank owns this logical element in an exclusive output row.
        unsafe {
            self.pointer
                .cast_mut()
                .add(along(self.origin, self.stride, index))
                .cast::<f32>()
                .write_unaligned(value)
        }
    }
}

struct Block {
    values: [MaybeUninit<f32>; BLOCK],
    gathered: [[MaybeUninit<f32>; BLOCK]; 2],
}

impl Block {
    fn fill(&mut self, inputs: [Span; 2], (start, count, isa): (usize, usize, IsaLane)) {
        let pointers = std::array::from_fn(|operand| {
            if inputs[operand].stride == 4 {
                return inputs[operand]
                    .pointer
                    .wrapping_add(along(inputs[operand].origin, 4, start))
                    .cast::<f32>();
            }
            for index in 0..count {
                self.gathered[operand][index].write(inputs[operand].read(start + index));
            }
            self.gathered[operand].as_ptr().cast::<f32>()
        });

        // SAFETY: both source spans cover count initialized elements; values owns
        // the exclusive BLOCK destination; the bound source ISA has runtime guards.
        unsafe { add(isa, pointers, (self.values.as_mut_ptr().cast(), count)) };
    }

    #[inline]
    fn read(&self, index: usize) -> f32 {
        // SAFETY: callers read only the logical count initialized by the last fill.
        unsafe { self.values[index].assume_init() }
    }
}

#[inline]
fn exponential(value: f32) -> f32 {
    let mut output = 0.0;
    // SAFETY: the scalar lane writes one exclusive F32 slot.
    unsafe { exp_lanes(F32x1::splat(value)).store(&mut output) };
    output
}

/// # Safety
/// `inputs` address `count` initialized elements, `output` addresses `count` exclusive element
/// slots, and the host supports the ISA `isa` selects.
unsafe fn add(isa: IsaLane, inputs: [*const f32; 2], (output, count): (*mut f32, usize)) {
    // SAFETY: the caller establishes complete initialized source spans, exclusive
    // destination storage and the selected runtime ISA eligibility.
    unsafe {
        match isa {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            IsaLane::Avx512 => avx512(inputs, (output, count)),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            IsaLane::Avx2 => avx2(inputs, (output, count)),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            IsaLane::Sse => sse(inputs, (output, count)),
            _ => {
                packed_binary_tile::<_, F32x1>(
                    crate::ops::add::AddBody,
                    inputs[0],
                    inputs[1],
                    output,
                    0,
                    count,
                    false,
                );
            }
        }
    }
}

macro_rules! softmax_vector {
    ($name:ident, $feature:literal, $lanes:ty) => {
        /// # Safety
        /// The host supports the enabled target feature, `inputs` address `count` initialized
        /// elements, and `output` addresses `count` exclusive element slots.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name(inputs: [*const f32; 2], (output, count): (*mut f32, usize)) {
            // SAFETY: the caller proves spans; this driver establishes the ISA for
            // the whole inlined Add body, including its original NaN repair.
            unsafe {
                packed_binary_tile::<_, $lanes>(
                    crate::ops::add::AddBody,
                    inputs[0],
                    inputs[1],
                    output,
                    0,
                    count,
                    false,
                )
            };
        }
    };
}
softmax_vector!(sse, "sse2", crate::ops::shared::lanes::F32x4);
softmax_vector!(avx2, "avx2", crate::ops::shared::lanes::F32x8);
softmax_vector!(avx512, "avx512f", crate::ops::shared::lanes::F32x16);
