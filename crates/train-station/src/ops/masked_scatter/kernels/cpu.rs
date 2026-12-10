//! The CPU masked_scatter kernel: each block of positions consumes its own
//! stretch of the source.
//!
//! The discovery table gives every block the count of true positions it holds,
//! so a block starts at the source element numbered by the counts before it and
//! blocks run on any number of workers. A packed source is read by index with
//! no branch on the mask; any other source layout is walked in logical order by
//! a cursor. The kernel re-counts each block against the table and reports a
//! mask that no longer matches it as `Execution`; it never trusts the count for
//! memory safety (every source read is clamped inside the source).

use crate::dtype::BOOL_DTYPE;
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelOutcome, KernelSignature,
    partition_contiguous,
};
use crate::layout::Layout;
use crate::ops::copy::host_width;
use crate::ops::masked_select::Discovery;
use crate::ops::masked_select::blocks::{BLOCK, block_count, block_span};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::cpu::fill_input_strides;
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::index_lines::fits_target;
use crate::ops::shared::index_lines::{
    Channels, FirstFailure, Run, Segments, copy_configurations, nonempty_shape, nonempty_strides,
};
use crate::ops::shared::small::Small;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};

use crate::ops::masked_scatter::MASKED_SCATTER;

/// Writes the source into the true positions of a fresh packed copy of the target.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MaskedScatterCpuKernel;

/// Operand bases of a call. Ranks share them and write disjoint output.
#[derive(Clone, Copy)]
pub(in crate::ops::masked_scatter) struct Operands {
    pub(in crate::ops::masked_scatter) target: *const u8,
    pub(in crate::ops::masked_scatter) mask: *const u8,
    pub(in crate::ops::masked_scatter) source: *const u8,
    pub(in crate::ops::masked_scatter) output: *mut u8,
}

// SAFETY: the launch joins before the operands drop; ranks read the target,
// mask and source and write the disjoint output blocks they own.
unsafe impl Send for Operands {}
// SAFETY: as above.
unsafe impl Sync for Operands {}

/// The walk of one call: the target's shape with the target and (broadcast)
/// mask strides, the block table, and where the source lives.
pub(in crate::ops::masked_scatter) struct Geometry<'a> {
    pub(in crate::ops::masked_scatter) shape: &'a [usize],
    pub(in crate::ops::masked_scatter) strides: [&'a [isize]; 2],
    pub(in crate::ops::masked_scatter) bases: [isize; 2],
    pub(in crate::ops::masked_scatter) positions: usize,
    pub(in crate::ops::masked_scatter) counts: &'a [u32],
    pub(in crate::ops::masked_scatter) count: usize,
    pub(in crate::ops::masked_scatter) source: SourceLayout<'a>,
}

/// The source operand: a packed one is read by element number, any other is walked.
#[derive(Clone, Copy)]
pub(in crate::ops::masked_scatter) struct SourceLayout<'a> {
    pub(in crate::ops::masked_scatter) layout: &'a Layout,
    pub(in crate::ops::masked_scatter) packed: bool,
}

// SAFETY: `supports` admits a host-width target and source of one dtype and a
// Bool mask on cpu whose shape broadcasts onto the target, a resolved count and
// block table that agree with the position count and fit the source, and a
// packed output of the target's shape from offset 0. `run` writes output
// position `p` once, from the target or from a source element whose number is
// below the source's element count, so every access is inside the realized
// spans; a block that does not match its quota is reported, never published.
unsafe impl Kernel for MaskedScatterCpuKernel {
    type Attributes = Discovery;

    fn supports(&self, discovery: &Discovery, signature: KernelSignature<'_>) -> bool {
        let Discovery::Resolved { count, blocks } = discovery else {
            return false;
        };
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        let ([target, mask, source], [output]) = (inputs, outputs) else {
            return false;
        };
        host_width(target.dtype).is_some()
            && output.dtype == target.dtype
            && source.dtype == target.dtype
            && mask.dtype == BOOL_DTYPE.identity()
            && [target.device, mask.device, source.device, output.device]
                .iter()
                .all(|device| *device == CPU_DEVICE)
            && target.layout.element_stride() == output.layout.element_stride()
            && source.layout.element_stride() == output.layout.element_stride()
            && mask.layout.element_stride() == BOOL_DTYPE.element_stride()
            && output.layout.is_contiguous()
            && output.layout.byte_offset() == 0
            && output.shape() == target.shape()
            && fits_target(mask.shape(), target.shape())
            && blocks.as_slice().len() == block_count(target.layout.numel())
            && blocks.total() == *count
            && *count <= source.layout.numel()
    }

    fn configurations(
        &self,
        _discovery: &Discovery,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        let positions = query.signature().outputs[0].layout.numel();
        copy_configurations(query, block_count(positions))
    }

    #[allow(clippy::redundant_locals)] // the copy keeps the closure from capturing the raw pointers
    fn run(
        &self,
        discovery: &Discovery,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let Discovery::Resolved { count, blocks } = discovery else {
            unreachable!("supports admits resolved attributes only")
        };
        let positions = call.outputs()[0].spec().layout.numel();
        if positions == 0 {
            return Ok(KernelOutcome::Ready);
        }

        let [target, mask, source] = [call.inputs()[0], call.inputs()[1], call.inputs()[2]];
        let (target_layout, source_layout) = (target.spec().layout, source.spec().layout);
        let width = target_layout.element_stride();
        let mut mask_strides = Small::<isize, INLINE_RANK>::filled(target_layout.rank(), 0);
        fill_input_strides(
            mask.spec().layout,
            target_layout.shape(),
            mask_strides.as_mut_slice(),
        );

        let geometry = Geometry {
            shape: nonempty_shape(target_layout.shape()),
            strides: [
                nonempty_strides(target_layout.byte_strides()),
                nonempty_strides(mask_strides.as_slice()),
            ],
            bases: [
                target_layout.byte_offset() as isize,
                mask.spec().layout.byte_offset() as isize,
            ],
            positions,
            counts: blocks.as_slice(),
            count: *count,
            source: SourceLayout {
                layout: source_layout,
                packed: source_layout.is_contiguous(),
            },
        };

        let operands = Operands {
            target: target.as_ptr(),
            mask: mask.as_ptr(),
            source: source.as_ptr(),
            output: call.outputs()[0].as_mut_ptr(),
        };

        let workers = call
            .configuration()
            .map_or(1, |configuration| configuration.workers().max(1) as usize);
        let first = FirstFailure::new();

        call.run_ranked(workers, |rank| {
            let operands = operands;
            if rank >= workers {
                return;
            }

            let range = partition_contiguous(geometry.counts.len(), rank, workers);
            if range.0 < range.1 {
                // SAFETY: `supports` fixed the geometry and the quotas; the
                // dispatcher realized the inputs and owns the output until the join.
                unsafe { write_blocks(&geometry, width, (operands, range, &first)) };
            }
        })?;

        match first.get() {
            Some(_) => Err(TensorError::new(
                ErrorKind::Execution,
                "masked_scatter_ mask changed after its count was taken",
            )),
            None => Ok(KernelOutcome::Ready),
        }
    }
}

/// Writes blocks `range` and records a block whose mask no longer matches its count.
///
/// # Safety
///
/// `range` lies inside the counts, whose sum is at most the source's element
/// count. The target and mask strides address initialized elements for every
/// position of the geometry and the output is exclusively owned for these blocks.
pub(in crate::ops::masked_scatter) unsafe fn write_blocks(
    geometry: &Geometry<'_>,
    width: usize,
    work: (Operands, (usize, usize), &FirstFailure),
) {
    let (operands, (first_block, end_block), first) = work;
    // SAFETY: forwarded from the caller for the matching element type.
    unsafe {
        match width {
            1 => write_typed::<u8>(geometry, operands, ((first_block, end_block), first)),
            2 => write_typed::<u16>(geometry, operands, ((first_block, end_block), first)),
            4 => write_typed::<u32>(geometry, operands, ((first_block, end_block), first)),
            8 => write_typed::<u64>(geometry, operands, ((first_block, end_block), first)),
            16 => write_typed::<u128>(geometry, operands, ((first_block, end_block), first)),
            _ => unreachable!("host element widths are 1, 2, 4, 8 and 16"),
        }
    }
}

/// Where a block's source elements come from.
enum Feed<'a> {
    /// No true position: the block copies the target.
    None,
    /// A packed source read by element number, clamped below `last + 1`.
    Packed {
        base: *const u8,
        first: usize,
        last: usize,
    },
    /// Any other layout, walked in logical order.
    Walked(Cursor<'a>),
}

/// A logical-order walk over a strided source, one element at a time.
struct Cursor<'a> {
    walk: Segments<'a, 1>,
    offset: isize,
    left: usize,
    step: isize,
}

impl Cursor<'_> {
    /// The byte offset of the next source element.
    #[inline]
    fn take(&mut self) -> isize {
        if self.left == 0 {
            let run = self.walk.next(usize::MAX);
            self.offset = run.offsets[0];
            self.left = run.len;
        }

        let at = self.offset;
        self.offset += self.step;
        self.left -= 1;
        at
    }
}

/// # Safety
/// As [`write_blocks`] for `size_of::<T>() == width`.
unsafe fn write_typed<T: Copy>(
    geometry: &Geometry<'_>,
    operands: Operands,
    work: ((usize, usize), &FirstFailure),
) {
    let (blocks, failure) = work;
    let (first_block, end_block) = blocks;

    let mut walk = Segments::<2>::at(
        Channels {
            shape: geometry.shape,
            strides: geometry.strides,
            bases: geometry.bases,
        },
        first_block * BLOCK,
    );
    let steps = walk.steps();
    let mut consumed: usize = geometry.counts[..first_block]
        .iter()
        .map(|&count| count as usize)
        .sum();

    for block in first_block..end_block {
        let quota = geometry.counts[block] as usize;
        let (start, length) = block_span(block, geometry.positions);

        let mut feed = if quota == 0 {
            Feed::None
        } else if geometry.source.packed {
            Feed::Packed {
                base: operands
                    .source
                    .wrapping_add(geometry.source.layout.byte_offset()),
                first: consumed,
                last: geometry.count - 1,
            }
        } else {
            let layout = geometry.source.layout;
            Feed::Walked(Cursor {
                walk: Segments::<1>::at(
                    Channels {
                        shape: nonempty_shape(layout.shape()),
                        strides: [nonempty_strides(layout.byte_strides())],
                        bases: [layout.byte_offset() as isize],
                    },
                    consumed,
                ),
                offset: 0,
                left: 0,
                step: nonempty_strides(layout.byte_strides())
                    .last()
                    .copied()
                    .unwrap_or(0),
            })
        };

        let (mut left, mut position, mut taken, mut stale) = (length, start, 0usize, false);

        while left > 0 {
            let run = walk.next(left);
            left -= run.len;
            // SAFETY: forwarded from the caller; `feed` stays inside the source.
            let used = unsafe {
                write_run::<T>(
                    operands,
                    (&run, steps, position),
                    (&mut feed, quota, &mut taken),
                )
            };
            stale |= used;
            position += run.len;
        }

        if stale || taken != quota {
            failure.note(block);
            return;
        }
        consumed += quota;
    }
}

/// Writes one run; returns whether a mask byte selected a position past the quota.
///
/// # Safety
///
/// As [`write_blocks`] for the elements of `run`; `feed` addresses source
/// elements inside the source for every number below its limit.
#[inline(always)]
unsafe fn write_run<T: Copy>(
    operands: Operands,
    run: (&Run<2>, [isize; 2], usize),
    feed: (&mut Feed<'_>, usize, &mut usize),
) -> bool {
    let (run, [target_step, mask_step], position) = run;
    let (feed, quota, taken) = feed;
    let [mut target_at, mut mask_at] = run.offsets;
    let output = operands.output.cast::<T>();
    let mut stale = false;

    for slot in 0..run.len {
        // SAFETY: forwarded from the caller.
        unsafe {
            let selected = operands.mask.offset(mask_at).read() != 0;
            let kept = operands
                .target
                .offset(target_at)
                .cast::<T>()
                .read_unaligned();

            let value = match feed {
                Feed::None => {
                    stale |= selected;
                    kept
                }
                Feed::Packed { base, first, last } => {
                    let number = (*first + *taken).min(*last);
                    let picked = base.cast::<T>().add(number).read_unaligned();
                    *taken += usize::from(selected);
                    // A random mask must not become a branch the predictor cannot learn.
                    std::hint::select_unpredictable(selected, picked, kept)
                }
                Feed::Walked(cursor) => {
                    if selected {
                        if *taken < quota {
                            *taken += 1;
                            operands
                                .source
                                .offset(cursor.take())
                                .cast::<T>()
                                .read_unaligned()
                        } else {
                            stale = true;
                            kept
                        }
                    } else {
                        kept
                    }
                }
            };

            output.add(position + slot).write(value);
        }
        target_at += target_step;
        mask_at += mask_step;
    }

    stale
}

pub(in crate::ops::masked_scatter) fn install_kernel(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    register_cpu_kernel(
        builder,
        MASKED_SCATTER,
        ("masked_scatter_cpu", "1.0.0"),
        (None, PrioritySlot::F32),
        MaskedScatterCpuKernel,
    )
}
