//! The masked_select adjoint: write the cotangent back to the selected positions.

use crate::error::TensorError;
use crate::execution::Value;
use crate::kernel::Proposal;
use crate::kernel::{
    ElementwiseSpec, IsaLane, LiveSpan, elementwise_candidates, partition_contiguous,
};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::adjoint::schedule::{
    ScheduleBind, bind_and_run, checkout_dense, elementwise_force, prefer_schedule, publish_checked,
};
use crate::ops::shared::broadcast::infer_broadcast;
use crate::ops::shared::cpu::fill_input_strides;
use crate::ops::shared::index_lines::{Channels, Segments, nonempty_shape, nonempty_strides};
use crate::ops::shared::simd::Isa;
use crate::ops::shared::small::Small;
use crate::ops::shared::sum::adjoint::sum_to;
use crate::tensor::Tensor;

use super::blocks::{Blocks, block_span};

#[derive(Clone, Copy)]
struct Pointers {
    mask: *const u8,
    source: *const u8,
    gradient: *mut u8,
    width: usize,
}

// SAFETY: the launch joins before the leases drop; ranks read the mask and
// cotangent and write the disjoint gradient blocks they own.
unsafe impl Send for Pointers {}
// SAFETY: as above.
unsafe impl Sync for Pointers {}

/// The gradient of the source: the cotangent at each selected position of the
/// common shape and `+0` elsewhere, summed onto `source_shape` if it broadcast.
///
/// Every gradient position is written once from the saved mask and block table;
/// nothing is counted again and no arithmetic mask touches an unselected value.
pub(super) fn masked_select_adjoint(
    cotangent: &Tensor,
    mask: &Tensor,
    plan: (&Blocks, &[usize]),
) -> Result<Tensor, TensorError> {
    let (blocks, source_shape) = plan;
    let width = cotangent.dtype().element_stride();
    let common = infer_broadcast(source_shape, mask.shape(), width)?;
    let runtime = cotangent.value().runtime();
    let mut checked = checkout_dense(runtime, common.shape(), cotangent.value().dtype())?;
    let positions = common.numel();

    if positions > 0 {
        let mut mask_strides = Small::<isize, INLINE_RANK>::filled(common.rank(), 0);
        fill_input_strides(mask.layout(), common.shape(), mask_strides.as_mut_slice());
        let strides = [nonempty_strides(mask_strides.as_slice())];

        let cotangent_lease = Value::realize(cotangent.value())?;
        let mask_lease = Value::realize(mask.value())?;

        let pointers = Pointers {
            mask: mask_lease.as_ptr(),
            source: cotangent_lease.as_ptr(),
            gradient: checked.allocation.as_mut_ptr(),
            width,
        };

        let counts = blocks.as_slice();
        let cotangent_layout = cotangent.layout();
        let cotangent_stride = cotangent_layout.byte_strides()[0];
        let mask_inner = mask_strides.as_slice().last().copied().unwrap_or(0);
        let vector = expand_tier(mask_inner, cotangent_stride, width);

        let plan = WritePlan {
            channels: Channels {
                shape: nonempty_shape(common.shape()),
                strides,
                bases: [mask.layout().byte_offset() as isize],
            },
            counts,
            cotangent: (cotangent_stride, cotangent_layout.byte_offset() as isize),
            pointers,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            vector,
        };

        let issued = (positions as u64).saturating_mul(1 + 2 * width as u64);
        let limit = runtime
            .cpu_executor()
            .client_worker_limit(runtime.cpu_client())
            .max(1) as u32;

        let schedules = elementwise_candidates(ElementwiseSpec {
            isa: if vector == 2 {
                IsaLane::Avx2
            } else {
                IsaLane::Scalar
            },
            span: LiveSpan::Packed,
            numel: positions,
            worker_limit: limit.min(counts.len().clamp(1, u32::MAX as usize) as u32),
            flops_per_element: 1,
            logical_bytes: issued,
            issued_bytes: issued,
            cache_bytes: issued,
            dtype_bytes: width as u16,
            proposal: Proposal::SEED,
        });

        let candidates = schedules.as_slice();

        bind_and_run(
            ScheduleBind {
                runtime,
                preferred: prefer_schedule(candidates),
                candidates,
                forced: elementwise_force(runtime),
                kernel_name: "masked_select_adjoint_cpu",
                kernel_version: "1.0.0",
            },
            |grant, configuration| {
                let workers = configuration.workers().max(1) as usize;
                grant.exact_team(grant.client(), workers)?.run(|rank| {
                    if rank >= workers {
                        return;
                    }
                    let range = partition_contiguous(counts.len(), rank, workers);
                    if range.0 < range.1 {
                        // SAFETY: the saved table sums to the cotangent length and
                        // the strides address the realized mask and cotangent.
                        unsafe { write_blocks(&plan, range) };
                    }
                })
            },
        )?;

        drop(mask_lease);
        drop(cotangent_lease);
    }

    let gradient = publish_checked(runtime, checked);
    sum_to(&gradient, source_shape)
}

/// Everything a rank needs to write its blocks of the gradient.
#[derive(Clone, Copy)]
struct WritePlan<'a> {
    channels: Channels<'a, 1>,
    counts: &'a [u32],
    /// Byte stride and byte offset of the rank-1 cotangent.
    cotangent: (isize, isize),
    pointers: Pointers,
    /// 2 when AVX2 expand owns unit-stride runs; 0 keeps the scalar walk.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    vector: u8,
}

fn expand_tier(mask_inner: isize, cotangent_stride: isize, width: usize) -> u8 {
    if mask_inner != 1 || cotangent_stride != width as isize {
        return 0;
    }
    u8::from(Isa::Avx2.host_available()) * 2
}

/// Writes blocks `range` of the gradient.
///
/// # Safety
///
/// `range` lies inside the plan's counts, whose entries sum to the cotangent
/// length. The mask strides address initialized mask bytes for every position,
/// the cotangent addresses initialized elements, and the gradient is packed
/// over the positions and exclusively owned for these blocks.
unsafe fn write_blocks(plan: &WritePlan<'_>, range: (usize, usize)) {
    let WritePlan {
        channels,
        counts,
        pointers,
        ..
    } = *plan;
    let (first, end) = range;
    let positions: usize = channels.shape.iter().product();
    let mut base: usize = counts[..first].iter().map(|&count| count as usize).sum();
    for (block, &quota) in counts.iter().enumerate().take(end).skip(first) {
        let quota = quota as usize;
        let (start, length) = block_span(block, positions);

        if quota == 0 {
            // SAFETY: forwarded from the caller; the block's gradient span is its own.
            unsafe {
                std::ptr::write_bytes(
                    pointers.gradient.add(start * pointers.width),
                    0,
                    length * pointers.width,
                )
            };
            continue;
        }

        let mut cursor = Segments::<1>::at(channels, start);
        let [mask_step] = cursor.steps();
        let (mut left, mut position, mut taken) = (length, start, 0usize);

        while left > 0 {
            let run = cursor.next(left);
            left -= run.len;
            // SAFETY: forwarded from the caller. The vector prefix stops before a group
            // would pass the quota; the scalar tail repeats the last slot only then.
            taken = unsafe {
                scatter_run(
                    plan,
                    (run.offsets[0], mask_step),
                    (position, base, taken, quota, run.len),
                )
            };
            position += run.len;
        }
        base += quota;
    }
}

/// Writes one contiguous index run. Returns the block's selected count so far.
///
/// # Safety
///
/// The run is inside the caller's block, `quota > 0`, and the plan pointers cover
/// every mask byte, cotangent slot and gradient element the run can touch.
unsafe fn scatter_run(
    plan: &WritePlan<'_>,
    mask: (isize, isize),
    place: (usize, usize, usize, usize, usize),
) -> usize {
    let (mask_at, mask_step) = mask;
    let (position, base, mut taken, quota, len) = place;
    let pointers = plan.pointers;
    let width = pointers.width;
    let (cotangent_stride, cotangent_base) = plan.cotangent;
    let mut used = 0usize;

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if plan.vector != 0 && taken < quota && mask_step == 1 && cotangent_stride == width as isize {
        // SAFETY: the feature was selected from the host. The group stays inside this run
        // and does not read past the remaining cotangent quota.
        let (advanced, filled) = unsafe {
            let buffers = super::expand::Expand {
                mask: pointers.mask.offset(mask_at),
                source: pointers
                    .source
                    .offset(cotangent_base + (base + taken) as isize * cotangent_stride),
                output: pointers.gradient.add(position * width),
                width,
            };
            super::expand::expand(buffers, quota - taken, len)
        };
        used = advanced;
        taken += filled;
    }

    while used < len {
        // SAFETY: forwarded from the caller. `quota > 0`, so the clamp stays in the block.
        unsafe {
            let selected = pointers
                .mask
                .offset(mask_at + used as isize * mask_step)
                .read()
                != 0;
            let slot = base + taken.min(quota - 1);
            let output = pointers.gradient.add((position + used) * width);

            if selected {
                let source = pointers
                    .source
                    .offset(cotangent_base + slot as isize * cotangent_stride);
                output.copy_from_nonoverlapping(source, width);
            } else {
                output.write_bytes(0, width);
            }

            taken += usize::from(selected);
        }
        used += 1;
    }

    taken
}
