//! Half-source canonical broadcast reductions, F32 maps and W64 accumulation.
use crate::dtype::{Bf16, F16, F16_DTYPE, Half};
use crate::error::TensorError;
use crate::ops::shared::adjoint::schedule::{
    ScheduleBind, checkout_for, publish_checked, reduction_force, take_adjoint_panic,
};
use crate::ops::shared::canonical::sum_axes::{AxisPlace, ReduceAxes};
use crate::ops::shared::canonical::sum_map::SumMap;
use crate::ops::shared::canonical::sum_to::{SumToRequest, reduction_schedule_of};
use crate::ops::shared::canonical::{
    BLOCK, LeafKind, block_spans, combine_planned, reduce_blocks, strided_block,
};
use crate::ops::shared::rank_slots::Slots;
use crate::tensor::Tensor;

pub(crate) fn sum_to_half(request: SumToRequest<'_>) -> Result<Tensor, TensorError> {
    if request.source.dtype().identity() == F16_DTYPE.identity() {
        run::<F16>(request)
    } else {
        run::<Bf16>(request)
    }
}

struct Work<'a> {
    source: *const u8,
    layout: &'a crate::Layout,
    map: SumMap<'a>,
    axes: ReduceAxes,
    out: *mut u8,
    count: usize,
    extent: usize,
    /// The target has the source's shape: each destination is its one contribution.
    single: bool,
}
// SAFETY: input/factor leases outlive joined work; outputs have disjoint destination owners.
unsafe impl Send for Work<'_> {}
// SAFETY: ranks only read shared sources and write disjoint half destinations.
unsafe impl Sync for Work<'_> {}

fn run<H: Half>(request: SumToRequest<'_>) -> Result<Tensor, TensorError> {
    let runtime = request.source.value().runtime();
    let mut checked = checkout_for::<H>(
        runtime,
        request.target_shape,
        request.source.value().dtype(),
    )?;

    let count = checked.layout.numel();
    let extent = request.source.numel() / count;

    let schedule = reduction_schedule_of(
        runtime,
        H::descriptor(),
        (request.source.numel(), extent),
        LeafKind::Scalar,
    )?;

    let work = Work {
        axes: ReduceAxes::build(
            request.source.shape(),
            request.target_shape,
            request.leading,
        ),
        source: request.source_pointer,
        layout: request.source.layout(),
        map: request.map,
        out: checked.allocation.as_mut_ptr(),
        count,
        extent,
        single: extent == 1 && request.leading == 0,
    };
    let panic_after_admit = take_adjoint_panic();
    crate::ops::shared::adjoint::schedule::bind_and_run(
        ScheduleBind {
            runtime,
            preferred: schedule.preferred,
            candidates: schedule.stored(),
            forced: reduction_force(runtime),
            kernel_name: "sum_to_cpu",
            kernel_version: "1.0.0",
        },
        |grant, configuration| {
            let workers = configuration.workers().max(1) as usize;
            let blocks = extent.div_ceil(BLOCK);

            if count >= workers {
                return grant.run(|rank| {
                    if panic_after_admit && rank == 0 {
                        panic!("adjoint panic after admission");
                    }
                    for destination in rank * count / workers..(rank + 1) * count / workers {
                        work.store::<H>(destination, work.part::<H>(destination, (0, blocks)));
                    }
                });
            }

            let (spans, length) =
                block_spans(blocks, workers as u32, configuration.tile_k().into());

            for destination in 0..count {
                let mut partials = [(0usize, 0usize, 0.0f32); 4];
                let slots = Slots::new(partials.as_mut_ptr());
                grant.run(|rank| {
                    if panic_after_admit && rank == 0 {
                        panic!("adjoint panic after admission");
                    }
                    if rank < length {
                        let span = spans[rank];
                        slots.write(
                            rank,
                            (
                                span.lo,
                                span.hi,
                                work.part::<H>(destination, (span.lo, span.hi)),
                            ),
                        );
                    }
                })?;
                work.store::<H>(destination, combine_planned(blocks, &partials[..length]));
            }

            Ok(())
        },
    )?;
    Ok(publish_checked(runtime, checked))
}

impl Work<'_> {
    fn part<H: Half>(&self, destination: usize, range: (usize, usize)) -> f32 {
        let mut coordinates =
            crate::ops::shared::small::Small::<usize, 8>::filled(self.layout.rank(), 0);
        let coords = coordinates.as_mut_slice();
        let layout = self.layout;
        let mut offset = self.axes.offset(AxisPlace {
            layout,
            dest: destination,
            step: range.0 * BLOCK,
            coords,
        });

        if self.single {
            // A same-shape map adds nothing, so a contribution keeps its sign of zero.
            return self.contribution::<H>(offset, coords);
        }

        reduce_blocks(range, |block| {
            strided_block(self.extent, block, |_step| {
                let value = self.contribution::<H>(offset, coords);
                offset = self.axes.advance_step(layout, coords, offset);
                value
            })
        })
    }

    /// The mapped contribution at source `offset`, rounded to the half.
    fn contribution<H: Half>(&self, offset: usize, coords: &[usize]) -> f32 {
        // SAFETY: axes maps this logical contribution to initialized half storage.
        let seed = unsafe { self.source.add(offset).cast::<H>().read_unaligned() }.widen();
        let read = |pointer: *const u8, layout: &crate::Layout| {
            let offset = crate::ops::shared::canonical::sum_map::broadcast_offset(
                layout,
                coords,
                coords.len(),
            );
            // SAFETY: mapped coordinates belong to each broadcast factor's live lease.
            unsafe { pointer.add(offset).cast::<H>().read_unaligned() }.widen()
        };

        let value = match self.map {
            SumMap::Identity => seed,
            SumMap::Negate => -seed,
            SumMap::Mul { pointer, layout } => seed * read(pointer, layout),
            SumMap::Div { pointer, layout } => seed / read(pointer, layout),
            SumMap::DivRight {
                left,
                left_layout,
                right,
                right_layout,
            } => {
                let right = read(right, right_layout);
                let ratio = H::narrow(read(left, left_layout) / right).widen();
                let slope = H::narrow(ratio / right).widen();
                // The multiply's canonical NaN, as the F32 `DivRightBody` keeps it.
                crate::ops::shared::lane_ops::canonical_mul(-seed, slope)
            }
        };

        H::narrow(value).widen()
    }

    fn store<H: Half>(&self, destination: usize, value: f32) {
        debug_assert!(destination < self.count);
        // SAFETY: this rank exclusively owns the checked destination slot.
        unsafe {
            self.out
                .cast::<H>()
                .add(destination)
                .write(H::narrow(value));
        }
    }
}

#[cfg(test)]
mod tests;
