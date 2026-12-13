//! First-tie min and max. The earlier row-major index wins ties and NaN pairs.

use crate::dtype::{F32_DTYPE, I64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::KernelCall;
use crate::layout::Layout;
use crate::operation::{InferredOutputs, TensorSpec};
use crate::ops::min::{lane_width, scan_independent, scan_packed};
use crate::ops::shared::reduction::family::{reduced_output, single_f32_cpu_input};
use crate::ops::shared::reduction::{ReduceOptions, Reduction, Winner, better};
use crate::ops::shared::simd::Isa;

pub(crate) fn infer_extreme(
    name: &str,
    attributes: &ReduceOptions,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let input = single_f32_cpu_input(inputs, name)?;
    let plan = Reduction::prepare(input.shape(), attributes)?;
    // ATen refuses an empty reduced extent even when the output is empty too ([0, 0] over axis 0).

    if plan.reduced_extent() == 0 {
        return Err(TensorError::new(
            ErrorKind::Execution,
            format!("{name} of an empty reduction has no identity"),
        ));
    }

    reduced_output(&plan, &F32_DTYPE)
}

pub(crate) fn execute_extreme(
    call: &mut KernelCall<'_>,
    options: &ReduceOptions,
    mode: (bool, Option<Isa>),
) -> Result<(), TensorError> {
    let (minimum, isa) = mode;

    let plan = Reduction::prepare(call.inputs()[0].spec().layout.shape(), options)?;
    let count = plan.output_count();

    if count == 0 {
        return Ok(());
    }

    if plan.reduced_extent() == 0 {
        return Err(TensorError::new(
            ErrorKind::Execution,
            "empty reduction has no identity",
        ));
    }

    let (destination, base, indexed) = {
        let output = &mut call.outputs()[0];
        (
            output.as_mut_ptr(),
            output.spec().layout.byte_offset(),
            output.spec().dtype == I64_DTYPE.identity(),
        )
    };

    let input = call.inputs()[0];
    let view = ExtremeView {
        ptr: input.as_ptr(),
        layout: input.spec().layout,
        plan: &plan,
        extent: plan.reduced_extent(),
        minimum,
        isa,
        packed: plan.packed_suffix(input.spec().layout),
    };

    let workers = call
        .configuration()
        .map(|configuration| configuration.workers())
        .unwrap_or(1)
        .max(1);

    if count >= workers as usize {
        let team = (workers as usize).clamp(1, count);
        let owned = view;
        let output = SharedOut {
            ptr: destination,
            base,
            indexed,
        };
        call.run_ranked(team, move |rank| {
            let start = rank * count / team;
            let end = (rank + 1) * count / team;
            scan_rows(&owned, (start, end), output);
        })?;
        return Ok(());
    }

    for row in 0..count {
        let winner = parallel_row(call, &view, (row, workers))?;
        SharedOut {
            ptr: destination,
            base,
            indexed,
        }
        .store(row, winner);
    }

    Ok(())
}

#[derive(Clone, Copy)]
struct ExtremeView<'a> {
    ptr: *const u8,
    layout: &'a Layout,
    plan: &'a Reduction,
    extent: usize,
    minimum: bool,
    isa: Option<Isa>,
    packed: bool,
}

// SAFETY: the owner joins before dropping the input lease.
unsafe impl Send for ExtremeView<'_> {}
// SAFETY: workers only read the input.
unsafe impl Sync for ExtremeView<'_> {}

fn parallel_row(
    call: &KernelCall<'_>,
    view: &ExtremeView<'_>,
    job: (usize, u32),
) -> Result<Winner, TensorError> {
    let (row, workers) = job;
    let used = (workers as usize).clamp(1, view.extent.min(4));

    if used <= 1 {
        return Ok(scan_row(view, row, (0, view.extent)));
    }

    let mut parts = [Winner { bits: 0, index: 0 }; 4];
    let slots = PartPtr(parts.as_mut_ptr());
    let copied = *view;
    call.run_ranked(used, move |rank| {
        let start = rank * copied.extent / used;
        let end = (rank + 1) * copied.extent / used;
        let winner = scan_row(&copied, row, (start, end));
        slots.store(rank, winner);
    })?;

    let mut best = parts[0];
    for part in parts.iter().take(used).skip(1) {
        best = better(view.minimum, best, *part);
    }

    Ok(best)
}

fn scan_rows(view: &ExtremeView<'_>, range: (usize, usize), output: SharedOut) {
    let (mut row, end) = range;
    let width = lane_width(view.isa);
    let inner = view.plan.inner_rows(view.layout);

    while row < end {
        if width > 1
            && end - row >= width
            && inner - row % inner >= width
            && view.extent <= u32::MAX as usize
        {
            let offset = view.plan.element_offset(view.layout, (row, 0));
            // SAFETY: `inner` proves width adjacent rows at each step. The complete
            // reduction fits u32 indices, and the kernel's supports gate proved ISA.
            let winners = unsafe {
                scan_independent(
                    view.ptr.add(offset).cast(),
                    (view.extent, inner),
                    (view.minimum, view.isa),
                )
            };
            for (lane, winner) in winners.iter().copied().enumerate().take(width) {
                output.store(row + lane, winner);
            }
            row += width;
        } else {
            output.store(row, scan_row(view, row, (0, view.extent)));
            row += 1;
        }
    }
}

fn scan_row(view: &ExtremeView<'_>, row: usize, range: (usize, usize)) -> Winner {
    let (start, end) = range;

    if view.packed && lane_width(view.isa) > 1 {
        let offset = view.layout.byte_offset() + (row * view.extent + start) * 4;
        // SAFETY: this nonempty range is inside a packed F32 input row.
        let values =
            unsafe { std::slice::from_raw_parts(view.ptr.add(offset).cast::<f32>(), end - start) };
        let mut winner = scan_packed(values, view.minimum, view.isa);
        winner.index += start;
        return winner;
    }

    let mut best = Winner {
        bits: load(view, (row, start)).to_bits(),
        index: start,
    };

    for index in start + 1..end {
        let next = Winner {
            bits: load(view, (row, index)).to_bits(),
            index,
        };
        best = better(view.minimum, best, next);
    }

    best
}

fn load(view: &ExtremeView<'_>, index: (usize, usize)) -> f32 {
    let offset = view.plan.element_offset(view.layout, index);
    // SAFETY: `offset` is a logical element of the realized input.
    unsafe { view.ptr.add(offset).cast::<f32>().read() }
}

#[derive(Clone, Copy)]
struct PartPtr(*mut Winner);
// SAFETY: the pointer addresses the owner's stack array, which outlives the join.
unsafe impl Send for PartPtr {}
// SAFETY: ranks write disjoint slots.
unsafe impl Sync for PartPtr {}

impl PartPtr {
    fn store(self, rank: usize, value: Winner) {
        // SAFETY: `rank` is this worker's slot.
        unsafe { self.0.add(rank).write(value) }
    }
}

#[derive(Clone, Copy)]
struct SharedOut {
    ptr: *mut u8,
    base: usize,
    indexed: bool,
}
// SAFETY: the pointer addresses the output lease, which outlives the join.
unsafe impl Send for SharedOut {}
// SAFETY: ranks write disjoint output elements.
unsafe impl Sync for SharedOut {}

impl SharedOut {
    fn store(self, index: usize, winner: Winner) {
        // SAFETY: this rank owns the output element; inference proved its native dtype.
        unsafe {
            if self.indexed {
                self.ptr
                    .add(self.base + index * 8)
                    .cast::<i64>()
                    .write(winner.index as i64);
            } else {
                self.ptr
                    .add(self.base + index * 4)
                    .cast::<u32>()
                    .write(winner.bits);
            }
        }
    }
}
