//! First-tie argmin and argmax. The earlier logical index wins.

use crate::dtype::I64_DTYPE;
use crate::error::{ErrorKind, TensorError};
use crate::kernel::KernelCall;
use crate::layout::Layout;
use crate::operation::{InferredOutputs, TensorSpec};
use crate::ops::shared::reduction::family::{
    reduced_output, require_cpu, require_f32, single_input,
};
use crate::ops::shared::reduction::{ReduceOptions, Reduction, Winner, better};

pub(crate) fn infer_arg(
    name: &str,
    attributes: &ReduceOptions,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let input = single_input(inputs, name)?;

    if attributes.dims().len() != 1 {
        return Err(TensorError::new(
            ErrorKind::Shape,
            format!("{name} requires one dimension"),
        ));
    }

    require_f32(input, name)?;
    require_cpu(input, name)?;
    let plan = Reduction::prepare(input.shape(), attributes)?;

    // ATen refuses an empty reduced extent even when the output is empty too ([0, 0] over axis 0).
    if plan.reduced_extent() == 0 {
        return Err(TensorError::new(
            ErrorKind::Execution,
            format!("{name} of an empty reduction has no identity"),
        ));
    }

    reduced_output(&plan, &I64_DTYPE)
}

pub(crate) fn execute_arg(
    call: &mut KernelCall<'_>,
    options: &ReduceOptions,
    minimum: bool,
) -> Result<(), TensorError> {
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

    let (destination, base) = output_base(call);
    let input = call.inputs()[0];
    let view = ArgView {
        ptr: input.as_ptr(),
        layout: input.spec().layout,
        plan: &plan,
        extent: plan.reduced_extent(),
        minimum,
    };

    let workers = worker_count(call);
    let sink = IndexOut {
        ptr: destination,
        base,
    };

    if count >= workers {
        let team = workers.clamp(1, count);
        let owned = view;
        call.run_ranked(team, move |rank| {
            let start = rank * count / team;
            let end = (rank + 1) * count / team;
            for row in start..end {
                let index = scan_row(&owned, row, (0, owned.extent)).index;
                sink.store(row, index);
            }
        })?;
        return Ok(());
    }

    for row in 0..count {
        let winner = parallel_row(call, &view, (row, workers))?;
        sink.store(row, winner.index);
    }

    Ok(())
}

#[derive(Clone, Copy)]
struct ArgView<'a> {
    ptr: *const u8,
    layout: &'a Layout,
    plan: &'a Reduction,
    extent: usize,
    minimum: bool,
}

// SAFETY: the owner joins before dropping the input lease.
unsafe impl Send for ArgView<'_> {}
// SAFETY: workers only read the input.
unsafe impl Sync for ArgView<'_> {}

fn parallel_row(
    call: &KernelCall<'_>,
    view: &ArgView<'_>,
    job: (usize, usize),
) -> Result<Winner, TensorError> {
    let (row, workers) = job;
    let used = workers.clamp(1, view.extent.min(4));

    if used <= 1 {
        return Ok(scan_row(view, row, (0, view.extent)));
    }

    let mut parts = [Winner { bits: 0, index: 0 }; 4];
    let slots = PartPtr(parts.as_mut_ptr());
    let copied = *view;
    call.run_ranked(used, move |rank| {
        let start = rank * copied.extent / used;
        let end = (rank + 1) * copied.extent / used;
        slots.store(rank, scan_row(&copied, row, (start, end)));
    })?;

    let mut best = parts[0];
    for part in parts.iter().take(used).skip(1) {
        best = better(view.minimum, best, *part);
    }

    Ok(best)
}

fn scan_row(view: &ArgView<'_>, row: usize, range: (usize, usize)) -> Winner {
    let (start, end) = range;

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

fn load(view: &ArgView<'_>, index: (usize, usize)) -> f32 {
    let offset = view.plan.element_offset(view.layout, index);
    // SAFETY: `offset` is a logical element of the realized F32 input.
    unsafe { view.ptr.add(offset).cast::<f32>().read() }
}

fn worker_count(call: &KernelCall<'_>) -> usize {
    call.configuration()
        .map(|configuration| configuration.workers())
        .unwrap_or(1)
        .max(1) as usize
}

fn output_base(call: &mut KernelCall<'_>) -> (*mut u8, usize) {
    let output = &mut call.outputs()[0];
    (output.as_mut_ptr(), output.spec().layout.byte_offset())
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
struct IndexOut {
    ptr: *mut u8,
    base: usize,
}
// SAFETY: the pointer addresses the output lease, which outlives the join.
unsafe impl Send for IndexOut {}
// SAFETY: ranks write disjoint output elements.
unsafe impl Sync for IndexOut {}

impl IndexOut {
    fn store(self, row: usize, index: usize) {
        let offset = self.base.wrapping_add(row.wrapping_mul(8));
        // A realized F32 tensor cannot address more than `i64::MAX` elements.
        let value = index as i64;
        // SAFETY: `row` belongs to this rank and the output is exclusive i64.
        unsafe { self.ptr.add(offset).cast::<i64>().write(value) }
    }
}
