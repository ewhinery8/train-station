//! Boolean any and all. Empty `any` is false; empty `all` is true.

use crate::dtype::{BOOL_DTYPE, F32_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{KernelCall, KernelSignature};
use crate::layout::Layout;
use crate::operation::{InferredOutputs, TensorSpec};
use crate::ops::shared::reduction::family::{reduced_output, require_cpu, single_input};
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::runtime::CPU_DEVICE;

pub(crate) fn infer_mask(
    name: &str,
    attributes: &ReduceOptions,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let input = single_input(inputs, name)?;

    if attributes.dims().len() > 1 {
        return Err(TensorError::new(
            ErrorKind::Shape,
            format!("{name} reduces one axis or every axis"),
        ));
    }
    if input.dtype != F32_DTYPE.identity() && input.dtype != BOOL_DTYPE.identity() {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            format!("{name} requires f32 or bool"),
        ));
    }
    require_cpu(input, name)?;

    let plan = Reduction::prepare(input.shape(), attributes)?;
    reduced_output(&plan, &BOOL_DTYPE)
}

pub(crate) fn execute_mask(
    call: &mut KernelCall<'_>,
    options: &ReduceOptions,
    every: bool,
) -> Result<(), crate::error::TensorError> {
    let plan = Reduction::prepare(call.inputs()[0].spec().layout.shape(), options)?;
    let count = plan.output_count();

    if count == 0 {
        return Ok(());
    }

    let (destination, base) = output_base(call);
    let sink = MaskOut {
        ptr: destination,
        base,
    };

    if plan.reduced_extent() == 0 {
        for row in 0..count {
            sink.store(row, every);
        }
        return Ok(());
    }

    let input = call.inputs()[0];
    let view = MaskView {
        ptr: input.as_ptr(),
        layout: input.spec().layout,
        plan: &plan,
        extent: plan.reduced_extent(),
        every,
        float: input.spec().dtype == F32_DTYPE.identity(),
    };

    let workers = worker_count(call);
    if count >= workers {
        let team = workers.clamp(1, count);
        let owned = view;
        call.run_ranked(team, move |rank| {
            let start = rank * count / team;
            let end = (rank + 1) * count / team;
            for row in start..end {
                sink.store(row, scan_row(&owned, row, (0, owned.extent)));
            }
        })?;
        return Ok(());
    }

    for row in 0..count {
        sink.store(row, parallel_row(call, &view, (row, workers))?);
    }

    Ok(())
}

pub(crate) fn matches_mask(options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;

    if inputs.len() != 1 || outputs.len() != 1 {
        return false;
    }

    let input_dtype = inputs[0].dtype;
    if (input_dtype != F32_DTYPE.identity() && input_dtype != BOOL_DTYPE.identity())
        || inputs[0].device != CPU_DEVICE
        || outputs[0].dtype != BOOL_DTYPE.identity()
        || outputs[0].device != CPU_DEVICE
    {
        return false;
    }

    let Ok(plan) = Reduction::prepare(inputs[0].layout.shape(), options) else {
        return false;
    };

    let output = &outputs[0].layout;
    output.shape() == plan.output_shape()
        && output.is_contiguous()
        && output.element_stride() == BOOL_DTYPE.element_stride()
}

#[derive(Clone, Copy)]
struct MaskView<'a> {
    ptr: *const u8,
    layout: &'a Layout,
    plan: &'a Reduction,
    extent: usize,
    every: bool,
    float: bool,
}

// SAFETY: the owner joins before dropping the input lease.
unsafe impl Send for MaskView<'_> {}
// SAFETY: workers only read the input.
unsafe impl Sync for MaskView<'_> {}

fn parallel_row(
    call: &KernelCall<'_>,
    view: &MaskView<'_>,
    job: (usize, usize),
) -> Result<bool, crate::error::TensorError> {
    let (row, workers) = job;
    let used = workers.clamp(1, view.extent.min(4));

    if used <= 1 {
        return Ok(scan_row(view, row, (0, view.extent)));
    }

    let mut parts = [false; 4];
    let slots = PartPtr(parts.as_mut_ptr());
    let copied = *view;

    call.run_ranked(used, move |rank| {
        let start = rank * copied.extent / used;
        let end = (rank + 1) * copied.extent / used;
        slots.store(rank, scan_row(&copied, row, (start, end)));
    })?;

    Ok(fold(view.every, &parts[..used]))
}

fn scan_row(view: &MaskView<'_>, row: usize, range: (usize, usize)) -> bool {
    let (start, end) = range;
    let mut acc = view.every;

    for index in start..end {
        let bit = load(view, (row, index));
        acc = if view.every { acc && bit } else { acc || bit };
        if acc != view.every {
            return acc;
        }
    }

    acc
}

fn fold(every: bool, parts: &[bool]) -> bool {
    let mut acc = every;
    for bit in parts {
        acc = if every { acc && *bit } else { acc || *bit };
    }
    acc
}

fn load(view: &MaskView<'_>, index: (usize, usize)) -> bool {
    let offset = byte_offset(view.plan, view.layout, index);
    // SAFETY: `offset` is a logical element of the realized input.
    unsafe {
        if view.float {
            view.ptr.add(offset).cast::<f32>().read() != 0.0
        } else {
            view.ptr.add(offset).read() != 0
        }
    }
}

fn byte_offset(plan: &Reduction, layout: &Layout, index: (usize, usize)) -> usize {
    let (row, step) = index;
    if contiguous_suffix(plan, layout) {
        let linear = row.wrapping_mul(plan.reduced_extent()).wrapping_add(step);
        return layout
            .byte_offset()
            .wrapping_add(linear.wrapping_mul(layout.element_stride()));
    }

    let strides = layout.byte_strides();
    let shape = layout.shape();
    let mut offset = layout.byte_offset();
    offset = place(offset, step, (shape, strides, plan.reduced()));
    place(offset, row, (shape, strides, plan.kept()))
}

fn contiguous_suffix(plan: &Reduction, layout: &Layout) -> bool {
    if !layout.is_contiguous() {
        return false;
    }

    let rank = layout.rank();
    let count = plan.reduced().len();
    count == 0
        || plan
            .reduced()
            .iter()
            .enumerate()
            .all(|(index, axis)| *axis == rank - count + index)
}

fn place(mut offset: usize, index: usize, place: (&[usize], &[isize], &[usize])) -> usize {
    let (shape, strides, axes) = place;
    let mut rest = index;

    for &axis in axes.iter().rev() {
        let dim = shape[axis];
        let coord = if dim == 0 { 0 } else { rest % dim };
        rest /= dim.max(1);
        offset = offset.wrapping_add_signed((coord as isize).wrapping_mul(strides[axis]));
    }

    offset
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
struct PartPtr(*mut bool);
// SAFETY: the pointer addresses the owner's stack array, which outlives the join.
unsafe impl Send for PartPtr {}
// SAFETY: ranks write disjoint slots.
unsafe impl Sync for PartPtr {}

impl PartPtr {
    fn store(self, rank: usize, value: bool) {
        // SAFETY: `rank` is this worker's slot.
        unsafe { self.0.add(rank).write(value) }
    }
}

#[derive(Clone, Copy)]
struct MaskOut {
    ptr: *mut u8,
    base: usize,
}
// SAFETY: the pointer addresses the output lease, which outlives the join.
unsafe impl Send for MaskOut {}
// SAFETY: ranks write disjoint output elements.
unsafe impl Sync for MaskOut {}

impl MaskOut {
    fn store(self, row: usize, value: bool) {
        let offset = self.base.wrapping_add(row);
        // SAFETY: `row` belongs to this rank and the output is exclusive bool.
        unsafe { self.ptr.add(offset).write(u8::from(value)) }
    }
}
