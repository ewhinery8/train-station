//! All/any traversal with vector comparisons and the existing row/team ownership.

use std::marker::PhantomData;

use crate::dtype::{BOOL_DTYPE, F32_DTYPE};
use crate::error::TensorError;
use crate::kernel::KernelCall;
use crate::layout::Layout;
use crate::ops::all::contract::truth_format;
use crate::ops::all::kernels::lanes::{TruthTile, full_mask, lane_width, scan_tile};
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::ops::shared::simd::Isa;

pub(crate) fn execute_mask(
    call: &mut KernelCall<'_>,
    options: &ReduceOptions,
    mode: (bool, Option<Isa>),
) -> Result<(), TensorError> {
    let dtype = call.inputs()[0].spec().dtype;
    if lane_width(mode.1, true) == 1
        && (dtype == F32_DTYPE.identity() || dtype == BOOL_DTYPE.identity())
    {
        return crate::ops::shared::reduction::mask::execute_mask(call, options, mode.0);
    }

    let (width, _) = truth_format(dtype).expect("eligibility proved a built-in truth format");
    match width {
        1 => execute_of::<u8>(call, options, mode),
        2 => execute_of::<u16>(call, options, mode),
        4 => execute_of::<u32>(call, options, mode),
        8 => execute_of::<u64>(call, options, mode),
        16 => execute_of::<u128>(call, options, mode),
        _ => unreachable!("built-in truth widths"),
    }
}

trait TruthBits: Copy {
    fn nonzero(self, mask: u128) -> bool;
}

macro_rules! truth_bits {
    ($($element:ty),* $(,)?) => {$(
        impl TruthBits for $element {
            #[inline(always)]
            fn nonzero(self, mask: u128) -> bool {
                self & mask as Self != 0
            }
        }
    )*};
}
truth_bits!(u8, u16, u32, u64, u128);

fn execute_of<Bits: TruthBits>(
    call: &mut KernelCall<'_>,
    options: &ReduceOptions,
    mode: (bool, Option<Isa>),
) -> Result<(), TensorError> {
    let (every, isa) = mode;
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
    let dtype = input.spec().dtype;
    let float = dtype == F32_DTYPE.identity();
    let view = MaskView::<Bits> {
        ptr: input.as_ptr(),
        layout: input.spec().layout,
        plan: &plan,
        extent: plan.reduced_extent(),
        every,
        isa,
        packed: plan.packed_suffix(input.spec().layout),
        float,
        width: if float || size_of::<Bits>() == 1 {
            lane_width(isa, float)
        } else {
            1
        },
        mask: truth_format(dtype).unwrap().1,
        _bits: PhantomData,
    };

    let workers = worker_count(call);
    if count >= workers {
        let team = workers.clamp(1, count);
        let owned = view;
        call.run_ranked(team, move |rank| {
            let start = rank * count / team;
            let end = (rank + 1) * count / team;
            scan_rows(&owned, (start, end), sink);
        })?;
        return Ok(());
    }

    for row in 0..count {
        sink.store(row, parallel_row(call, &view, (row, workers))?);
    }

    Ok(())
}

#[derive(Clone, Copy)]
struct MaskView<'a, Bits> {
    ptr: *const u8,
    layout: &'a Layout,
    plan: &'a Reduction,
    extent: usize,
    every: bool,
    float: bool,
    isa: Option<Isa>,
    packed: bool,
    width: usize,
    mask: u128,
    _bits: PhantomData<Bits>,
}

// SAFETY: the owner joins before dropping the input lease.
unsafe impl<Bits> Send for MaskView<'_, Bits> {}
// SAFETY: workers only read the input.
unsafe impl<Bits> Sync for MaskView<'_, Bits> {}

fn parallel_row<Bits: TruthBits>(
    call: &KernelCall<'_>,
    view: &MaskView<'_, Bits>,
    job: (usize, usize),
) -> Result<bool, TensorError> {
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

fn scan_row<Bits: TruthBits>(view: &MaskView<'_, Bits>, row: usize, range: (usize, usize)) -> bool {
    let (start, end) = range;
    let mut acc = view.every;
    let mut tail_start = start;
    let width = view.width;

    if width > 1 && view.packed && end - start >= width {
        let element_size = size_of::<Bits>();
        let offset = view.layout.byte_offset() + (row * view.extent + start) * element_size;
        let steps = (end - start) / width;

        // SAFETY: each full vector stays inside this packed row's granted range.
        let mask = unsafe {
            scan_tile(
                TruthTile {
                    pointer: view.ptr.add(offset),
                    stride: width * element_size,
                    steps,
                    float: view.float,
                    every: view.every,
                    independent: false,
                },
                view.isa,
            )
        };

        acc = if view.every {
            mask == full_mask(width)
        } else {
            mask != 0
        };

        if acc != view.every {
            return acc;
        }

        tail_start += steps * width;
    }

    for index in tail_start..end {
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

fn load<Bits: TruthBits>(view: &MaskView<'_, Bits>, index: (usize, usize)) -> bool {
    let offset = if view.packed {
        view.layout.byte_offset() + (index.0 * view.extent + index.1) * size_of::<Bits>()
    } else {
        view.plan.element_offset(view.layout, index)
    };

    // SAFETY: `offset` is a logical element of the realized input.
    unsafe {
        view.ptr
            .add(offset)
            .cast::<Bits>()
            .read_unaligned()
            .nonzero(view.mask)
    }
}

fn scan_rows<Bits: TruthBits>(view: &MaskView<'_, Bits>, range: (usize, usize), sink: MaskOut) {
    let (mut row, end) = range;
    let width = view.width;
    let inner = view.plan.inner_rows(view.layout);

    while row < end {
        if width > 1 && end - row >= width && inner - row % inner >= width {
            let offset = view.plan.element_offset(view.layout, (row, 0));
            let element_size = size_of::<Bits>();

            // SAFETY: `inner` proves width adjacent rows at every reduced step.
            let mask = unsafe {
                scan_tile(
                    TruthTile {
                        pointer: view.ptr.add(offset),
                        stride: inner * element_size,
                        steps: view.extent,
                        float: view.float,
                        every: view.every,
                        independent: true,
                    },
                    view.isa,
                )
            };

            for lane in 0..width {
                sink.store(row + lane, mask & (1 << lane) != 0);
            }
            row += width;
        } else {
            sink.store(row, scan_row(view, row, (0, view.extent)));
            row += 1;
        }
    }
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
