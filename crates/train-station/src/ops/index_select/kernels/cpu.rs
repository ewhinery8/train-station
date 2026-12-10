//! The CPU index_select kernel.
//!
//! A packed source is copied as slabs: the source is `[outer, bound, inner]`
//! around the axis and each `(outer, index)` pair is one contiguous slab. Any
//! other layout runs the gather walk with the index vector viewed at stride
//! zero on every other axis.

use crate::dtype::{Element, I32_DTYPE};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelOutcome, KernelSignature,
    partition_contiguous,
};
use crate::layout::Layout;
use crate::ops::copy::host_width;
use crate::ops::gather::index;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::gather_rows::{GatherRows, RowPointers};
use crate::ops::shared::index_lines::{
    FirstFailure, index_error, nonempty_shape, nonempty_strides, out_of_range,
    selection_configurations,
};
use crate::ops::shared::small::Small;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};

use crate::ops::index_select::INDEX_SELECT;

/// Selects slices of the source along the attribute axis into a fresh packed output.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct IndexSelectCpuKernel;

/// `outer` and `inner` extents of a packed source around the axis, and the element width.
#[derive(Clone, Copy)]
struct Slabs {
    outer: usize,
    inner: usize,
    width: usize,
}

impl Slabs {
    fn of(layout: &Layout, dim: usize) -> Option<Self> {
        if !layout.is_contiguous() {
            return None;
        }
        let shape = nonempty_shape(layout.shape());
        Some(Self {
            outer: shape[..dim].iter().product(),
            inner: shape[dim + 1..].iter().product(),
            width: layout.element_stride(),
        })
    }
}

/// The index vector: base pointer, byte offset of element 0, byte stride, count,
/// and the axis it indexes with that axis' extent.
#[derive(Clone, Copy)]
struct Vector {
    base: *const u8,
    offset: isize,
    stride: isize,
    count: usize,
    dim: usize,
    bound: usize,
}

// SAFETY: the launch joins before the operand drops; ranks only read the index.
unsafe impl Send for Vector {}
// SAFETY: as above.
unsafe impl Sync for Vector {}

/// Source and output bases of a slab copy.
#[derive(Clone, Copy)]
struct SlabPointers {
    source: *const u8,
    output: *mut u8,
}

// SAFETY: the launch joins before the operands drop; ranks write disjoint slabs.
unsafe impl Send for SlabPointers {}
// SAFETY: as above.
unsafe impl Sync for SlabPointers {}

// SAFETY: `supports` admits a host-width source on cpu, an I32 or I64 index vector on
// cpu, a packed output from offset 0 whose shape is the source's with the axis
// resized to the index count, and a wrapped axis. `run` checks every index
// against the axis extent before an address is formed, and a source address is
// formed only from such an index, so every read is inside the source span the
// dispatcher realized; each output element is written once by its rank's
// disjoint range.
unsafe impl Kernel for IndexSelectCpuKernel {
    type Attributes = usize;

    fn supports(&self, dim: &usize, signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        let ([table, index], [output]) = (inputs, outputs) else {
            return false;
        };

        let count = index.layout.numel();
        let rank = table.layout.rank();

        host_width(table.dtype).is_some()
            && output.dtype == table.dtype
            && index::width(index.dtype).is_some()
            && index.layout.rank() <= 1
            && [table.device, index.device, output.device]
                .iter()
                .all(|device| *device == CPU_DEVICE)
            && table.layout.element_stride() == output.layout.element_stride()
            && Some(index.layout.element_stride()) == index::width(index.dtype)
            && output.layout.is_contiguous()
            && output.layout.byte_offset() == 0
            && *dim < nonempty_shape(table.shape()).len()
            && output.layout.rank() == rank
            && if rank == 0 {
                count == 1
            } else {
                output.shape().iter().enumerate().all(|(axis, &extent)| {
                    extent
                        == if axis == *dim {
                            count
                        } else {
                            table.shape()[axis]
                        }
                })
            }
    }

    fn configurations(&self, dim: &usize, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        let signature = query.signature();
        let output_count = signature.outputs[0].layout.numel();

        let units = if output_count == 0 {
            0
        } else {
            match Slabs::of(signature.inputs[0].layout, *dim) {
                Some(slabs) => slabs.outer * signature.inputs[1].layout.numel(),
                None => output_count,
            }
        };

        selection_configurations(query, units)
    }

    fn run(&self, dim: &usize, call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        if call.inputs()[1].spec().dtype == I32_DTYPE.identity() {
            run::<i32>(dim, call)
        } else {
            run::<i64>(dim, call)
        }
    }
}

fn run<I: Element + Into<i64>>(
    dim: &usize,
    mut call: KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let [table, index] = [call.inputs()[0], call.inputs()[1]];
    let (table_layout, index_layout) = (table.spec().layout, index.spec().layout);
    let count = index_layout.numel();

    if count == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let vector = Vector {
        base: index.as_ptr(),
        offset: index_layout.byte_offset() as isize,
        stride: index_layout.byte_strides().first().copied().unwrap_or(0),
        count,
        dim: *dim,
        bound: nonempty_shape(table_layout.shape())[*dim],
    };

    if call.outputs()[0].spec().layout.numel() == 0 {
        // SAFETY: `supports` fixed the vector geometry; the index was realized.
        return unsafe { vector.check_all::<I>() };
    }
    let Some(slabs) = Slabs::of(table_layout, *dim) else {
        return run_walk::<I>(table, &vector, &mut call);
    };

    let job = SlabJob {
        slabs,
        vector: &vector,
        pointers: SlabPointers {
            // SAFETY: the byte offset lies inside the realized source span.
            source: unsafe { table.as_ptr().add(table_layout.byte_offset()) },
            output: call.outputs()[0].as_mut_ptr(),
        },
    };

    // Many outer positions reuse each index: check the vector once, serially
    // and in order, instead of once per pair.
    let prechecked = slabs.outer > 1;
    if prechecked {
        // SAFETY: `supports` fixed the vector geometry; the index was realized.
        unsafe { vector.check_all::<I>()? };
    }

    let workers = workers_of(&call);
    let pairs = slabs.outer * count;
    let first = FirstFailure::new();

    call.run_ranked(workers, |rank| {
        if rank >= workers {
            return;
        }

        let range = partition_contiguous(pairs, rank, workers);
        if range.0 < range.1 {
            // SAFETY: `supports` fixed the geometry; the dispatcher owns the
            // output exclusively until the join.
            unsafe { copy_slabs::<I>(&job, (range.0, range.1, &first), prechecked) };
        }
    })?;

    match first.get() {
        // SAFETY: the position is a recorded failing pair of this call.
        Some(pair) => Err(unsafe { vector.failure::<I>(pair % count) }),
        None => Ok(KernelOutcome::Ready),
    }
}

fn workers_of(call: &KernelCall<'_>) -> usize {
    call.configuration()
        .map_or(1, |configuration| configuration.workers().max(1) as usize)
}

/// The operands of a slab copy.
#[derive(Clone, Copy)]
struct SlabJob<'a> {
    slabs: Slabs,
    vector: &'a Vector,
    pointers: SlabPointers,
}

impl Vector {
    /// # Safety
    /// `entry < count`, and the vector addresses initialized I elements.
    unsafe fn failure<I: Element + Into<i64>>(&self, entry: usize) -> TensorError {
        // SAFETY: forwarded from the caller.
        let value =
            unsafe { index::read::<I>(self.base, self.offset + entry as isize * self.stride) };

        index_error("index_select", value, (self.dim, self.bound))
    }

    /// Validates every index when the output has no elements to copy.
    ///
    /// # Safety
    /// The vector addresses `count` initialized I elements.
    unsafe fn check_all<I: Element + Into<i64>>(&self) -> Result<KernelOutcome, TensorError> {
        for entry in 0..self.count {
            // SAFETY: forwarded from the caller.
            let value =
                unsafe { index::read::<I>(self.base, self.offset + entry as isize * self.stride) };
            if out_of_range(value, self.bound) {
                return Err(index_error("index_select", value, (self.dim, self.bound)));
            }
        }

        Ok(KernelOutcome::Ready)
    }
}

pub(in crate::ops::index_select) fn check_index(
    index: &crate::Tensor,
    (dim, bound): (usize, usize),
) -> Result<(), TensorError> {
    let lease = crate::execution::Value::realize(index.value())?;
    let layout = index.layout();
    let vector = Vector {
        base: lease.as_ptr(),
        offset: layout.byte_offset() as isize,
        stride: layout.byte_strides().first().copied().unwrap_or(0),
        count: index.numel(),
        dim,
        bound,
    };

    // SAFETY: the index dtype was checked at inference and the lease covers its layout.
    unsafe {
        if index.dtype().identity() == I32_DTYPE.identity() {
            vector.check_all::<i32>()?;
        } else {
            vector.check_all::<i64>()?;
        }
    }

    Ok(())
}

/// Copies the `(outer, entry)` pairs `start..end`; a pair is `inner * width` bytes.
///
/// A slab of one, four or eight bytes is copied by its width with the width a
/// compile-time constant, so the common row-gather of a vector is a plain load
/// and store; any other slab is one `memcpy` each.
///
/// # Safety
///
/// `start..end` lies inside `outer * count` pairs. The vector addresses
/// initialized I elements. For every outer position and index in `0..bound`
/// the source holds one slab at `(outer * bound + index) * inner * width`; the
/// output holds pair `p` at `p * inner * width` and is exclusively owned for
/// `start..end`. With `prechecked` the caller has checked every index.
unsafe fn copy_slabs<I: Element + Into<i64>>(
    job: &SlabJob<'_>,
    work: (usize, usize, &FirstFailure),
    prechecked: bool,
) {
    let slab = job.slabs.inner * job.slabs.width;

    // SAFETY: forwarded from the caller; each closure copies exactly `slab` bytes.
    unsafe {
        match (slab, prechecked) {
            (1, false) => copy_pairs::<I, true, 1>(job, work, |from, to| to.write(from.read())),
            (1, true) => copy_pairs::<I, false, 1>(job, work, |from, to| to.write(from.read())),
            (4, false) => copy_pairs::<I, true, 4>(job, work, |from, to| copy_word(from, to)),
            (4, true) => copy_pairs::<I, false, 4>(job, work, |from, to| copy_word(from, to)),
            (8, false) => copy_pairs::<I, true, 8>(job, work, |from, to| copy_double(from, to)),
            (8, true) => copy_pairs::<I, false, 8>(job, work, |from, to| copy_double(from, to)),
            (_, false) => copy_pairs::<I, true, 0>(job, work, |from, to| {
                from.copy_to_nonoverlapping(to, slab)
            }),
            (_, true) => copy_pairs::<I, false, 0>(job, work, |from, to| {
                from.copy_to_nonoverlapping(to, slab)
            }),
        }
    }
}

/// # Safety
/// `from` addresses four initialized bytes and `to` four exclusive ones.
#[inline(always)]
unsafe fn copy_word(from: *const u8, to: *mut u8) {
    // SAFETY: forwarded from the caller.
    unsafe {
        to.cast::<u32>()
            .write_unaligned(from.cast::<u32>().read_unaligned());
    }
}

/// # Safety
/// `from` addresses eight initialized bytes and `to` eight exclusive ones.
#[inline(always)]
unsafe fn copy_double(from: *const u8, to: *mut u8) {
    // SAFETY: forwarded from the caller.
    unsafe {
        to.cast::<u64>()
            .write_unaligned(from.cast::<u64>().read_unaligned());
    }
}

/// # Safety
/// As [`copy_slabs`]; with `CHECK` false the caller has checked every index.
/// `SLAB` is the slab size in bytes, or 0 when it is only known at run time.
/// `copy` moves one slab from a valid source to the output slot.
///
/// The pairs of one outer position are one run over the index vector, so the
/// hot loop carries no outer bookkeeping and holds the vector's fields in
/// registers (a store through the raw output pointer could otherwise alias them).
#[inline(always)]
unsafe fn copy_pairs<I: Element + Into<i64>, const CHECK: bool, const SLAB: usize>(
    job: &SlabJob<'_>,
    work: (usize, usize, &FirstFailure),
    copy: impl Fn(*const u8, *mut u8),
) {
    let (start, end, first) = work;
    let SlabJob {
        slabs,
        vector,
        pointers,
    } = *job;
    let Vector {
        base,
        offset,
        stride,
        count,
        bound,
        ..
    } = *vector;

    let slab = if SLAB == 0 {
        slabs.inner * slabs.width
    } else {
        SLAB
    };
    let (mut outer, mut entry) = (start / count, start % count);
    let mut pair = start;

    while pair < end {
        let run = (count - entry).min(end - pair);
        // SAFETY: `outer < outer extent` for a pair inside the range.
        let source = unsafe { pointers.source.add(outer * bound * slab) };
        // SAFETY: the run's pairs are inside this rank's exclusive output range.
        let output = unsafe { pointers.output.add(pair * slab) };
        let mut at = offset + entry as isize * stride;
        for step in 0..run {
            // SAFETY: forwarded from the caller.
            let value = unsafe { index::read::<I>(base, at) };

            if CHECK && out_of_range(value, bound) {
                first.note(pair + step);
                return;
            }

            // SAFETY: the index is in range (checked here or by the caller), so
            // the slab is inside the source; the output slab is this pair's own.
            unsafe { copy(source.add(value as usize * slab), output.add(step * slab)) };
            at += stride;
        }

        pair += run;
        entry = 0;
        outer += 1;
    }
}

/// The gather walk over the output positions, for a source that is not packed.
fn run_walk<I: Element + Into<i64>>(
    table: crate::kernel::KernelInput<'_>,
    vector: &Vector,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let table_layout = table.spec().layout;
    let output_layout = call.outputs()[0].spec().layout;
    let numel = output_layout.numel();
    let mut index_strides = Small::<isize, INLINE_RANK>::filled(output_layout.rank().max(1), 0);
    index_strides.as_mut_slice()[vector.dim] = vector.stride;

    let rows = GatherRows {
        operation: "index_select",
        shape: nonempty_shape(output_layout.shape()),
        index: (index_strides.as_slice(), vector.offset),
        table: (
            nonempty_strides(table_layout.byte_strides()),
            table_layout.byte_offset() as isize,
        ),
        dim: vector.dim,
        bound: vector.bound,
        width: table_layout.element_stride(),
    };

    let pointers = RowPointers {
        index: vector.base,
        table: table.as_ptr(),
        output: call.outputs()[0].as_mut_ptr(),
    };

    let workers = workers_of(call);
    let first = FirstFailure::new();

    call.run_ranked(workers, |rank| {
        if rank >= workers {
            return;
        }

        let range = partition_contiguous(numel, rank, workers);
        if range.0 < range.1 {
            // SAFETY: `supports` fixed the geometry; the dispatcher realized both
            // inputs and owns the output exclusively until the join.
            unsafe { index::copy::<I>(&rows, pointers, (range.0, range.1, &first)) };
        }
    })?;

    match first.get() {
        // SAFETY: `position` is a recorded failing output position.
        Some(position) => Err(unsafe { index::failure::<I>(&rows, pointers.index, position) }),
        None => Ok(KernelOutcome::Ready),
    }
}

pub(in crate::ops::index_select) fn install_kernel(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    register_cpu_kernel(
        builder,
        INDEX_SELECT,
        ("index_select_cpu", "1.0.0"),
        (None, PrioritySlot::F32),
        IndexSelectCpuKernel,
    )
}
