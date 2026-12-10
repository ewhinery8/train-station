//! The forward body shared by `scatter` and `scatter_add`: a packed copy of the
//! target, then the indexed writes by column.
//!
//! The copy is cut into element ranges and the writes into column ranges, one
//! launch each, so a rank never reads a slot another rank is writing. Within a
//! column the entries run in ascending order of `dim`, so the last logical
//! writer of `scatter` wins and `scatter_add` adds in ascending logical source
//! order for every worker count.

use crate::dtype::Element;
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, IsaLane, KernelCall, KernelOutcome,
    KernelSignature, LiveSpan, cap_workers, elementwise_candidates, partition_contiguous,
};
use crate::ops::gather::index;
use crate::ops::shared::column_walk::{
    Assign, ColumnJob, ColumnPointers, ColumnShape, Columns, Combine, IndexView, lowest_failure,
};
use crate::ops::shared::copy_tiles::{CopyPointers, copy_logical_range};
use crate::ops::shared::index_lines::{FirstFailure, nonempty_shape, nonempty_strides};
use crate::runtime::CPU_DEVICE;

/// Whether `index` may scatter `source` into a target of shape `table` along `dim`.
///
/// ATen's rule: the ranks agree with rank 0 counted as one axis, the index is no
/// larger than the target on every axis but `dim`, and no larger than the
/// source on every axis. An index without elements writes nothing and nothing
/// is compared.
pub(crate) fn scatter_fits(shapes: (&[usize], &[usize], &[usize]), dim: usize) -> bool {
    let (table, index, source) = shapes;

    if index.contains(&0) {
        return true;
    }

    let (table, shape, source) = (
        nonempty_shape(table),
        nonempty_shape(index),
        nonempty_shape(source),
    );

    table.len() == shape.len()
        && source.len() == shape.len()
        && dim < table.len()
        && shape
            .iter()
            .zip(table)
            .enumerate()
            .all(|(axis, (&wanted, &available))| axis == dim || wanted <= available)
        && shape
            .iter()
            .zip(source)
            .all(|(&wanted, &available)| wanted <= available)
}

/// The facts `supports` of a scatter kernel re-establishes: host dtypes on cpu
/// (`dtype_ok` narrows them), an I32 or I64 index, the source of the target's dtype, a
/// packed output of the target's shape and an index that fits.
pub(crate) fn scatter_supports(
    dim: usize,
    signature: KernelSignature<'_>,
    dtype_ok: impl Fn(crate::dtype::DtypeIdentity) -> bool,
) -> bool {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;

    let ([table, index, source], [output]) = (inputs, outputs) else {
        return false;
    };

    dtype_ok(table.dtype)
        && source.dtype == table.dtype
        && output.dtype == table.dtype
        && index::width(index.dtype) == Some(index.layout.element_stride())
        && [table.device, index.device, source.device, output.device]
            .iter()
            .all(|device| *device == CPU_DEVICE)
        && table.layout.element_stride() == output.layout.element_stride()
        && source.layout.element_stride() == output.layout.element_stride()
        && output.layout.is_contiguous()
        && output.layout.byte_offset() == 0
        && output.shape() == table.shape()
        && dim < nonempty_shape(table.shape()).len()
        && scatter_fits((table.shape(), index.shape(), source.shape()), dim)
}

/// Bytes an indexed write moves: the target copied once (read and written), per
/// entry its index and `per_entry_reads` more bytes, and each slot written at
/// most once beyond the copy (an entry's slot is a cache hit after the copy, so a
/// slot is not charged per entry).
pub(crate) fn write_traffic(target_bytes: u64, entries: u64, width: (u64, u64, u64)) -> u64 {
    let (width, index_width, per_entry_reads) = width;
    target_bytes
        .saturating_mul(2)
        .saturating_add(entries.saturating_mul(index_width + per_entry_reads))
        .saturating_add(entries.saturating_mul(width).min(target_bytes))
}

/// Team schedules: serial plus the 2 and 4 worker teams the issued traffic pays
/// for, never more workers than columns. The traffic is [`write_traffic`] with the
/// source read per entry.
pub(crate) fn scatter_configurations(
    dim: usize,
    query: ConfigurationQuery<'_>,
) -> ConfigurationSet {
    let signature = query.signature();
    let (index, output) = (signature.inputs[1].layout, signature.outputs[0].layout);
    let width = output.element_stride().max(1) as u64;
    let entries = index.numel();

    let columns = match nonempty_shape(index.shape()).get(dim) {
        Some(&line) if line > 0 => entries / line,
        _ => entries,
    };

    let moved = write_traffic(
        (output.numel() as u64).saturating_mul(width),
        entries as u64,
        (width, index.element_stride() as u64, width),
    );

    elementwise_candidates(ElementwiseSpec {
        isa: IsaLane::Scalar,
        span: LiveSpan::Packed,
        numel: output.numel().max(entries),
        worker_limit: cap_workers(query).min(columns.clamp(1, u32::MAX as usize) as u32),
        flops_per_element: 1,
        logical_bytes: moved,
        issued_bytes: moved,
        cache_bytes: moved,
        dtype_bytes: width.clamp(1, 255) as u16,
        proposal: query.proposal(),
    })
}

/// The scatter body for the element width of `M`: copy the target, write the
/// indexed elements, report the lowest failing index.
///
/// Inputs are the target, the index and the source; the output is the packed
/// result. A failure leaves the output unpublished.
pub(crate) fn run_scatter<M: Combine>(
    call: &mut KernelCall<'_>,
    dim: usize,
    operation: &'static str,
) -> Result<KernelOutcome, TensorError> {
    if call.inputs()[1].spec().layout.element_stride() == size_of::<i64>() {
        run_typed::<M, i64>(call, dim, operation)
    } else {
        run_typed::<M, i32>(call, dim, operation)
    }
}

fn run_typed<M: Combine, I: Element + Into<i64>>(
    call: &mut KernelCall<'_>,
    dim: usize,
    operation: &'static str,
) -> Result<KernelOutcome, TensorError> {
    let [table, index, source] = [call.inputs()[0], call.inputs()[1], call.inputs()[2]];
    let (table_layout, index_layout, source_layout) = (
        table.spec().layout,
        index.spec().layout,
        source.spec().layout,
    );

    let output_layout = call.outputs()[0].spec().layout;
    let numel = output_layout.numel();
    let output = call.outputs()[0].as_mut_ptr();
    let workers = call
        .configuration()
        .map_or(1, |configuration| configuration.workers().max(1) as usize);

    if numel > 0 {
        let copy = CopyPointers {
            source: table.as_ptr(),
            output,
            width: M::WIDTH,
        };

        #[allow(clippy::redundant_locals)]
        // the copy keeps the closure from capturing the raw pointers
        call.run_ranked(workers, |rank| {
            let copy = copy;
            if rank >= workers {
                return;
            }

            let range = partition_contiguous(numel, rank, workers);

            if range.0 < range.1 {
                // SAFETY: `supports` fixed the geometry; the dispatcher realized
                // the target and owns the output until the join.
                unsafe { copy_logical_range(table_layout, copy, range) };
            }
        })?;
    }

    if index_layout.numel() == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let shape = nonempty_shape(index_layout.shape());
    let index_strides = nonempty_strides(index_layout.byte_strides());
    let columns = Columns::new(&ColumnShape {
        operation,
        dim,
        bound: nonempty_shape(output_layout.shape())[dim],
        shape,
        strides: [
            index_strides,
            nonempty_strides(source_layout.byte_strides()),
            nonempty_strides(output_layout.byte_strides()),
        ],
        bases: [
            index_layout.byte_offset() as isize,
            source_layout.byte_offset() as isize,
            0,
        ],
    });

    let first = FirstFailure::new();
    let job = ColumnJob {
        pointers: ColumnPointers {
            index: index.as_ptr(),
            source: source.as_ptr(),
            target: output,
        },
        first: &first,
    };

    call.run_ranked(workers, |rank| {
        if rank >= workers {
            return;
        }

        let range = partition_contiguous(columns.columns, rank, workers);

        if range.0 < range.1 {
            // SAFETY: `supports` fixed the geometry; each column owns its target
            // slots, and every index is checked before a target address is formed.
            unsafe { columns.write::<M, I>(&job, range) };
        }
    })?;

    if first.get().is_some() {
        // SAFETY: the index is realized and every position of its shape holds an index of type I.
        return Err(unsafe {
            lowest_failure::<I>(
                operation,
                (dim, columns.bound),
                IndexView {
                    base: index.as_ptr(),
                    shape,
                    strides: index_strides,
                    offset: index_layout.byte_offset() as isize,
                },
            )
        });
    }

    Ok(KernelOutcome::Ready)
}

/// [`run_scatter`] for `scatter`: stores a copy of each source element, whose
/// width is 1, 2, 4, 8 or 16 bytes.
pub(crate) fn run_assign(
    call: &mut KernelCall<'_>,
    dim: usize,
    width: usize,
) -> Result<KernelOutcome, TensorError> {
    match width {
        1 => run_scatter::<Assign<u8>>(call, dim, "scatter"),
        2 => run_scatter::<Assign<u16>>(call, dim, "scatter"),
        4 => run_scatter::<Assign<u32>>(call, dim, "scatter"),
        8 => run_scatter::<Assign<u64>>(call, dim, "scatter"),
        16 => run_scatter::<Assign<u128>>(call, dim, "scatter"),
        _ => unreachable!("host element widths are 1, 2, 4, 8 and 16"),
    }
}
