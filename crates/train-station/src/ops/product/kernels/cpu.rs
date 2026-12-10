//! Canonical product of each reduced row.

use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, IsaLane, KernelCall, KernelOutcome, KernelSignature,
};
use crate::layout::Layout;
use crate::ops::shared::canonical::{BLOCK, block_spans, spans_cover};
use crate::ops::shared::reduction::{
    ReduceOptions, Reduction, matches_output, reduction_extent_configurations,
};
use crate::ops::shared::row_walk::{RowLeaf, RowSource, impl_reduction_kernels};
use crate::ops::shared::simd::Isa;

use crate::ops::product::tree::{combine_product, product_row_blocks};

/// CPU scalar kernel for [`crate::ops::product::Product`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ProductCpuScalarKernel;

/// AVX-512 leaves of the canonical product tree.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ProductCpuAvx512Kernel;

/// AVX2 leaves of the canonical product tree.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ProductCpuAvx2Kernel;

/// SSE2 leaves of the canonical product tree.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ProductCpuSseKernel;

pub(in crate::ops::product) fn product_supports(
    options: &ReduceOptions,
    signature: KernelSignature<'_>,
) -> bool {
    matches_output(options, signature)
}

pub(in crate::ops::product) fn execute(
    call: &mut KernelCall<'_>,
    options: &ReduceOptions,
    isa: Option<Isa>,
) -> Result<(), TensorError> {
    if crate::ops::shared::half_reduce::is_half(call.inputs()[0].spec().dtype) {
        return crate::ops::shared::half_reduce::execute::<
            { crate::ops::shared::half_reduce::PRODUCT },
        >(call, options);
    }

    let plan = Reduction::prepare(call.inputs()[0].spec().layout.shape(), options)?;
    let count = plan.output_count();
    if count == 0 {
        return Ok(());
    }

    let output = {
        let slot = &mut call.outputs()[0];
        SharedOut {
            ptr: slot.as_mut_ptr(),
            base: slot.spec().layout.byte_offset(),
        }
    };

    let extent = plan.reduced_extent();
    if extent == 0 {
        for index in 0..count {
            output.store(index, 1.0);
        }
        return Ok(());
    }

    let input = call.inputs()[0];
    let view = ProductView {
        ptr: input.as_ptr(),
        layout: input.spec().layout,
        plan: &plan,
        extent,
        isa,
    };
    let workers = schedule_workers(call);

    if count == 1 {
        let total = parallel_product(call, &view, (0, workers))?;
        output.store(0, total);
        return Ok(());
    }

    if count >= workers as usize {
        let owned = view;
        let team = (workers as usize).clamp(1, count);

        call.run_ranked(team, move |rank| {
            let start = rank * count / team;
            let end = (rank + 1) * count / team;
            for row in start..end {
                output.store(row, serial_product(&owned, row));
            }
        })?;
        return Ok(());
    }

    for row in 0..count {
        let total = parallel_product(call, &view, (row, workers))?;
        output.store(row, total);
    }

    Ok(())
}

#[derive(Clone, Copy)]
struct ProductView<'a> {
    ptr: *const u8,
    layout: &'a Layout,
    plan: &'a Reduction,
    extent: usize,
    isa: Option<Isa>,
}

// SAFETY: the owner joins before dropping the input lease.
unsafe impl Send for ProductView<'_> {}
// SAFETY: workers only read the input.
unsafe impl Sync for ProductView<'_> {}

fn schedule_workers(call: &KernelCall<'_>) -> u32 {
    call.configuration()
        .map(|configuration| configuration.workers())
        .unwrap_or(1)
        .max(1)
}

fn chunk_exp(call: &KernelCall<'_>) -> u32 {
    call.configuration()
        .map(|configuration| u32::from(configuration.tile_k()))
        .unwrap_or(0)
}

fn span_product(
    view: &ProductView<'_>,
    row: usize,
    span: crate::ops::shared::canonical::BlockSpan,
) -> f32 {
    let source = RowSource {
        ptr: view.ptr,
        layout: view.layout,
        plan: view.plan,
    };
    let leaf = RowLeaf::new(source, row, view.isa);
    product_row_blocks(&leaf, (span.lo, span.hi))
}

fn serial_product(view: &ProductView<'_>, row: usize) -> f32 {
    span_product(
        view,
        row,
        crate::ops::shared::canonical::BlockSpan {
            lo: 0,
            hi: view.extent.div_ceil(BLOCK),
        },
    )
}

fn parallel_product(
    call: &KernelCall<'_>,
    view: &ProductView<'_>,
    job: (usize, u32),
) -> Result<f32, TensorError> {
    let (row, workers) = job;
    let blocks = view.extent.div_ceil(BLOCK);
    let exp = chunk_exp(call);

    let team = if spans_cover(blocks, workers, exp) {
        workers
    } else {
        1
    };

    let (spans, count) = block_spans(blocks, team, exp);
    if count <= 1 {
        return Ok(serial_product(view, row));
    }

    let mut parts = [(0usize, 0usize, 1.0f32); 4];
    let slots = Slots(parts.as_mut_ptr());
    let view = *view;

    call.run_ranked(count, move |rank| {
        if rank >= count {
            return;
        }
        let span = spans[rank];
        let value = span_product(&view, row, span);
        slots.store(rank, (span.lo, span.hi, value));
    })?;

    Ok(combine_product(blocks, &parts[..count]))
}

#[derive(Clone, Copy)]
struct Slots(*mut (usize, usize, f32));
// SAFETY: the pointer addresses the owner's stack array, which outlives the join.
unsafe impl Send for Slots {}
// SAFETY: ranks write disjoint slots.
unsafe impl Sync for Slots {}

impl Slots {
    fn store(self, rank: usize, value: (usize, usize, f32)) {
        // SAFETY: `rank` is this worker's slot.
        unsafe { self.0.add(rank).write(value) }
    }
}

#[derive(Clone, Copy)]
struct SharedOut {
    ptr: *mut u8,
    base: usize,
}
// SAFETY: the pointer addresses the output lease, which outlives the join.
unsafe impl Send for SharedOut {}
// SAFETY: ranks write disjoint output elements.
unsafe impl Sync for SharedOut {}

impl SharedOut {
    fn store(self, index: usize, value: f32) {
        let offset = self.base.wrapping_add(index.wrapping_mul(4));
        // SAFETY: `index` belongs to this rank and the output is exclusive f32.
        unsafe { self.ptr.add(offset).cast::<f32>().write(value) }
    }
}

fn configurations(
    options: &ReduceOptions,
    query: ConfigurationQuery<'_>,
    isa: IsaLane,
) -> ConfigurationSet {
    reduction_extent_configurations(options, query, isa)
}

fn run_product(
    attributes: &ReduceOptions,
    call: &mut KernelCall<'_>,
    isa: Option<Isa>,
) -> Result<KernelOutcome, TensorError> {
    execute(call, attributes, isa)?;
    Ok(KernelOutcome::Ready)
}

impl_reduction_kernels!(
    with_isa ReduceOptions,
    product_supports,
    configurations,
    run_product,
    ProductCpuScalarKernel,
    ProductCpuSseKernel,
    ProductCpuAvx2Kernel,
    ProductCpuAvx512Kernel
);
