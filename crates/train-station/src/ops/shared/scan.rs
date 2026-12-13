//! Ordered scans along one axis. Independent rows use SIMD lanes and the existing team.

#![allow(clippy::too_many_arguments)]

use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome, partition_contiguous};
use crate::ops::shared::axis_rows::{along, read_f32, reduced_axis, row_origin, write_f32};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lane_ops::canonical_nan;
use crate::ops::shared::lanes::F64x1;
use crate::ops::shared::simd::Isa;

/// Sequential association along the named axis.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum ScanKind {
    Sum,
    Prod,
}

pub(crate) fn run_scan(
    dim: i64,
    kind: ScanKind,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let input = call.inputs()[0];

    // Integer and complex scans publish a different encoding than this F32 carry.
    if input.spec().dtype != crate::F32_DTYPE.identity() {
        return crate::ops::cumsum::kernels::wide::run(dim, kind, call);
    }

    let source_layout = input.spec().layout;
    let axis = reduced_axis(source_layout.shape(), dim as isize)?;

    if call.outputs()[0].spec().layout.numel() == 0 || axis.rows == 0 || axis.extent == 0 {
        return Ok(KernelOutcome::Ready);
    }

    // Each F32 row retains its F64 carry, so a register holds half as many rows as F32 lanes.
    let isa = isa.filter(|isa| axis.rows >= isa.width() / 2);
    let width = isa.map_or(1, |isa| isa.width() / 2);
    let blocks = axis.rows.div_ceil(width);

    let pointers = ScanPtrs {
        source: input.as_ptr(),
        destination: call.outputs()[0].as_mut_ptr(),
    };

    let shape = source_layout.shape();
    let source_strides = source_layout.byte_strides();
    let source_base = source_layout.byte_offset();
    let destination_strides = call.outputs()[0].spec().layout.byte_strides();

    let workers = call
        .configuration()
        .map(|configuration| configuration.workers().max(1) as usize)
        .unwrap_or(1)
        .min(blocks);

    let view = ScanView {
        pointers,
        shape,
        source_strides,
        source_base,
        destination_strides,
        axis: axis.axis,
        extent: axis.extent,
        kind,
    };

    call.run_ranked(workers, move |rank| {
        if rank >= workers {
            return;
        }

        let (start, end) = partition_contiguous(blocks, rank, workers);
        let start = start * width;
        let end = end.saturating_mul(width).min(axis.rows);

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Some(isa) = isa {
            // SAFETY: the selected kernel's supports gates its ISA; each rank owns these rows.
            unsafe {
                match isa {
                    Isa::Sse => scan_sse(&view, start, end),
                    Isa::Avx2 => scan_avx2(&view, start, end),
                    Isa::Avx512 => scan_avx512(&view, start, end),
                }
            }
            return;
        }

        for row in start..end {
            scan_row(&view, row);
        }
    })?;

    Ok(KernelOutcome::Ready)
}

#[derive(Clone, Copy)]
struct ScanPtrs {
    source: *const u8,
    destination: *mut u8,
}

// SAFETY: the launch joins before return, and each rank writes disjoint rows.
unsafe impl Send for ScanPtrs {}
// SAFETY: workers read the input and write disjoint output rows.
unsafe impl Sync for ScanPtrs {}

#[derive(Clone, Copy)]
struct ScanView<'a> {
    pointers: ScanPtrs,
    shape: &'a [usize],
    source_strides: &'a [isize],
    source_base: usize,
    destination_strides: &'a [isize],
    axis: usize,
    extent: usize,
    kind: ScanKind,
}

// SAFETY: the owner joins before the layouts drop.
unsafe impl Send for ScanView<'_> {}
// SAFETY: workers read shared geometry and write disjoint rows.
unsafe impl Sync for ScanView<'_> {}

// Only the three instantiations below use this body; WIDTH equals L::WIDTH. Every lane owns
// one whole row. Gathering row neighbours handles transposes and signed/broadcast strides
// without packing the tensor or changing its published layout.
#[inline(always)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn scan_rows<L: LaneOps<Elem = f64>, const WIDTH: usize, const PRODUCT: bool>(
    view: &ScanView<'_>,
    start: usize,
    end: usize,
) {
    let source_stride = view.source_strides.get(view.axis).copied().unwrap_or(0);
    let destination_stride = view
        .destination_strides
        .get(view.axis)
        .copied()
        .unwrap_or(0);

    let mut row = start;

    while end - row >= WIDTH {
        let mut source_offsets: [usize; WIDTH] = std::array::from_fn(|lane| {
            row_origin(
                view.shape,
                view.source_strides,
                view.source_base,
                view.axis,
                row + lane,
            )
        });
        let mut destination_offsets: [usize; WIDTH] = std::array::from_fn(|lane| {
            row_origin(
                view.shape,
                view.destination_strides,
                0,
                view.axis,
                row + lane,
            )
        });
        let mut carry = L::splat(if PRODUCT { 1.0 } else { 0.0 });

        for _ in 0..view.extent {
            let values: [f64; WIDTH] = std::array::from_fn(|lane| {
                f64::from(read_f32(view.pointers.source, source_offsets[lane]))
            });
            // SAFETY: values contains exactly L::WIDTH initialized doubles.
            let values = unsafe { L::load(values.as_ptr()) };
            let next = if PRODUCT {
                carry.mul(values)
            } else {
                carry.add(values)
            };
            carry = canonical_nan((carry, values), next);

            let mut published = [0.0f64; WIDTH];
            // SAFETY: published contains exactly L::WIDTH exclusive double slots.
            unsafe { carry.store(published.as_mut_ptr()) };
            for lane in 0..WIDTH {
                write_f32(
                    view.pointers.destination,
                    destination_offsets[lane],
                    published[lane] as f32,
                );
                source_offsets[lane] = source_offsets[lane].wrapping_add_signed(source_stride);
                destination_offsets[lane] =
                    destination_offsets[lane].wrapping_add_signed(destination_stride);
            }
        }

        row += WIDTH;
    }

    for row in row..end {
        scan_row(view, row);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! scan_specialist {
    ($name:ident, $feature:literal, $lanes:ident, $width:literal) => {
        /// # Safety
        /// The named target feature is available; the view owns rows in `start..end`.
        #[target_feature(enable = $feature)]
        unsafe fn $name(view: &ScanView<'_>, start: usize, end: usize) {
            use crate::ops::shared::lanes::$lanes;

            match view.kind {
                ScanKind::Sum => scan_rows::<$lanes, $width, false>(view, start, end),
                ScanKind::Prod => scan_rows::<$lanes, $width, true>(view, start, end),
            }
        }
    };
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
scan_specialist!(scan_sse, "sse2", F64x2, 2);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
scan_specialist!(scan_avx2, "avx2", F64x4, 4);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
scan_specialist!(scan_avx512, "avx512f", F64x8, 8);

fn scan_row(view: &ScanView<'_>, row: usize) {
    let source_origin = row_origin(
        view.shape,
        view.source_strides,
        view.source_base,
        view.axis,
        row,
    );
    let destination_origin = row_origin(view.shape, view.destination_strides, 0, view.axis, row);
    let source_stride = view.source_strides.get(view.axis).copied().unwrap_or(0);
    let destination_stride = view
        .destination_strides
        .get(view.axis)
        .copied()
        .unwrap_or(0);

    // ATen accumulates a row in double and rounds each published element, so a transient overflow,
    // underflow or cancellation inside the row does not reach later elements.
    let mut acc = match view.kind {
        ScanKind::Sum => 0.0f64,
        ScanKind::Prod => 1.0f64,
    };

    for index in 0..view.extent {
        let value = f64::from(read_f32(
            view.pointers.source,
            along(source_origin, source_stride, index),
        ));
        let next = match view.kind {
            ScanKind::Sum => acc + value,
            ScanKind::Prod => acc * value,
        };
        acc = canonical_nan((F64x1(acc), F64x1(value)), F64x1(next)).0;
        write_f32(
            view.pointers.destination,
            along(destination_origin, destination_stride, index),
            acc as f32,
        );
    }
}

// F32 reverse bodies sit beside the typed reverse scans. These names stay the VJP entry.
pub(crate) use crate::ops::cumsum::kernels::f32_reverse::{cumprod_vjp, reverse_cumsum};
