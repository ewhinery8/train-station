//! Typed ordered scans. SIMD lanes own independent rows; carries never cross lanes.

use std::ops::{Add, Div, Mul};

use crate::dtype::{Bf16, F16};
use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome, partition_contiguous};
use crate::layout::Layout;
use crate::ops::shared::axis_rows::{along, reduced_axis, row_origin};
use crate::ops::shared::canonical::{
    BLOCK, BLOCK_F64, reduce_blocks, strided_block, strided_block_f64,
};
use crate::ops::shared::lane_ops::{LaneElement, LaneOps, canonical_nan};
use crate::ops::shared::scan::ScanKind;
use crate::ops::shared::simd::Isa;

/// Arithmetic precision retained between published scan elements.
pub(crate) trait Accumulator:
    Copy + PartialEq + Add<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;
    fn sum(count: usize, load: impl FnMut(usize) -> Self) -> Self;
}

impl Accumulator for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    fn sum(count: usize, mut load: impl FnMut(usize) -> Self) -> Self {
        reduce_blocks((0, count.div_ceil(BLOCK_F64)), |block| {
            strided_block_f64(count, block, &mut load)
        })
    }
}

impl Accumulator for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    fn sum(count: usize, mut load: impl FnMut(usize) -> Self) -> Self {
        reduce_blocks((0, count.div_ceil(BLOCK)), |block| {
            strided_block(count, block, &mut load)
        })
    }
}

/// Storage and accumulator contract for the newly supported scan dtypes.
pub(crate) trait ScanElement: LaneElement {
    type Acc: Accumulator;
    const ZERO: Self;
    const ONE: Self;
    fn widen(self) -> Self::Acc;
    fn narrow(value: Self::Acc) -> Self;
}

impl ScanElement for f64 {
    type Acc = f64;
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    #[inline]
    fn widen(self) -> Self::Acc {
        self
    }
    #[inline]
    fn narrow(value: Self::Acc) -> Self {
        value
    }
}

macro_rules! half_element {
    ($element:ty, $one:expr) => {
        impl ScanElement for $element {
            type Acc = f32;
            const ZERO: Self = Self::from_bits(0);
            const ONE: Self = Self::from_bits($one);
            #[inline]
            fn widen(self) -> Self::Acc {
                self.to_f32()
            }
            #[inline]
            fn narrow(value: Self::Acc) -> Self {
                Self::from_f32(value)
            }
        }
    };
}

half_element!(F16, 0x3c00);
half_element!(Bf16, 0x3f80);

/// One logical row in a validated tensor layout, with byte addressing for signed strides.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Row {
    origin: usize,
    stride: isize,
}

impl Row {
    #[inline]
    pub(crate) fn new(layout: &Layout, axis: usize, row: usize) -> Self {
        Self {
            origin: row_origin(
                layout.shape(),
                layout.byte_strides(),
                layout.byte_offset(),
                axis,
                row,
            ),
            stride: layout.byte_strides().get(axis).copied().unwrap_or(0),
        }
    }

    #[inline]
    pub(crate) fn read<E: ScanElement>(self, pointer: *const u8, index: usize) -> E {
        // SAFETY: the realized input and validated layout cover every logical row element.
        unsafe {
            pointer
                .add(along(self.origin, self.stride, index))
                .cast::<E>()
                .read_unaligned()
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)] // Row geometry, storage, index and value are independent.
    pub(crate) fn write<E: ScanElement>(self, pointer: *mut u8, index: usize, value: E) {
        // SAFETY: the exclusive output lease covers this logical element; ranks own disjoint rows.
        unsafe {
            pointer
                .add(along(self.origin, self.stride, index))
                .cast::<E>()
                .write_unaligned(value)
        };
    }
}

struct ScanView<'a> {
    source: *const u8,
    destination: *mut u8,
    source_layout: &'a Layout,
    destination_layout: &'a Layout,
    axis: usize,
    extent: usize,
}

// SAFETY: the ranked launch joins before leases/layouts drop; ranks own disjoint output rows.
unsafe impl Sync for ScanView<'_> {}

pub(crate) fn run<E: ScanElement>(
    (dim, kind): (i64, ScanKind),
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let input = call.inputs()[0];
    let layout = input.spec().layout;
    let axis = reduced_axis(layout.shape(), dim as isize)?;

    if layout.numel() == 0 {
        return Ok(KernelOutcome::Ready);
    }

    if layout.shape().is_empty() {
        let source = Row::new(layout, 0, 0);
        let destination = Row::new(call.outputs()[0].spec().layout, 0, 0);
        destination.write(
            call.outputs()[0].as_mut_ptr(),
            0,
            source.read::<E>(input.as_ptr(), 0),
        );
        return Ok(KernelOutcome::Ready);
    }

    let view = ScanView {
        source: input.as_ptr(),
        destination: call.outputs()[0].as_mut_ptr(),
        source_layout: layout,
        destination_layout: call.outputs()[0].spec().layout,
        axis: axis.axis,
        extent: axis.extent,
    };
    let width = lane_width::<E>(isa);
    let blocks = axis.rows.div_ceil(width);
    let workers = call
        .configuration()
        .map_or(1, |configuration| configuration.workers().max(1) as usize)
        .min(blocks);

    call.run_ranked(workers, |rank| {
        if rank >= workers {
            return;
        }
        let (start, end) = partition_contiguous(blocks, rank, workers);
        let range = (start * width, end.saturating_mul(width).min(axis.rows));
        match kind {
            ScanKind::Sum => dispatch::<E, false>(&view, range, isa),
            ScanKind::Prod => dispatch::<E, true>(&view, range, isa),
        }
    })?;

    Ok(KernelOutcome::Ready)
}

fn lane_width<E: ScanElement>(isa: Option<Isa>) -> usize {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    match isa {
        Some(Isa::Sse) => E::Sse::WIDTH,
        Some(Isa::Avx2) => E::Avx2::WIDTH,
        Some(Isa::Avx512) => E::Avx512::WIDTH,
        None => 1,
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = isa;
        1
    }
}

fn dispatch<E: ScanElement, const PRODUCT: bool>(
    view: &ScanView<'_>,
    range: (usize, usize),
    isa: Option<Isa>,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Some(isa) = isa {
        // SAFETY: the kernel's supports predicate requires the selected CPU/OS features.
        unsafe {
            match isa {
                Isa::Sse => scan_sse::<E, PRODUCT>(view, range),
                Isa::Avx2 => scan_avx2::<E, PRODUCT>(view, range),
                Isa::Avx512 => scan_avx512::<E, PRODUCT>(view, range),
            }
        }
        return;
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = isa;
    rows::<E, E::Scalar, PRODUCT>(view, range);
}

macro_rules! specialist {
    ($name:ident, $feature:literal, $lanes:ident) => {
        /// # Safety
        /// The named CPU feature is available; the caller owns the indicated rows.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name<E: ScanElement, const PRODUCT: bool>(
            view: &ScanView<'_>,
            range: (usize, usize),
        ) {
            rows::<E, E::$lanes, PRODUCT>(view, range);
        }
    };
}

specialist!(scan_sse, "sse2", Sse);
specialist!(scan_avx2, "avx2", Avx2);
specialist!(scan_avx512, "avx512f", Avx512);

#[inline(always)]
fn rows<E: ScanElement, L: LaneOps<Elem = E>, const PRODUCT: bool>(
    view: &ScanView<'_>,
    (start, end): (usize, usize),
) {
    let mut row = start;
    while end - row >= L::WIDTH {
        let mut sources = [Row {
            origin: 0,
            stride: 0,
        }; 16];
        let mut destinations = sources;

        for lane in 0..L::WIDTH {
            sources[lane] = Row::new(view.source_layout, view.axis, row + lane);
            destinations[lane] = Row::new(view.destination_layout, view.axis, row + lane);
        }
        let mut carry = L::splat(if PRODUCT { E::ONE } else { E::ZERO });

        for index in 0..view.extent {
            let mut values = [E::ZERO; 16];
            for lane in 0..L::WIDTH {
                values[lane] = sources[lane].read(view.source, index);
            }

            // SAFETY: the fixed array covers every lane of the selected register (at most 16).
            let values = unsafe { L::load(values.as_ptr()) };
            let next = if PRODUCT {
                carry.mul(values)
            } else {
                carry.add(values)
            };
            carry = canonical_nan((carry, values), next);
            let mut published = [E::ZERO; 16];
            // SAFETY: published covers every lane; half stores round without changing carry.
            unsafe { carry.store(published.as_mut_ptr()) };

            for lane in 0..L::WIDTH {
                destinations[lane].write(view.destination, index, published[lane]);
            }
        }

        row += L::WIDTH;
    }

    if row < end {
        rows::<E, E::Scalar, PRODUCT>(view, (row, end));
    }
}
