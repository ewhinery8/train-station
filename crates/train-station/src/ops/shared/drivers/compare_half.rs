//! Half comparison driver: Bool bytes out of two F16 or Bf16 operands, widened to F32 registers
//! on the packed path and a scalar lane walk for strided or broadcast layouts.
//!
//! Widening a half to F32 is exact, so the F32 comparison of the widened values is the IEEE
//! comparison of the halves: `-0 == +0`, and a NaN compares unequal to everything. The F32
//! comparison driver ([`super::boolean`]) is not generic over the element: its machine code
//! is the incumbent of the F32 comparison kernels and stays untouched.

#![allow(clippy::too_many_arguments)]

use crate::dtype::Half;
use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::bodies::CompareBody;
use crate::ops::shared::cpu::{
    Offsets, StridedAxes, advance_offsets, fill_input_strides, packed_widths,
};
use crate::ops::shared::lane_ops::LaneElement;
use crate::ops::shared::lanes::{F32x1, LaneMask, Lanes};
use crate::ops::shared::simd::Isa;

/// Widest F32 register: the lane buffer a widening load fills.
const MAX_LANES: usize = 16;

/// Run a comparison body on `H` operands; packs Bool bytes on the packed path.
pub(crate) fn run_compare_body_half<B: CompareBody, H: Half + LaneElement>(
    body: B,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let left = call.inputs()[0];
    let right = call.inputs()[1];
    let packed = packed_widths(
        [
            left.spec().layout,
            right.spec().layout,
            call.outputs()[0].spec().layout,
        ],
        [H::BYTES, 1],
    );

    if !packed {
        return run_compare_strided::<B, H>(body, call);
    }

    let numel = call.outputs()[0].spec().layout.numel();
    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let left_ptr = left
        .as_ptr()
        .wrapping_add(left.spec().layout.byte_offset())
        .cast::<H>();
    let right_ptr = right
        .as_ptr()
        .wrapping_add(right.spec().layout.byte_offset())
        .cast::<H>();
    let out_ptr = call.outputs()[0]
        .as_mut_ptr()
        .wrapping_add(call.outputs()[0].spec().layout.byte_offset());

    // SAFETY: packed spans the caller proved; every lane written is an active one.
    unsafe {
        match isa {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(isa) => x86::run(body, isa, (left_ptr, right_ptr, out_ptr), numel),
            _ => packed_compare_tile::<B, H, F32x1>(body, (left_ptr, right_ptr, out_ptr), numel),
        }
    }

    Ok(KernelOutcome::Ready)
}

/// Loads `L::WIDTH` halves and widens each to an F32 lane.
///
/// # Safety
/// `pointer` addresses `L::WIDTH` initialized half values (possibly unaligned), and the host ISA
/// matches `L`.
#[inline(always)]
// SAFETY: the caller proved `L::WIDTH` initialized elements.
unsafe fn load_widened<H: Half, L: Lanes>(pointer: *const H) -> L {
    let mut values = [0.0f32; MAX_LANES];
    for (lane, value) in values.iter_mut().enumerate().take(L::WIDTH) {
        // SAFETY: `lane < WIDTH` elements the caller proved initialized.
        *value = unsafe { pointer.add(lane).read_unaligned() }.widen();
    }

    // SAFETY: the buffer holds `MAX_LANES >= WIDTH` initialized F32 values.
    unsafe { L::load(values.as_ptr()) }
}

/// Compares `count` elements from the start of the packed spans, `L::WIDTH` at a time, then one
/// element at a time.
///
/// # Safety
/// Host ISA matches `L`; the spans address `count` initialized half values and `count` exclusive
/// Bool bytes.
#[inline(always)]
// SAFETY: packed spans the caller proved; only active lanes are written.
unsafe fn packed_compare_tile<B: CompareBody, H: Half, L: Lanes>(
    body: B,
    spans: (*const H, *const H, *mut u8),
    count: usize,
) {
    let (left, right, out) = spans;
    let wide_end = count / L::WIDTH * L::WIDTH;
    let mut index = 0;
    while index < wide_end {
        // SAFETY: `index + WIDTH <= count` lanes of the caller's spans.
        unsafe {
            let mask = body.apply_mask(
                load_widened::<H, L>(left.add(index)),
                load_widened::<H, L>(right.add(index)),
            );
            L::store_bool_mask(mask, out.add(index), L::Mask::first_n(L::WIDTH));
        }
        index += L::WIDTH;
    }

    while index < count {
        // SAFETY: `index < count` of the caller's spans.
        unsafe {
            let mask = body.apply_mask(
                load_widened::<H, F32x1>(left.add(index)),
                load_widened::<H, F32x1>(right.add(index)),
            );
            F32x1::store_bool_mask(mask, out.add(index), <F32x1 as Lanes>::Mask::first_n(1));
        }
        index += 1;
    }
}

/// Scalar lane walk over strided or broadcast operands.
fn run_compare_strided<B: CompareBody, H: Half>(
    body: B,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let left = call.inputs()[0];
    let right = call.inputs()[1];
    let destination = call.outputs()[0].spec().layout;

    if destination.numel() == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let left_layout = left.spec().layout;
    let right_layout = right.spec().layout;
    let mut offsets = Offsets {
        left: left_layout.byte_offset(),
        right: right_layout.byte_offset(),
        out: destination.byte_offset(),
    };

    let rank = destination.rank();
    let mut inline_left = [0isize; INLINE_RANK];
    let mut inline_right = [0isize; INLINE_RANK];
    let mut inline_coords = [0usize; INLINE_RANK];
    let (mut heap_left, mut heap_right, mut heap_coords);

    let (left_strides, right_strides, coords) = if rank <= INLINE_RANK {
        (
            &mut inline_left[..rank],
            &mut inline_right[..rank],
            &mut inline_coords[..rank],
        )
    } else {
        heap_left = vec![0; rank];
        heap_right = vec![0; rank];
        heap_coords = vec![0; rank];
        (
            &mut heap_left[..],
            &mut heap_right[..],
            &mut heap_coords[..],
        )
    };

    fill_input_strides(left_layout, destination.shape(), left_strides);
    fill_input_strides(right_layout, destination.shape(), right_strides);

    let left_base = left.as_ptr();
    let right_base = right.as_ptr();
    let out_base = call.outputs()[0].as_mut_ptr();

    let mut walk = StridedAxes {
        shape: destination.shape(),
        left_strides,
        right_strides,
        out_strides: destination.byte_strides(),
        coords,
    };

    for index in 0..destination.numel() {
        // SAFETY: the offsets address initialized operand elements and an exclusive output byte
        // of the layouts the caller proved.
        unsafe {
            let mask = body.apply_mask(
                load_widened::<H, F32x1>(left_base.add(offsets.left).cast()),
                load_widened::<H, F32x1>(right_base.add(offsets.right).cast()),
            );
            F32x1::store_bool_mask(
                mask,
                out_base.add(offsets.out),
                <F32x1 as Lanes>::Mask::first_n(1),
            );
        }
        if index + 1 == destination.numel() {
            break;
        }
        advance_offsets(&mut offsets, &mut walk);
    }

    Ok(KernelOutcome::Ready)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    //! `#[target_feature]` instantiations of the packed half comparison loop.

    use super::{CompareBody, Half, Isa, packed_compare_tile};
    use crate::ops::shared::lanes::{F32x4, F32x8, F32x16};

    macro_rules! target_compare_half {
        ($name:ident, $feature:literal, $lanes:ty) => {
            /// # Safety
            /// The host supports the enabled ISA.
            /// `spans` address `count` initialized half values for each operand and `count`
            /// exclusive Bool bytes.
            #[target_feature(enable = $feature)]
            unsafe fn $name<B: CompareBody, H: Half>(
                body: B,
                spans: (*const H, *const H, *mut u8),
                count: usize,
            ) {
                // SAFETY: the caller enabled this ISA and proved the packed span.
                unsafe { packed_compare_tile::<B, H, $lanes>(body, spans, count) }
            }
        };
    }
    target_compare_half!(compare_sse, "sse2", F32x4);
    target_compare_half!(compare_avx2, "avx2,fma", F32x8);
    target_compare_half!(compare_avx512, "avx512f", F32x16);

    /// # Safety
    /// The host has `isa`; the spans address `count` initialized half values and `count`
    /// exclusive Bool bytes.
    // SAFETY: the caller enabled this ISA and proved the packed span.
    pub(super) unsafe fn run<B: CompareBody, H: Half>(
        body: B,
        isa: Isa,
        spans: (*const H, *const H, *mut u8),
        count: usize,
    ) {
        match isa {
            // SAFETY: the caller enabled this ISA and proved the packed span.
            Isa::Sse => unsafe { compare_sse(body, spans, count) },
            // SAFETY: the caller enabled this ISA and proved the packed span.
            Isa::Avx2 => unsafe { compare_avx2(body, spans, count) },
            // SAFETY: the caller enabled this ISA and proved the packed span.
            Isa::Avx512 => unsafe { compare_avx512(body, spans, count) },
        }
    }
}
