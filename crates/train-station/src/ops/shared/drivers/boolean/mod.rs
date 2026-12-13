//! Compare and Bool elementwise body runners.

#![allow(clippy::min_ident_chars, clippy::too_many_arguments)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::x86::{run_bool_binary, run_bool_unary, run_compare};
use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::bodies::{BoolBinaryBody, BoolUnaryBody, CompareBody};
use crate::ops::shared::cpu::{
    Offsets, StridedAxes, advance_offsets, fill_input_strides, packed_elementwise, packed_unary,
    packed_widths,
};
use crate::ops::shared::lanes::{ByteLanes, F32x1, LaneMask, Lanes, U8x1};
use crate::ops::shared::simd::Isa;
/// Run a compare body; packs Bool bytes on the packed path.
pub(crate) fn run_compare_body<B: CompareBody>(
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
        [4, 1],
    );

    if !packed {
        // Strided compare: scalar lane walk packing u8.
        return run_compare_strided(body, call);
    }

    let numel = call.outputs()[0].spec().layout.numel();
    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let left_ptr = left
        .as_ptr()
        .wrapping_add(left.spec().layout.byte_offset())
        .cast::<f32>();
    let right_ptr = right
        .as_ptr()
        .wrapping_add(right.spec().layout.byte_offset())
        .cast::<f32>();
    let out_ptr = call.outputs()[0]
        .as_mut_ptr()
        .wrapping_add(call.outputs()[0].spec().layout.byte_offset());

    // SAFETY: packed spans the caller proved; only active lanes are written.
    unsafe {
        match isa {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(isa) => run_compare(body, isa, left_ptr, right_ptr, out_ptr, 0, numel),
            _ => {
                packed_compare_tile::<B, F32x1>(body, left_ptr, right_ptr, out_ptr, 0, numel);
            }
        }
    }

    Ok(KernelOutcome::Ready)
}

fn run_compare_strided<B: CompareBody>(
    body: B,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    // Reuse existing scalar walker via body at F32x1.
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

    // SAFETY: packed spans the caller proved; only active lanes are written.
    unsafe {
        let mut walk = StridedAxes {
            shape: destination.shape(),
            left_strides,
            right_strides,
            out_strides: destination.byte_strides(),
            coords,
        };

        for index in 0..destination.numel() {
            let mask = body.apply_mask(
                F32x1::load(left_base.add(offsets.left).cast()),
                F32x1::load(right_base.add(offsets.right).cast()),
            );
            F32x1::store_bool_mask(
                mask,
                out_base.add(offsets.out),
                <F32x1 as Lanes>::Mask::first_n(1),
            );
            if index + 1 == destination.numel() {
                break;
            }
            advance_offsets(&mut offsets, &mut walk);
        }
    }

    Ok(KernelOutcome::Ready)
}

pub(crate) fn run_bool_binary_body<B: BoolBinaryBody>(
    body: B,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    use crate::ops::shared::lanes::U8x1;

    let left = call.inputs()[0];
    let right = call.inputs()[1];

    let packed = packed_elementwise(
        left.spec().layout,
        right.spec().layout,
        call.outputs()[0].spec().layout,
    );

    if !packed {
        crate::ops::shared::cpu::binary_cpu::<u8, u8>(
            [left, right],
            &mut call.outputs()[0],
            ([1, 1], move |a, b| {
                body.apply_bytes(U8x1::from_byte(a), U8x1::from_byte(b))
                    .byte()
            }),
        );
        return Ok(KernelOutcome::Ready);
    }

    let numel = call.outputs()[0].spec().layout.numel();
    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let left_ptr = left.as_ptr().wrapping_add(left.spec().layout.byte_offset());
    let right_ptr = right
        .as_ptr()
        .wrapping_add(right.spec().layout.byte_offset());
    let out_ptr = call.outputs()[0]
        .as_mut_ptr()
        .wrapping_add(call.outputs()[0].spec().layout.byte_offset());

    // SAFETY: packed Bool layouts; host ISA gated by caller.
    unsafe {
        match isa {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(isa) => run_bool_binary(body, isa, left_ptr, right_ptr, out_ptr, 0, numel),
            _ => {
                packed_bool_binary_tile::<B, U8x1>(body, left_ptr, right_ptr, out_ptr, 0, numel);
            }
        }
    }

    Ok(KernelOutcome::Ready)
}

pub(crate) fn run_bool_unary_body<B: BoolUnaryBody>(
    body: B,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    use crate::ops::shared::lanes::U8x1;

    let input = call.inputs()[0];
    let packed = packed_unary(input.spec().layout, call.outputs()[0].spec().layout);

    if !packed {
        crate::ops::shared::cpu::unary_cpu::<u8, u8>(
            input,
            &mut call.outputs()[0],
            ([1, 1], move |a| body.apply_bytes(U8x1::from_byte(a)).byte()),
        );
        return Ok(KernelOutcome::Ready);
    }

    let numel = call.outputs()[0].spec().layout.numel();
    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let in_ptr = input
        .as_ptr()
        .wrapping_add(input.spec().layout.byte_offset());
    let out_ptr = call.outputs()[0]
        .as_mut_ptr()
        .wrapping_add(call.outputs()[0].spec().layout.byte_offset());

    // SAFETY: packed Bool layouts; host ISA gated by caller.
    unsafe {
        match isa {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(isa) => run_bool_unary(body, isa, in_ptr, out_ptr, 0, numel),
            _ => {
                packed_bool_unary_tile::<B, U8x1>(body, in_ptr, out_ptr, 0, numel);
            }
        }
    }

    Ok(KernelOutcome::Ready)
}

/// # Safety
/// Host ISA matches `L`; packed F32 inputs and exclusive Bool output.
#[inline(always)]
// SAFETY: packed spans the caller proved; only active lanes are written.
pub(crate) unsafe fn packed_compare_tile<B: CompareBody, L: Lanes>(
    body: B,
    left: *const f32,
    right: *const f32,
    out: *mut u8,
    start: usize,
    end: usize,
) {
    if start >= end {
        return;
    }

    let mut index = start;
    let wide_end = start + (end - start) / L::WIDTH * L::WIDTH;
    while index < wide_end {
        // SAFETY: packed spans the caller proved; only active lanes are written.
        unsafe {
            let mask = body.apply_mask(L::load(left.add(index)), L::load(right.add(index)));
            L::store_bool_mask(mask, out.add(index), L::Mask::first_n(L::WIDTH));
        }
        index += L::WIDTH;
    }

    while index < end {
        // SAFETY: packed spans the caller proved; only active lanes are written.
        unsafe {
            let mask = body.apply_mask(F32x1::load(left.add(index)), F32x1::load(right.add(index)));
            F32x1::store_bool_mask(mask, out.add(index), <F32x1 as Lanes>::Mask::first_n(1));
        }
        index += 1;
    }
}

/// # Safety
/// Packed u8 spans; `B` matches the host ISA width.
#[inline(always)]
// SAFETY: packed spans the caller proved; only active lanes are written.
pub(crate) unsafe fn packed_bool_binary_tile<Body: BoolBinaryBody, B: ByteLanes>(
    body: Body,
    left: *const u8,
    right: *const u8,
    out: *mut u8,
    start: usize,
    end: usize,
) {
    if start >= end {
        return;
    }

    let mut index = start;
    let wide_end = start + (end - start) / B::WIDTH * B::WIDTH;
    while index < wide_end {
        // SAFETY: packed spans the caller proved; only active lanes are written.
        unsafe {
            body.apply_bytes(B::load(left.add(index)), B::load(right.add(index)))
                .store(out.add(index));
        }
        index += B::WIDTH;
    }

    while index < end {
        // SAFETY: packed spans the caller proved; only active lanes are written.
        unsafe {
            body.apply_bytes(U8x1::load(left.add(index)), U8x1::load(right.add(index)))
                .store(out.add(index));
        }
        index += 1;
    }
}

/// # Safety
/// Packed u8 spans; `B` matches the host ISA width.
#[inline(always)]
// SAFETY: packed spans the caller proved; only active lanes are written.
pub(crate) unsafe fn packed_bool_unary_tile<Body: BoolUnaryBody, B: ByteLanes>(
    body: Body,
    input: *const u8,
    out: *mut u8,
    start: usize,
    end: usize,
) {
    if start >= end {
        return;
    }

    let mut index = start;
    let wide_end = start + (end - start) / B::WIDTH * B::WIDTH;
    while index < wide_end {
        // SAFETY: packed spans the caller proved; only active lanes are written.
        unsafe {
            body.apply_bytes(B::load(input.add(index)))
                .store(out.add(index));
        }
        index += B::WIDTH;
    }

    while index < end {
        // SAFETY: packed spans the caller proved; only active lanes are written.
        unsafe {
            body.apply_bytes(U8x1::load(input.add(index)))
                .store(out.add(index));
        }
        index += 1;
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests;
