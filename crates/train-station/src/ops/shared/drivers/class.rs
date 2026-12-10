//! Unary classification into packed Bool bytes.

#![allow(clippy::too_many_arguments)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::x86::run_classify;
use crate::dtype::F32_DTYPE;
use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::bodies::ClassifyBody;
use crate::ops::shared::cpu::{
    UnaryOffsets, UnaryStridedAxes, advance_unary_offsets, fill_input_strides, packed_unary_widths,
};
use crate::ops::shared::lanes::{F32x1, LaneMask, Lanes};
use crate::ops::shared::simd::Isa;

pub(crate) fn run_classify_body<B: ClassifyBody>(
    body: B,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let input = call.inputs()[0];
    let destination = call.outputs()[0].spec().layout;
    let numel = destination.numel();
    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let out = call.outputs()[0].as_mut_ptr();
    if input.spec().dtype != F32_DTYPE.identity() {
        // Bool and every integer dtype are finite, never NaN, and never infinite: the result is a
        // constant that reads no element, whatever the width.
        // SAFETY: the output lease is exclusive and contiguous for `numel` bytes.
        unsafe { out.write_bytes(body.integral_byte(), numel) };
        return Ok(KernelOutcome::Ready);
    }

    let source = input.spec().layout;
    let packed = packed_unary_widths([source, destination], [source.element_stride(), 1]);

    if packed {
        let input_ptr = input
            .as_ptr()
            .wrapping_add(source.byte_offset())
            .cast::<f32>();
        // SAFETY: packed F32 span and exclusive Bool output; ISA gated by the kernel.
        unsafe {
            match isa {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Some(isa) => run_classify(body, isa, input_ptr, out, 0, numel),
                _ => packed_classify_tile::<B, F32x1>(body, input_ptr, out, 0, numel),
            }
        }
        return Ok(KernelOutcome::Ready);
    }

    classify_strided(body, call)
}

fn classify_strided<B: ClassifyBody>(
    body: B,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let input = call.inputs()[0];
    let destination = call.outputs()[0].spec().layout;
    let source = input.spec().layout;
    let rank = destination.rank();

    let mut offsets = UnaryOffsets {
        input: source.byte_offset(),
        out: destination.byte_offset(),
    };

    let mut inline_strides = [0isize; INLINE_RANK];
    let mut inline_coords = [0usize; INLINE_RANK];
    let (mut heap_strides, mut heap_coords);

    let (input_strides, coords) = if rank <= INLINE_RANK {
        (&mut inline_strides[..rank], &mut inline_coords[..rank])
    } else {
        heap_strides = vec![0; rank];
        heap_coords = vec![0; rank];
        (&mut heap_strides[..], &mut heap_coords[..])
    };

    fill_input_strides(source, destination.shape(), input_strides);
    let in_base = input.as_ptr();
    let out_base = call.outputs()[0].as_mut_ptr();

    // SAFETY: the strided span is inside the input lease; each output byte is exclusive.
    unsafe {
        let mut walk = UnaryStridedAxes {
            shape: destination.shape(),
            input_strides,
            out_strides: destination.byte_strides(),
            coords,
        };

        for index in 0..destination.numel() {
            let mask = body.apply_mask(F32x1::load(in_base.add(offsets.input).cast()));
            F32x1::store_bool_mask(
                mask,
                out_base.add(offsets.out),
                <F32x1 as Lanes>::Mask::first_n(1),
            );
            if index + 1 == destination.numel() {
                break;
            }
            advance_unary_offsets(&mut offsets, &mut walk);
        }
    }

    Ok(KernelOutcome::Ready)
}

/// # Safety
/// `input` holds `end - start` F32 values and `out` holds that many exclusive bytes.
#[inline(always)]
pub(crate) unsafe fn packed_classify_tile<B: ClassifyBody, L: Lanes>(
    body: B,
    input: *const f32,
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
        // SAFETY: the tile lies inside the proved span.
        unsafe {
            let mask = body.apply_mask(L::load(input.add(index)));
            L::store_bool_mask(mask, out.add(index), L::Mask::first_n(L::WIDTH));
        }
        index += L::WIDTH;
    }

    while index < end {
        // SAFETY: the scalar tail lane is inside the proved span.
        unsafe {
            let mask = body.apply_mask(F32x1::load(input.add(index)));
            F32x1::store_bool_mask(mask, out.add(index), <F32x1 as Lanes>::Mask::first_n(1));
        }
        index += 1;
    }
}
