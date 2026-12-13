//! Packed same-dtype real-float body. The tail is the scalar formula, not a masked store.
//!
//! Each lane subtracts, multiplies, then adds. The `|weight| < 0.5` choice selects that result
//! or `end - (end - start) * (1 - weight)`. Registers do not contract with FMA.

#![allow(
    clippy::too_many_arguments,
    reason = "a packed lane threads sources, the weight and the index span"
)]

use crate::dtype::NumericKind;
use crate::ops::shared::lanes::{F32x4, F32x8, F32x16, Lanes};
use crate::ops::shared::simd::Isa;

use crate::ops::lerp::formula::lerp_f32;
use crate::ops::lerp::forward::walk::Sources;

mod half;
mod wide;

/// # Safety
/// The host implements `isa`. `[start, end)` is a disjoint packed span of `sources.kinds[3]`,
/// and every input has that dtype, a zero byte offset and the output's shape.
pub(in crate::ops::lerp) unsafe fn run(sources: Sources, isa: Isa, start: usize, end: usize) {
    // SAFETY: the caller proved `isa` and a packed span of `sources.kinds[3]`.
    unsafe {
        match (sources.kinds[3], isa) {
            (NumericKind::F32, Isa::Sse) => sse_f32(sources, start, end),
            (NumericKind::F32, Isa::Avx2) => avx2_f32(sources, start, end),
            (NumericKind::F32, Isa::Avx512) => avx512_f32(sources, start, end),
            (NumericKind::F64, _) => wide::run(sources, isa, start, end),
            (NumericKind::F16 | NumericKind::Bf16, _) => half::run(sources, isa, start, end),
            _ => {}
        }
    }
}

#[inline(always)]
pub(in crate::ops::lerp) fn lerp_lanes_f32<L: Lanes>(start: L, end: L, weight: L) -> L {
    let delta = end.sub(start);
    let small = weight.abs().cmplt(L::splat(0.5));
    let low = start.add(weight.mul(delta));
    let high = end.sub(delta.mul(L::splat(1.0).sub(weight)));
    L::select(small, low, high)
}

/// # Safety
/// The host supports SSE2, and `[start, end)` is a packed F32 span.
#[target_feature(enable = "sse2")]
unsafe fn sse_f32(sources: Sources, start: usize, end: usize) {
    // SAFETY: the caller proved an SSE host and a packed f32 span.
    unsafe { lanes_f32::<F32x4>(sources, start, end) }
}

/// # Safety
/// The host supports AVX2, and `[start, end)` is a packed F32 span.
#[target_feature(enable = "avx2")]
unsafe fn avx2_f32(sources: Sources, start: usize, end: usize) {
    // SAFETY: the caller proved an AVX2 host and a packed f32 span.
    unsafe { lanes_f32::<F32x8>(sources, start, end) }
}

/// # Safety
/// The host supports AVX-512F, and `[start, end)` is a packed F32 span.
#[target_feature(enable = "avx512f")]
unsafe fn avx512_f32(sources: Sources, start: usize, end: usize) {
    // SAFETY: the caller proved an AVX-512F host and a packed f32 span.
    unsafe { lanes_f32::<F32x16>(sources, start, end) }
}

/// # Safety
/// Host ISA matches `L`. `[start, end)` is a packed span of f32.
#[inline(always)]
unsafe fn lanes_f32<L: Lanes>(sources: Sources, start: usize, end: usize) {
    let start_ptr = sources.inputs[0].cast::<f32>();
    let end_ptr = sources.inputs[1].cast::<f32>();
    let weight_ptr = sources.inputs[2].cast::<f32>();
    let out = sources.out.cast::<f32>();
    let scalar = L::splat(sources.scalar.coeff_f32());

    let mut index = start;
    let wide_end = start + (end - start) / L::WIDTH * L::WIDTH;

    while index < wide_end {
        // SAFETY: a full register lies in the packed span.
        unsafe {
            let weight = if sources.count == 2 {
                scalar
            } else {
                L::load(weight_ptr.add(index))
            };

            L::store(
                lerp_lanes_f32(
                    L::load(start_ptr.add(index)),
                    L::load(end_ptr.add(index)),
                    weight,
                ),
                out.add(index),
            );
        }
        index += L::WIDTH;
    }

    while index < end {
        // SAFETY: the scalar tail stays in the span.
        unsafe {
            let weight = if sources.count == 2 {
                sources.scalar.coeff_f32()
            } else {
                weight_ptr.add(index).read_unaligned()
            };

            out.add(index).write_unaligned(lerp_f32(
                start_ptr.add(index).read_unaligned(),
                end_ptr.add(index).read_unaligned(),
                weight,
            ));
        }
        index += 1;
    }
}
