//! Packed f64 body. The tail is the scalar formula.

#![allow(
    clippy::too_many_arguments,
    reason = "a packed f64 lane threads sources, the weight and the index span"
)]

use crate::ops::shared::lane_ops::CompareLanes;
use crate::ops::shared::lanes::{F64x2, F64x4, F64x8};
use crate::ops::shared::simd::Isa;

use crate::ops::lerp::formula::lerp_f64;
use crate::ops::lerp::forward::walk::Sources;

/// # Safety
/// The host implements `isa`. `[start, end)` is a disjoint packed f64 span.
pub(super) unsafe fn run(sources: Sources, isa: Isa, start: usize, end: usize) {
    // SAFETY: the caller proved `isa` and a packed f64 span.
    unsafe {
        match isa {
            Isa::Sse => sse(sources, start, end),
            Isa::Avx2 => avx2(sources, start, end),
            Isa::Avx512 => avx512(sources, start, end),
        }
    }
}

#[inline(always)]
fn lerp_lanes<L: CompareLanes>(start: L, end: L, weight: L) -> L {
    let delta = end.sub(start);
    let small = weight.abs().cmplt(L::splat(0.5));
    let low = start.add(weight.mul(delta));
    let high = end.sub(delta.mul(L::splat(1.0).sub(weight)));
    L::select(small, low, high)
}

/// # Safety
/// The host supports SSE2, and `[start, end)` is a packed F64 span.
#[target_feature(enable = "sse2")]
unsafe fn sse(sources: Sources, start: usize, end: usize) {
    // SAFETY: the caller proved an SSE host and a packed f64 span.
    unsafe { lanes::<F64x2>(sources, start, end) }
}

/// # Safety
/// The host supports AVX2, and `[start, end)` is a packed F64 span.
#[target_feature(enable = "avx2")]
unsafe fn avx2(sources: Sources, start: usize, end: usize) {
    // SAFETY: the caller proved an AVX2 host and a packed f64 span.
    unsafe { lanes::<F64x4>(sources, start, end) }
}

/// # Safety
/// The host supports AVX-512F, and `[start, end)` is a packed F64 span.
#[target_feature(enable = "avx512f")]
unsafe fn avx512(sources: Sources, start: usize, end: usize) {
    // SAFETY: the caller proved an AVX-512F host and a packed f64 span.
    unsafe { lanes::<F64x8>(sources, start, end) }
}

/// # Safety
/// Host ISA matches `L`. `[start, end)` is a packed span of f64.
#[inline(always)]
unsafe fn lanes<L: CompareLanes>(sources: Sources, start: usize, end: usize) {
    let start_ptr = sources.inputs[0].cast::<L::Elem>();
    let end_ptr = sources.inputs[1].cast::<L::Elem>();
    let weight_ptr = sources.inputs[2].cast::<L::Elem>();
    let out = sources.out.cast::<L::Elem>();
    let scalar = L::splat(sources.scalar.coeff_f64());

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
                lerp_lanes(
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
                sources.scalar.coeff_f64()
            } else {
                weight_ptr.add(index).read_unaligned()
            };

            out.add(index).write_unaligned(lerp_f64(
                start_ptr.add(index).read_unaligned(),
                end_ptr.add(index).read_unaligned(),
                weight,
            ));
        }
        index += 1;
    }
}
