//! Packed half body. Lanes widen to f32; a scalar weight is the f32 value, not a narrowed half.

#![allow(
    clippy::too_many_arguments,
    reason = "a packed half lane threads sources, the f32 weight and the index span"
)]

use crate::dtype::{Bf16, F16, Half, NumericKind};
use crate::ops::shared::lanes::{F32x4, F32x8, F32x16, Lanes};
use crate::ops::shared::simd::Isa;

use super::lerp_lanes_f32;
use crate::ops::lerp::formula::lerp_f32;
use crate::ops::lerp::forward::walk::Sources;

/// # Safety
/// The host implements `isa`. `[start, end)` is a disjoint packed half span of one dtype.
pub(super) unsafe fn run(sources: Sources, isa: Isa, start: usize, end: usize) {
    // SAFETY: the caller proved `isa` and a packed half span.
    unsafe {
        match (sources.kinds[3], isa) {
            (NumericKind::F16, Isa::Sse) => sse::<F16>(sources, start, end),
            (NumericKind::F16, Isa::Avx2) => avx2::<F16>(sources, start, end),
            (NumericKind::F16, Isa::Avx512) => avx512::<F16>(sources, start, end),
            (NumericKind::Bf16, Isa::Sse) => sse::<Bf16>(sources, start, end),
            (NumericKind::Bf16, Isa::Avx2) => avx2::<Bf16>(sources, start, end),
            (NumericKind::Bf16, Isa::Avx512) => avx512::<Bf16>(sources, start, end),
            _ => {}
        }
    }
}

/// # Safety
/// The host supports SSE2, and `[start, end)` is a packed span of `H`.
#[target_feature(enable = "sse2")]
unsafe fn sse<H: Half>(sources: Sources, start: usize, end: usize) {
    // SAFETY: the caller proved an SSE host and a packed half span.
    unsafe { lanes::<H, F32x4>(sources, start, end) }
}

/// # Safety
/// The host supports AVX2, and `[start, end)` is a packed span of `H`.
#[target_feature(enable = "avx2")]
unsafe fn avx2<H: Half>(sources: Sources, start: usize, end: usize) {
    // SAFETY: the caller proved an AVX2 host and a packed half span.
    unsafe { lanes::<H, F32x8>(sources, start, end) }
}

/// # Safety
/// The host supports AVX-512F, and `[start, end)` is a packed span of `H`.
#[target_feature(enable = "avx512f")]
unsafe fn avx512<H: Half>(sources: Sources, start: usize, end: usize) {
    // SAFETY: the caller proved an AVX-512F host and a packed half span.
    unsafe { lanes::<H, F32x16>(sources, start, end) }
}

/// # Safety
/// Host ISA matches `L`. `[start, end)` is a packed span of `H`.
#[inline(always)]
unsafe fn lanes<H: Half, L: Lanes>(sources: Sources, start: usize, end: usize) {
    let start_ptr = sources.inputs[0].cast::<H>();
    let end_ptr = sources.inputs[1].cast::<H>();
    let weight_ptr = sources.inputs[2].cast::<H>();
    let out = sources.out.cast::<H>();
    let scalar = L::splat(sources.scalar.coeff_f32());

    let mut index = start;
    let wide_end = start + (end - start) / L::WIDTH * L::WIDTH;

    while index < wide_end {
        // SAFETY: a full register lies in the packed half span.
        unsafe {
            let weight = if sources.count == 2 {
                scalar
            } else {
                load::<H, L>(weight_ptr.add(index))
            };

            store::<H, L>(
                lerp_lanes_f32(
                    load::<H, L>(start_ptr.add(index)),
                    load::<H, L>(end_ptr.add(index)),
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
                weight_ptr.add(index).read_unaligned().widen()
            };

            out.add(index).write_unaligned(H::narrow(lerp_f32(
                start_ptr.add(index).read_unaligned().widen(),
                end_ptr.add(index).read_unaligned().widen(),
                weight,
            )));
        }
        index += 1;
    }
}

/// # Safety
/// `pointer` addresses `L::WIDTH` initialized half values, and the host ISA matches `L`.
#[inline(always)]
unsafe fn load<H: Half, L: Lanes>(pointer: *const H) -> L {
    let mut values = [0.0f32; 16];
    for (lane, value) in values.iter_mut().enumerate().take(L::WIDTH) {
        // SAFETY: `lane < WIDTH` elements the caller proved initialized.
        *value = unsafe { pointer.add(lane).read_unaligned() }.widen();
    }
    // SAFETY: the buffer holds `WIDTH` initialized f32 lanes.
    unsafe { L::load(values.as_ptr()) }
}

/// # Safety
/// `pointer` addresses `L::WIDTH` exclusive half slots, and the host ISA matches `L`.
#[inline(always)]
unsafe fn store<H: Half, L: Lanes>(lanes: L, pointer: *mut H) {
    let mut values = [0.0f32; 16];
    // SAFETY: the buffer covers the register.
    unsafe { lanes.store(values.as_mut_ptr()) };
    for (lane, value) in values.iter().enumerate().take(L::WIDTH) {
        // SAFETY: `lane < WIDTH` exclusive slots the caller proved.
        unsafe { pointer.add(lane).write_unaligned(H::narrow(*value)) };
    }
}
