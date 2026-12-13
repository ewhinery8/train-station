//! Packed same-dtype `f32` and `f64` body. The tail is the scalar formula, not a masked store.
//!
//! Registers multiply, divide, then add. They do not contract with FMA.

#![allow(
    clippy::too_many_arguments,
    reason = "a packed lane threads sources, the coefficient and the index span"
)]

use crate::dtype::NumericKind;
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::lanes::{F32x4, F32x8, F32x16, F64x2, F64x4, F64x8};
use crate::ops::shared::simd::Isa;

use crate::ops::addcdiv::forward::walk::Sources;

mod half;

/// # Safety
/// The host implements `isa`. `[start, end)` is a disjoint packed span of `sources.kinds[3]`,
/// and every input has that dtype, a zero byte offset and the output's shape.
pub(in crate::ops::addcdiv) unsafe fn run(sources: Sources, isa: Isa, start: usize, end: usize) {
    let coeff_f32 = sources.value.coeff_f32();
    let coeff_f64 = sources.value.coeff_f64();
    // SAFETY: the caller proved `isa` and a packed span of `sources.kinds[3]`.
    unsafe {
        match (sources.kinds[3], isa) {
            (NumericKind::F32, Isa::Sse) => sse_f32(sources, coeff_f32, start, end),
            (NumericKind::F32, Isa::Avx2) => avx2_f32(sources, coeff_f32, start, end),
            (NumericKind::F32, Isa::Avx512) => avx512_f32(sources, coeff_f32, start, end),
            (NumericKind::F64, Isa::Sse) => sse_f64(sources, coeff_f64, start, end),
            (NumericKind::F64, Isa::Avx2) => avx2_f64(sources, coeff_f64, start, end),
            (NumericKind::F64, Isa::Avx512) => avx512_f64(sources, coeff_f64, start, end),
            (NumericKind::F16 | NumericKind::Bf16, _) => {
                half::run(sources, isa, coeff_f32, start, end)
            }
            _ => {}
        }
    }
}

/// # Safety
/// The host supports SSE2, and `[start, end)` is a packed F32 span.
#[target_feature(enable = "sse2")]
unsafe fn sse_f32(sources: Sources, coeff: f32, start: usize, end: usize) {
    // SAFETY: the caller proved an SSE host and a packed f32 span.
    unsafe { lanes::<F32x4>(sources, coeff, start, end) }
}

/// # Safety
/// The host supports AVX2, and `[start, end)` is a packed F32 span.
#[target_feature(enable = "avx2")]
unsafe fn avx2_f32(sources: Sources, coeff: f32, start: usize, end: usize) {
    // SAFETY: the caller proved an AVX2 host and a packed f32 span.
    unsafe { lanes::<F32x8>(sources, coeff, start, end) }
}

/// # Safety
/// The host supports AVX-512F, and `[start, end)` is a packed F32 span.
#[target_feature(enable = "avx512f")]
unsafe fn avx512_f32(sources: Sources, coeff: f32, start: usize, end: usize) {
    // SAFETY: the caller proved an AVX-512F host and a packed f32 span.
    unsafe { lanes::<F32x16>(sources, coeff, start, end) }
}

/// # Safety
/// The host supports SSE2, and `[start, end)` is a packed F64 span.
#[target_feature(enable = "sse2")]
unsafe fn sse_f64(sources: Sources, coeff: f64, start: usize, end: usize) {
    // SAFETY: the caller proved an SSE host and a packed f64 span.
    unsafe { lanes::<F64x2>(sources, coeff, start, end) }
}

/// # Safety
/// The host supports AVX2, and `[start, end)` is a packed F64 span.
#[target_feature(enable = "avx2")]
unsafe fn avx2_f64(sources: Sources, coeff: f64, start: usize, end: usize) {
    // SAFETY: the caller proved an AVX2 host and a packed f64 span.
    unsafe { lanes::<F64x4>(sources, coeff, start, end) }
}

/// # Safety
/// The host supports AVX-512F, and `[start, end)` is a packed F64 span.
#[target_feature(enable = "avx512f")]
unsafe fn avx512_f64(sources: Sources, coeff: f64, start: usize, end: usize) {
    // SAFETY: the caller proved an AVX-512F host and a packed f64 span.
    unsafe { lanes::<F64x8>(sources, coeff, start, end) }
}

/// # Safety
/// Host ISA matches `L`. `[start, end)` is a packed span of `L::Elem`.
#[inline(always)]
unsafe fn lanes<L: LaneOps>(sources: Sources, coeff: L::Elem, start: usize, end: usize) {
    let self_ptr = sources.inputs[0].cast::<L::Elem>();
    let t1 = sources.inputs[1].cast::<L::Elem>();
    let t2 = sources.inputs[2].cast::<L::Elem>();
    let out = sources.out.cast::<L::Elem>();

    let coefficient = L::splat(coeff);
    let mut index = start;
    let wide_end = start + (end - start) / L::WIDTH * L::WIDTH;

    while index < wide_end {
        // SAFETY: a full register lies in the packed span.
        unsafe {
            let quotient = coefficient
                .mul(L::load(t1.add(index)))
                .div(L::load(t2.add(index)));
            L::store(L::load(self_ptr.add(index)).add(quotient), out.add(index));
        }
        index += L::WIDTH;
    }

    while index < end {
        // SAFETY: the scalar tail stays in the span.
        unsafe { store_lane::<L>(sources, coeff, index) };
        index += 1;
    }
}

/// # Safety
/// `index` addresses one initialized input element and one exclusive output element.
#[inline(always)]
unsafe fn store_lane<L: LaneOps>(sources: Sources, coeff: L::Elem, index: usize) {
    type Scalar<L> = <<L as LaneOps>::Elem as LaneElement>::Scalar;

    let self_ptr = sources.inputs[0].cast::<L::Elem>();
    let t1 = sources.inputs[1].cast::<L::Elem>();
    let t2 = sources.inputs[2].cast::<L::Elem>();
    let out = sources.out.cast::<L::Elem>();

    // SAFETY: one element of the caller's packed span.
    unsafe {
        let quotient = Scalar::<L>::splat(coeff)
            .mul(Scalar::<L>::load(t1.add(index)))
            .div(Scalar::<L>::load(t2.add(index)));
        Scalar::<L>::load(self_ptr.add(index))
            .add(quotient)
            .store(out.add(index));
    }
}
