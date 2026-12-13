//! Lane-mix invariance of the F32 `log` / `log2` / `log10` / `log1p` cores: a
//! lane's bits do not depend on its neighbours or on the vector width. Mixed
//! `log1p` vectors take both the primary and the general reconstruction; scalar
//! lanes take one, so equality checks them against each other.

#![allow(clippy::min_ident_chars)]

use super::super::lanes::{F32x1, Lanes};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::super::simd::Isa;
use crate::ops::shared::math::log::{log_lanes, log1p_lanes, log2_lanes, log10_lanes};

fn samples() -> Vec<f32> {
    let mut values: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        2.0,
        10.0,
        1.0e-38,
        1.0e-45,
        f32::MIN_POSITIVE,
        1.0e-8,
        -1.0e-8,
        0.4142136,
        -0.2928932,
        3.4e38,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    // Whole bit space (both signs, subnormals, specials), then the dense
    // ranges around the reduction thresholds (`sqrt 2` mantissa, `log1p` bands).
    values.extend((0..u32::MAX / 2003).map(|i| f32::from_bits(i * 2003)));
    values.extend(
        (0x3f00_0000u32..0x4100_0000)
            .step_by(1009)
            .map(f32::from_bits),
    );
    values.extend(
        (0x3000_0000u32..0x3f80_0000)
            .step_by(1013)
            .map(|b| -f32::from_bits(b)),
    );
    values.extend(
        (0x0000_0001u32..0x0100_0000)
            .step_by(997)
            .map(f32::from_bits),
    );
    values
}

type Scalar = fn(F32x1) -> F32x1;

fn scalar(function: Scalar, value: f32) -> u32 {
    let mut out = 0.0f32;
    // SAFETY: `out` is one initialized f32 slot.
    unsafe { function(F32x1::splat(value)).store(&mut out) };
    out.to_bits()
}

/// Run one function over `values` in `L`-wide chunks and compare to scalar bits.
///
/// # Safety
/// The host supports the ISA of `L`; `values` holds at least `L::WIDTH` values.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn wide_matches<L: Lanes>(narrow: Scalar, wide: fn(L) -> L, values: &[f32]) {
    for start in (0..=values.len() - L::WIDTH).step_by(L::WIDTH) {
        let chunk = &values[start..start + L::WIDTH];
        let mut out = vec![0.0f32; L::WIDTH];
        // SAFETY: the chunk and `out` each hold `L::WIDTH` f32 values.
        unsafe { wide(L::load(chunk.as_ptr())).store(out.as_mut_ptr()) };

        for (lane, (&input, &got)) in chunk.iter().zip(&out).enumerate() {
            assert_eq!(
                got.to_bits(),
                scalar(narrow, input),
                "lane {lane} of {} input bits {:#010x}",
                L::WIDTH,
                input.to_bits()
            );
        }
    }
}

/// # Safety
/// The host supports the ISA of `L`; `values` holds at least `L::WIDTH` values.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn every_function<L: Lanes>(values: &[f32]) {
    // SAFETY: forwarded from the caller, who proved the lane type's ISA.
    unsafe {
        wide_matches::<L>(log_lanes::<F32x1>, log_lanes::<L>, values);
        wide_matches::<L>(log2_lanes::<F32x1>, log2_lanes::<L>, values);
        wide_matches::<L>(log10_lanes::<F32x1>, log10_lanes::<L>, values);
        wide_matches::<L>(log1p_lanes::<F32x1>, log1p_lanes::<L>, values);
    }
}

/// # Safety
/// The host supports SSE2.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn sse(values: &[f32]) {
    // SAFETY: the caller proved the host runs SSE2.
    unsafe { every_function::<super::super::lanes::F32x4>(values) };
}

/// # Safety
/// The host supports AVX2 and FMA.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2(values: &[f32]) {
    // SAFETY: the caller proved the host runs AVX2 and FMA.
    unsafe { every_function::<super::super::lanes::F32x8>(values) };
}

#[test]
fn log_family_lane_bits_do_not_depend_on_neighbours_or_width() {
    let values = samples();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if Isa::Sse.host_available() {
            // SAFETY: the host has the required ISA and OS state.
            unsafe { sse(&values) };
        }
        if Isa::Avx2.host_available() {
            // SAFETY: the host has AVX2/FMA and the required OS state.
            unsafe { avx2(&values) };
        }
    }

    let mut digest = 0xcbf2_9ce4_8422_2325u64;
    for &value in &values {
        for function in [
            log_lanes::<F32x1>,
            log2_lanes::<F32x1>,
            log10_lanes::<F32x1>,
            log1p_lanes::<F32x1>,
        ] {
            digest = (digest ^ u64::from(scalar(function, value))).wrapping_mul(0x0100_0000_01b3);
        }
    }

    // Pins the scalar results to a fixed digest; lane equality alone
    // cannot detect a shared change to exponent reduction.
    assert_eq!(digest, 0xb7e8_18ba_cb3f_30f1, "n={}", values.len());
}
