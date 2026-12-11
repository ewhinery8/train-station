//! Lane-mix invariance of the F32 `exp` / `exp2` / `expm1` cores: a lane's bits
//! do not depend on its neighbours or on the vector width. Mixed-exponent
//! vectors take the combined `expm1` reconstruction; scalar lanes take the
//! per-`k` branches, so equality checks both against each other.

#![allow(clippy::min_ident_chars)]

use super::super::lanes::{F32x1, Lanes};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::super::simd::Isa;
use crate::ops::shared::math::exp::{exp_lanes, exp_lanes_nonpositive, exp2_lanes, expm1_lanes};

fn samples() -> Vec<f32> {
    let mut values: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        88.72,
        88.73,
        -87.3,
        -103.9,
        -104.0,
        128.0,
        -150.0,
        127.9,
        -126.5,
        18.7,
        -18.8,
        1.0e-8,
        -1.0e-8,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    // Whole bit space, then the dense range where reductions pick every `k`.
    values.extend((0..u32::MAX / 2003).map(|i| f32::from_bits(i * 2003)));
    values.extend(
        (0x2edb_e6ffu32..0x4302_0000)
            .step_by(1009)
            .map(f32::from_bits),
    );
    values.extend(
        (0x2edb_e6ffu32..0x4302_0000)
            .step_by(1013)
            .map(|b| -f32::from_bits(b)),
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
        wide_matches::<L>(exp_lanes::<F32x1>, exp_lanes::<L>, values);
        wide_matches::<L>(exp2_lanes::<F32x1>, exp2_lanes::<L>, values);
        wide_matches::<L>(expm1_lanes::<F32x1>, expm1_lanes::<L>, values);

        // The non-positive form against the general one, lane mixes included.
        let below: Vec<f32> = nonpositive(values);
        wide_matches::<L>(exp_lanes::<F32x1>, exp_lanes_nonpositive::<L>, &below);
    }
}

/// The samples a softmax can form: at or below zero, not NaN.
fn nonpositive(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .copied()
        .filter(|&value| value <= 0.0)
        .collect()
}

#[test]
fn nonpositive_exp_has_the_bits_of_exp_on_every_scalar_sample() {
    let values = nonpositive(&samples());
    assert!(values.len() > 1_000_000);
    assert!(values.contains(&f32::NEG_INFINITY));

    for &value in &values {
        assert_eq!(
            scalar(exp_lanes_nonpositive::<F32x1>, value),
            scalar(exp_lanes::<F32x1>, value),
            "input bits {:#010x}",
            value.to_bits()
        );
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
fn exp_family_lane_bits_do_not_depend_on_neighbours_or_width() {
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
            exp_lanes::<F32x1>,
            exp2_lanes::<F32x1>,
            expm1_lanes::<F32x1>,
        ] {
            digest = (digest ^ u64::from(scalar(function, value))).wrapping_mul(0x0100_0000_01b3);
        }
    }

    // Pins the result bits across changes to the reconstruction.
    assert_eq!(digest, 0x6e91_4196_e707_a1f5, "n={}", values.len());
}
