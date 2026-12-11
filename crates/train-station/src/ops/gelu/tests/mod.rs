//! GELU contract tests. Expectations are Decimal-generated fixtures, not an f64
//! formula of the kernel's own form: the earlier tests compared the kernel with a
//! copy of the cancelling `1 + tanh(u)` / `1 + erf(x / sqrt2)` evaluation.

pub(super) mod fixtures;

use super::GeluApproximation;
use crate::ops::gelu::tests::fixtures::{SEEDED, UNSEEDED};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lanes::{F32x1, Lanes};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::math::gelu::{
    gelu_erf_grad, gelu_erf_lanes, gelu_tanh_grad, gelu_tanh_lanes,
};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::simd::Isa;
use crate::tensor::Tensor;

/// Forward ULP limit of the step contract.
const FORWARD_MAX_ULP: u32 = 1;
/// Seeded elementwise VJP ULP limit of the step contract.
const GRADIENT_MAX_ULP: u32 = 2;

const KINDS: [GeluApproximation; 2] = [GeluApproximation::Tanh, GeluApproximation::Erf];

fn fixture_column(kind: GeluApproximation, tanh: usize, erf: usize) -> usize {
    match kind {
        GeluApproximation::Tanh => tanh,
        GeluApproximation::Erf => erf,
    }
}

/// Sign-magnitude distance; zeros of either sign are equal, NaN equals NaN.
fn ulp_distance(left: f32, right: f32) -> u32 {
    if left.is_nan() || right.is_nan() {
        return if left.is_nan() && right.is_nan() {
            0
        } else {
            u32::MAX
        };
    }
    if left == 0.0 && right == 0.0 {
        return 0;
    }
    if left.is_infinite() || right.is_infinite() {
        return if left.to_bits() == right.to_bits() {
            0
        } else {
            u32::MAX
        };
    }

    let map = |value: f32| {
        let bits = value.to_bits() as i32;
        if bits < 0 { i32::MIN - bits } else { bits }
    };

    map(left).abs_diff(map(right))
}

fn inputs() -> Vec<f32> {
    UNSEEDED.iter().map(|row| f32::from_bits(row[0])).collect()
}

fn gradient(approximate: GeluApproximation, inputs: &[f32], seeds: &[f32]) -> Vec<f32> {
    let input = Tensor::from_slice(inputs)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let seed = Tensor::from_slice(seeds).unwrap();

    input
        .gelu(approximate)
        .unwrap()
        .mul(&seed)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    input.grad().unwrap().to_vec::<f32>().unwrap()
}

#[test]
fn forward_matches_decimal_fixtures_within_one_ulp() {
    let input = Tensor::from_slice(&inputs()).unwrap();

    for kind in KINDS {
        let column = fixture_column(kind, 1, 2);
        let got = input.gelu(kind).unwrap().to_vec::<f32>().unwrap();

        for (row, value) in UNSEEDED.iter().zip(&got) {
            let expected = f32::from_bits(row[column]);
            assert!(
                ulp_distance(*value, expected) <= FORWARD_MAX_ULP,
                "{kind:?} x={:e} got={:08x} expected={:08x}",
                f32::from_bits(row[0]),
                value.to_bits(),
                row[column]
            );
        }
    }
}

#[test]
fn seeded_gradient_matches_decimal_fixtures_within_two_ulp() {
    let unit = vec![1.0f32; UNSEEDED.len()];

    for kind in KINDS {
        let column = fixture_column(kind, 3, 4);
        let got = gradient(kind, &inputs(), &unit);

        for (row, value) in UNSEEDED.iter().zip(&got) {
            let expected = f32::from_bits(row[column]);
            assert!(
                ulp_distance(*value, expected) <= GRADIENT_MAX_ULP,
                "{kind:?} gradient x={:e} got={:08x} expected={:08x}",
                f32::from_bits(row[0]),
                value.to_bits(),
                row[column]
            );
        }

        let points: Vec<f32> = SEEDED.iter().map(|row| f32::from_bits(row[0])).collect();
        let seeds: Vec<f32> = SEEDED.iter().map(|row| f32::from_bits(row[1])).collect();

        let got = gradient(kind, &points, &seeds);
        let column = fixture_column(kind, 2, 3);

        for (row, value) in SEEDED.iter().zip(&got) {
            let expected = f32::from_bits(row[column]);
            assert!(
                ulp_distance(*value, expected) <= GRADIENT_MAX_ULP,
                "{kind:?} seeded gradient x={:e} seed={:e} got={:08x} expected={:08x}",
                f32::from_bits(row[0]),
                f32::from_bits(row[1]),
                value.to_bits(),
                row[column]
            );
        }
    }
}

/// The earlier tail counterexamples, by name: the cancelling form
/// fails each at the stated input, and the fixture carries the true value.
#[test]
fn tail_counterexamples_are_not_flushed_or_cancelled() {
    let cases: [(GeluApproximation, f32, f32); 6] = [
        (GeluApproximation::Tanh, -6.0, -8.439_647e-11),
        (GeluApproximation::Tanh, -7.25, -1.0e-16),
        (GeluApproximation::Erf, -6.0, -5.919_525_9e-9),
        (GeluApproximation::Erf, -8.0, -4.976_768_5e-15),
        (GeluApproximation::Erf, -8.375, -2.3e-16),
        (GeluApproximation::Erf, -10.0, -7.619_853e-23),
    ];

    for (kind, input, approximate) in cases {
        let got = Tensor::from_slice(&[input])
            .unwrap()
            .gelu(kind)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0];
        assert!(got < 0.0 && got.is_finite(), "{kind:?} {input} -> {got:e}");

        // Two significant digits are enough to tell the true tail from a flushed or cancelled one.
        let ratio = f64::from(got) / f64::from(approximate);
        assert!((0.5..2.0).contains(&ratio), "{kind:?} {input} -> {got:e}");
    }
}

#[test]
fn signed_zero_nonfinite_and_saturation_follow_the_formula() {
    let specials = [
        0.0f32,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1.0e20,
        -1.0e20,
        f32::MAX,
        -f32::MAX,
        f32::from_bits(1),
        -f32::from_bits(1),
    ];

    for kind in KINDS {
        let got = Tensor::from_slice(&specials)
            .unwrap()
            .gelu(kind)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();

        // Erf stores every zero as +0 (LibTorch does); Tanh keeps the sign of its f64 value.
        let negative_zero = match kind {
            GeluApproximation::Erf => 0,
            GeluApproximation::Tanh => 0x8000_0000,
        };

        assert_eq!(got[0].to_bits(), 0, "{kind:?} +0");
        assert_eq!(got[1].to_bits(), negative_zero, "{kind:?} -0");
        assert_eq!(got[2], f32::INFINITY, "{kind:?} +inf");
        assert!(got[3].is_nan(), "{kind:?} -inf is -inf * 0");
        assert!(got[4].is_nan(), "{kind:?} NaN");
        assert_eq!(got[5], 1.0e20, "{kind:?} 1e20 passes through");
        assert_eq!(got[6].to_bits(), negative_zero, "{kind:?} -1e20");
        assert_eq!(got[7], f32::MAX, "{kind:?} MAX");
        assert_eq!(got[8].to_bits(), negative_zero, "{kind:?} -MAX");

        // `x * Phi(x)` is one half of the smallest subnormal plus a tail the f64 product
        // drops: it rounds to 0 (a tie), the exact value to the subnormal. One ULP apart.
        assert!(got[9].to_bits() <= 1, "{kind:?} min subnormal");
        assert!(
            got[10].to_bits() == negative_zero || got[10].to_bits() == 0x8000_0001,
            "{kind:?} -min subnormal"
        );
    }
}

/// Saturation of the slope and nonfinite seeds: no `0 * Inf` in an inactive arm.
#[test]
fn gradient_saturation_and_nonfinite_seeds_keep_the_documented_values() {
    // Tanh keeps its limiting slopes at infinity and at 1e20 (bits 0x3f800000).
    let tanh = gradient(
        GeluApproximation::Tanh,
        &[1.0e20, f32::INFINITY, f32::NEG_INFINITY, -1.0e20],
        &[1.0; 4],
    );
    assert_eq!(tanh[0].to_bits(), 0x3f80_0000);
    assert_eq!(tanh[1].to_bits(), 0x3f80_0000);
    assert_eq!(tanh[2], 0.0);
    assert_eq!(tanh[3], 0.0);

    // Erf: `x * pdf` is `inf * 0` at infinity, a real IEEE NaN that LibTorch shares.
    let erf = gradient(
        GeluApproximation::Erf,
        &[1.0e20, f32::INFINITY, f32::NEG_INFINITY, -1.0e20],
        &[1.0; 4],
    );
    assert_eq!(erf[0].to_bits(), 0x3f80_0000);
    assert!(erf[1].is_nan() && erf[2].is_nan());
    assert_eq!(erf[3], 0.0);

    for kind in KINDS {
        let grad = gradient(
            kind,
            &[0.5, 0.5, -0.5, 2.0, f32::NAN, 0.5],
            &[
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::MAX,
                1.0,
                0.0,
            ],
        );

        assert!(grad[0].is_nan(), "{kind:?} NaN seed");
        assert_eq!(grad[1], f32::INFINITY, "{kind:?} +inf seed");
        assert_eq!(
            grad[2],
            f32::NEG_INFINITY,
            "{kind:?} -inf seed, positive slope"
        );
        assert_eq!(grad[3], f32::INFINITY, "{kind:?} overflow of seed * slope");
        assert!(grad[4].is_nan(), "{kind:?} NaN input");
        assert_eq!(grad[5], 0.0, "{kind:?} zero seed");
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn lane_forward<L: Lanes>(kind: GeluApproximation, inputs: &[f32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(inputs.len());

    for chunk in inputs.chunks(L::WIDTH) {
        let mut padded = [0.0f32; 32];
        padded[..chunk.len()].copy_from_slice(chunk);
        let mut result = [0.0f32; 32];

        // SAFETY: `padded` and `result` hold at least `L::WIDTH` (at most 16) f32 values.
        unsafe {
            let x = L::load(padded.as_ptr());
            let y = match kind {
                GeluApproximation::Tanh => gelu_tanh_lanes(x),
                GeluApproximation::Erf => gelu_erf_lanes(x),
            };
            y.store(result.as_mut_ptr());
        }

        out.extend(result[..chunk.len()].iter().map(|value| value.to_bits()));
    }

    out
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn lane_gradient<L: Lanes>(kind: GeluApproximation, seeds: &[f32], inputs: &[f32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(inputs.len());

    for (seed_chunk, chunk) in seeds.chunks(L::WIDTH).zip(inputs.chunks(L::WIDTH)) {
        let mut padded = [0.0f32; 32];
        let mut seed_padded = [1.0f32; 32];
        padded[..chunk.len()].copy_from_slice(chunk);
        seed_padded[..chunk.len()].copy_from_slice(seed_chunk);
        let mut result = [0.0f32; 32];

        // SAFETY: the arrays hold at least `L::WIDTH` (at most 16) f32 values.
        unsafe {
            let x = L::load(padded.as_ptr());
            let seed = L::load(seed_padded.as_ptr());
            let y = match kind {
                GeluApproximation::Tanh => gelu_tanh_grad(seed, x),
                GeluApproximation::Erf => gelu_erf_grad(seed, x),
            };
            y.store(result.as_mut_ptr());
        }

        out.extend(result[..chunk.len()].iter().map(|value| value.to_bits()));
    }

    out
}

/// Every width must return the scalar lane's bits (NaN payload aside).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn assert_lane_bits<L: Lanes>(name: &str) {
    let points = inputs();
    let seeded_points: Vec<f32> = SEEDED.iter().map(|row| f32::from_bits(row[0])).collect();
    let seeds: Vec<f32> = SEEDED.iter().map(|row| f32::from_bits(row[1])).collect();

    for kind in KINDS {
        let scalar = lane_forward::<F32x1>(kind, &points);
        let wide = lane_forward::<L>(kind, &points);
        assert_eq!(scalar, wide, "{name} {kind:?} forward");

        let scalar = lane_gradient::<F32x1>(kind, &seeds, &seeded_points);
        let wide = lane_gradient::<L>(kind, &seeds, &seeded_points);
        assert_eq!(scalar, wide, "{name} {kind:?} gradient");
    }
}

/// # Safety
/// The host supports SSE2.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn sse_lane_bits() {
    assert_lane_bits::<crate::ops::shared::lanes::F32x4>("sse2");
}

/// # Safety
/// The host supports AVX2 and FMA.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_lane_bits() {
    assert_lane_bits::<crate::ops::shared::lanes::F32x8>("avx2");
}

/// # Safety
/// The host supports AVX-512F.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_lane_bits() {
    assert_lane_bits::<crate::ops::shared::lanes::F32x16>("avx512f");
}

#[test]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn scalar_sse2_avx2_and_avx512_lanes_return_identical_bits() {
    // The scalar lane already met the fixtures above through `F32x1` tails; this
    // pins every wider body to it, including a partial last register.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if Isa::Sse.host_available() {
            // SAFETY: the host has SSE2.
            unsafe { sse_lane_bits() };
        }
        if Isa::Avx2.host_available() {
            // SAFETY: the host has AVX2 and FMA and the OS saves their state.
            unsafe { avx2_lane_bits() };
        }
        if Isa::Avx512.host_available() {
            // SAFETY: the host has AVX-512F and the OS saves its state.
            unsafe { avx512_lane_bits() };
        }
    }
}

#[test]
fn tail_lane_and_in_place_agree_with_the_out_of_place_result() {
    for kind in KINDS {
        let mut values = vec![0.25f32; 17];
        values[16] = -6.0;
        values[0] = 1.0e20;

        let published = Tensor::from_slice(&values)
            .unwrap()
            .gelu(kind)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();

        let tail = Tensor::from_slice(&[-6.0f32])
            .unwrap()
            .gelu(kind)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();

        assert_eq!(published[16].to_bits(), tail[0].to_bits(), "{kind:?}");
        assert_eq!(published[0].to_bits(), 1.0e20f32.to_bits(), "{kind:?}");

        let mut inplace = Tensor::from_slice(&values).unwrap();
        inplace.gelu_(kind).unwrap();
        assert_eq!(inplace.to_vec::<f32>().unwrap(), published, "{kind:?}");
    }
}
