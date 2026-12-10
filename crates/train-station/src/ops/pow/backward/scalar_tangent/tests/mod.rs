//! Accurate scalar B, strict classes and borrowed-span configuration controls.

use super::ScalarBaseTangentBody;
use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::{BackwardOptions, BuiltinCpuProvider, CpuFeatures, Runtime, Tensor};

fn value(base: f32, exponent: f32, seed: f32) -> f32 {
    f32::from_bits(
        ScalarBaseTangentBody { exponent }
            .apply(F32x1::splat(seed), F32x1::splat(base))
            .to_bits(),
    )
}

fn accurate(actual: f32, reference: f32) -> bool {
    if actual == 0.0 || reference == 0.0 || !actual.is_finite() || !reference.is_finite() {
        actual.to_bits() == reference.to_bits()
    } else {
        actual.to_bits().abs_diff(reference.to_bits()) <= 2
    }
}

#[test]
fn scalar_fused_base_tangent_preserves_exact_dyadic_classes_and_parity() {
    for (base, exponent, seed, expected) in [
        (
            f32::from_bits(1),
            f32::from_bits(0x3e19_999a),
            1.0,
            0x7d71_062b,
        ),
        (2.0, -149.0, f32::MAX, 0xb814_ffff),
        (2.0, -160.0, f32::MAX, 0xb29f_ffff),
        (-1.0, 33_554_432.0, 1.0, 0xcc00_0000),
        (-1.0, 18_014_398_509_481_984.0, 1.0, 0xda80_0000),
        (-1.0, -18_014_398_509_481_984.0, 1.0, 0x5a80_0000),
        (-0.0, 33_554_432.0, 1.0, 0x8000_0000),
        (f32::NEG_INFINITY, 33_554_432.0, 1.0, 0xff80_0000),
        (2.0, f32::from_bits(1), 1.0, 0x0000_0001),
        (1.5, f32::from_bits(1), 0.75, 0x0000_0001),
    ] {
        assert!(
            accurate(value(base, exponent, seed), f32::from_bits(expected)),
            "x={:08x} e={:08x} g={:08x}",
            base.to_bits(),
            exponent.to_bits(),
            seed.to_bits()
        );
    }
    assert_eq!(value(2.0, f32::from_bits(1), 1.0).to_bits(), 1);
    assert_eq!(value(-0.0, 33_554_432.0, 1.0).to_bits(), 0x8000_0000);
    assert_eq!(
        value(f32::NEG_INFINITY, 33_554_432.0, 1.0).to_bits(),
        0xff80_0000
    );
}

#[test]
fn scalar_fused_base_tangent_corrects_premature_power_rounding_classes() {
    let tiny = f32::from_bits((127 - 100) << 23);
    let large = f32::from_bits((127 + 64) << 23);
    // Historical scalar expressions have exact dyadic premature Float zero.
    let historical_tiny = (tiny * tiny.sqrt()) * 2.5;
    let historical_large = -(1.0 / (large * large));
    assert_eq!(historical_tiny.to_bits(), 0);
    assert_eq!(historical_large.to_bits(), 0x8000_0000);
    assert!((historical_tiny * f32::INFINITY).is_nan());
    assert!((historical_large * f32::INFINITY).is_nan());
    // Accurate factors round to Float ±minsub/2^-128 before nonfinite seeds.
    assert_eq!(value(tiny, 2.5, f32::INFINITY).to_bits(), 0x7f80_0000);
    assert_eq!(value(large, -1.0, f32::INFINITY).to_bits(), 0xff80_0000);
    let exact_factor = 2.5 * f64::from_bits((1023u64 - 150) << 52);
    let exact_product = exact_factor * f64::from(f32::MAX);
    // The dyadic significand products fit F64 exactly; no powf oracle here.
    assert_eq!(
        value(tiny, 2.5, f32::MAX).to_bits(),
        (exact_product as f32).to_bits()
    );
}

#[test]
fn scalar_fused_base_tangent_keeps_factor_overflow_zero_and_nan_policy() {
    for seed in [0.0f32, -0.0, 0.5, -0.5, f32::INFINITY, f32::NAN] {
        let expected = if seed == 0.0 || seed.is_nan() {
            0x7fc0_0000
        } else if seed.is_sign_negative() {
            0xff80_0000
        } else {
            0x7f80_0000
        };
        assert_eq!(value(2.0e38, 2.0, seed).to_bits(), expected);
        assert_eq!(value(f32::NAN, -0.0, seed).to_bits(), 0);
    }
    assert_eq!(
        value(2.0, 2.5, f32::from_bits(0xffc0_5678)).to_bits(),
        0x7fc0_0000
    );
    assert_eq!(value(-2.0, 2.5, 1.0).to_bits(), 0x7fc0_0000);
    assert_eq!(value(-0.0, 2.5, -0.0).to_bits(), 0x8000_0000);
    assert!(!accurate(f32::MAX, f32::INFINITY));
    assert!(!accurate(0.0, f32::from_bits(1)));
    assert!(!accurate(-0.0, 0.0));
}

#[test]
fn scalar_fused_base_tangent_signed_nonunit_population_meets_two_ulp() {
    let mut state = 0x0c0f_feedu32;
    let mut next = || {
        state = state.wrapping_mul(2_246_822_519).wrapping_add(326_648_991);
        state
    };
    let seeds = [0.25, -0.25, 2.0, -2.0, 4.0, -4.0, 1.0, -1.5];
    for index in 0..8192 {
        let base = f32::from_bits(0x3e80_0000 | (next() & 0x007f_ffff));
        let exponent = ((next() % 800) as i32 - 400) as f32 / 50.0;
        let seed = seeds[index % seeds.len()];
        let reference = if exponent == 0.0 {
            0.0
        } else {
            (f64::from(seed)
                * f64::from(exponent)
                * f64::from(base).powf(f64::from(exponent) - 1.0)) as f32
        };
        let candidate = value(base, exponent, seed);
        assert!(
            accurate(candidate, reference),
            "x={:08x} e={:08x} g={:08x} got={:08x} reference={:08x}",
            base.to_bits(),
            exponent.to_bits(),
            seed.to_bits(),
            candidate.to_bits(),
            reference.to_bits()
        );
    }
}

fn gradients(runtime: &Runtime, geometry: (usize, bool), exponent: f32) -> Vec<u32> {
    let (length, offset) = geometry;
    runtime.enter(|| {
        let cases = [
            0.25,
            0.5,
            1.0,
            1.5,
            2.0,
            -1.0,
            -0.0,
            f32::INFINITY,
            f32::from_bits(1),
        ];
        let mut backing = Vec::with_capacity(length + usize::from(offset));
        if offset {
            backing.push(99.0);
        }
        backing.extend((0..length).map(|index| cases[index % cases.len()]));
        let mut base = Tensor::from_slice(&backing).unwrap();
        if offset {
            base = base
                .slice(0, crate::SliceRange::new(1, length + 1))
                .unwrap();
        }
        let base = base.requires_grad(true).unwrap();
        let seed = Tensor::from_slice(
            &(0..length)
                .map(|index| {
                    [
                        0.25f32,
                        -0.25,
                        2.0,
                        -2.0,
                        0.0,
                        -0.0,
                        f32::INFINITY,
                        f32::NAN,
                    ][index % 8]
                })
                .collect::<Vec<_>>(),
        )
        .unwrap();
        base.pow_scalar(exponent)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(seed.clone()),
                ..Default::default()
            })
            .unwrap();
        assert!(seed.grad().is_none());
        base.grad()
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    })
}

#[test]
fn scalar_fused_base_tangent_public_attrs_layouts_and_isa_are_canonical() {
    let host = CpuFeatures::detect();
    let variants = [
        (CpuFeatures::none(), true),
        (CpuFeatures::none().with_sse2(true), host.sse2()),
        (
            CpuFeatures::none()
                .with_sse2(true)
                .with_avx2(true)
                .with_fma(true),
            host.avx2() && host.fma(),
        ),
        (
            CpuFeatures::none().with_avx512f(true).with_fma(true),
            host.avx512f() && host.fma(),
        ),
    ];
    let attributes = [
        0.0,
        -0.0,
        1.0,
        1.5,
        2.0,
        2.5,
        3.0,
        -1.0,
        -2.0,
        0.5,
        -0.5,
        1.25,
        -2.25,
        4.0,
        f32::from_bits(1.5f32.to_bits() + 1),
        33_554_432.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for length in [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 1023, 1024, 1025] {
        for offset in [false, true] {
            let mut previous = None;
            for (features, available) in variants {
                if !available {
                    continue;
                }
                let runtime = Runtime::builder()
                    .cpu_features(features)
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap();
                let got: Vec<_> = attributes
                    .into_iter()
                    .map(|attribute| gradients(&runtime, (length, offset), attribute))
                    .collect();
                if let Some(expected) = &previous {
                    assert_eq!(
                        &got, expected,
                        "{features:?} length={length} offset={offset}"
                    );
                }
                previous = Some(got);
            }
        }
    }
}
