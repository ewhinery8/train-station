//! Independent mathematical enclosure, strict classes and SIMD/layout controls.

use super::{Evaluation, boundary, evaluate_scalar, exponent_gradient};
use crate::kernel::DispatchMode;
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::runtime::CpuFeatures;
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

fn admitted(inputs: (f32, f32, f32)) -> f32 {
    match evaluate_scalar(inputs) {
        Evaluation::Admitted(value) => value,
        Evaluation::Unresolved(value) => panic!("unresolved {inputs:?}: {value:?}"),
    }
}

fn value(inputs: (f32, f32, f32), result: f32) -> f32 {
    let (base, exponent, seed) = inputs;
    f32::from_bits(
        exponent_gradient(
            F32x1::splat(seed),
            (
                F32x1::splat(base),
                F32x1::splat(exponent),
                F32x1::splat(result),
            ),
        )
        .to_bits(),
    )
}

fn accurate(actual: f32, expected: f32) -> bool {
    if actual == 0.0 || expected == 0.0 || !actual.is_finite() || !expected.is_finite() {
        actual.to_bits() == expected.to_bits()
    } else {
        actual.to_bits().abs_diff(expected.to_bits()) <= 2
    }
}

#[test]
fn exponent_tangent_repairs_the_signed_three_ulp_case() {
    let inputs = (
        f32::from_bits(0x3ec1_b56a),
        f32::from_bits(0xc008_f5c3),
        f32::from_bits(0x4080_0000),
    );

    let candidate = admitted(inputs);
    assert!(accurate(candidate, f32::from_bits(0xc1f8_f781)));
    assert_eq!(boundary::check_candidate(inputs, candidate), Some(true));
    assert!(!accurate(
        f32::from_bits(0xc1f8_f77e),
        f32::from_bits(0xc1f8_f781)
    ));
}

#[test]
fn exponent_tangent_zero_sign_and_finite_zero_seed_are_exact() {
    for base in [0.25f32, 0.5, 1.0, 2.0, 16.0, f32::MAX, f32::from_bits(1)] {
        for exponent in [-300.0, -150.0, 0.0, 31.75, 32.0, 300.0, f32::MAX] {
            for seed in [0.0f32, -0.0] {
                let sign =
                    (seed.to_bits() & 0x8000_0000) ^ if base < 1.0 { 0x8000_0000 } else { 0 };
                assert_eq!(admitted((base, exponent, seed)).to_bits(), sign);
                assert_eq!(value((base, exponent, seed), f32::INFINITY).to_bits(), sign);
            }
        }
    }

    for (base, exponent) in [(2.0, -300.0), (0.5, 300.0)] {
        for seed in [0.25f32, -0.25, 2.0, -2.0, f32::MAX, -f32::MAX] {
            let sign = (seed.to_bits() & 0x8000_0000) ^ if base < 1.0 { 0x8000_0000 } else { 0 };
            assert_eq!(admitted((base, exponent, seed)).to_bits(), sign);
        }
    }

    // Wrong-sign zero of the native computation, separate from finite ULP scoring.
    assert_eq!(
        admitted((2.0, f32::from_bits(0xc314_ffff), -0.25)).to_bits(),
        0x8000_0000
    );

    for (inputs, expected) in [
        ((2.0, f32::MAX, 1.0), f32::INFINITY),
        ((0.5, f32::MAX, 1.0), -0.0),
        ((2.0, -f32::MAX, -1.0), -0.0),
        ((0.5, -f32::MAX, -1.0), f32::INFINITY),
        ((1.0, f32::MAX, -1.0), -0.0),
        ((2.0, f32::MAX, -0.0), -0.0),
    ] {
        assert_eq!(boundary::check_candidate(inputs, expected), Some(true));
    }
}

#[test]
fn exponent_tangent_recovers_saved_power_underflow_and_factor_overflow() {
    for inputs in [
        (2.0f32, -150.0, f32::MAX),
        (2.0, -149.0, f32::MAX),
        (16.0, 31.75, 0.25),
        (16.0, 32.0, 0.125),
    ] {
        let candidate = admitted(inputs);
        assert!(candidate.is_finite() && candidate != 0.0, "{inputs:?}");

        assert_eq!(
            boundary::check_candidate(inputs, candidate),
            Some(true),
            "{inputs:?}"
        );

        assert_eq!(value(inputs, 0.0).to_bits(), candidate.to_bits());
        assert_eq!(value(inputs, f32::INFINITY).to_bits(), candidate.to_bits());
    }

    for seed in [1.0f32, -1.0] {
        let candidate = admitted((2.0, 200.0, seed));
        assert_eq!(
            candidate.to_bits(),
            if seed > 0.0 { 0x7f80_0000 } else { 0xff80_0000 }
        );
    }
}

#[test]
fn exponent_tangent_keeps_exceptional_saved_result_and_zero_base_policies() {
    for (inputs, result, expected) in [
        ((-0.0f32, -3.0, 1.0), f32::NEG_INFINITY, 0x7f80_0000),
        ((0.0, -3.0, 1.0), f32::INFINITY, 0xff80_0000),
        ((0.0, 3.0, -0.0), 0.0, 0x8000_0000),
        ((0.0, 3.0, -4.0), 0.0, 0x8000_0000),
        ((0.0, 0.0, f32::INFINITY), 1.0, 0x7fc0_0000),
        ((0.0, 0.0, f32::NAN), 1.0, 0x7fc0_0000),
        ((-2.0, 2.0, 1.0), 4.0, 0x7fc0_0000),
        ((2.0, f32::INFINITY, 0.0), f32::INFINITY, 0x7fc0_0000),
        ((2.0, -150.0, f32::INFINITY), 0.0, 0x7fc0_0000),
        ((1.0, f32::NAN, -4.0), 1.0, 0x8000_0000),
        ((1.0, 2.5, f32::INFINITY), 1.0, 0x7fc0_0000),
    ] {
        assert_eq!(value(inputs, result).to_bits(), expected, "{inputs:?}");
    }
}

#[test]
fn exponent_tangent_admission_rejects_class_sign_and_accuracy_faults() {
    assert!(matches!(
        boundary::unresolved_midpoint(),
        Evaluation::Unresolved(_)
    ));
    assert!(!accurate(f32::MAX, f32::INFINITY));
    assert!(!accurate(0.0, f32::from_bits(1)));
    assert!(!accurate(-0.0, 0.0));
    assert!(!accurate(1.0, f32::from_bits(1.0f32.to_bits() + 3)));
    assert_eq!(
        boundary::check_candidate((2.0, 1.0, 1.0), -1.0),
        Some(false)
    );
}

#[test]
fn exponent_tangent_signed_population_meets_independent_enclosure() {
    let mut state = 0x0c0f_feedu32;
    let mut next = || {
        state = state.wrapping_mul(2_246_822_519).wrapping_add(326_648_991);
        state
    };

    let seeds = [0.25, -0.25, 2.0, -2.0, 4.0, -4.0, 1.0, -1.5];
    for index in 0..8192 {
        let base = f32::from_bits(0x3e80_0000 | (next() & 0x007f_ffff));
        let exponent = ((next() % 800) as i32 - 400) as f32 / 50.0;
        let inputs = (base, exponent, seeds[index % seeds.len()]);
        let candidate = admitted(inputs);

        assert_eq!(
            boundary::check_candidate(inputs, candidate),
            Some(true),
            "x={:08x} e={:08x} g={:08x} candidate={:08x}",
            base.to_bits(),
            exponent.to_bits(),
            inputs.2.to_bits(),
            candidate.to_bits()
        );
    }
}

fn gradients(runtime: &Runtime, geometry: (usize, bool), cases: &[(f32, f32, f32)]) -> Vec<u32> {
    let (length, offset) = geometry;
    runtime.enter(|| {
        let mut bases = Vec::with_capacity(length + usize::from(offset));
        let mut exponents = Vec::with_capacity(length + usize::from(offset));

        if offset {
            bases.push(99.0);
            exponents.push(99.0);
        }

        bases.extend((0..length).map(|index| cases[index % cases.len()].0));
        exponents.extend((0..length).map(|index| cases[index % cases.len()].1));
        let seeds: Vec<_> = (0..length)
            .map(|index| cases[index % cases.len()].2)
            .collect();

        let mut base = Tensor::from_slice(&bases).unwrap();
        let mut exponent = Tensor::from_slice(&exponents).unwrap();
        if offset {
            base = base
                .slice(0, crate::SliceRange::new(1, length + 1))
                .unwrap();
            exponent = exponent
                .slice(0, crate::SliceRange::new(1, length + 1))
                .unwrap();
        }

        let exponent = exponent.requires_grad(true).unwrap();

        base.pow(&exponent)
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_slice(&seeds).unwrap()),
                ..Default::default()
            })
            .unwrap();

        exponent
            .grad()
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    })
}

#[test]
fn exponent_tangent_forced_isa_offset_and_tails_are_canonical() {
    let host = CpuFeatures::detect();
    let ordinary = [
        (
            f32::from_bits(0x3ec1_b56a),
            f32::from_bits(0xc008_f5c3),
            4.0,
        ),
        (2.0, -150.0, f32::MAX),
        (16.0, 31.75, 0.25),
        (16.0, 32.0, -0.0),
        (0.5, 300.0, -4.0),
        (0.0, 3.0, -4.0),
        (-0.0, -3.0, 1.0),
    ];
    let units = [
        (1.0, 0.0, -4.0),
        (1.0, 1.5, -0.0),
        (1.0, 2.5, 0.25),
        (1.0, f32::INFINITY, 0.0),
        (1.0, f32::NAN, -1.0),
        (1.0, 2.0, f32::INFINITY),
    ];
    let inactive = [
        (0.25, 2.5, -0.0),
        (16.0, f32::MAX, -0.0),
        (0.25, -f32::MAX, 0.0),
        (1.0, f32::NAN, -4.0),
        (1.0, f32::INFINITY, f32::INFINITY),
        (0.0, 3.0, -4.0),
        (-2.0, 2.0, 1.0),
    ];

    for length in [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 1023, 1024, 1025] {
        for offset in [false, true] {
            let mut previous = None;
            for (suffix, available) in [
                ("scalar", true),
                ("sse", host.sse2()),
                ("avx2", host.avx2() && host.fma()),
                ("avx512", host.avx512f() && host.fma()),
            ] {
                if !available {
                    continue;
                }

                let runtime = Runtime::builder()
                    .cpu_features(crate::runtime::CpuFeatures::ALL)
                    .dispatch_mode(DispatchMode::force(
                        format!("pow_tangents_cpu_{suffix}"),
                        "1.0.0",
                    ))
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap();

                let got = [
                    gradients(&runtime, (length, offset), &ordinary),
                    gradients(&runtime, (length, offset), &units),
                    gradients(&runtime, (length, offset), &inactive),
                ];

                if let Some(expected) = &previous {
                    assert_eq!(&got, expected, "{suffix} length={length} offset={offset}");
                }

                previous = Some(got);
            }
        }
    }
}
