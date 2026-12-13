use super::{base_gradient, boundary};
use crate::kernel::DispatchMode;
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::runtime::CpuFeatures;
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

fn value(base: f32, exponent: f32, seed: f32) -> f32 {
    let mut output = [0.0f32];
    let result = base_gradient(
        F32x1::splat(seed),
        F32x1::splat(base),
        F32x1::splat(exponent),
    );

    // SAFETY: one exclusive initialized output slot covers the scalar width.
    unsafe { result.store(output.as_mut_ptr()) };
    output[0]
}

fn accurate(actual: f32, expected: u32) -> bool {
    let reference = f32::from_bits(expected);
    if actual == 0.0 || reference == 0.0 || !actual.is_finite() || !reference.is_finite() {
        actual.to_bits() == expected
    } else {
        actual.to_bits().abs_diff(expected) <= 2
    }
}

#[test]
fn base_tangent_certified_dyadic_and_negative_parity_cases() {
    for (base, exponent, seed, expected) in [
        (
            f32::from_bits(1),
            f32::from_bits(0x3e19_999a),
            1.0,
            0x7d71_062b,
        ),
        (2.0, -149.0, f32::MAX, 0xb814_ffff),
        (2.0, -160.0, f32::MAX, 0xb29f_ffff),
        (2.0, -149.0, 0.25, 0x8000_0013),
        (2.0, f32::from_bits(1), 1.0, 0x0000_0001),
        (2.0, f32::from_bits(0x8000_0001), 1.0, 0x8000_0000),
        (0.5, f32::from_bits(1), 0.25, 0x0000_0000),
        (0.5, f32::from_bits(0x8000_0001), 0.25, 0x8000_0001),
        (1.5, f32::from_bits(1), 0.75, 0x0000_0001),
        (0.75, f32::from_bits(1), 0.375, 0x0000_0000),
        (0.75, f32::from_bits(0x8000_0001), 0.375, 0x8000_0001),
        (-1.0, 33_554_432.0, 1.0, 0xcc00_0000),
        (-1.0, 18_014_398_509_481_984.0, 1.0, 0xda80_0000),
        (-1.0, -18_014_398_509_481_984.0, 1.0, 0x5a80_0000),
        (-2.0, 18_014_398_509_481_984.0, 1.0, 0xff80_0000),
        (-0.5, 18_014_398_509_481_984.0, 1.0, 0x8000_0000),
        (-0.0, 33_554_432.0, 1.0, 0x8000_0000),
        (f32::NEG_INFINITY, 33_554_432.0, 1.0, 0xff80_0000),
        (-0.0, -33_554_432.0, 1.0, 0x7f80_0000),
        (f32::NEG_INFINITY, -33_554_432.0, 1.0, 0x0000_0000),
    ] {
        let actual = value(base, exponent, seed);
        assert!(
            accurate(actual, expected),
            "x={:08x} e={:08x} g={:08x} got={:08x} expected={expected:08x}",
            base.to_bits(),
            exponent.to_bits(),
            seed.to_bits(),
            actual.to_bits()
        );
    }

    // These expected signs follow original integer parity, not Double(e-1).
    assert_eq!(
        value(-1.0, 18_014_398_509_481_984.0, 1.0).to_bits(),
        0xda80_0000
    );
    assert_eq!(value(2.0, f32::from_bits(1), 1.0).to_bits(), 1);
    assert_eq!(
        value(2.0, f32::from_bits(0x8000_0001), 1.0).to_bits(),
        0x8000_0000
    );
    assert_eq!(value(1.5, f32::from_bits(1), 0.75).to_bits(), 1);
    assert_eq!(value(0.75, f32::from_bits(1), 0.375).to_bits(), 0);
    assert_eq!(
        value(0.75, f32::from_bits(0x8000_0001), 0.375).to_bits(),
        0x8000_0001
    );
}

#[test]
fn base_tangent_class_metric_rejects_boundary_and_sign_faults() {
    assert!(!accurate(f32::MAX, f32::INFINITY.to_bits()));
    assert!(!accurate(f32::INFINITY, f32::MAX.to_bits()));
    assert!(!accurate(0.0, 1));
    assert!(!accurate(f32::from_bits(1), 0));
    assert!(!accurate(-0.0, 0));
    assert!(!accurate(1.0, 1.0f32.to_bits() + 3));
}

#[test]
fn base_tangent_unit_base_route_keeps_nonfinite_and_zero_policy() {
    for exponent in [
        0.0f32,
        -0.0,
        0.15,
        -2.25,
        2.5,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ] {
        for seed in [0.0f32, -0.0, 0.25, -4.0, f32::MAX, f32::INFINITY, f32::NAN] {
            let expected = if exponent == 0.0 {
                0.0
            } else if exponent.is_finite() && seed.is_finite() {
                (f64::from(exponent) * f64::from(seed)) as f32
            } else {
                exponent * seed
            };

            let expected = if expected.is_nan() {
                0x7fc0_0000
            } else {
                expected.to_bits()
            };

            assert_eq!(value(1.0, exponent, seed).to_bits(), expected);
        }
    }
}

#[test]
fn base_tangent_preserves_factor_overflow_and_exceptional_seed_classes() {
    for seed in [0.5, 0.0, -0.0, f32::INFINITY, f32::NAN] {
        let actual = value(2.0e38, 2.0, seed);
        if seed == 0.0 || seed.is_nan() {
            assert_eq!(actual.to_bits(), 0x7fc0_0000);
        } else {
            assert_eq!(actual, f32::INFINITY);
        }
    }

    for seed in [0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert_eq!(value(f32::NAN, -0.0, seed).to_bits(), 0);
        let actual = value(f32::NAN, 1.0, seed);
        assert_eq!(
            actual.to_bits(),
            if seed.is_nan() {
                0x7fc0_0000
            } else {
                seed.to_bits()
            }
        );
    }

    assert!(value(-2.0, 0.25, 1.0).is_nan());
    assert!(value(2.0, -277.0, f32::INFINITY).is_nan());
    assert_eq!(value(2.0, -149.0, -0.0).to_bits(), 0);
    assert_eq!(value(0.0, f32::from_bits(1), 0.5), f32::INFINITY);
    assert_eq!(value(f32::INFINITY, f32::from_bits(1), 0.5).to_bits(), 0);
    assert!(value(f32::NAN, f32::from_bits(1), 0.5).is_nan());
}

fn gradients(runtime: &Runtime, geometry: (usize, bool), cases: &[(f32, f32, f32)]) -> Vec<u32> {
    let (length, offset) = geometry;
    runtime.enter(|| {
        let count = length + usize::from(offset);
        let bases: Vec<_> = (0..count)
            .map(|index| cases[index % cases.len()].0)
            .collect();
        let exponents: Vec<_> = (0..length)
            .map(|index| cases[(index + usize::from(offset)) % cases.len()].1)
            .collect();
        let seeds: Vec<_> = (0..length)
            .map(|index| cases[(index + usize::from(offset)) % cases.len()].2)
            .collect();
        let tensor = Tensor::from_slice(&bases).unwrap();
        let base = if offset {
            tensor.slice(0, crate::SliceRange::new(1, count)).unwrap()
        } else {
            tensor
        };
        let base = base.requires_grad(true).unwrap();

        base.pow(&Tensor::from_slice(&exponents).unwrap())
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_slice(&seeds).unwrap()),
                ..Default::default()
            })
            .unwrap();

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
fn base_tangent_forced_isa_offset_and_group_tails_are_canonical() {
    let host = CpuFeatures::detect();
    let ordinary = [
        (0.25f32, f32::from_bits(0xc170_0001), 1.0),
        (f32::from_bits(1), f32::from_bits(0x3e19_999a), 1.0),
        (2.0, -149.0, f32::MAX),
        (-1.0, 33_554_432.0, 1.0),
        (2.0e38, 2.0, 0.5),
        (0.0, 2.0, -1.0),
    ];
    let units = [
        (1.0, 0.0, f32::INFINITY),
        (1.0, 2.5, -0.25),
        (1.0, -2.25, -4.0),
        (1.0, f32::from_bits(1), f32::MAX),
        (1.0, f32::INFINITY, 0.0),
        (1.0, f32::NAN, 1.0),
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
                ];

                if let Some(expected) = &previous {
                    assert_eq!(&got, expected, "{suffix} length={length} offset={offset}");
                }

                previous = Some(got);
            }
        }
    }
}

#[test]
fn base_tangent_boundary_refinement_resolves_adjacent_zero_points() {
    let exponent = f32::from_bits((-149.0f32).to_bits() - 1);
    let factor = boundary::refine(2.0, exponent);
    assert!(!boundary::uncertain(factor, 1.0, boundary::REFINED_ERROR));

    let actual = value(2.0, exponent, 1.0);
    let reference = f64::from(exponent) * 2.0f64.powf(f64::from(exponent) - 1.0);
    assert!(actual.to_bits().abs_diff((reference as f32).to_bits()) <= 2);

    // A still-straddling enclosure must remain visible, never a certified pass.
    assert!(boundary::uncertain(
        f64::from_bits(873u64 << 52),
        1.0,
        boundary::REFINED_ERROR
    ));
}
