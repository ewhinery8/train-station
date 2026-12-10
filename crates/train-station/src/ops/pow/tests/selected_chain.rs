//! Exact selected forward chain; accurate seeded scalar VJP and historical control.

use std::io::Write;

use super::super::body::pow_lanes;
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::ops::shared::simd::Isa;
use crate::{BackwardOptions, BuiltinCpuProvider, DispatchMode, Runtime, Tensor};

fn chain_inputs() -> Vec<f32> {
    let mut values = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        4.0,
        -4.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0123),
        f32::from_bits(0xffc0_4567),
        f32::from_bits(0x7fa0_0123),
        f32::from_bits(0xffa0_4567),
        f32::from_bits(1),
        f32::from_bits(0x007f_ffff),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        -f32::MAX,
    ];

    for exponent in 0u32..255 {
        for mantissa in [0u32, 1, 0x003f_ffff, 0x007f_ffff] {
            values.push(f32::from_bits(exponent << 23 | mantissa));
        }
    }

    values
}

fn old_power(base: f32) -> f32 {
    f32::from_bits(pow_lanes(F32x1::splat(base), F32x1::splat(1.5)).to_bits())
}

#[test]
fn three_halves_selected_chain_preserves_classes_range_and_offset_tails() {
    let values = chain_inputs();
    for (base, bits) in [
        (-0.0, 0),
        (0.0, 0),
        (1.0, 0x3f80_0000),
        (4.0, 0x4100_0000),
        (-1.0, 0x7fc0_0000),
        (f32::NEG_INFINITY, 0x7f80_0000),
        (f32::INFINITY, 0x7f80_0000),
        (f32::from_bits(0xffa0_4567), 0x7fc0_0000),
    ] {
        assert_eq!(old_power(base).to_bits(), bits);
    }

    for (isa, suffix) in [
        (None, "scalar"),
        (Some(Isa::Sse), "sse"),
        (Some(Isa::Avx2), "avx2"),
        (Some(Isa::Avx512), "avx512"),
    ] {
        if isa.is_some_and(|isa| !isa.host_available()) {
            continue;
        }

        let runtime = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .dispatch_mode(DispatchMode::force(
                format!("pow_scalar_cpu_{suffix}"),
                "1.0.0",
            ))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            for length in [
                0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025,
            ] {
                for unit in [false, true] {
                    let mut backing = vec![99.0];
                    backing.extend((0..length).map(|index| {
                        if unit {
                            1.0
                        } else {
                            values[index % values.len()]
                        }
                    }));

                    let expected: Vec<_> = backing[1..]
                        .iter()
                        .map(|base| old_power(*base).to_bits())
                        .collect();

                    let input = Tensor::from_slice(&backing)
                        .unwrap()
                        .slice(0, crate::SliceRange::new(1, length + 1))
                        .unwrap();

                    let actual: Vec<_> = input
                        .pow_scalar(1.5)
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect();

                    assert_eq!(actual, expected, "{suffix}/{length}/{unit}");
                }
            }
        });
    }
}

#[test]
fn scalar_two_point_five_vjp_adopts_accurate_wide_factor() {
    let values = chain_inputs();
    let seeds: Vec<_> = (0..values.len())
        .map(|index| {
            [
                0.0,
                -0.0,
                1.0,
                -1.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
                2.0,
            ][index % 8]
        })
        .collect();
    let expected: Vec<_> = values
        .iter()
        .zip(&seeds)
        .map(|(&base, &seed)| two_point_five_reference(base, seed))
        .collect();

    // Historical diagnostics retain the removed Float power/factor association.
    let historical: Vec<_> = values
        .iter()
        .zip(&seeds)
        .map(|(&base, &seed)| (seed * (old_power(base) * 2.5)).to_bits())
        .collect();

    for (isa, suffix) in [
        (None, "scalar"),
        (Some(Isa::Sse), "sse"),
        (Some(Isa::Avx2), "avx2"),
        (Some(Isa::Avx512), "avx512"),
    ] {
        if isa.is_some_and(|isa| !isa.host_available()) {
            continue;
        }

        let runtime = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .dispatch_mode(DispatchMode::force(
                format!("pow_scalar_cpu_{suffix}"),
                "1.0.0",
            ))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let input = Tensor::from_slice(&values)
                .unwrap()
                .requires_grad(true)
                .unwrap();

            input
                .pow_scalar(2.5)
                .unwrap()
                .backward_with(BackwardOptions {
                    seed: Some(Tensor::from_slice(&seeds).unwrap()),
                    ..Default::default()
                })
                .unwrap();

            let actual: Vec<_> = input
                .grad()
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();

            for (&actual, &expected) in actual.iter().zip(&expected) {
                let candidate = f32::from_bits(actual);
                let passed = if candidate == 0.0
                    || expected == 0.0
                    || !candidate.is_finite()
                    || !expected.is_finite()
                {
                    candidate.to_bits() == expected.to_bits()
                } else {
                    candidate.to_bits().abs_diff(expected.to_bits()) <= 2
                };

                assert!(
                    passed,
                    "{suffix}/scalar VJP got={actual:08x} reference={:08x}",
                    expected.to_bits()
                );
            }

            writeln!(
                std::io::stderr(),
                "historical scalar2.5 Float-chain differences {suffix}: {}",
                actual
                    .iter()
                    .zip(&historical)
                    .filter(|(new, old)| new != old)
                    .count()
            )
            .unwrap();
        });
    }
}

// Independent F64 square-root estimate, not the production logarithm/Padé path.
// Literal dyadic class certificates live in scalar_tangent_tests; this sweep
// does not claim a universal midpoint certificate.
fn two_point_five_reference(base: f32, seed: f32) -> f32 {
    let factor = if base.is_nan() || (base < 0.0 && base.is_finite()) {
        f64::NAN
    } else {
        let base = f64::from(base.abs());
        (2.5 * base) * base.sqrt()
    };
    let rounded = factor as f32;
    let value = if rounded.is_infinite() || !seed.is_finite() {
        rounded * seed
    } else {
        (factor * f64::from(seed)) as f32
    };

    if value.is_nan() {
        f32::from_bits(0x7fc0_0000)
    } else {
        value
    }
}
