//! Signed zeros, NaN, infinities, subnormals, overflow and ties in the seed, for every
//! differentiable target and every cast mode (a mode never changes a float-target gradient).
use train_station::{
    BF16_DTYPE, Bf16, C64, C64_DTYPE, C128, C128_DTYPE, CastMode, CastOptions, Dtype, F16,
    F16_DTYPE, F32_DTYPE, F64_DTYPE, Tensor,
};

use super::half::{BFLOAT16, BINARY16, Format};
use super::{MODES, assert_gradient, gradient, leaf, seeded};

/// Gradient of `leaf.cast_with(dtype, mode)` seeded with `seed` (one lane per element).
fn cast_back(dtype: &Dtype, mode: CastMode, seed: Tensor) -> Vec<u32> {
    let lanes = seed.shape()[0];
    let base = leaf(&vec![1.0; lanes], &[lanes]);
    seeded(&base.cast_with(dtype, CastOptions { mode }).unwrap(), seed);
    gradient(&base)
}

#[test]
fn oracle_matches_known_half_fixtures() {
    assert_eq!(BINARY16.decode(0x3c00), 1.0);
    assert_eq!(BINARY16.decode(0x7bff), 65504.0);
    assert_eq!(BINARY16.decode(0x0001), 2f32.powi(-24));
    assert_eq!(BINARY16.decode(0xfc00), f32::NEG_INFINITY);
    assert_eq!(BFLOAT16.decode(0x3f80), 1.0);
    assert_eq!(BFLOAT16.decode(0x7f7f), f32::from_bits(0x7f7f_0000));
    assert_eq!(BINARY16.encode_exact(-0.25), 0xb400);
    assert_eq!(BFLOAT16.encode_exact(1.5), 0x3fc0);
    assert_eq!(BINARY16.round(65519.0), 65504.0);
    assert_eq!(BINARY16.round(65520.0), f32::INFINITY);
    assert_eq!(BINARY16.round(1.0 + 2f32.powi(-11)), 1.0);
    assert_eq!(
        BINARY16.round(1.0 + 3.0 * 2f32.powi(-11)),
        1.0 + 2f32.powi(-9)
    );
    assert_eq!(BINARY16.round(2f32.powi(-25)).to_bits(), 0);
    assert_eq!(BINARY16.round(-1.5 * 2f32.powi(-25)), -2f32.powi(-24));
    assert_eq!(BFLOAT16.round(f32::MAX), f32::INFINITY);
    assert_eq!(BFLOAT16.round(1.0 + 2f32.powi(-8)), 1.0);
}

pub(super) fn half_seed_patterns(format: Format) -> Vec<u16> {
    let one = format.encode_exact(1.0);
    let largest = if format.decode(0x7bff) == 65504.0 {
        0x7bff
    } else {
        0x7f7f
    };
    let infinity = if largest == 0x7bff { 0x7c00 } else { 0x7f80 };

    vec![
        0,
        0x8000,
        one,
        one | 0x8000,
        1,
        0x8001,
        largest,
        largest | 0x8000,
        infinity,
        infinity | 0x8000,
        infinity | 0x0001,
        infinity | 0x8000 | 0x0040,
        format.encode_exact(0.5) | 0x8000,
    ]
}

#[test]
fn a_half_seed_widens_exactly_in_every_mode() {
    for (dtype, format) in [(&F16_DTYPE, BINARY16), (&BF16_DTYPE, BFLOAT16)] {
        let patterns = half_seed_patterns(format);
        let expected: Vec<f32> = patterns.iter().map(|&bits| format.decode(bits)).collect();

        for mode in MODES {
            let seed = if dtype.identity() == F16_DTYPE.identity() {
                Tensor::from_slice(
                    &patterns
                        .iter()
                        .map(|&bits| F16::from_bits(bits))
                        .collect::<Vec<_>>(),
                )
            } else {
                Tensor::from_slice(
                    &patterns
                        .iter()
                        .map(|&bits| Bf16::from_bits(bits))
                        .collect::<Vec<_>>(),
                )
            };

            let actual = cast_back(dtype, mode, seed.unwrap());
            assert_gradient(
                &actual,
                &expected,
                &format!("{} {mode:?}", dtype.identity().name),
            );
        }
    }
}

#[test]
fn an_f64_seed_rounds_to_nearest_even_f32_and_overflows_to_infinity() {
    let halfway = f64::from(f32::MAX) + 2f64.powi(103);
    let seeds = [
        0.0,
        -0.0,
        1.0 + 2f64.powi(-24),
        1.0 + 3.0 * 2f64.powi(-24),
        -(1.0 + 2f64.powi(-24)),
        1e300,
        -1e300,
        halfway,
        halfway.next_down(),
        f64::from(f32::MIN_POSITIVE) * 0.5,
        1e-300,
        -1e-300,
        f64::from_bits(1),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        -f64::NAN,
    ];

    // Rust's own correctly rounded narrowing is the independent oracle.
    let expected: Vec<f32> = seeds.iter().map(|&seed| seed as f32).collect();
    assert_eq!(expected[7], f32::INFINITY);
    assert_eq!(expected[8], f32::MAX);
    assert_eq!(expected[2], 1.0);
    assert_eq!(expected[3], 1.0 + 2f32.powi(-22));

    for mode in MODES {
        let seed = Tensor::from_slice(&seeds).unwrap();
        let actual = cast_back(&F64_DTYPE, mode, seed);
        assert_gradient(&actual, &expected, &format!("f64 {mode:?}"));
    }
}

#[test]
fn a_complex_seed_keeps_its_real_part_whatever_its_imaginary_part() {
    let components = [
        0.0f32,
        -0.0,
        1.5,
        -2.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(1),
        f32::MAX,
    ];

    let pairs: Vec<(f32, f32)> = components
        .iter()
        .flat_map(|&re| components.iter().map(move |&im| (re, im)))
        .collect();
    let expected: Vec<f32> = pairs.iter().map(|&(re, _)| re).collect();

    for mode in MODES {
        let single: Vec<C64> = pairs.iter().map(|&(re, im)| C64::new(re, im)).collect();
        let actual = cast_back(&C64_DTYPE, mode, Tensor::from_slice(&single).unwrap());
        assert_gradient(&actual, &expected, &format!("c64 {mode:?}"));
        // A C128 component rounds to F32 as an F64 seed does: the pairs reuse F32-exact values.
        let double: Vec<C128> = pairs
            .iter()
            .map(|&(re, im)| C128::new(f64::from(re), f64::from(im)))
            .collect();
        let actual = cast_back(&C128_DTYPE, mode, Tensor::from_slice(&double).unwrap());
        assert_gradient(&actual, &expected, &format!("c128 {mode:?}"));
    }

    let wide = [
        1e300,
        -1e300,
        1.0 + 2f64.powi(-24),
        f64::from(f32::MAX) + 2f64.powi(103),
        -0.0,
    ];
    let double: Vec<C128> = wide.iter().map(|&re| C128::new(re, f64::NAN)).collect();
    let expected: Vec<f32> = wide.iter().map(|&re| re as f32).collect();

    let actual = cast_back(
        &C128_DTYPE,
        CastMode::Exact,
        Tensor::from_slice(&double).unwrap(),
    );
    assert_gradient(&actual, &expected, "c128 rounded real part");
}

#[test]
fn a_narrowing_round_trip_rounds_the_f32_seed_to_the_half_format() {
    let seeds: Vec<f32> = [
        0x7fc1_2345u32,
        0xff81_2345,
        0x7f80_0000,
        0xff80_0000,
        0,
        0x8000_0000,
        1,
        0x3f80_0001,
        0xc049_0fdb,
        0x7f7f_ffff,
        0xff7f_ffff,
    ]
    .map(f32::from_bits)
    .into_iter()
    .chain([
        1.0 + 2f32.powi(-11),
        1.0 + 3.0 * 2f32.powi(-11),
        1.0 + 2f32.powi(-8),
        1.0 + 3.0 * 2f32.powi(-8),
        65504.0,
        65519.0,
        65520.0,
        -65520.0,
        2f32.powi(-24),
        2f32.powi(-25),
        1.5 * 2f32.powi(-25),
        -2f32.powi(-26),
        6.0e-5,
        3.0e38,
    ])
    .collect();

    for (dtype, format) in [(&F16_DTYPE, BINARY16), (&BF16_DTYPE, BFLOAT16)] {
        let expected: Vec<f32> = seeds.iter().map(|&seed| format.round(seed)).collect();

        for mode in MODES {
            let base = leaf(&vec![1.0; seeds.len()], &[seeds.len()]);
            let output = base
                .cast_with(dtype, CastOptions { mode })
                .unwrap()
                .cast(&F32_DTYPE)
                .unwrap();
            seeded(&output, Tensor::from_slice(&seeds).unwrap());
            let name = dtype.identity().name;
            assert_gradient(&gradient(&base), &expected, &format!("{name} {mode:?}"));
        }
    }
}
