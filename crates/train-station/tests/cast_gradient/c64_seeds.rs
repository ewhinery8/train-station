//! How a cotangent is rounded on its way back to a C64 source, and the round trips. An F32
//! cotangent returns its value as the real part, an F64 cotangent rounds once to F32 (an
//! overflow becomes infinity), a half cotangent widens exactly, and a C128 cotangent rounds each
//! component to F32 keeping the sign and top payload bits of a NaN. A real cotangent always
//! returns an imaginary part of +0, whatever the real part is. The mode never changes any of it.
use train_station::{
    BF16_DTYPE, Bf16, C64, C64_DTYPE, C128, C128_DTYPE, CastOptions, F16, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, Tensor,
};

use super::MODES;
use super::c64_source::{
    Expected, assert_gradient, cast_back, components, gradient, leaf, narrow, seeded,
};
use super::half::{BFLOAT16, BINARY16};

/// F32 values with ties, overflow, underflow, subnormals, signed zeros and nonfinites around
/// both half formats, then every 16-bit high pattern extended by five low halves, so every F32
/// exponent and every rounding neighbourhood is probed.
pub(super) fn f32_probes() -> Vec<f32> {
    let mut probes = vec![
        0.0,
        -0.0,
        1.0 + 2f32.powi(-11),
        1.0 + 3.0 * 2f32.powi(-11),
        1.0 + 2f32.powi(-8),
        65504.0,
        65519.99,
        65520.0,
        -65520.0,
        2f32.powi(-25),
        1.5 * 2f32.powi(-24),
        f32::from_bits(0x7f7f_8000),
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0xffc1_2345),
        f32::from_bits(0x7f80_0001),
    ];

    for high in 0..=u16::MAX {
        for low in [0u32, 0x7fff, 0x8000, 0x8001, 0xffff] {
            probes.push(f32::from_bits(u32::from(high) << 16 | low));
        }
    }

    probes
}

/// An F32 cotangent returns its value as the real part with an imaginary +0, in every mode.
#[test]
fn an_f32_seed_returns_its_value_with_a_positive_zero_imaginary_part() {
    let seeds = f32_probes();
    let expected: Vec<[f32; 2]> = seeds.iter().map(|&seed| [seed, 0.0]).collect();

    for mode in MODES {
        let actual = cast_back(&F32_DTYPE, mode, Tensor::from_slice(&seeds).unwrap());
        assert_gradient(
            &actual,
            Expected::any_nan(&expected),
            &format!("f32 {mode:?}"),
        );
    }
}

/// An F64 cotangent rounds to F32 once. Values an intermediate rounding or a truncation would
/// move separate the single rounding: `1 + 2^-24 + 2^-40` (up, not a tie to 1), the halfway
/// point to infinity `2^128 - 2^103` and the values just below it, and `2^-149 + 2^-150`
/// (a tie to the even `2^-148`).
#[test]
fn an_f64_seed_rounds_once_to_f32_and_overflows_to_infinity() {
    let overflow = 2f64.powi(128) - 2f64.powi(103);
    let mut seeds = vec![
        1.0 + 2f64.powi(-24),
        1.0 + 2f64.powi(-24) + 2f64.powi(-40),
        -(1.0 + 2f64.powi(-24) + 2f64.powi(-40)),
        1.0 + 3.0 * 2f64.powi(-24),
        overflow - 2f64.powi(80),
        -(overflow - 2f64.powi(80)),
        overflow,
        overflow + 2f64.powi(80),
        -overflow,
        2f64.powi(-150),
        2f64.powi(-150) + 2f64.powi(-200),
        -(2f64.powi(-150) + 2f64.powi(-200)),
        2f64.powi(-149) + 2f64.powi(-150),
        1e300,
        -1e300,
        1e39,
        1e-300,
        1e-50,
        f64::MAX,
        f64::from_bits(1),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        0.0,
        -0.0,
    ];

    seeds.extend(f32_probes().iter().map(|&seed| f64::from(seed)));
    let expected: Vec<[f32; 2]> = seeds.iter().map(|&seed| [narrow(seed), 0.0]).collect();

    for mode in MODES {
        let actual = cast_back(&F64_DTYPE, mode, Tensor::from_slice(&seeds).unwrap());
        assert_gradient(
            &actual,
            Expected::any_nan(&expected),
            &format!("f64 {mode:?}"),
        );
    }
}

/// Every F16 and every BF16 pattern as a cotangent widens exactly (signed zeros and infinities
/// included) with an imaginary +0.
#[test]
fn every_half_seed_pattern_widens_exactly_with_a_positive_zero_imaginary_part() {
    let patterns: Vec<u16> = (0..=u16::MAX).collect();
    let halves: Vec<F16> = patterns.iter().map(|&bits| F16::from_bits(bits)).collect();
    let brains: Vec<Bf16> = patterns.iter().map(|&bits| Bf16::from_bits(bits)).collect();
    let expected_f16: Vec<[f32; 2]> = patterns
        .iter()
        .map(|&bits| [BINARY16.decode(bits), 0.0])
        .collect();
    let expected_bf16: Vec<[f32; 2]> = patterns
        .iter()
        .map(|&bits| [BFLOAT16.decode(bits), 0.0])
        .collect();

    for mode in MODES {
        let actual = cast_back(&F16_DTYPE, mode, Tensor::from_slice(&halves).unwrap());
        assert_gradient(
            &actual,
            Expected::any_nan(&expected_f16),
            &format!("f16 {mode:?}"),
        );
        let actual = cast_back(&BF16_DTYPE, mode, Tensor::from_slice(&brains).unwrap());
        assert_gradient(
            &actual,
            Expected::any_nan(&expected_bf16),
            &format!("bf16 {mode:?}"),
        );
    }
}

/// The components a C128 cotangent is built from: signed zeros, subnormals, ties, values that
/// overflow F32 on the way back, both infinities and NaNs with signs and payloads.
fn c128_components() -> Vec<f64> {
    let overflow = 2f64.powi(128) - 2f64.powi(103);
    vec![
        0.0,
        -0.0,
        1.5,
        -2.5,
        1.0 + 2f64.powi(-24) + 2f64.powi(-40),
        2f64.powi(-149),
        2f64.powi(-150),
        2f64.powi(-150) + 2f64.powi(-200),
        f64::from(f32::MAX),
        overflow - 2f64.powi(80),
        overflow,
        1e300,
        -1e300,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::from_bits(0xfff1_2345_6789_abcd),
        f64::from_bits(0x7ff0_0000_2000_0000),
    ]
}

/// Every pair of the components above as a C128 cotangent: each component rounds to F32 on its
/// own (the imaginary part is kept, its signed zero and NaN payload included, never zeroed).
#[test]
fn a_c128_seed_rounds_each_component_to_f32_and_keeps_the_imaginary_part() {
    let parts = c128_components();
    let pairs: Vec<(f64, f64)> = parts
        .iter()
        .flat_map(|&re| parts.iter().map(move |&im| (re, im)))
        .collect();
    let expected: Vec<[f32; 2]> = pairs
        .iter()
        .map(|&(re, im)| [narrow(re), narrow(im)])
        .collect();
    let seed: Vec<C128> = pairs.iter().map(|&(re, im)| C128::new(re, im)).collect();

    for mode in MODES {
        let actual = cast_back(&C128_DTYPE, mode, Tensor::from_slice(&seed).unwrap());
        assert_gradient(
            &actual,
            Expected::nan_payload(&expected),
            &format!("c128 {mode:?}"),
        );
    }
}

/// The F32 components every round trip starts from.
pub(super) fn c64_pairs() -> Vec<C64> {
    let parts = [
        0.0f32,
        -0.0,
        1.5,
        -2.0,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        1.0 + 2f32.powi(-11),
        65504.0,
        65520.0,
        2f32.powi(-25),
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0xffc1_2345),
    ];
    parts
        .iter()
        .flat_map(|&re| parts.iter().map(move |&im| C64::new(re, im)))
        .collect()
}

/// `C64 -> through -> C64` with a C64 seed: C128 returns value and seed bit for bit (payload
/// kept); a real dtype keeps only the real part, rounded to it, with an imaginary +0 both
/// forward and back.
#[test]
fn a_round_trip_through_every_float_target_returns_the_expected_value_and_seed() {
    let pairs = c64_pairs();
    let round_to = |through: &str, value: f32| match through {
        "f16" => BINARY16.round(value),
        "bf16" => BFLOAT16.round(value),
        _ => value,
    };
    let kept: Vec<[f32; 2]> = pairs.iter().map(|pair| [pair.re, pair.im]).collect();

    for through in [&C128_DTYPE, &F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        let name = through.identity().name;
        let real_only: Vec<[f32; 2]> = pairs
            .iter()
            .map(|pair| [round_to(name, pair.re), 0.0])
            .collect();

        let expected = if through.identity() == C128_DTYPE.identity() {
            Expected::nan_payload(&kept)
        } else {
            Expected::any_nan(&real_only)
        };

        for mode in MODES {
            let context = format!("{name} {mode:?}");
            let base = leaf(&pairs, &[pairs.len()]);
            let output = base
                .cast_with(through, CastOptions { mode })
                .unwrap()
                .cast_with(&C64_DTYPE, CastOptions { mode })
                .unwrap();

            assert_gradient(&components(&output), expected, &format!("{context} value"));

            seeded(&output, Tensor::from_slice(&pairs).unwrap());
            assert_gradient(&gradient(&base), expected, &format!("{context} seed"));
        }
    }
}

/// A C64 round trip through itself is the source: the same dtype records no cast.
#[test]
fn casting_to_the_source_dtype_passes_the_cotangent_through_unchanged() {
    let pairs = c64_pairs();
    for mode in MODES {
        let base = leaf(&pairs, &[pairs.len()]);
        let output = base.cast_with(&C64_DTYPE, CastOptions { mode }).unwrap();
        seeded(&output, Tensor::from_slice(&pairs).unwrap());
        let want: Vec<[f32; 2]> = pairs.iter().map(|pair| [pair.re, pair.im]).collect();
        assert_gradient(
            &gradient(&base),
            Expected::nan_payload(&want),
            &format!("{mode:?}"),
        );
    }
}
