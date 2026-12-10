//! How a cotangent returns to a C128 source, and the round trips. Nothing rounds on the way
//! back: an F32 cotangent, an F64 cotangent and every half cotangent return their value exactly
//! as the real part, and a C64 cotangent widens each component exactly keeping the imaginary
//! part, its signed zero and a NaN's sign and payload. A real cotangent always returns an
//! imaginary part of +0, whatever the real part is. The mode never changes any of it. An F64
//! value that F32 cannot hold (a gradient narrowed through F32 would move it) is in every row.
use train_station::{
    BF16_DTYPE, Bf16, C64_DTYPE, C128, C128_DTYPE, CastOptions, F16, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, Tensor,
};

use super::MODES;
use super::c64_seeds::{c64_pairs, f32_probes};
use super::c64_source::narrow;
use super::c128_source::{
    Expected, assert_gradient, cast_back, components, gradient, leaf, seeded, widen,
};
use super::half::{BFLOAT16, BINARY16};

/// F64 values around every rounding a narrower format would apply: ties, overflow midpoints,
/// subnormals, values only F64 holds, signed zeros and nonfinites, then every F32 probe widened.
fn f64_probes() -> Vec<f64> {
    let overflow = 2f64.powi(128) - 2f64.powi(103);
    let mut probes = vec![
        1.0 + 2f64.powi(-24),
        1.0 + 2f64.powi(-24) + 2f64.powi(-40),
        -(1.0 + 2f64.powi(-24) + 2f64.powi(-40)),
        1.0 + 2f64.powi(-52),
        1.0 + 3.0 * 2f64.powi(-24),
        overflow - 2f64.powi(80),
        overflow,
        overflow + 2f64.powi(80),
        -overflow,
        2f64.powi(128),
        2f64.powi(-150),
        2f64.powi(-150) + 2f64.powi(-200),
        2f64.powi(-149) + 2f64.powi(-150),
        65520.0 + 2f64.powi(-30),
        1e300,
        -1e300,
        1e39,
        1e-300,
        1e-50,
        f64::MAX,
        f64::MIN,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::from_bits(0x800f_ffff_ffff_ffff),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        0.0,
        -0.0,
    ];

    probes.extend(f32_probes().iter().map(|&seed| f64::from(seed)));
    probes
}

/// An F32 cotangent returns its value exactly as the real part with an imaginary +0.
#[test]
fn an_f32_seed_returns_its_value_with_a_positive_zero_imaginary_part() {
    let seeds = f32_probes();
    let expected: Vec<[f64; 2]> = seeds.iter().map(|&seed| [f64::from(seed), 0.0]).collect();

    for mode in MODES {
        let actual = cast_back(&F32_DTYPE, mode, Tensor::from_slice(&seeds).unwrap());
        assert_gradient(
            &actual,
            Expected::any_nan(&expected),
            &format!("f32 {mode:?}"),
        );
    }
}

/// An F64 cotangent returns exactly: no rounding to F32, so values F32 would move (ties,
/// overflow, subnormals, `1e300`, the largest finite value) come back bit for bit.
#[test]
fn an_f64_seed_returns_its_value_exactly_with_a_positive_zero_imaginary_part() {
    let seeds = f64_probes();
    let expected: Vec<[f64; 2]> = seeds.iter().map(|&seed| [seed, 0.0]).collect();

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
    let expected_f16: Vec<[f64; 2]> = patterns
        .iter()
        .map(|&bits| [f64::from(BINARY16.decode(bits)), 0.0])
        .collect();
    let expected_bf16: Vec<[f64; 2]> = patterns
        .iter()
        .map(|&bits| [f64::from(BFLOAT16.decode(bits)), 0.0])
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

/// Every pair of F32 components (signed zeros, subnormals, ties, infinities, NaNs with signs
/// and payloads) as a C64 cotangent: each component widens exactly on its own and the imaginary
/// part is kept, its signed zero and NaN payload included, never zeroed.
#[test]
fn a_c64_seed_widens_each_component_exactly_and_keeps_the_imaginary_part() {
    let pairs = c64_pairs();
    let expected: Vec<[f64; 2]> = pairs
        .iter()
        .map(|pair| [widen(pair.re), widen(pair.im)])
        .collect();

    for mode in MODES {
        let actual = cast_back(&C64_DTYPE, mode, Tensor::from_slice(&pairs).unwrap());
        assert_gradient(
            &actual,
            Expected::nan_payload(&expected),
            &format!("c64 {mode:?}"),
        );
    }
}

/// The F64 components every round trip starts from.
fn c128_pairs() -> Vec<C128> {
    let parts = [
        0.0f64,
        -0.0,
        1.5,
        -2.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1.0 + 2f64.powi(-52),
        1.0 + 2f64.powi(-24) + 2f64.powi(-40),
        65504.0,
        65520.0 + 2f64.powi(-30),
        2f64.powi(-25),
        f64::from(f32::MAX),
        2f64.powi(128) - 2f64.powi(103),
        1e300,
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::from_bits(0xfff1_2345_6789_abcd),
        f64::from_bits(0x7ff0_0000_2000_0000),
    ];
    parts
        .iter()
        .flat_map(|&re| parts.iter().map(move |&im| C128::new(re, im)))
        .collect()
}

/// `C128 -> through -> C128` with a C128 seed: the seed and the value take the same trip, so one
/// expectation serves both. C64 narrows each component once to F32 (per-component overflow,
/// ties and NaN sign and payload) and widens it back; F32 and the halves keep the real part
/// rounded once from its F64 value with an imaginary +0; F64 keeps the real part exactly.
#[test]
fn a_round_trip_through_every_float_target_returns_the_expected_value_and_seed() {
    let pairs = c128_pairs();
    let round_to = |through: &str, value: f64| match through {
        "f16" => BINARY16.round_f64(value),
        "bf16" => BFLOAT16.round_f64(value),
        "f32" => widen(narrow(value)),
        _ => value,
    };

    let narrowed: Vec<[f64; 2]> = pairs
        .iter()
        .map(|pair| [widen(narrow(pair.re)), widen(narrow(pair.im))])
        .collect();

    for through in [&C64_DTYPE, &F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        let name = through.identity().name;
        let real_only: Vec<[f64; 2]> = pairs
            .iter()
            .map(|pair| [round_to(name, pair.re), 0.0])
            .collect();

        let expected = if through.identity() == C64_DTYPE.identity() {
            Expected::nan_payload(&narrowed)
        } else {
            Expected::any_nan(&real_only)
        };

        for mode in MODES {
            let context = format!("{name} {mode:?}");
            let base = leaf(&pairs, &[pairs.len()]);
            let output = base
                .cast_with(through, CastOptions { mode })
                .unwrap()
                .cast_with(&C128_DTYPE, CastOptions { mode })
                .unwrap();

            assert_gradient(&components(&output), expected, &format!("{context} value"));

            seeded(&output, Tensor::from_slice(&pairs).unwrap());
            assert_gradient(&gradient(&base), expected, &format!("{context} seed"));
        }
    }
}

/// A C128 round trip through itself is the source: the same dtype records no cast.
#[test]
fn casting_to_the_source_dtype_passes_the_cotangent_through_unchanged() {
    let pairs = c128_pairs();
    for mode in MODES {
        let base = leaf(&pairs, &[pairs.len()]);
        let output = base.cast_with(&C128_DTYPE, CastOptions { mode }).unwrap();
        seeded(&output, Tensor::from_slice(&pairs).unwrap());
        let want: Vec<[f64; 2]> = pairs.iter().map(|pair| [pair.re, pair.im]).collect();

        assert_gradient(
            &gradient(&base),
            Expected::nan_payload(&want),
            &format!("{mode:?}"),
        );
    }
}
