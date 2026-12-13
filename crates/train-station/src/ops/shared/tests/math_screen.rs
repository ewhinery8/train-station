//! Scalar re-check of the step-89 lane bodies. Not the 2^32 gate.

#![allow(clippy::too_many_arguments)]

use super::super::lanes::{F32x1, Lanes};
use crate::ops::shared::math::asin::{acos_lanes, asin_lanes};
use crate::ops::shared::math::atan::{atan_lanes, atan2_lanes};
use crate::ops::shared::math::erf::{erf_lanes, erfc_lanes};
use crate::ops::shared::math::hyper::{
    acosh_lanes, asinh_lanes, atanh_lanes, cosh_lanes, sinh_lanes, tanh_lanes,
};

fn scalar(body: fn(F32x1) -> F32x1, input: f32) -> f32 {
    let mut output = 0.0;
    // SAFETY: `output` is one exclusive f32 slot.
    unsafe { body(F32x1::splat(input)).store(&mut output) };
    output
}

fn scalar2(body: fn(F32x1, F32x1) -> F32x1, y: f32, x: f32) -> f32 {
    let mut output = 0.0;
    // SAFETY: `output` is one exclusive f32 slot.
    unsafe { body(F32x1::splat(y), F32x1::splat(x)).store(&mut output) };
    output
}

fn ulp_distance(left: f32, right: f32) -> Option<u32> {
    if left.is_nan() && right.is_nan() {
        return Some(0);
    }
    if left.to_bits() == right.to_bits() {
        return Some(0);
    }
    if left.is_nan() || right.is_nan() || left.is_infinite() != right.is_infinite() {
        return None;
    }

    let sign_magnitude = |bits: i32| {
        if bits < 0 {
            0x8000_0000u32.wrapping_sub(bits as u32)
        } else {
            bits as u32
        }
    };
    Some(sign_magnitude(left.to_bits() as i32).abs_diff(sign_magnitude(right.to_bits() as i32)))
}

fn expect(name: &str, input: f32, got: f32, reference: f32) {
    match ulp_distance(got, reference) {
        Some(distance) if distance <= 1 => {}
        other => panic!(
            "{name}({input:e}) bits {:08x} vs {:08x} ({other:?} ULP)",
            got.to_bits(),
            reference.to_bits()
        ),
    }
}

fn libm_erf(x: f64) -> f64 {
    // SAFETY: glibc `erf` is the f64 oracle for this screen, not a vector path.
    unsafe extern "C" {
        fn erf(x: f64) -> f64;
        fn erfc(x: f64) -> f64;
    }
    let _ = erfc;
    // SAFETY: `x` is a finite f64 sample owned by this test.
    unsafe { erf(x) }
}

fn libm_erfc(x: f64) -> f64 {
    // SAFETY: glibc `erfc` is the f64 oracle for this screen, not a vector path.
    unsafe extern "C" {
        fn erfc(x: f64) -> f64;
    }
    // SAFETY: `x` is a finite f64 sample owned by this test.
    unsafe { erfc(x) }
}

#[test]
fn inverse_hyperbolic_erf_samples_stay_within_one_ulp() {
    let mut state = 0x89ab_cdefu32;
    let mut inputs = vec![
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.0,
        -1.0,
        2.0,
        -2.0,
        0.9,
        -0.9,
        1.0e-8,
        10.0,
        20.0,
        40.0,
        80.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
    ];

    for _ in 0..4_000 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let bits = state & 0x7fff_ffff;
        if (bits >> 23) == 0xff {
            continue;
        }
        inputs.push(f32::from_bits(bits));
        inputs.push(f32::from_bits(bits | 0x8000_0000));
    }

    for input in inputs {
        let wide = f64::from(input);
        expect("atan", input, scalar(atan_lanes, input), wide.atan() as f32);
        expect("sinh", input, scalar(sinh_lanes, input), wide.sinh() as f32);
        expect("cosh", input, scalar(cosh_lanes, input), wide.cosh() as f32);
        expect("tanh", input, scalar(tanh_lanes, input), wide.tanh() as f32);
        expect(
            "asinh",
            input,
            scalar(asinh_lanes, input),
            wide.asinh() as f32,
        );
        expect(
            "erf",
            input,
            scalar(erf_lanes, input),
            libm_erf(wide) as f32,
        );
        expect(
            "erfc",
            input,
            scalar(erfc_lanes, input),
            libm_erfc(wide) as f32,
        );

        if input.abs() <= 1.0 {
            expect("asin", input, scalar(asin_lanes, input), wide.asin() as f32);
            expect("acos", input, scalar(acos_lanes, input), wide.acos() as f32);
        }
        if input >= 1.0 {
            expect(
                "acosh",
                input,
                scalar(acosh_lanes, input),
                wide.acosh() as f32,
            );
        }
        if input.abs() < 1.0 {
            expect(
                "atanh",
                input,
                scalar(atanh_lanes, input),
                wide.atanh() as f32,
            );
        }
    }
}

#[test]
fn atan2_samples_stay_within_one_ulp() {
    let mut state = 0x0f1e_2d3cu32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f32::from_bits(state)
    };

    let mut pairs = vec![
        (0.0, 1.0),
        (-0.0, 1.0),
        (0.0, -1.0),
        (1.0, 0.0),
        (-1.0, 0.0),
        (1.0, 1.0),
        (1.0, -1.0),
        (-1.0, 1.0),
        (-1.0, -1.0),
        (f32::INFINITY, 1.0),
        (1.0, f32::INFINITY),
        (f32::INFINITY, f32::INFINITY),
        (f32::NEG_INFINITY, f32::INFINITY),
        (f32::NAN, 1.0),
        (1.0, f32::NAN),
    ];

    for _ in 0..4_000 {
        pairs.push((next(), next()));
    }

    for (y, x) in pairs {
        let got = scalar2(atan2_lanes, y, x);
        let reference = f64::atan2(f64::from(y), f64::from(x)) as f32;
        expect("atan2", y, got, reference);
    }
}
