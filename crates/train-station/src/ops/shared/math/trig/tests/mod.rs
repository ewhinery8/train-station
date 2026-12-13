use super::tan_lanes;
use crate::ops::shared::lanes::{F32x1, Lanes};

fn tan_scalar(input: f32) -> f32 {
    let mut output = 0.0;
    // SAFETY: `output` is one exclusive f32 slot.
    unsafe { tan_lanes(F32x1::splat(input)).store(&mut output) };
    output
}

fn ulp_distance(left: f32, right: f32) -> u32 {
    let left = left.to_bits() as i32;
    let right = right.to_bits() as i32;

    let sign_magnitude = |bits: i32| {
        if bits < 0 {
            0x8000_0000u32.wrapping_sub(bits as u32)
        } else {
            bits as u32
        }
    };

    sign_magnitude(left).abs_diff(sign_magnitude(right))
}

fn check(name: &str, input: f32, got: f32, reference: f32) {
    let distance = ulp_distance(got, reference);
    assert!(
        distance <= 1,
        "{name}({input}) bits {:08x} vs {:08x} ({distance} ULP)",
        got.to_bits(),
        reference.to_bits()
    );
}

fn scalar(body: fn(F32x1) -> F32x1, input: f32) -> f32 {
    let mut output = 0.0;
    // SAFETY: `output` is one exclusive f32 slot.
    unsafe { body(F32x1::splat(input)).store(&mut output) };
    output
}

#[test]
fn trig_samples_stay_within_one_ulp() {
    let mut state = 0x1234_5678u32;
    let mut inputs = vec![
        f32::from_bits(0xcf83_28ff),
        f32::from_bits(0x4fad_b863),
        f32::from_bits(0x47cd_246f),
        f32::from_bits(0x474d_246f),
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        1.0e-8,
        10.0,
        -100.0,
        131_072.0,
    ];

    for _ in 0..2_000 {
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
        check(
            "sin",
            input,
            scalar(super::sin_lanes, input),
            wide.sin() as f32,
        );
        check(
            "cos",
            input,
            scalar(super::cos_lanes, input),
            wide.cos() as f32,
        );
        check("tan", input, tan_scalar(input), wide.tan() as f32);
    }
}
