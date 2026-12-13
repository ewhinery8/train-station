use super::silu_lanes;
use crate::dtype::{Bf16, F16, Half};
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::ops::shared::math::act_half::{sigmoid_half_lanes, sigmoid_vjp_half, silu_half_lanes};
use crate::ops::shared::math::exp::exp_lanes;
use crate::ops::shared::math::gelu::gelu_erf_lanes;

#[test]
fn tiny_activation_midpoints_round_toward_positive_infinity() {
    for magnitude in [1u32, 2, 3, 4, 7, 0x007f_ffff, 0x0080_0001, 0x00ff_ffff] {
        let positive = F32x1::splat(f32::from_bits(magnitude));
        let negative = positive.neg();
        let positive_half = magnitude.div_ceil(2);
        let negative_half = 0x8000_0000 | (magnitude / 2);
        assert_eq!(silu_lanes(positive).to_bits(), positive_half);
        assert_eq!(silu_lanes(negative).to_bits(), negative_half);
        assert_eq!(gelu_erf_lanes(positive).to_bits(), positive_half);
        assert_eq!(
            gelu_erf_lanes(negative).to_bits(),
            if magnitude == 1 { 0 } else { negative_half },
        );
    }

    assert_eq!(
        silu_lanes(F32x1::splat(-0.0)).to_bits(),
        (-0.0f32).to_bits()
    );
    assert_eq!(gelu_erf_lanes(F32x1::splat(-0.0)).to_bits(), 0);
}

fn assert_half_activation_bits_preserved<H: Half>(values: impl Iterator<Item = H>) {
    let mut mismatches = [0usize; 3];
    let mut examples = Vec::new();

    for value in values {
        let value = value.widen();
        if value.is_nan() {
            continue;
        }

        let input = F32x1::splat(value);
        let one = F32x1::splat(1.0);
        let positive_denominator = one.add(exp_lanes(input.neg()));
        let exponential = exp_lanes(input);
        let negative_denominator = one.add(exponential);
        let old_sigmoid = F32x1::select(
            input.cmplt(F32x1::splat(0.0)),
            exponential.div(negative_denominator),
            one.div(positive_denominator),
        );
        let old_silu = F32x1::select(
            input.cmplt(F32x1::splat(0.0)),
            input.mul(exponential).div(negative_denominator),
            input.div(positive_denominator),
        );

        let mut compare = |index, actual: f32, expected: f32| {
            let actual = H::narrow(actual).widen().to_bits();
            let expected = H::narrow(expected).widen().to_bits();
            if actual != expected {
                mismatches[index] += 1;
                if examples.len() < 8 {
                    examples.push((index, value.to_bits(), actual, expected));
                }
            }
        };

        compare(
            0,
            f32::from_bits(sigmoid_half_lanes(input).to_bits()),
            f32::from_bits(old_sigmoid.to_bits()),
        );
        compare(
            1,
            f32::from_bits(silu_half_lanes(input).to_bits()),
            f32::from_bits(old_silu.to_bits()),
        );

        let saved = H::narrow(f32::from_bits(old_sigmoid.to_bits())).widen();
        for seed in [1.5, -0.0, f32::INFINITY, f32::NAN, -2.0, 3e38] {
            let seed = H::narrow(seed).widen();
            let expected = if H::ROUNDS_EACH_OPERATION {
                let complement = H::narrow(1.0 - saved).widen();
                H::narrow(seed * complement).widen() * saved
            } else {
                seed * (1.0 - saved) * saved
            };

            compare(
                2,
                f32::from_bits(sigmoid_vjp_half::<H, F32x1>(F32x1::splat(seed), input).to_bits()),
                expected,
            );
        }
    }

    assert_eq!(
        mismatches,
        [0; 3],
        "{} {examples:x?}",
        std::any::type_name::<H>()
    );
}

#[test]
fn half_activation_bits_preserve_f16() {
    assert_half_activation_bits_preserved((0..=u16::MAX).map(F16::from_bits));
}

#[test]
fn half_activation_bits_preserve_bf16() {
    assert_half_activation_bits_preserved((0..=u16::MAX).map(Bf16::from_bits));
}
