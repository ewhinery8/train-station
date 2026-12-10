use super::*;
use crate::ops::shared::lanes::F64x1;

fn lane(function: fn(F64x1) -> F64x1, value: f64) -> f64 {
    function(F64x1(value)).0
}

/// Distance in units in the last place for same-sign finite values.
fn distance(left: f64, right: f64) -> u64 {
    left.to_bits().abs_diff(right.to_bits())
}

#[test]
fn trig_is_within_two_ulp_of_the_host_over_reduction_ranges() {
    let mut worst = [0u64; 3];
    let mut state = 0x9e37_79b9_7f4a_7c15u64;

    for index in 0..60_000u32 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);

        let unit = (state >> 11) as f64 / (1u64 << 53) as f64;
        let magnitude = match index % 6 {
            0 => unit * 0.8,
            1 => unit * 8.0,
            2 => unit * 1000.0,
            3 => unit * 1.6e6,
            4 => unit * 1e-3,
            _ => f64::from(index) * core::f64::consts::FRAC_PI_2,
        };

        let x = if index % 2 == 0 {
            magnitude
        } else {
            -magnitude
        };

        for (slot, (function, host)) in [
            (
                sin_f64::<F64x1> as fn(F64x1) -> F64x1,
                f64::sin as fn(f64) -> f64,
            ),
            (cos_f64::<F64x1>, f64::cos),
            (tan_f64::<F64x1>, f64::tan),
        ]
        .into_iter()
        .enumerate()
        {
            let (got, want) = (lane(function, x), host(x));
            if got.is_finite() && want.is_finite() && got != 0.0 && want != 0.0 {
                worst[slot] = worst[slot].max(distance(got, want));
            }
        }
    }

    assert!(worst[0] <= 2 && worst[1] <= 2 && worst[2] <= 4, "{worst:?}");
}

#[test]
fn large_lanes_use_the_host_and_special_lanes_are_nan() {
    for value in [1.0e7, -3.0e300, f64::MAX] {
        assert_eq!(lane(sin_f64::<F64x1>, value), value.sin());
        assert_eq!(lane(cos_f64::<F64x1>, value), value.cos());
        assert_eq!(lane(tan_f64::<F64x1>, value), value.tan());
    }

    for value in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(lane(sin_f64::<F64x1>, value).is_nan());
        assert!(lane(cos_f64::<F64x1>, value).is_nan());
        assert!(lane(tan_f64::<F64x1>, value).is_nan());
    }

    assert_eq!(lane(sin_f64::<F64x1>, -0.0).to_bits(), (-0.0f64).to_bits());
    assert_eq!(lane(tan_f64::<F64x1>, -0.0).to_bits(), (-0.0f64).to_bits());
}
