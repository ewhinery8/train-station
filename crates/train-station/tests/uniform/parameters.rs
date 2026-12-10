//! Parameter domains: refused `loc` and `scale`, the accepted F32 endpoint-sum policy, zero scale,
//! tiny and overflowing intervals, the excluded upper endpoint after rounding, and population
//! sanity for a nonunit interval.
use train_station::{ErrorKind, Tensor};

use super::{KEY, UNIT, bits, definition, interval, key, of};

const NEG_ZERO: u32 = 0x8000_0000;

#[test]
fn nonfinite_loc_and_invalid_scale_are_shape_errors_at_every_count() {
    let bad_loc = [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    let bad_scale = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -1.0,
        -f32::MIN_POSITIVE,
        -f32::from_bits(1),
        -f32::MAX,
    ];

    for count in [0, 1, 1_000] {
        for loc in bad_loc {
            for scale in [1.0, 0.0, -0.0, f32::NAN] {
                let error = Tensor::uniform(&[count], KEY, interval(loc, scale))
                    .err()
                    .unwrap();
                assert_eq!(error.kind(), ErrorKind::Shape, "{loc} {scale} {count}");
            }
        }

        for scale in bad_scale {
            for loc in [0.0, 1.0, -f32::MAX, f32::MAX] {
                let error = Tensor::uniform(&[count], KEY, interval(loc, scale))
                    .err()
                    .unwrap();
                assert_eq!(error.kind(), ErrorKind::Shape, "{loc} {scale} {count}");
            }
        }
    }
}

#[test]
fn endpoint_sum_overflow_is_judged_in_f32_and_the_accepted_policy_is_pinned() {
    // Accepted policy: `loc + scale` is added in F32 and must be finite.
    for (loc, scale) in [
        (f32::MAX, f32::MAX),
        (f32::MAX, f32::MAX / 2.0),
        (f32::MAX / 2.0, f32::MAX),
        (f32::MAX, 3.0e38),
    ] {
        let error = Tensor::uniform(&[3], KEY, interval(loc, scale))
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::Shape, "{loc} {scale}");
    }

    // Sums that stay finite are accepted, including an F32 sum that rounds back to `MAX`: a
    // wider-than-F32 reference would refuse `MAX + 1`; this workspace does not.
    for (loc, scale) in [
        (f32::MAX, 1.0),
        (f32::MAX, 0.0),
        (-f32::MAX, f32::MAX),
        (-f32::MAX, 1.0),
        (f32::MAX / 2.0, f32::MAX / 2.0),
    ] {
        let dist = interval(loc, scale);
        assert_eq!(
            bits(&[257], KEY, dist),
            of(&definition(KEY, dist, 257)),
            "{loc} {scale}"
        );
    }
}

#[test]
fn zero_scale_publishes_loc_bit_for_bit_including_the_sign_of_zero() {
    for loc in [
        0.0f32,
        -0.0,
        1.5,
        -3.25,
        f32::MAX,
        -f32::MAX,
        f32::from_bits(1),
    ] {
        for scale in [0.0f32, -0.0] {
            for count in [1, 7, 66_049] {
                assert!(
                    bits(&[count], KEY, interval(loc, scale))
                        .iter()
                        .all(|&lane| lane == loc.to_bits()),
                    "{loc} {scale} {count}"
                );
            }
        }
    }

    assert_eq!(bits(&[2], KEY, interval(-0.0, 0.0)), vec![NEG_ZERO; 2]);
    assert_eq!(bits(&[2], KEY, interval(0.0, -0.0)), vec![0; 2]);

    // Zero scale does not excuse a refused `loc`.
    for loc in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let error = Tensor::uniform(&[3], KEY, interval(loc, 0.0))
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::Shape);
    }
}

#[test]
fn intervals_narrower_than_the_spacing_never_publish_the_excluded_endpoint() {
    // The F32 spacing at `loc` is at least the width, so a rounded sum either stays at `loc` or
    // reaches `loc + scale`; the excluded endpoint is repaired, never published.
    let subnormal = f32::from_bits(1);

    for dist in [
        interval(0.0, subnormal),
        interval(-0.0, subnormal),
        interval(subnormal, subnormal),
        interval(-subnormal, subnormal),
        interval(0.0, f32::MIN_POSITIVE),
        interval(1.0, f32::EPSILON),
        interval(-1.0, f32::EPSILON / 2.0),
        interval(1.0e20, 1.0),
        interval(f32::MAX, 1.0e30),
        interval(f32::MAX, 1.0),
        interval(-f32::MAX, 1.0e30),
    ] {
        let lanes = bits(&[8_193], KEY, dist);
        assert_eq!(lanes, of(&definition(KEY, dist, 8_193)), "{dist:?}");

        for lane in lanes {
            let value = f32::from_bits(lane);
            assert!(f64::from(value) >= dist.loc(), "{dist:?}");
            assert!(f64::from(value) - dist.loc() < dist.scale(), "{dist:?}");
        }
    }

    // One ulp at 1.0 publishes exactly `loc`; the rounded endpoint `1 + ulp` is excluded.
    assert!(
        bits(&[8_193], KEY, interval(1.0, f32::EPSILON))
            .iter()
            .all(|&lane| lane == 1.0f32.to_bits())
    );
}

#[test]
fn a_two_ulp_interval_publishes_both_inner_values_and_never_its_upper_end() {
    let dist = interval(1.0, 2.0 * f32::EPSILON);
    let lanes = bits(&[8_193], KEY, dist);
    let lower = 1.0f32.to_bits();
    let upper = (1.0 + f32::EPSILON).to_bits();

    assert!(lanes.iter().all(|&lane| lane == lower || lane == upper));
    assert!(lanes.contains(&lower) && lanes.contains(&upper));
    assert_eq!(lanes, of(&definition(KEY, dist, 8_193)));
}

#[test]
fn rounding_to_a_wider_grid_repairs_the_upper_endpoint_for_a_third_of_the_samples() {
    // At 2^24 the F32 spacing is 2. With width 1.5 every unit above 2/3 rounds the sum to
    // `loc + 2`, past the width; the repair returns `loc`, so no lane is `loc + 2`.
    let loc = 16_777_216.0f32;
    let dist = interval(loc, 1.5);
    let lanes = bits(&[30_000], KEY, dist);

    assert!(lanes.iter().all(|&lane| lane == loc.to_bits()));
    assert_eq!(lanes, of(&definition(KEY, dist, 30_000)));
}

#[test]
fn full_range_interval_stays_inside_the_half_open_span_and_matches_the_definition() {
    let dist = interval(-f32::MAX, f32::MAX);
    let values = Tensor::uniform(&[65_536], KEY, dist)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert!(
        values
            .iter()
            .all(|value| value.is_finite() && *value >= -f32::MAX && *value < 0.0)
    );

    // Declared before running: the mean of 65,536 units has standard deviation 0.0011.
    let mean_unit = values
        .iter()
        .map(|&value| (f64::from(value) + f64::from(f32::MAX)) / f64::from(f32::MAX))
        .sum::<f64>()
        / 65_536.0;
    assert!((mean_unit - 0.5).abs() < 0.01, "{mean_unit}");
    assert_eq!(of(&values), of(&definition(KEY, dist, 65_536)));
}

#[test]
fn nonunit_interval_population_is_flat_over_its_declared_width() {
    // Thresholds declared before running, at about eight standard deviations for the fixed
    // key: mean `-3 + 6/2 = 0` (deviation 0.0068), variance `6^2/12 = 3`, and sixteen equal bins.
    let dist = interval(-3.0, 6.0);
    let values = Tensor::uniform(&[65_536], KEY, dist)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

    let mean = values.iter().map(|&value| f64::from(value)).sum::<f64>() / 65_536.0;
    let variance = values
        .iter()
        .map(|&value| (f64::from(value) - mean).powi(2))
        .sum::<f64>()
        / 65_536.0;

    assert!(mean.abs() < 0.06, "{mean}");
    assert!((variance - 3.0).abs() < 0.15, "{variance}");

    let mut bins = [0usize; 16];
    for value in values {
        assert!((-3.0..3.0).contains(&value));
        bins[((f64::from(value) + 3.0) / 6.0 * 16.0) as usize] += 1;
    }
    assert!(
        bins.iter().all(|&count| count.abs_diff(4_096) < 400),
        "{bins:?}"
    );
}

#[test]
fn unit_draws_are_shared_by_every_interval_of_one_key() {
    // A width of 8 is the unit interval scaled by 8 (exact in F32), shifted by `loc`.
    let unit = definition(KEY, UNIT, 500);
    let scaled = bits(&[500], KEY, interval(0.0, 8.0));
    assert_eq!(
        scaled,
        of(&unit.iter().map(|value| value * 8.0).collect::<Vec<_>>())
    );

    let shifted = bits(&[500], key(KEY.seed(), KEY.counter()), interval(-4.0, 8.0));
    assert_eq!(
        shifted,
        of(&unit
            .iter()
            .map(|value| value * 8.0 - 4.0)
            .collect::<Vec<_>>())
    );
}
