//! Parameter domains: refused `loc` and `scale`, the accepted absence of an endpoint-sum guard,
//! zero scale, overflow to infinity, tiny scales, the bound on one standard value, and population
//! windows for a nonunit pair.
use train_station::{ErrorKind, Tensor};

use super::{KEY, UNIT, bits, definition, key, of, pair, standard, standard_bound};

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
                let error = Tensor::normal(&[count], KEY, pair(loc, scale))
                    .err()
                    .unwrap();
                assert_eq!(error.kind(), ErrorKind::Shape, "{loc} {scale} {count}");
            }
        }

        for scale in bad_scale {
            for loc in [0.0, 1.0, -f32::MAX, f32::MAX] {
                let error = Tensor::normal(&[count], KEY, pair(loc, scale))
                    .err()
                    .unwrap();
                assert_eq!(error.kind(), ErrorKind::Shape, "{loc} {scale} {count}");
            }
        }
    }
}

#[test]
fn negative_zero_scale_is_accepted_and_publishes_loc() {
    for loc in [0.0f32, -0.0, 2.5] {
        assert!(
            bits(&[9], KEY, pair(loc, -0.0))
                .iter()
                .all(|&lane| lane == loc.to_bits()),
            "{loc}"
        );
    }
}

#[test]
fn there_is_no_endpoint_sum_guard_and_overflow_publishes_infinity() {
    // Accepted policy: unlike `uniform`, `loc + scale` overflowing F32 is not a refusal. The
    // F64 combination is rounded once, so a large positive standard value at `MAX + MAX` is
    // `+Inf` (never a refusal or a saturation to `MAX`).
    for dist in [
        pair(f32::MAX, f32::MAX),
        pair(f32::MAX, f32::MAX / 2.0),
        pair(f32::MAX / 2.0, f32::MAX),
        pair(-f32::MAX, f32::MAX),
        pair(0.0, f32::MAX),
        pair(f32::MAX, 3.0e38),
    ] {
        let lanes = bits(&[2_049], KEY, dist);
        assert_eq!(lanes, of(&definition(KEY, dist, 2_049)), "{dist:?}");
        assert!(
            lanes.iter().all(|&lane| !f32::from_bits(lane).is_nan()),
            "{dist:?}"
        );
    }

    let samples = |dist| {
        Tensor::normal(&[2_049], KEY, dist)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    };

    // `MAX + MAX * standard` is `+Inf` for a positive standard value, finite for one in
    // `[-2, 0)`, and `-Inf` below `-2`; `-MAX + MAX * standard` mirrors it.
    let high = samples(pair(f32::MAX, f32::MAX));
    let low = samples(pair(-f32::MAX, f32::MAX));

    for (index, (above, below)) in high.iter().zip(&low).enumerate() {
        let expected = standard(KEY.seed(), KEY.counter() + index as u64);
        if expected > 0.0 {
            assert_eq!(*above, f32::INFINITY, "{index}");
        }
        if expected < -2.0 {
            assert_eq!(*above, f32::NEG_INFINITY, "{index}");
        }
        if expected > 2.0 {
            assert_eq!(*below, f32::INFINITY, "{index}");
        }
        if expected < 0.0 {
            assert_eq!(*below, f32::NEG_INFINITY, "{index}");
        }
    }

    for lanes in [&high, &low] {
        assert!(lanes.contains(&f32::INFINITY));
        assert!(lanes.contains(&f32::NEG_INFINITY));
        assert!(lanes.iter().any(|value| value.is_finite()));
    }

    // At `loc = 0` a sample reaches infinity only when `scale * standard` exceeds F32's range,
    // which the sign of the lane must follow.
    let centred = samples(pair(0.0, f32::MAX));
    for (index, value) in centred.iter().enumerate() {
        let expected = standard(KEY.seed(), KEY.counter() + index as u64);
        assert_eq!(value.is_infinite(), expected.abs() > 1.0, "{index}");

        if value.is_infinite() {
            assert_eq!(value.is_sign_negative(), expected < 0.0, "{index}");
        }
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
                    bits(&[count], KEY, pair(loc, scale))
                        .iter()
                        .all(|&lane| lane == loc.to_bits()),
                    "{loc} {scale} {count}"
                );
            }
        }
    }

    assert_eq!(bits(&[2], KEY, pair(-0.0, 0.0)), vec![NEG_ZERO; 2]);
    assert_eq!(bits(&[2], KEY, pair(0.0, -0.0)), vec![0; 2]);

    // Zero scale does not excuse a refused `loc`; the refusal precedes any publication.
    for loc in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let error = Tensor::normal(&[3], KEY, pair(loc, 0.0)).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Shape);
    }
}

#[test]
fn tiny_scales_stay_finite_and_equal_the_definition() {
    let subnormal = f32::from_bits(1);
    let one_ulp_below_max_half = 2.0f32.powi(99);

    for dist in [
        pair(0.0, subnormal),
        pair(-0.0, subnormal),
        pair(0.0, f32::MIN_POSITIVE),
        pair(0.0, f32::EPSILON),
        pair(subnormal, subnormal),
        pair(-subnormal, f32::MIN_POSITIVE),
        pair(1.0, subnormal),
        pair(1.0, f32::EPSILON),
        pair(f32::MAX, subnormal),
        pair(-f32::MAX, subnormal),
        // About a quarter of an ulp of `MAX`: the largest standard value cannot reach `+Inf`.
        pair(f32::MAX, one_ulp_below_max_half),
        pair(-f32::MAX, one_ulp_below_max_half),
    ] {
        let lanes = bits(&[8_193], KEY, dist);
        assert_eq!(lanes, of(&definition(KEY, dist, 8_193)), "{dist:?}");
        assert!(
            lanes.iter().all(|&lane| f32::from_bits(lane).is_finite()),
            "{dist:?}"
        );
    }

    // A subnormal scale at zero loc still produces more than one distinct value, signed.
    let lanes = Tensor::normal(&[8_193], KEY, pair(0.0, f32::from_bits(1)))
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert!(lanes.iter().any(|value| *value < 0.0));
    assert!(lanes.iter().any(|value| *value > 0.0));
    assert!(lanes.contains(&0.0));
}

#[test]
fn every_standard_value_is_finite_and_inside_the_box_muller_bound() {
    // `first` is at least 2^-53 and `|cos| <= 1`, so `|standard| <= 8.5714...`.
    let bound = standard_bound();
    assert!((8.57..8.58).contains(&bound), "{bound}");

    let values = Tensor::normal(&[65_536], KEY, UNIT)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

    for value in values {
        assert!(value.is_finite() && f64::from(value.abs()) <= bound as f32 as f64);
    }

    for draw in (0..200_000u64).step_by(7) {
        assert!(standard(4_242, draw).abs() <= bound);
    }
}

#[test]
fn nonunit_pair_population_follows_its_declared_window() {
    // Thresholds declared before running, at about eight standard deviations of each statistic
    // for 65,536 samples of one fixed key and `(loc, scale) = (5, 3)`: the mean 5 has deviation
    // 3/256 = 0.0117, the variance 9 has deviation 9 sqrt(2/65,536) = 0.0497, the share beyond
    // two scales (0.0455 of the samples) has deviation 53 samples, and half the samples lie
    // below `loc`.
    let dist = pair(5.0, 3.0);
    let values = Tensor::normal(&[65_536], KEY, dist)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

    let mean = values.iter().map(|&value| f64::from(value)).sum::<f64>() / 65_536.0;
    let variance = values
        .iter()
        .map(|&value| (f64::from(value) - mean).powi(2))
        .sum::<f64>()
        / 65_536.0;

    assert!((mean - 5.0).abs() < 0.1, "{mean}");
    assert!((variance - 9.0).abs() < 0.4, "{variance}");

    let beyond_two = values
        .iter()
        .filter(|&&value| (value - 5.0).abs() > 6.0)
        .count();
    assert!(beyond_two.abs_diff(2_982) < 430, "{beyond_two}");
    let below = values.iter().filter(|&&value| value < 5.0).count();
    assert!(below.abs_diff(32_768) < 1_100, "{below}");
    assert!(values.iter().all(|value| value.is_finite()));
    assert_eq!(of(&values), of(&definition(KEY, dist, 65_536)));
}

#[test]
fn standard_draws_are_shared_by_every_pair_of_one_key() {
    // Scale 4 is the unit normal scaled by 4 (exact in F32); loc 8 only shifts it.
    let unit = definition(KEY, UNIT, 500);
    assert_eq!(
        bits(&[500], KEY, pair(0.0, 4.0)),
        of(&unit.iter().map(|value| value * 4.0).collect::<Vec<_>>())
    );

    let shifted = bits(&[500], key(KEY.seed(), KEY.counter()), pair(8.0, 4.0));
    let expected = unit
        .iter()
        .map(|&value| (f64::from(value) * 4.0 + 8.0) as f32)
        .collect::<Vec<_>>();

    // The F64 combination rounds once; the doubly rounded value differs by at most an ulp of
    // the largest intermediate (4 * 8.6 + 8 < 64, ulp 7.6e-6), declared before running.
    for (lane, value) in shifted.iter().zip(&expected) {
        let lane = f32::from_bits(*lane);
        assert!((lane - value).abs() < 1.0e-5, "{lane} {value}");
    }
}
