//! The distribution judge: the declared `(loc, scale)`, the standard-value bound, overflow, moments
//! and tails, never the unit normal and never a transcendental function.
use crate::correctness::normal_typed::tests::faults::values;
use crate::correctness::normal_typed::tests::{
    KEY, MAX, NEGATIVE_MAX, NEGATIVE_ZERO, ONE, UNIT, library, scenario,
};

fn lanes_of(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// The deterministic standard-normal quantiles `Phi^-1((i + 0.5) / n)` by bisection on an erf-free
/// series: a population with exactly the standard moments, built without `ln`/`cos`.
fn quantiles(count: usize) -> Vec<f64> {
    // Acklam-free: integrate the density with a fine grid and invert the cumulative sum.
    let (low, high, grid) = (-9.0f64, 9.0f64, 400_000usize);
    let width = (high - low) / grid as f64;
    let density = |x: f64| (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let mut cumulative = Vec::with_capacity(grid);
    let mut sum = 0.0;
    for step in 0..grid {
        sum += density(low + (step as f64 + 0.5) * width) * width;
        cumulative.push(sum);
    }
    (0..count)
        .map(|index| {
            let target = (index as f64 + 0.5) / count as f64;
            let at = cumulative.partition_point(|&value| value < target);
            low + (at as f64 + 0.5) * width
        })
        .collect()
}

#[test]
fn normal_typed_distribution_judge_accepts_the_stream_on_every_declared_pair() {
    for parameters in [
        UNIT,
        (0x4120_0000, 0x4000_0000),
        (0xc120_0000, 0x4120_0000),
        (0x3000_0000, 0x3000_0000),
        (0xce6e_6b28, 0x4f6e_6b28),
        (0, 1),
        (MAX, ONE),
    ] {
        for count in [1u64, 100, 70_001] {
            let scenario = scenario(KEY, parameters, count);
            assert!(
                scenario.judge_distribution(&library(&scenario)),
                "{}",
                scenario.name()
            );
        }
    }
    // Zero scale: every sample is `loc`, whatever the zero sign.
    let zero = scenario(KEY, (NEGATIVE_ZERO, 0), 3);
    assert!(zero.judge_distribution(&values(3, &[NEGATIVE_ZERO; 3])));
    assert!(zero.judge_distribution(&values(3, &[0; 3])));
    assert!(!zero.judge_distribution(&values(3, &[ONE; 3])));
    // An empty output satisfies any pair; an error scenario has no distribution.
    assert!(scenario(KEY, UNIT, 0).judge_distribution(&values(0, &[])));
    assert!(!scenario(KEY, (f32::NAN.to_bits(), ONE), 0).judge_distribution(&values(0, &[])));
}

#[test]
fn normal_typed_distribution_judge_allows_infinity_exactly_where_the_parameters_overflow() {
    // `MAX + MAX * standard` reaches both infinities.
    let overflow = scenario(KEY, (MAX, MAX), 2000);
    assert!(overflow.judge_distribution(&library(&overflow)));
    let lanes = lanes_of(&[f32::INFINITY, f32::NEG_INFINITY]);
    assert!(scenario(KEY, (MAX, MAX), 2).judge_distribution(&values(2, &lanes)));
    // A loc at -MAX with a unit scale cannot reach `+Inf` (8.57 steps of 1), nor can unit
    // parameters reach either.
    assert!(
        !scenario(KEY, (NEGATIVE_MAX, ONE), 1)
            .judge_distribution(&values(1, &lanes_of(&[f32::INFINITY])))
    );
    assert!(!scenario(KEY, UNIT, 1).judge_distribution(&values(1, &lanes_of(&[f32::INFINITY]))));
    assert!(
        !scenario(KEY, UNIT, 1).judge_distribution(&values(1, &lanes_of(&[f32::NEG_INFINITY])))
    );
    // One side only: from loc -MAX with scale 2^125 (about MAX / 8), `-Inf` is within the reach
    // (MAX + 8.57 * scale) while `+Inf` is not (-MAX + 8.57 * scale is far below the range).
    let small = scenario(KEY, (NEGATIVE_MAX, 0x7e00_0000), 1); // scale 2^125 ~ MAX / 8
    assert!(!small.judge_distribution(&values(1, &lanes_of(&[f32::INFINITY]))));
    assert!(small.judge_distribution(&values(1, &lanes_of(&[f32::NEG_INFINITY]))));
    // NaN is never legitimate.
    assert!(!overflow.judge_distribution(&values(1, &lanes_of(&[f32::NAN]))));
}

#[test]
fn normal_typed_distribution_judge_rejects_range_shape_and_moment_faults() {
    let parameters = (0x4120_0000, 0x4000_0000); // loc 10, scale 2: reach 17.14
    let scenario = scenario(KEY, parameters, 4);
    assert!(scenario.judge_distribution(&values(4, &lanes_of(&[10.0, 12.5, -6.0, 27.0]))));

    for bad in [
        [10.0f32, 12.0, 15.0, 27.2],
        [10.0, 12.0, 15.0, -7.2],
        [10.0, 12.0, 15.0, f32::NAN],
        [10.0, 12.0, 15.0, f32::INFINITY],
        [10.0, 12.0, 15.0, 1.0e30],
    ] {
        assert!(
            !scenario.judge_distribution(&values(4, &lanes_of(&bad))),
            "{bad:?}"
        );
    }
    assert!(!scenario.judge_distribution(&values(3, &lanes_of(&[10.0, 12.0, 15.0]))));
    assert!(!scenario.judge_distribution(&values(4, &lanes_of(&[10.0; 3]))));

    // A population: the exact standard quantiles pass; a constant, a shifted mean, a wrong
    // variance, a thin tail and the unit-normal values for a nonunit pair all fail.
    let count = 70_000usize;
    let large = crate::correctness::normal_typed::tests::scenario(KEY, parameters, count as u64);
    let standard = quantiles(count);
    let population = |transform: &dyn Fn(f64) -> f64| {
        lanes_of(
            &standard
                .iter()
                .map(|&value| (10.0 + 2.0 * transform(value)) as f32)
                .collect::<Vec<_>>(),
        )
    };
    assert!(large.judge_distribution(&values(count as u64, &population(&|value| value))));
    assert!(
        !large.judge_distribution(&values(count as u64, &population(&|_| 0.0))),
        "constant"
    );
    assert!(
        !large.judge_distribution(&values(count as u64, &population(&|value| value + 0.2))),
        "shifted mean"
    );
    assert!(
        !large.judge_distribution(&values(count as u64, &population(&|value| value * 1.2))),
        "variance"
    );
    assert!(
        !large.judge_distribution(&values(
            count as u64,
            &population(&|value| value.clamp(-1.0, 1.0))
        )),
        "clipped tails"
    );
    // A scale 3% too wide: the variance is 6% high but the tail fractions are still inside their
    // windows, so only the variance check rejects it.
    assert!(
        !large.judge_distribution(&values(count as u64, &population(&|value| value * 1.03))),
        "variance alone"
    );
    // Alternating +-1: mean 0 and variance 1 exactly, but no sample lies beyond one standard
    // deviation, so only the tail check rejects it.
    let two_point = lanes_of(
        &(0..count)
            .map(|index| if index % 2 == 0 { 12.0 } else { 8.0 })
            .collect::<Vec<f32>>(),
    );
    assert!(
        !large.judge_distribution(&values(count as u64, &two_point)),
        "tails alone"
    );
    let unit = lanes_of(
        &standard
            .iter()
            .map(|&value| value as f32)
            .collect::<Vec<_>>(),
    );
    assert!(
        !large.judge_distribution(&values(count as u64, &unit)),
        "unit normal"
    );
}

#[test]
fn normal_typed_distribution_judge_skips_moments_for_a_scale_it_cannot_resolve() {
    // A scale of one F32 step at loc 1: a population is a few distinct values, so only the reach
    // is judged.
    let one_step = scenario(KEY, (ONE, 0x3400_0000), 70_000);
    assert!(one_step.judge_distribution(&values(70_000, &vec![ONE; 70_000])));
    let outside = values(70_000, &vec![0x3f80_0010; 70_000]);
    assert!(!one_step.judge_distribution(&outside));
}
