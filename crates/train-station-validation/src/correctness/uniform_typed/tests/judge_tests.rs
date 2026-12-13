//! The distribution judge: the declared interval and moments, never the unit interval.
use crate::correctness::uniform_typed::tests::faults::values;
use crate::correctness::uniform_typed::tests::{KEY, NEGATIVE_ZERO, ONE, UNIT, library, scenario};

fn lanes_of(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn uniform_typed_distribution_judge_accepts_the_stream_on_every_declared_interval() {
    for interval in [
        UNIT,
        (0xc120_0000, 0x4120_0000),
        (0x3000_0000, 0x3000_0000),
        (0xce6e_6b28, 0x4f6e_6b28),
    ] {
        for count in [1u64, 100, 70_001] {
            let scenario = scenario(KEY, interval, count);
            assert!(
                scenario.judge_distribution(&library(&scenario)),
                "{}",
                scenario.name()
            );
        }
    }
    // Zero width: every sample is `loc`, whatever the zero sign.
    let zero = scenario(KEY, (NEGATIVE_ZERO, 0), 3);
    assert!(zero.judge_distribution(&values(3, &[NEGATIVE_ZERO; 3])));
    assert!(zero.judge_distribution(&values(3, &[0; 3])));
    assert!(!zero.judge_distribution(&values(3, &[ONE; 3])));
    // An empty output satisfies any interval; an error scenario has no distribution.
    assert!(scenario(KEY, UNIT, 0).judge_distribution(&values(0, &[])));
    assert!(!scenario(KEY, (f32::NAN.to_bits(), ONE), 0).judge_distribution(&values(0, &[])));
}

#[test]
fn uniform_typed_distribution_judge_rejects_range_shape_and_moment_faults() {
    let interval = (0x4120_0000, 0x4120_0000); // [10, 20)
    let scenario = scenario(KEY, interval, 4);
    assert!(scenario.judge_distribution(&values(4, &lanes_of(&[10.0, 12.5, 15.0, 19.999]))));

    for bad in [
        [9.999f32, 12.0, 15.0, 17.0],
        [10.0, 12.0, 15.0, 20.0],
        [10.0, 12.0, 15.0, f32::NAN],
        [10.0, 12.0, 15.0, f32::INFINITY],
        // The unit-interval constant is outside this interval.
        [0.1, 0.2, 0.3, 0.4],
    ] {
        assert!(
            !scenario.judge_distribution(&values(4, &lanes_of(&bad))),
            "{bad:?}"
        );
    }
    assert!(!scenario.judge_distribution(&values(3, &lanes_of(&[10.0, 12.0, 15.0]))));
    assert!(!scenario.judge_distribution(&values(4, &lanes_of(&[10.0; 3]))));

    // A population: the right mean but one value repeated has the wrong variance; a skewed
    // population has the wrong mean; both pass the range check.
    let count = 70_000u64;
    let large = crate::correctness::uniform_typed::tests::scenario(KEY, interval, count);
    let honest = lanes_of(
        &(0..count)
            .map(|index| 10.0 + 10.0 * (index as f32 + 0.5) / count as f32)
            .collect::<Vec<_>>(),
    );
    assert!(large.judge_distribution(&values(count, &honest)));
    let constant = vec![15.0f32.to_bits(); count as usize];
    assert!(
        !large.judge_distribution(&values(count, &constant)),
        "constant"
    );
    let skewed = lanes_of(
        &(0..count)
            .map(|index| 10.0 + 5.0 * (index as f32 + 0.5) / count as f32)
            .collect::<Vec<_>>(),
    );
    assert!(
        !large.judge_distribution(&values(count, &skewed)),
        "skewed mean"
    );
    let unit_population = lanes_of(
        &(0..count)
            .map(|index| (index as f32 + 0.5) / count as f32)
            .collect::<Vec<_>>(),
    );
    assert!(
        !large.judge_distribution(&values(count, &unit_population)),
        "unit interval"
    );
}

#[test]
fn uniform_typed_distribution_judge_skips_moments_for_an_interval_it_cannot_resolve() {
    // Two F32 steps wide: a population is a few distinct values, so only the range is judged.
    let one_ulp = scenario(KEY, (ONE, 0x3400_0000), 70_000);
    let at_loc = values(70_000, &vec![ONE; 70_000]);
    assert!(one_ulp.judge_distribution(&at_loc));
    let outside = values(70_000, &vec![0x3f80_0002; 70_000]);
    assert!(!one_ulp.judge_distribution(&outside));
}
