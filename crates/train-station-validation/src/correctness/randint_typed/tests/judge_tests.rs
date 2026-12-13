//! The width-derived distribution judge: a payload outside the declared range or a population
//! far from the window fails, the candidate's unbiased stream and another sampler's plain
//! `%` reduction pass, and narrow, wide and maximum-skew widths each have a window derived from
//! their own width.
use super::super::judge::holds;
use crate::correctness::randint_typed::tests::faults::values;
use crate::correctness::randint_typed::tests::{KEY, generator, scenario};
use crate::worker::WorkerOutcome;

const POPULATION: u64 = 65_536;

/// Another sampler's reduction by a plain `%` of 32-bit words below `2^28` and 64-bit words
/// otherwise, from a deterministic word stream.
fn plain_modulo(range: (i64, i64), count: u64, seed: u64) -> Vec<i64> {
    let width = (i128::from(range.1) - i128::from(range.0)) as u64;
    let mut next = generator(seed);

    (0..count)
        .map(|_| {
            let word = if width >= 1 << 28 {
                next() << 3 ^ next() >> 13
            } else {
                next() & 0xffff_ffff
            };

            (i128::from(range.0) + i128::from(word % width)) as i64
        })
        .collect()
}

fn judged(range: (i64, i64), lanes: &[i64]) -> bool {
    holds(
        range,
        lanes.len() as u64,
        &values(lanes.len() as u64, lanes),
    )
}

#[test]
fn randint_typed_distribution_accepts_the_candidate_and_a_plain_modulo_sampler() {
    for range in [
        (-7, 6),
        (0, 2),
        (0, 7),
        (0, 1000),
        (i64::MIN, i64::MAX),
        (0, 1 << 27),
        (0, 1 << 28),
        (-5, (1 << 28) + 17),
        (i64::MIN, 1),
    ] {
        let candidate = scenario(KEY, range, POPULATION + 1);
        assert!(
            candidate.judge_distribution(&WorkerOutcome::Outputs(match &candidate.expected {
                super::super::Expected::Values { count, bytes } =>
                    vec![crate::worker::EncodedTensor::new(
                        vec![*count as u64],
                        bytes.clone()
                    )],
                super::super::Expected::Error(_) => unreachable!(),
            })),
            "{range:?}"
        );
        assert!(
            judged(range, &plain_modulo(range, POPULATION + 1, 99)),
            "{range:?}"
        );
    }
}

#[test]
fn randint_typed_distribution_accepts_the_maximum_skew_of_a_plain_modulo_reduction() {
    // Width `2^63 + 1`: the plain `%` of a 64-bit word favors the low residues about two to one;
    // the window carries that exact skew, so a faithful sampler of that reduction passes.
    let low = i64::MIN;
    let range = (low, low + 1 + i64::MAX);
    let width = (1u64 << 63) + 1;
    let mut next = generator(5);
    let skewed: Vec<i64> = (0..POPULATION)
        .map(|_| {
            let word = (u64::from(next() as u32) << 32) | u64::from(next() as u32);

            (i128::from(low) + i128::from(word % width)) as i64
        })
        .collect();
    assert!(judged(range, &skewed));
    let unbiased = lanes_of(range, 3);
    assert!(judged(range, &unbiased));
}

fn lanes_of(range: (i64, i64), seed: u64) -> Vec<i64> {
    let scenario = scenario((seed, 0), range, POPULATION);
    crate::correctness::randint_typed::tests::lanes(&scenario)
}

#[test]
fn randint_typed_distribution_rejects_out_of_range_constant_and_collapsed_populations() {
    let range = (-7, 6);
    let honest = lanes_of(range, 4);
    assert!(judged(range, &honest));
    for index in [0usize, 1000, POPULATION as usize - 1] {
        for outside in [-8, 6, i64::MIN, i64::MAX] {
            let mut wrong = honest.clone();
            wrong[index] = outside;
            assert!(!judged(range, &wrong), "{outside} at {index}");
        }
    }
    // A constant, one end only, and half the range are all inside the range and still fail.
    assert!(!judged(range, &vec![-7; POPULATION as usize]));
    assert!(!judged(range, &vec![5; POPULATION as usize]));
    let half: Vec<i64> = honest.iter().map(|value| value.rem_euclid(7) - 7).collect();
    assert!(!judged(range, &half));
    // A narrow bias: one residue doubled by dropping its neighbour.
    let biased: Vec<i64> = honest
        .iter()
        .map(|&value| if value == -6 { -7 } else { value })
        .collect();
    assert!(!judged(range, &biased));
    // A wide range whose values all sit in the low tenth.
    let wide = (i64::MIN, i64::MAX);
    let low_tenth: Vec<i64> = lanes_of(wide, 6)
        .iter()
        .map(|&value| i64::MIN + (value as u64 >> 4) as i64 / 4)
        .collect();
    assert!(!judged(wide, &low_tenth));
}

#[test]
fn randint_typed_distribution_checks_shape_count_bytes_and_width_one() {
    let range = (-7, 6);
    let honest = lanes_of(range, 7);
    assert!(!holds(
        range,
        POPULATION,
        &values(POPULATION - 1, &honest[1..])
    ));
    assert!(!holds(range, POPULATION + 1, &values(POPULATION, &honest)));
    let narrow = WorkerOutcome::Outputs(vec![crate::worker::EncodedTensor::new(
        vec![POPULATION],
        honest
            .iter()
            .flat_map(|&value| (value as i32).to_le_bytes())
            .collect(),
    )]);
    assert!(!holds(range, POPULATION, &narrow));
    let rank_two = WorkerOutcome::Outputs(vec![crate::worker::EncodedTensor::new(
        vec![256, 256],
        honest
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )]);
    assert!(!holds(range, POPULATION, &rank_two));
    assert!(!holds(range, 0, &WorkerOutcome::Outputs(vec![])));
    // An empty range has no distribution; width one is the constant `low`.
    assert!(!holds((3, 3), 0, &values(0, &[])));
    assert!(holds((3, 4), 4, &values(4, &[3; 4])));
    assert!(!holds((3, 4), 4, &values(4, &[3, 3, 3, 4])));
    // Small populations are held only to the range.
    assert!(holds(range, 3, &values(3, &[-7, -7, -7])));
    assert!(!holds(range, 3, &values(3, &[-7, -7, 6])));
}

#[test]
fn randint_typed_distribution_is_not_a_judge_of_an_error_scenario() {
    let refused = scenario(KEY, (5, 5), 3);
    assert!(!refused.judge_distribution(&values(3, &[5, 5, 5])));
}
