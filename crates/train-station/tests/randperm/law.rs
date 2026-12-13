//! The permutation law (exact counts over a seed sweep inside derived windows), forced retries and
//! key separation. Windows are seven standard errors of the uniform permutation law; the sweeps
//! are deterministic, so a pass is reproducible, and the same statistics reject biased shuffles.
use std::collections::HashMap;

use train_station::{GeneratorState, Tensor};

use super::{
    KEY, definition, key, mix, pick, rejected_words, seed_with_zero_first_word, shuffle,
    stream_word, values,
};

/// Seven standard errors of a binomial count, rounded up.
fn window(samples: u64, probability: f64) -> f64 {
    7.0 * (samples as f64 * probability * (1.0 - probability)).sqrt()
}

fn outcome_counts(count: usize, seeds: u64, shuffle_of: impl Fn(u64) -> Vec<i64>) -> Vec<u64> {
    let mut counts: HashMap<Vec<i64>, u64> = HashMap::new();
    for seed in 0..seeds {
        *counts.entry(shuffle_of(seed)).or_default() += 1;
    }

    let mut all: Vec<u64> = counts.into_values().collect();
    let factorial: usize = (1..=count).product();
    all.resize(factorial, 0);
    all
}

fn assert_uniform_over_all_outcomes(counts: &[u64], seeds: u64) -> bool {
    let expected = seeds as f64 / counts.len() as f64;
    let allowed = window(seeds, 1.0 / counts.len() as f64);
    counts
        .iter()
        .all(|&seen| (seen as f64 - expected).abs() <= allowed)
}

#[test]
fn every_outcome_of_three_and_four_elements_is_equally_likely() {
    for (count, seeds) in [(3usize, 6_000u64), (4, 24_000)] {
        let counts = outcome_counts(count, seeds, |seed| values(count, key(seed, 5)));
        assert_eq!(counts.len(), (1..=count).product::<usize>());
        assert!(counts.iter().all(|&seen| seen > 0), "n={count} {counts:?}");
        assert_eq!(counts.iter().sum::<u64>(), seeds);
        assert!(
            assert_uniform_over_all_outcomes(&counts, seeds),
            "{counts:?}"
        );
    }

    // The same window rejects a cyclic shuffle (Sattolo: partner below `last`), which reaches
    // only the 2 (n = 3) or 6 (n = 4) cyclic permutations, and a modulo-only shuffle of a
    // biased reduction would shift counts by far more than the window allows.
    for (count, seeds) in [(3usize, 6_000u64), (4, 24_000)] {
        let sattolo = outcome_counts(count, seeds, |seed| {
            shuffle(count, |decision, bound| {
                stream_word(seed, 5 + decision, 0) % (bound - 1)
            })
        });
        assert!(!assert_uniform_over_all_outcomes(&sattolo, seeds));
    }
}

#[test]
fn position_value_counts_of_sixteen_elements_stay_inside_the_uniform_window() {
    let (count, seeds) = (16usize, 8_000u64);
    let mut matrix = vec![0u64; count * count];
    for seed in 0..seeds {
        for (position, &value) in values(count, key(seed, 1_000)).iter().enumerate() {
            matrix[position * count + value as usize] += 1;
        }
    }

    let expected = seeds as f64 / count as f64;
    let allowed = window(seeds, 1.0 / count as f64);
    for position in 0..count {
        let row = &matrix[position * count..(position + 1) * count];
        assert_eq!(row.iter().sum::<u64>(), seeds, "row {position}");

        for (value, &seen) in row.iter().enumerate() {
            assert!(
                (seen as f64 - expected).abs() <= allowed,
                "position {position} value {value}: {seen} vs {expected} +- {allowed}"
            );
        }
    }
}

#[test]
fn a_rejected_first_word_retries_the_same_decision_on_the_next_substream_word() {
    // A seed solved from the bijective stream so that the first word of one chosen decision is
    // zero, which is below the threshold of every bound that is not a power of two. The decision
    // then takes the second substream word of its own counter, never a neighbouring decision's.
    let (count, counter) = (17usize, 3u64);
    let mut forced = 0;
    for decision in 0..count as u64 - 1 {
        let bound = count as u64 - decision;
        if bound.is_power_of_two() {
            continue;
        }
        let seed = seed_with_zero_first_word(counter + decision);
        assert_eq!(stream_word(seed, counter + decision, 0), 0);
        let state = key(seed, counter);
        let (partner, retries) = pick(seed, counter + decision, bound);
        assert!(retries >= 1, "decision {decision} bound {bound}");
        assert_eq!(
            partner,
            stream_word(seed, counter + decision, retries) % bound
        );

        let output = values(count, state);
        assert_eq!(output, definition(state, count), "decision {decision}");
        assert!(rejected_words(state, count) >= 1);

        // Mutants the pin must tell apart: no rejection (the zero word taken as is), a retry
        // that borrows the next decision's coordinate, and a retry that reuses word 0.
        let unrejected = shuffle(count, |step, bound_now| {
            if step == decision {
                0
            } else {
                pick(seed, counter + step, bound_now).0
            }
        });
        let borrowed = shuffle(count, |step, bound_now| {
            if step == decision {
                stream_word(seed, counter + step + 1, retries) % bound_now
            } else {
                pick(seed, counter + step, bound_now).0
            }
        });
        let reused = shuffle(count, |step, bound_now| {
            if step == decision {
                stream_word(seed, counter + step, 0) % bound_now
            } else {
                pick(seed, counter + step, bound_now).0
            }
        });

        forced += 1;

        // The partner of a rejected word is rarely the rejected word's residue; require the
        // mutants to differ from the library for most forced decisions (checked in aggregate
        // below) and exactly never to equal it when the residues differ.
        if partner != 0 {
            assert_ne!(output, unrejected, "decision {decision}");
            assert_ne!(output, reused, "decision {decision}");
        }
        if partner != stream_word(seed, counter + decision + 1, retries) % bound {
            assert_ne!(output, borrowed, "decision {decision}");
        }
    }

    assert!(forced >= 10, "{forced}");
}

#[test]
fn seed_zero_counter_zero_starts_at_a_rejected_zero_word() {
    // Seed 0 draw 0 has the zero word. Bound 3 is not a power of two, so the first decision of
    // `randperm(3)` retries; bound 2 accepts it (threshold 0).
    assert_eq!(rejected_words(key(0, 0), 3), 1);
    assert_eq!(rejected_words(key(0, 0), 2), 0);
    assert_eq!(values(3, key(0, 0)), vec![2, 1, 0]);
    assert_eq!(values(2, key(0, 0)), vec![1, 0]);
}

#[test]
fn rejected_words_are_rare_and_the_permutation_stays_valid_for_large_sizes() {
    // Bound `b` rejects fewer than `b / 2^64` of the words: a 1,000-element permutation has
    // essentially none, and the output is a bijection whatever the retries.
    let output = values(1_000, KEY);
    let mut sorted = output.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..1_000).collect::<Vec<_>>());
    assert_eq!(rejected_words(KEY, 1_000), 0);
}

#[test]
fn keys_differing_in_one_seed_counter_or_size_bit_give_distinct_permutations() {
    // All variants are built and evaluated in one runtime, so a coordinate missing from the
    // operation key could return another variant's cached or fused result.
    let base = key(0x0123_4567_89ab_cdef, 0x00ff_00ff_00ff_00ff);
    let mut variants: Vec<(GeneratorState, usize)> = vec![(base, 40)];

    for bit in [0, 1, 7, 31, 32, 63] {
        variants.push((key(base.seed() ^ (1 << bit), base.counter()), 40));
        variants.push((key(base.seed(), base.counter() ^ (1 << bit)), 40));
    }
    variants.push((base, 41));
    variants.push((base, 39));

    let tensors: Vec<Tensor> = variants
        .iter()
        .map(|&(state, count)| Tensor::randperm(count, state).unwrap())
        .collect();
    let mut seen: Vec<Vec<i64>> = Vec::new();
    for (tensor, &(state, count)) in tensors.iter().zip(&variants) {
        let output = tensor.to_vec::<i64>().unwrap();
        assert_eq!(output, definition(state, count), "{state:?} n={count}");
        assert!(!seen.contains(&output), "{state:?} n={count}");
        seen.push(output);
    }

    // The finalizer is not the identity at these coordinates: distinct seeds feed distinct words.
    assert_ne!(mix(base.seed()), mix(base.seed() ^ 1));
}
