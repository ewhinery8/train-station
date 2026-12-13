//! The permutation-law judge: a non-bijection or a population far from the window fails, the
//! candidate's stream and another library's shuffle pass, and the identity, a reversal, a
//! rotation, a block-local and a half-shuffled permutation each fail at a size that resolves them.
use super::super::judge::holds;
use crate::correctness::randperm_typed::tests::faults::values;
use crate::correctness::randperm_typed::tests::{KEY, generator, scenario};
use crate::worker::WorkerOutcome;

const POPULATION: u64 = 65_536;

/// Another library's uniform shuffle: forward Fisher-Yates over a plain `%` of a 64-bit word
/// from a deterministic word stream.
fn other_shuffle(count: u64, seed: u64) -> Vec<i64> {
    let mut next = generator(seed);
    let mut output: Vec<i64> = (0..count as i64).collect();
    for index in 0..count - 1 {
        let other = index + next() % (count - index);
        output.swap(index as usize, other as usize);
    }

    output
}

fn judged(lanes: &[i64]) -> bool {
    holds(lanes.len() as u64, &values(lanes.len() as u64, lanes))
}

#[test]
fn randperm_typed_distribution_accepts_the_candidate_and_another_uniform_shuffle() {
    for count in [POPULATION, POPULATION + 1, 70_001, 100_003] {
        let candidate = scenario(KEY, count);
        assert!(
            candidate.judge(&crate::correctness::randperm_typed::tests::library(
                &candidate
            ))
        );
        let outcome = values(
            count,
            &crate::correctness::randperm_typed::tests::lanes(&candidate),
        );
        assert!(candidate.judge_distribution(&outcome), "{count}");
        for seed in [1, 99] {
            assert!(judged(&other_shuffle(count, seed)), "{count} seed {seed}");
        }
    }
}

#[test]
fn randperm_typed_distribution_rejects_structured_permutations() {
    let count = POPULATION as i64 + 1;
    let identity: Vec<i64> = (0..count).collect();
    assert!(!judged(&identity), "identity");
    let reversed: Vec<i64> = (0..count).rev().collect();
    assert!(!judged(&reversed), "reversal");
    let rotated: Vec<i64> = (0..count)
        .map(|index| (index + count / 3) % count)
        .collect();
    assert!(!judged(&rotated), "rotation");

    // Positions shuffled only inside their own sixteenth: every cell off the diagonal is empty.
    let block = count as usize / 16 + 1;
    let mut lanes: Vec<i64> = (0..count).collect();
    for chunk in lanes.chunks_mut(block) {
        let mut next = generator(chunk[0] as u64);
        for index in (1..chunk.len()).rev() {
            chunk.swap(index, (next() % (index as u64 + 1)) as usize);
        }
    }
    assert!(!judged(&lanes), "block-local");

    // Only the first half is shuffled; the second half keeps its identity.
    let half = count as usize / 2;
    let mut shuffled = other_shuffle(half as u64, 7);
    shuffled.extend(half as i64..count);
    assert!(!judged(&shuffled), "half shuffled");
}

#[test]
fn randperm_typed_distribution_requires_an_exact_bijection() {
    let count = POPULATION + 1;
    let honest = other_shuffle(count, 3);
    assert!(judged(&honest));

    let mut duplicate = honest.clone();
    duplicate[0] = duplicate[1];
    assert!(!judged(&duplicate), "duplicate");
    let mut outside = honest.clone();
    outside[5] = count as i64;
    assert!(!judged(&outside), "value equal to the count");
    let mut negative = honest.clone();
    negative[5] = -1;
    assert!(!judged(&negative), "negative value");
    assert!(!holds(
        count,
        &values(count - 1, &honest[..honest.len() - 1])
    ));
    assert!(!holds(count + 1, &values(count, &honest)), "count mismatch");

    // Below the window bound only the bijection is checked, so the identity is a permutation.
    let identity: Vec<i64> = (0..1000).collect();
    assert!(judged(&identity));
    assert!(judged(&[]));
    assert!(judged(&[0]));
    assert!(!judged(&[1]));
    assert!(!judged(&[0, 0]));

    // An error or foreign outcome is not a permutation.
    let failure = WorkerOutcome::Failure {
        kind: crate::ValidationErrorKind::Operation,
        message: String::new(),
        operation_kind: None,
        mutation_atomic: true,
    };
    assert!(!holds(3, &failure));
    assert!(!scenario(KEY, u64::MAX).judge_distribution(&values(2, &[1, 0])));
    assert!(!holds(1 << 61, &values(2, &[1, 0])));
}
