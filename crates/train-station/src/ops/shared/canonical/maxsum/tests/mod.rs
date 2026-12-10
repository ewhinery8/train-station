use super::{MaxSum, block_max_sum, canonical_max_sum, combine_max_sum, reduce_range};
use crate::ops::shared::canonical::split_point;

/// Max-sum of block indices `[lo, hi)`. A fresh streaming counter matches `T` on that sequence.
fn max_sum_span(n: usize, lo: usize, hi: usize, load: impl Fn(usize) -> f32) -> MaxSum {
    reduce_range(lo, hi, |block| block_max_sum(n, block, &load))
}

/// `T(0, blocks)` split. `blocks >= 2`.
fn max_sum_split(blocks: usize) -> usize {
    split_point(blocks)
}

#[test]
fn negative_infinity_blocks_contribute_zero_beside_finite_blocks() {
    let block = super::BLOCK;
    for finite_at in [0, block - 1, block, 2 * block + 5, 3 * block - 1] {
        let mut values = vec![f32::NEG_INFINITY; 3 * block];
        values[finite_at] = 2.0;
        let other = (finite_at + block) % values.len();
        values[other] = 2.0;

        let stats = canonical_max_sum(values.len(), |index| values[index]);

        assert_eq!(stats.max, 2.0, "{finite_at}");
        assert_eq!(stats.sum, 2.0, "{finite_at}");
    }

    let all = vec![f32::NEG_INFINITY; 2 * block];
    let stats = canonical_max_sum(all.len(), |index| all[index]);

    assert_eq!(stats.max, f32::NEG_INFINITY);
    assert_eq!(stats.sum, 0.0);
}

#[test]
fn within_row_split_matches_the_full_tree() {
    let values: Vec<f32> = (0..3000)
        .map(|index| ((index * 17) % 97) as f32 - 40.0)
        .collect();

    let full = canonical_max_sum(values.len(), |index| values[index]);
    let blocks = values.len().div_ceil(super::BLOCK);
    let mid = max_sum_split(blocks);
    let left = max_sum_span(values.len(), 0, mid, |index| values[index]);
    let right = max_sum_span(values.len(), mid, blocks, |index| values[index]);
    let joined = combine_max_sum(left, right);

    assert_eq!(joined.max.to_bits(), full.max.to_bits());
    assert_eq!(joined.sum.to_bits(), full.sum.to_bits());
}
