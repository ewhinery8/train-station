use super::{Leaf, index_at, indexed_extent, mask_at, operand_shapes};
use crate::worker::TimingPattern;

#[test]
fn leaves_follow_the_pattern_and_operation() {
    assert_eq!(
        TimingPattern::SelectIndex.select_leaves("gather"),
        Some(&[Leaf::F32, Leaf::I64][..])
    );
    assert_eq!(
        TimingPattern::SelectMask10.select_leaves("masked_fill"),
        Some(&[Leaf::F32, Leaf::Bool][..])
    );
    assert_eq!(
        TimingPattern::SelectIndex.select_leaves("scatter_add"),
        Some(&[Leaf::F32, Leaf::I64, Leaf::F32][..])
    );
    assert_eq!(
        TimingPattern::SelectMask50.select_leaves("masked_scatter"),
        Some(&[Leaf::F32, Leaf::Bool, Leaf::F32][..])
    );
    assert_eq!(TimingPattern::SelectMask50.select_leaves("scatter"), None);
    let (target, index) = ((2, [8, 4, 1]), (1, [6, 1, 1]));
    assert_eq!(
        operand_shapes("scatter", target, index),
        [target, index, index]
    );
    assert_eq!(
        operand_shapes("masked_scatter", target, index),
        [target, index, target]
    );
    assert_eq!(operand_shapes("gather", target, index), [target, index]);
    assert_eq!(
        TimingPattern::SelectIndex.select_leaves("masked_select"),
        None
    );
    assert_eq!(TimingPattern::SelectMask50.select_leaves("gather"), None);
    assert_eq!(TimingPattern::Repeated.select_leaves("gather"), None);
}

#[test]
fn indices_stay_inside_the_extent_and_masks_hit_their_density() {
    assert!((0..10_000).all(|i| (0..7).contains(&index_at(i, 7))));
    assert_eq!(index_at(5, 0), 0);
    for percent in [10u64, 50, 90] {
        let hits = (0..100_000)
            .map(|i| u64::from(mask_at(i, percent)))
            .sum::<u64>();
        let observed = hits as f64 / 1000.0;
        assert!(
            (observed - percent as f64).abs() < 1.0,
            "{percent}: {observed}"
        );
    }
}

#[test]
fn the_indexed_extent_wraps_a_negative_dim() {
    let dims = [50_000, 256, 1];
    assert_eq!(indexed_extent(&0i64.to_le_bytes(), 2, dims), Some(50_000));
    assert_eq!(indexed_extent(&(-1i64).to_le_bytes(), 2, dims), Some(256));
    assert_eq!(indexed_extent(&2i64.to_le_bytes(), 2, dims), None);
    assert_eq!(indexed_extent(&[], 2, dims), None);
}
