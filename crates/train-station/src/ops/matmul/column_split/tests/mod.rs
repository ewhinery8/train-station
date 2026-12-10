use super::{Cut, PARTS};
use crate::ops::shared::canonical::{combine_planned, reduce_blocks};

/// Every cut's subtrees recombine to the streaming counter's sum of the same blocks,
/// with values whose sum depends on the order of every addition.
#[test]
fn cut_subtrees_recombine_to_the_serial_tree() {
    let value = |block: usize| (block as f32 + 1.0).sqrt() * 1.000_123_4f32.powi(block as i32);

    for blocks in (1..200).chain([255, 256, 257, 1000, 1023, 1024, 1025, 4097]) {
        let serial = reduce_blocks((0, blocks), value);

        for workers in [2usize, 3, 4, 8] {
            let cut = Cut::of(blocks, workers);
            assert!(cut.parts <= PARTS, "{blocks} blocks, {workers} workers");
            assert!(cut.chunk.is_power_of_two());

            let parts: Vec<(usize, usize, f32)> = (0..cut.parts)
                .map(|part| {
                    let (lo, hi) = cut.span(part);
                    assert!(lo < hi && hi <= blocks);
                    (lo, hi, reduce_blocks((lo, hi), value))
                })
                .collect();
            assert_eq!(parts.last().map(|part| part.1), Some(blocks));

            let planned = combine_planned(blocks, &parts);
            let sums: Vec<f32> = parts.iter().map(|part| part.2).collect();
            let combined = cut.combine(&sums);
            assert_eq!(
                (planned.to_bits(), combined.to_bits()),
                (serial.to_bits(), serial.to_bits()),
                "{blocks} blocks, {workers} workers"
            );
        }
    }
}
