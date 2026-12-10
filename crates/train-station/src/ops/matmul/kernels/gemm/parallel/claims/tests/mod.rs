use std::sync::atomic::AtomicUsize;

use super::{Cells, Spread, claim, full_rounds, uneven};

#[test]
fn every_unit_is_claimed_once_by_static_and_dynamic_teams() {
    // Few units, a unit per claim, and enough for a claim to take several.
    for total in [0, 1, 3, 4, 31, 32, 33, 4096, 4099] {
        for workers in [2, 4] {
            for dynamic in [false, true] {
                let counter = AtomicUsize::new(0);
                let counter = dynamic.then_some(&counter);
                let claimed: Vec<Vec<usize>> = std::thread::scope(|scope| {
                    let ranks: Vec<_> = (0..workers)
                        .map(|rank| {
                            scope.spawn(move || {
                                let mut units = Vec::new();
                                claim(counter, (rank, workers, total), |unit| units.push(unit));
                                units
                            })
                        })
                        .collect();
                    ranks.into_iter().map(|rank| rank.join().unwrap()).collect()
                });

                let mut every: Vec<usize> = claimed.iter().flatten().copied().collect();
                every.sort_unstable();
                assert!(every.iter().copied().eq(0..total), "{total} {workers}");

                if !dynamic {
                    // Contiguous runs in rank order, within one unit of equal.
                    let flat: Vec<usize> = claimed.iter().flatten().copied().collect();
                    assert!(flat.iter().copied().eq(0..total));
                    for units in &claimed {
                        assert!(units.len().abs_diff(total / workers) <= 1);
                    }
                }
            }
        }
    }
}

#[test]
fn few_units_that_leave_a_partial_round_are_uneven() {
    for (units, workers, expected) in [
        (0, 4, false),
        (1, 4, true),
        (4, 4, false),
        (6, 4, true),
        (31, 4, true),
        // Eight units for each worker hide the partial round.
        (33, 4, false),
        (3, 2, true),
        (15, 2, true),
        (17, 2, false),
    ] {
        assert_eq!(uneven(units, workers), expected, "{units} {workers}");
    }

    // The multiple of blocks that fills the rounds beside `across` others.
    for (workers, across, multiple) in [
        (4, 1, 4),
        (4, 2, 2),
        (4, 3, 4),
        (4, 4, 1),
        (4, 6, 2),
        (4, 33, 1),
        (2, 1, 2),
        (2, 3, 2),
        (2, 4, 1),
    ] {
        assert_eq!(full_rounds(workers, across), multiple, "{workers} {across}");
    }
}

#[test]
fn spread_blocks_cover_an_extent_within_a_tile_of_each_other() {
    // `(extent, tile)`, the longest block, the multiple and the count of blocks.
    for (span, longest, multiple, count) in [
        ((1024, 6), 60, 4, 20),
        ((512, 6), 24, 4, 24),
        // One block becomes one for each worker, and never more than there are tiles.
        ((64, 6), 510, 4, 4),
        ((13, 6), 510, 4, 3),
        ((6, 6), 510, 4, 1),
        ((0, 6), 510, 4, 0),
        ((67, 16), 16, 1, 5),
        ((700, 16), 512, 1, 2),
        // A block shorter than a tile is the tile.
        ((10, 6), 4, 1, 3),
    ] {
        let spread = Spread::new(span, longest, multiple);
        assert_eq!(spread.count(), count, "{span:?} {longest} {multiple}");

        let tile = span.1.min(longest);
        let blocks: Vec<_> = (0..count).map(|index| spread.block(index)).collect();
        let mut next = 0;
        for &(first, length) in &blocks {
            assert_eq!(first, next, "{span:?}");
            assert!(length > 0 && length <= longest.max(tile), "{span:?}");
            next = first + length;
        }
        assert_eq!(next, span.0, "{span:?}");

        // Every block but the last, which the extent cuts, is whole tiles.
        let whole = &blocks[..count.saturating_sub(1)];
        let longest = whole.iter().map(|block| block.1).max().unwrap_or(0);
        let shortest = whole.iter().map(|block| block.1).min().unwrap_or(0);
        assert!(longest - shortest <= tile, "{span:?}");
        assert!(whole.iter().all(|block| block.1 % tile == 0), "{span:?}");
    }
}

#[test]
fn claims_of_cells_cover_every_row_of_every_lane_once() {
    // `(rows, strip)`, `(columns, tile, widest)` and the matrices of a call.
    for (tall, wide, batch) in [
        ((45usize, 6usize), (67usize, 16usize, 48usize), 1usize),
        ((64, 6), (64, 16, 32), 3),
        ((7, 6), (700, 16, 176), 1),
        ((1300, 6), (7, 16, 16), 5),
        ((6, 6), (100, 16, 16), 2),
    ] {
        let columns = Spread::new((wide.0, wide.1), wide.2, 1);
        let cells = Cells {
            columns,
            lanes: columns.count() * batch,
            strips: tall.0.div_ceil(tall.1),
            strip: tall.1,
            rows: tall.0,
        };

        // Equal shares, whole lanes, and row blocks of at most `tallest` strips.
        for (units, tallest) in [
            (4, usize::MAX),
            (2, 3),
            (cells.lanes, usize::MAX),
            (cells.lanes * 2, 1),
            (cells.lanes * cells.strips, 1),
        ] {
            let mut covered = vec![0u8; batch * tall.0 * wide.0];
            for unit in 0..units {
                cells.pieces((unit, units, tallest), |matrix, (rows, across)| {
                    assert!(rows.1 > 0 && rows.1 <= tallest.saturating_mul(tall.1));
                    assert_eq!(rows.0 % tall.1, 0);
                    for row in rows.0..rows.0 + rows.1 {
                        for column in across.0..across.0 + across.1 {
                            covered[(matrix * tall.0 + row) * wide.0 + column] += 1;
                        }
                    }
                });
            }
            assert!(
                covered.iter().all(|&count| count == 1),
                "{tall:?} {wide:?} {batch} {units} {tallest}"
            );
        }
    }
}
