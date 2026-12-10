//! Whole-product schedules: which feed a product gets and how its tiles follow the caches.

use super::super::*;
use crate::kernel::TileFeed;

const L1: u64 = 48 * 1024;
const L2: u64 = 3 * 1024 * 1024;

fn spec(shape: (usize, usize, usize), dtype_bytes: u16, feed: TileFeed) -> MatmulSpec {
    let (rows, columns, k) = shape;
    MatmulSpec {
        isa: IsaLane::Avx2,
        jobs: rows,
        worker_limit: 4,
        batch: 1,
        rows,
        columns,
        k,
        dtype_bytes,
        blocked: true,
        l1_bytes: Some(L1),
        l2_bytes: Some(L2),
        l3_bytes: Some(36 * 1024 * 1024),
        hybrid_or_unknown: true,
        proposal: Proposal::SEED,
        feed,
    }
}

fn in_place(columns: usize, dtype_bytes: u16) -> TileFeed {
    TileFeed::InPlace {
        right_row_bytes: columns as u64 * u64::from(dtype_bytes),
    }
}

fn serial(spec: MatmulSpec) -> KernelConfiguration {
    matmul_candidates(spec).as_slice()[0]
}

#[test]
fn operands_read_in_place_stay_live_at_every_width() {
    let live = serial(spec((1000, 1000, 1000), 4, in_place(1000, 4)));
    assert_eq!(live.identity().name(), "serial-mnk-avx2-6x16-direct");
    assert_eq!(live.packing(), PackingChoice::Direct);
    assert_eq!(live.resources().scratch_bytes(), 0);
    // 32 K terms per sweep over an output block that fills half of L2.
    assert_eq!((live.tile_k(), live.tile_n()), (32, 1008));
    assert!(u64::from(live.tile_m()) * u64::from(live.tile_n()) * 4 <= L2 / 2);

    // Right rows 2048 bytes apart share two places in every L1 set. Live sweeps still lead,
    // and the pack stays a candidate the tuner may adopt on a cache with fewer ways.
    for (shape, bytes, names) in [
        (
            (512usize, 512usize, 512usize),
            4u16,
            ("serial-mnk-avx2-6x16-direct", "serial-mnk-avx2-6x16-packed"),
        ),
        (
            (1024, 1024, 1024),
            4,
            ("serial-mnk-avx2-6x16-direct", "serial-mnk-avx2-6x16-packed"),
        ),
        (
            (256, 256, 256),
            8,
            ("serial-mnk-avx2-6x8-direct", "serial-mnk-avx2-6x8-packed"),
        ),
    ] {
        let set = matmul_candidates(spec(shape, bytes, in_place(shape.1, bytes)));
        assert_eq!(set.as_slice()[0].identity().name(), names.0);

        let packed = set
            .as_slice()
            .iter()
            .find(|item| item.identity().name() == names.1)
            .expect("packed candidate");
        assert!(!packed.force_only(), "{} is tunable", names.1);
        assert!(packed.work().issued_bytes() >= set.as_slice()[0].work().issued_bytes());

        // One right panel of two vectors per K term stays within half of L1.
        let panel = u64::from(packed.tile_k()) * u64::from(packed.nr()) * u64::from(bytes);
        assert!(panel <= L1 / 2, "{} panel {panel}", names.1);
        assert_eq!(packed.tile_n() % packed.nr(), 0);
        assert_eq!(packed.tile_m() % packed.mr(), 0);

        let team = set
            .as_slice()
            .iter()
            .find(|item| item.workers() == 4 && !item.force_only())
            .expect("four-worker team");
        assert_eq!(team.identity().name(), "team4-mnk-edge-tile");
    }
}

#[test]
fn few_rows_and_single_columns_stay_live() {
    // Too few row strips to repay a pack: a short sweep keeps colliding rows apart.
    let skinny = serial(spec((4, 512, 2048), 4, in_place(512, 4)));
    assert_eq!(skinny.identity().name(), "serial-mnk-avx2-short-m");
    assert_eq!(
        (skinny.packing(), skinny.tile_k()),
        (PackingChoice::Direct, 8)
    );

    // Its sweeps reload an output block that never leaves L1, so the traffic it streams is
    // each operand and the output once, however short the sweeps are.
    assert_eq!(
        skinny.work().issued_bytes(),
        4 * (4 * 2048 + 2048 * 512 + 4 * 512)
    );

    // An outer product has one K term: nothing a pack could save, so the live form never
    // claims more traffic than the packed candidate and keeps leading.
    let outer = matmul_candidates(spec((1024, 1024, 1), 4, in_place(1024, 4)));
    assert_eq!(outer.as_slice()[0].packing(), PackingChoice::Direct);
    for candidate in outer.as_slice() {
        assert!(candidate.work().issued_bytes() >= outer.as_slice()[0].work().issued_bytes());
    }

    let vector = serial(spec((1024, 1, 1024), 4, in_place(1, 4)));
    assert_eq!(vector.identity().name(), "serial-mnk-avx2-gemv");
    assert_eq!(vector.packing(), PackingChoice::Direct);

    // One column is summed on the canonical tree, so its K tile is a leaf block of the
    // tree whatever the caches, and it is never packed.
    for (bytes, terms) in [(4u16, 1024u16), (8, 512)] {
        let dot = serial(spec((1, 1, 65536), bytes, in_place(1, bytes)));
        assert_eq!(dot.identity().name(), "serial-mnk-avx2-gemv");
        assert_eq!(
            (dot.packing(), dot.tile_k()),
            (PackingChoice::Direct, terms)
        );
    }
}

#[test]
fn strided_operands_pack_and_both_forms_stay_forceable() {
    let strided = matmul_candidates(spec(
        (300, 300, 300),
        4,
        TileFeed::Strided {
            left: false,
            right: true,
        },
    ));
    assert_eq!(
        strided.as_slice()[0].identity().name(),
        "serial-mnk-avx2-6x16-packed"
    );

    // Deep enough for many K panels: the direct form of a strided feed is not swept live,
    // so it claims no less traffic than the pack and the pack keeps leading.
    let deep = matmul_candidates(spec(
        (16, 128, 8193),
        4,
        TileFeed::Strided {
            left: false,
            right: true,
        },
    ));
    let direct = deep
        .as_slice()
        .iter()
        .find(|item| item.packing() == PackingChoice::Direct && item.workers() == 1)
        .expect("direct alternative");
    assert_eq!(deep.as_slice()[0].packing(), PackingChoice::SharedPanel);
    assert!(direct.work().issued_bytes() >= deep.as_slice()[0].work().issued_bytes());

    let live = matmul_candidates(spec((300, 300, 300), 4, in_place(300, 4)));
    let packed = live
        .as_slice()
        .iter()
        .find(|item| item.identity().name() == "serial-mnk-avx2-6x16-packed")
        .expect("packed alternative");
    assert!(packed.force_only());
}

#[test]
fn live_teams_count_every_matrix_of_a_batch() {
    let mut batch = spec((128, 128, 64), 4, in_place(128, 4));
    batch.batch = 96;
    batch.jobs = 96 * 128;

    let set = matmul_candidates(batch);
    let team = set
        .as_slice()
        .iter()
        .find(|item| item.workers() == 4 && !item.force_only())
        .expect("four-worker team");
    assert_eq!(team.identity().name(), "team4-mnk-edge-tile");
}

/// Cache budgets a planner run may see, `(l1, l2, l3)` with `None` for a level that was
/// not detected: a small core without a last-level cache, a mid one, this host's, and
/// nothing detected.
const BUDGETS: [(&str, [Option<u64>; 3]); 4] = [
    ("small", [Some(32 << 10), Some(256 << 10), None]),
    ("mid", [Some(32 << 10), Some(1 << 20), Some(16 << 20)]),
    ("host", [Some(L1), Some(L2), Some(36 << 20)]),
    ("unknown", [None, None, None]),
];

/// `spec` as a planner run under `budget` and a worker limit sees it.
fn budgeted(spec: MatmulSpec, budget: [Option<u64>; 3], worker_limit: u32) -> MatmulSpec {
    MatmulSpec {
        l1_bytes: budget[0],
        l2_bytes: budget[1],
        l3_bytes: budget[2],
        worker_limit,
        ..spec
    }
}

/// Every feed, element width, cache budget and worker limit gets schedules whose teams
/// respect the limit, whose tiles are never empty, and whose packs and live output blocks
/// stay inside the cache level they are sized for.
#[test]
fn every_cache_budget_and_worker_limit_gets_schedules_that_fit() {
    let right = TileFeed::Strided {
        left: false,
        right: true,
    };
    let left = TileFeed::Strided {
        left: true,
        right: false,
    };
    let shapes = [
        (8usize, 8usize, 8usize),
        (4, 1536, 512),
        (1, 1536, 512),
        (512, 512, 512),
        (64, 4096, 1024),
        (4096, 16, 32),
        (2048, 2048, 2048),
    ];

    for (label, budget) in BUDGETS {
        let l1 = budget[0].unwrap_or(32 << 10);
        let l2 = budget[1].unwrap_or(256 << 10);

        for (bytes, limit) in [(4u16, 1u32), (4, 2), (4, 4), (4, 16), (8, 2), (8, 16)] {
            for shape in shapes {
                let feeds = [in_place(shape.1, bytes), right, left, TileFeed::Across];
                for feed in feeds {
                    let set = matmul_candidates(budgeted(spec(shape, bytes, feed), budget, limit));
                    let case = format!("{label} {shape:?} {bytes} bytes {feed:?} limit {limit}");
                    assert_eq!(set.as_slice()[0].workers(), 1, "{case}");

                    for item in set.as_slice() {
                        let name = item.identity().name();
                        let (rows, columns, terms) = (
                            u64::from(item.tile_m()),
                            u64::from(item.tile_n()),
                            u64::from(item.tile_k()),
                        );
                        assert!(item.workers() <= limit, "{case} {name}");
                        assert!(rows >= 1 && columns >= 1 && terms >= 1, "{case} {name}");

                        let element = u64::from(bytes);
                        if item.packing() == PackingChoice::Direct {
                            assert_eq!(item.resources().scratch_bytes(), 0, "{case} {name}");
                            // A live output block is revisited by every sweep from L2.
                            if matches!(feed, TileFeed::InPlace { .. }) && shape.1 > 1 {
                                let block = rows.min(shape.0 as u64) * columns * element;
                                assert!(block <= l2 / 2 + 12 * columns * element, "{case} {name}");
                            }
                        } else {
                            // One right panel, two vectors a K term, stays in half of
                            // L1, and the window every row block rereads in half of L2
                            // unless a last-level cache is known to hold 512 columns.
                            let panel = terms * 64;
                            assert!(panel <= l1 / 2 || terms == 8, "{case} {name}");
                            let window = terms * columns * element;
                            let known = budget[2].is_some() && columns <= 512;
                            assert!(window <= l2 / 2 || known, "{case} {name}: {window}");
                        }
                    }
                }
            }
        }
    }
}

/// Tiles follow the budget: a smaller L1 never deepens a packed panel, a smaller L2 never
/// widens a pack window or a live block, and a few rows across the right operand pack
/// nothing under any budget.
#[test]
fn tiles_shrink_with_the_cache_budget() {
    let right = TileFeed::Strided {
        left: false,
        right: true,
    };
    let tiles = |feed: TileFeed, shape: (usize, usize, usize), budget: [Option<u64>; 3]| {
        let item = serial(budgeted(spec(shape, 4, feed), budget, 4));
        (item.packing(), item.tile_k(), item.tile_n(), item.tile_m())
    };
    let [small, mid, host, unknown] = BUDGETS.map(|(_, budget)| budget);
    let shape = (2048, 2048, 2048);

    let packed = [small, mid, host].map(|budget| tiles(right, shape, budget));
    assert!(
        packed
            .iter()
            .all(|item| item.0 == PackingChoice::SharedPanel)
    );
    assert!(packed[0].1 <= packed[1].1 && packed[1].1 <= packed[2].1);
    assert!(packed[0].2 <= packed[1].2 && packed[1].2 <= packed[2].2);
    // Nothing detected plans as the small budget does: the safe side of every level.
    assert_eq!(tiles(right, shape, unknown), packed[0]);

    let live = [small, mid, host].map(|budget| tiles(in_place(2048, 4), shape, budget));
    assert!(live.iter().all(|item| item.0 == PackingChoice::Direct));
    let block = |item: &(PackingChoice, u16, u16, u16)| u32::from(item.2) * u32::from(item.3);
    assert!(block(&live[0]) <= block(&live[1]) && block(&live[1]) <= block(&live[2]));
    assert_eq!(tiles(in_place(2048, 4), shape, unknown), live[0]);

    for budget in [small, mid, host, unknown] {
        for rows in [1usize, 2, 8] {
            let across = tiles(TileFeed::Across, (rows, 1536, 512), budget);
            assert_eq!(across.0, PackingChoice::Direct, "{rows} rows");
        }
    }
}

#[test]
fn held_scratch_is_declared_by_every_schedule_beside_its_packs() {
    let strided = TileFeed::Strided {
        left: false,
        right: true,
    };
    for spec in [
        spec((512, 128, 512), 4, strided),
        spec((64, 16, 64), 8, in_place(16, 8)),
    ] {
        let plain = matmul_candidates(spec);
        let held = matmul_candidates(spec).holding(4096);
        assert_eq!(plain.len(), held.len());

        for (plain, held) in plain.as_slice().iter().zip(held.as_slice()) {
            assert_eq!(plain.identity(), held.identity());
            assert_eq!(
                held.resources().scratch_bytes(),
                plain.resources().scratch_bytes() + 4096,
                "{}",
                plain.identity().name()
            );
            assert_eq!(
                held.resources().needs_barrier(),
                plain.resources().needs_barrier()
            );
        }
    }
}
