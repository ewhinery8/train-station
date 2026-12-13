use super::super::elementwise::elementwise_work;
use super::super::*;

/// A linear-shaped AVX2 F32 product on four workers of unknown core classes.
fn team_spec(shape: (usize, usize, usize, usize)) -> MatmulSpec {
    let (batch, rows, columns, k) = shape;
    MatmulSpec {
        isa: IsaLane::Avx2,
        jobs: batch * rows,
        worker_limit: 4,
        batch,
        rows,
        columns,
        k,
        dtype_bytes: 4,
        blocked: true,
        l1_bytes: None,
        l2_bytes: None,
        l3_bytes: None,
        hybrid_or_unknown: true,
        proposal: Proposal::SEED,
        feed: crate::kernel::TileFeed::PerTile,
    }
}

/// The widest team a seed set offers without force: the first stored of that width.
fn widest(set: &ConfigurationSet) -> KernelConfiguration {
    *set.as_slice()
        .iter()
        .rev()
        .filter(|item| !item.force_only())
        .max_by_key(|item| item.workers())
        .expect("serial")
}

#[test]
fn matmul_payback_boundaries_keep_forced_teams_and_bind_complete_schedules() {
    use PackingChoice::{Direct, PrivatePanel, SharedPanel};

    // `(batch, rows, columns, k)`, the widest team and what its workers pack.
    for (shape, expected, packing) in [
        // Nothing packed, tiles claimed: 512 Ki flops with one row more for reading the
        // right operand, and four tiles for each pair of workers.
        ((1, 4, 128, 409), 1, Direct),
        ((1, 4, 128, 410), 4, Direct),
        ((1, 1, 512, 255), 1, Direct),
        ((1, 1, 512, 256), 4, Direct),
        ((1, 3, 128, 683), 2, Direct),
        ((1, 4, 128, 683), 4, Direct),
        ((4, 6, 128, 32), 1, Direct),
        ((16, 6, 128, 512), 4, Direct),
        ((1, 128, 128, 1), 1, Direct),
        // Private panels pay while what they pack again is within half of what each added
        // worker brings. One window is packed once more for each added worker, sixteen
        // rows' use each time: 32 rows repay that and 31 do not.
        ((1, 31, 16, 600), 1, SharedPanel),
        ((1, 32, 16, 600), 4, PrivatePanel),
        // Three register tiles of columns make two whole windows and not four.
        ((1, 8, 48, 1400), 2, PrivatePanel),
        ((1, 8, 128, 512), 4, PrivatePanel),
        ((1, 128, 128, 511), 4, PrivatePanel),
        ((2, 8, 128, 512), 4, PrivatePanel),
        ((16, 8, 128, 512), 4, PrivatePanel),
        // Matrices large enough for the barriers of a shared pack keep private panels
        // that pack less than a tenth again.
        ((1, 512, 128, 256), 4, PrivatePanel),
        ((1, 1024, 512, 512), 4, PrivatePanel),
    ] {
        let set = matmul_candidates(team_spec(shape));
        let team = widest(&set);
        assert_eq!(team.workers(), expected, "{shape:?}");
        assert_eq!(team.packing(), packing, "{shape:?}");

        let forced = *set
            .as_slice()
            .iter()
            .find(|item| item.workers() == 4)
            .expect("checked forced team");
        let (bound, reason) =
            bind_configuration(forced, set.as_slice(), (1, None)).expect("serial rebind");
        assert_eq!(bound.workers(), 1);
        assert!(!bound.force_only());
        assert_eq!(reason, FallbackReason::SmallerGrant);
        let (rebound, _) = bind_configuration(forced, set.as_slice(), (4, None)).unwrap();
        assert!(!rebound.force_only() && rebound.workers() <= expected);
        let named = ForcedSchedule {
            name: forced.identity().name(),
            workers: 4,
            version: None,
        };
        let (bound, _) = bind_configuration(forced, set.as_slice(), (4, Some(named))).unwrap();
        assert_eq!(bound, forced);
        assert!(bind_configuration(forced, set.as_slice(), (1, Some(named))).is_err());
    }
}

#[test]
fn private_windows_cost_least_and_declare_every_workers_pack() {
    // `(batch, rows, columns, k)` and the columns of a window: the count of windows that
    // packs least again, between a left block for every window and a right window for
    // every share that ends inside one.
    for (shape, columns) in [
        // Few rows: whole windows, one for each worker.
        ((1, 8, 128, 512), 32),
        ((1, 64, 1536, 512), 384),
        // Two windows, each shared by two workers.
        ((1, 128, 128, 512), 64),
        ((1, 45, 67, 300), 48),
        // Many rows: one window shared by rows.
        ((1, 1024, 512, 512), 512),
        // A batch gives every matrix the windows that fill the team's rounds.
        ((2, 8, 128, 512), 64),
        ((3, 8, 128, 512), 32),
        ((16, 8, 128, 512), 128),
        // Five tall matrices: sharing their rows packs less than four windows of each.
        ((5, 128, 64, 64), 64),
    ] {
        let spec = team_spec(shape);
        let set = matmul_candidates(spec);
        let team = widest(&set);
        let serial = set.as_slice()[0];
        assert_eq!(team.workers(), 4, "{shape:?}");
        assert_eq!(team.packing(), PackingChoice::PrivatePanel, "{shape:?}");
        assert_eq!(team.tile_n(), columns, "{shape:?}");
        // The row block keeps its serial size: a worker runs every block of its window.
        assert_eq!(team.tile_m(), serial.tile_m(), "{shape:?}");

        let (workers, panel) = (u64::from(team.workers()), u64::from(team.tile_k()));
        let left = (u64::from(team.tile_m()) * panel * workers * 4).next_multiple_of(64);
        let right = (panel * u64::from(team.tile_n()) * 4).next_multiple_of(64);
        assert_eq!(team.resources().scratch_bytes(), left + right * workers);
    }
}

#[test]
fn packed_teams_weigh_the_operand_that_is_slow_to_pack() {
    use PackingChoice::{PrivatePanel, SharedPanel};
    let strided = |left, right| crate::kernel::TileFeed::Strided { left, right };

    // The whole-product drivers read a left operand in place and copy a right one whose
    // columns are adjacent; only a strided operand is slow to pack.
    for (feed, shape, packing, columns) in [
        // Column windows cost nothing, and a share of rows a strided right window.
        (strided(false, true), (1, 256, 64, 64), PrivatePanel, 16),
        (strided(false, true), (1, 1024, 512, 512), PrivatePanel, 128),
        // A strided left operand is packed for every window: one window, shared by rows.
        (strided(true, false), (1, 512, 512, 512), PrivatePanel, 512),
        // Both strided: private panels pack more than a tenth again until the rows are
        // many, so a matrix of 32 Mi flops shares one pack.
        (strided(true, true), (1, 1024, 512, 512), PrivatePanel, 512),
        (strided(true, true), (1, 512, 512, 512), SharedPanel, 512),
        (strided(true, true), (1, 256, 256, 256), SharedPanel, 256),
        (strided(true, true), (1, 256, 256, 255), PrivatePanel, 128),
    ] {
        // A last-level cache is known, so a pack window may be wider than L2 holds.
        let set = matmul_candidates(MatmulSpec {
            feed,
            l3_bytes: Some(16 << 20),
            ..team_spec(shape)
        });
        let team = widest(&set);
        assert_eq!(team.workers(), 4, "{feed:?} {shape:?}");
        assert_eq!(team.packing(), packing, "{feed:?} {shape:?}");
        assert_eq!(team.tile_n(), columns, "{feed:?} {shape:?}");
    }
}

#[test]
fn a_vector_kernel_offers_every_team_the_scalar_kernel_does() {
    // The scalar kernel's team must never be the widest schedule of a product.
    for batch in [1, 2, 3, 5, 64] {
        for rows in [1, 6, 7, 64, 128, 171, 191, 192, 512, 4096] {
            for columns in [2, 16, 17, 48, 64, 512] {
                for k in [8, 512, 4096] {
                    let vector = team_spec((batch, rows, columns, k));
                    let scalar = MatmulSpec {
                        isa: IsaLane::Scalar,
                        blocked: false,
                        ..vector
                    };
                    for feed in [
                        crate::kernel::TileFeed::PerTile,
                        crate::kernel::TileFeed::Strided {
                            left: false,
                            right: true,
                        },
                        crate::kernel::TileFeed::InPlace {
                            right_row_bytes: 4 * columns as u64,
                        },
                    ] {
                        let offered = widest(&matmul_candidates(MatmulSpec { feed, ..vector }));
                        let floor = widest(&matmul_candidates(MatmulSpec { feed, ..scalar }));
                        assert!(
                            offered.workers() >= floor.workers(),
                            "{:?} {feed:?}",
                            (batch, rows, columns, k)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn matmul_cost_grows_with_k_for_a_fixed_output() {
    let base = MatmulSpec {
        isa: IsaLane::Avx2,
        jobs: 64,
        worker_limit: 1,
        batch: 1,
        rows: 64,
        columns: 64,
        k: 8,
        dtype_bytes: 4,
        blocked: true,
        l1_bytes: None,
        l2_bytes: None,
        l3_bytes: None,
        hybrid_or_unknown: false,
        proposal: Proposal::SEED,
        feed: crate::kernel::TileFeed::PerTile,
    };
    let short = matmul_candidates(base);
    let long = matmul_candidates(MatmulSpec {
        k: 256,
        proposal: Proposal::SEED,
        ..base
    });
    let short_work = short.as_slice()[0].work();
    let long_work = long.as_slice()[0].work();
    assert!(long_work.flops() > short_work.flops());
    assert!(long_work.issued_bytes() > short_work.issued_bytes());
    assert!(long_work.issued_bytes() >= long_work.logical_bytes() / 4);
    assert!(!short_work.cache_known());
    let fitted = matmul_candidates(MatmulSpec {
        l2_bytes: Some(32 * 1024),
        proposal: Proposal::SEED,
        ..base
    });
    assert!(fitted.as_slice()[0].work().cache_known());
    assert!(fitted.as_slice()[0].tile_k() > 0);
    assert!(fitted.as_slice()[0].mr() > 0);
}

#[test]
fn narrow_isa_beats_a_wide_lane_on_a_short_vector() {
    let scalar = elementwise_work(
        ElementwiseSpec {
            isa: IsaLane::Scalar,
            span: LiveSpan::Packed,
            numel: 3,
            worker_limit: 1,
            flops_per_element: 1,
            logical_bytes: 36,
            issued_bytes: 36,
            cache_bytes: 36,
            dtype_bytes: 4,
            proposal: Proposal::SEED,
        },
        IsaLane::Scalar,
        1,
    );
    let wide = elementwise_work(
        ElementwiseSpec {
            isa: IsaLane::Avx512,
            span: LiveSpan::Packed,
            numel: 3,
            worker_limit: 1,
            flops_per_element: 1,
            logical_bytes: 36,
            issued_bytes: 36,
            cache_bytes: 36,
            dtype_bytes: 4,
            proposal: Proposal::SEED,
        },
        IsaLane::Avx512,
        1,
    );
    let scalar_cost = estimate_cost(CostInput::from_work(1, scalar, true));
    let wide_cost = estimate_cost(CostInput::from_work(1, wide, true));
    assert!(scalar_cost.ranking() < wide_cost.ranking());
    assert!(!wide_cost.peak_known());
}

#[test]
fn blocked_issued_bytes_count_register_reloads() {
    let spec = MatmulSpec {
        isa: IsaLane::Avx2,
        jobs: 64,
        worker_limit: 1,
        batch: 1,
        rows: 64,
        columns: 64,
        k: 32,
        dtype_bytes: 4,
        blocked: true,
        l1_bytes: None,
        l2_bytes: None,
        l3_bytes: None,
        hybrid_or_unknown: false,
        proposal: Proposal::SEED,
        feed: crate::kernel::TileFeed::PerTile,
    };
    let work = matmul_candidates(spec).as_slice()[0].work();
    let packed = 64u64 * 32 * 4 + 32 * 64 * 4 + 64 * 64 * 4;
    assert!(work.issued_bytes() >= packed / 2);
    assert!(work.cache_bytes() > 0);
    assert!(!work.bandwidth_known());
    assert!(!work.peak_known());
    let tail = matmul_candidates(MatmulSpec {
        rows: 4,
        columns: 3,
        k: 2,
        jobs: 4,
        proposal: Proposal::SEED,
        ..spec
    });
    let tail_work = tail.as_slice()[0].work();
    assert!(tail_work.issued_bytes() > 0);
}

/// A wide host offers classes of 16 and 32 workers; a matmul body holds eight ranks at
/// its panel barrier, so no proposal may ask for more. A 256-cube problem is the first
/// whose flops and rows admit sixteen, and a worker panicking past the barrier's slots
/// would have left the whole team waiting.
#[test]
fn matmul_proposals_never_exceed_the_barrier_of_the_panel_body() {
    use crate::runtime::{ClassTopology, WorkerClasses};
    let classes = WorkerClasses::derive(ClassTopology {
        logical: 64,
        physical: Some(32),
        domains: &[16],
        performance: None,
        quota: None,
    });
    assert!(classes.contains(16) && classes.contains(32), "{classes:?}");
    for edge in [256usize, 512, 1024, 4096] {
        let mut widest = 0;
        for page in 0..8u8 {
            let set = matmul_candidates(MatmulSpec {
                isa: IsaLane::Avx2,
                jobs: edge,
                worker_limit: 64,
                batch: 1,
                rows: edge,
                columns: edge,
                k: edge,
                dtype_bytes: 4,
                blocked: true,
                l1_bytes: None,
                l2_bytes: None,
                l3_bytes: None,
                hybrid_or_unknown: false,
                proposal: Proposal {
                    mode: ConfigurationMode::Propose { page },
                    classes,
                    team_bytes_kib: 64,
                },
                feed: crate::kernel::TileFeed::PerTile,
            });
            for item in set.as_slice() {
                widest = widest.max(item.workers());
            }
        }
        assert!(
            (2..=MATMUL_TEAM_LIMIT).contains(&widest),
            "{edge}: widest proposed matmul team {widest}"
        );
    }
}

/// The seed set of an F32 product of `shape` on `isa` under a limit of `limit` workers.
fn seed_under(isa: IsaLane, shape: (usize, usize, usize, usize), limit: u32) -> ConfigurationSet {
    matmul_candidates(MatmulSpec {
        isa,
        worker_limit: limit,
        blocked: isa != IsaLane::Scalar,
        l1_bytes: Some(48 * 1024),
        l2_bytes: Some(2 * 1024 * 1024),
        l3_bytes: Some(32 * 1024 * 1024),
        ..team_spec(shape)
    })
}

/// The widest team a square AVX2 product of `edge` offers without force under `limit`.
fn widest_team(edge: usize, limit: u32) -> u32 {
    widest(&seed_under(IsaLane::Avx2, (1, edge, edge, edge), limit)).workers()
}

#[test]
fn matmul_teams_widen_with_the_flops_of_each_worker() {
    // 2 * 128^3 flops leave a worker of eight under its share; 2 * 256^3 are eight shares.
    for edge in [16, 64, 128] {
        assert!(widest_team(edge, 24) <= 4, "{edge}");
    }
    assert_eq!(widest_team(256, 24), 8);
    assert_eq!(widest_team(2048, 24), 16);
    assert_eq!(widest_team(2048, 16), 8);
    assert_eq!(widest_team(2048, 12), 8);
    assert!((16..=MATMUL_TEAM_LIMIT).contains(&widest_team(2048, 64)));

    // A team above four leaves a quarter of the limit free.
    for limit in [8, 9] {
        assert_eq!(widest_team(2048, limit), 4, "{limit}");
    }
    assert_eq!(widest_team(2048, 2), 2);
}

#[test]
fn a_wider_limit_keeps_every_schedule_of_four_workers() {
    // `(batch, rows, columns, k)`: small, large, short, one column, one term and batched.
    let shapes = [
        (1, 64, 64, 64),
        (1, 256, 256, 256),
        (1, 512, 512, 512),
        (1, 2048, 2048, 2048),
        (1, 1024, 1024, 64),
        (1, 4, 4096, 4096),
        (1, 4096, 4, 4096),
        (1, 4096, 1, 4096),
        (1, 4096, 4096, 1),
        (32, 128, 768, 768),
        (64, 16, 16, 16),
    ];
    let lanes = [
        IsaLane::Scalar,
        IsaLane::Sse,
        IsaLane::Avx2,
        IsaLane::Avx512,
    ];

    for (isa, shape) in lanes
        .into_iter()
        .flat_map(|isa| shapes.map(|shape| (isa, shape)))
    {
        let narrow = seed_under(isa, shape, 4);

        for limit in [9, 12, 16, 24, 64] {
            let wide = seed_under(isa, shape, limit);
            let above = |item: &&KernelConfiguration| item.workers() > MAX_TEAM;
            let added = wide.as_slice().iter().filter(above).count();
            assert_eq!(
                wide.len(),
                narrow.len() + added,
                "{isa:?} {shape:?} {limit}"
            );

            // A name forced under four workers is one every wider limit can run.
            for item in narrow.as_slice() {
                let kept = wide.as_slice().iter().any(|other| {
                    other.identity().name() == item.identity().name()
                        && other.workers() == item.workers()
                        && other.force_only() == item.force_only()
                });
                assert!(
                    kept,
                    "{isa:?} {shape:?} {limit}: {}",
                    item.identity().name()
                );
            }
        }
    }
}
