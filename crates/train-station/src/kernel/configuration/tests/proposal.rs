//! Tuning proposals: deterministic, bounded, legal, unique, and bitwise identical to
//! the analytical incumbent for every page, team, tail, blocking and packing choice.

use super::super::*;
use crate::kernel::configuration::tests::proposal_harness::{Rig, Subject, poison};
use crate::operation::Operation;
use crate::ops::{Add, Exp, Matmul, Sum, SumDims, shared::reduction::ReduceOptions};
use crate::runtime::ClassTopology;

/// Largest team the heavy tests try. `TS_PROPOSAL_TEAM=16 taskset -c 0-23` raises it past the
/// default eight to cover teams the default host cpuset cannot run.
fn team_size() -> u32 {
    std::env::var("TS_PROPOSAL_TEAM")
        .ok()
        .and_then(|text| text.parse().ok())
        .unwrap_or(8)
}

/// Classes beyond the 1/2/4 seed, with non-powers of two: 1 2 3 4 6 8 (and 16).
fn ladder() -> WorkerClasses {
    WorkerClasses::derive(ClassTopology {
        logical: team_size(),
        physical: Some(team_size()),
        domains: &[6],
        performance: Some(3),
        quota: None,
    })
}

/// Re-runs the named test in a fresh process so the private executor can reserve its
/// full team; inside the suite other executors already hold part of the process budget.
fn isolated(flag: &str, name: &str) -> bool {
    #[cfg(feature = "parallel")]
    {
        let exact = format!("kernel::configuration::tests::proposal::{name}");
        crate::runtime::tests::support::isolate_quiet_process(flag, &exact)
    }

    #[cfg(not(feature = "parallel"))]
    {
        let _ = (flag, name);
        false
    }
}

/// A rig in a process with a free budget: it must reach every CPU this process may use,
/// up to eight, so teams above four really run.
fn full_rig() -> Rig {
    let rig = Rig::new(8);
    let cpus = std::thread::available_parallelism().map_or(1, |count| count.get() as u32);

    if cfg!(feature = "parallel") {
        assert!(
            rig.limit() >= cpus.min(8),
            "granted {} of {cpus} cpus",
            rig.limit()
        );
    }

    rig
}

/// `(shape, values)` per input.
type Inputs<'a> = &'a [(&'a [usize], &'a [f32])];

#[derive(Default)]
struct Coverage {
    runs: usize,
    widest: u32,
    masked: usize,
    packed: usize,
    direct: usize,
    blocking: usize,
    names: Vec<&'static str>,
}

fn values(count: usize, seed: u32) -> Vec<f32> {
    (0..count)
        .map(|index| {
            let phase = (index as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed);
            let unit = (phase >> 8) as f32 / (1u32 << 24) as f32;
            (unit - 0.5) * 2000.0 * (1.0 + (index % 7) as f32)
        })
        .collect()
}

/// Checks every proposal page for one operation and returns what ran.
fn check<O: Operation>(rig: &Rig, case: (&O, Inputs<'_>), probe: (WorkerClasses, u32)) -> Coverage {
    let (operation, inputs) = case;
    let (classes, team_bytes_kib) = probe;
    let subject = Subject::new(rig, operation, inputs);

    subject.select(|selection| {
        let (list, pages, largest) = selection.proposals(classes, team_bytes_kib);
        let (again, pages_again, _) = selection.proposals(classes, team_bytes_kib);
        let parameters: Vec<_> = list.iter().map(|item| item.parameters()).collect();

        assert_eq!(
            parameters,
            again
                .iter()
                .map(|item| item.parameters())
                .collect::<Vec<_>>(),
            "proposals are deterministic"
        );
        assert_eq!(pages, pages_again);
        assert!(largest <= MAX_CANDIDATES && pages <= MAX_PROPOSALS / MAX_CANDIDATES);
        assert!(list.len() <= MAX_PROPOSALS && !list.is_empty());

        for (index, item) in parameters.iter().enumerate() {
            assert!(!parameters[..index].contains(item), "unique: {item:?}");
        }

        let incumbent = selection.incumbent.parameters();
        assert!(
            parameters.contains(&incumbent),
            "incumbent {incumbent:?} on a page"
        );

        let expected = selection.run(selection.incumbent);
        assert!(
            !expected.contains(&poison()),
            "incumbent wrote every element"
        );

        let mut coverage = Coverage::default();
        for configuration in list {
            assert!(!configuration.force_only() && configuration.replay());
            let workers = configuration.workers();

            assert!(
                workers <= rig.limit(),
                "{workers} workers within the client limit"
            );
            assert!(
                workers <= 4 || classes.contains(workers),
                "{workers} is a class"
            );
            assert!(
                workers <= crate::kernel::MATMUL_TEAM_LIMIT
                    || !configuration.identity().name().contains("mnk"),
                "a matmul team past the barrier's slots: {:?}",
                configuration.parameters()
            );

            if workers > rig.limit() {
                continue;
            }

            assert_eq!(
                selection.run(configuration),
                expected,
                "bitwise identical: {:?}",
                configuration.parameters()
            );

            coverage.runs += 1;
            coverage.widest = coverage.widest.max(workers);
            coverage.masked += usize::from(configuration.tail() == TailStrategy::MaskedEdge);
            coverage.packed += usize::from(configuration.packing() == PackingChoice::SharedPanel);
            coverage.direct += usize::from(configuration.packing() == PackingChoice::Direct);
            coverage.blocking +=
                usize::from(configuration.tile_k() != selection.incumbent.tile_k());

            let name = configuration.identity().name();
            if !coverage.names.contains(&name) {
                coverage.names.push(name);
            }
        }

        coverage
    })
}

#[test]
fn elementwise_proposals_are_bitwise_identical_at_every_boundary() {
    if isolated(
        "TS_PROPOSAL_ELEMENTWISE",
        "elementwise_proposals_are_bitwise_identical_at_every_boundary",
    ) {
        return;
    }

    let rig = full_rig();
    let sizes = [
        1usize, 7, 8, 9, 15, 16, 17, 33, 4095, 4096, 4097, 8191, 8192, 8193, 65535, 65536, 65537,
    ];
    let mut wide = Coverage::default();

    for size in sizes {
        let (left, right) = (values(size, 1), values(size, 2));
        let inputs: [(&[usize], &[f32]); 2] = [(&[size], &left), (&[size], &right)];

        for kib in [64, 16] {
            let covered = check(&rig, (&Add, &inputs), (ladder(), kib));
            wide.runs += covered.runs;
            wide.widest = wide.widest.max(covered.widest);
            wide.masked += covered.masked;
            wide.names.extend(covered.names);
        }

        let unary = [(&[size][..], &left[..])];
        check(&rig, (&Exp, &unary), (ladder(), 16));
    }

    assert!(wide.runs >= sizes.len() * 2);
    assert!(wide.masked > 0 || !crate::runtime::CpuFeatures::detect().avx2());

    if rig.limit() >= 8 {
        assert_eq!(
            wide.widest,
            rig.limit(),
            "teams past the four-worker ceiling ran"
        );
        assert!(wide.names.contains(&"teamn-scalar-cleanup"));
        assert!(
            wide.names.contains(&"team4-masked-edge")
                || !crate::runtime::CpuFeatures::detect().avx2()
        );
    }
}

#[test]
fn broadcast_and_skinny_elementwise_shapes_stay_identical() {
    if isolated(
        "TS_PROPOSAL_BROADCAST",
        "broadcast_and_skinny_elementwise_shapes_stay_identical",
    ) {
        return;
    }

    let rig = full_rig();
    let wide = values(257 * 33, 3);
    let row = values(33, 4);
    let splat = values(1, 5);
    let long = values(70_001, 6);
    let column = values(64, 7);
    let block = values(64 * 70, 8);
    let cases: [[(&[usize], &[f32]); 2]; 5] = [
        [(&[257, 33], &wide), (&[1, 33], &row)],
        [(&[70_001], &long), (&[1], &splat)],
        [(&[1, 70_001], &long), (&[1, 70_001], &long)],
        [(&[64, 70], &block), (&[64, 1], &column)],
        [(&[70_001, 1], &long), (&[70_001, 1], &long)],
    ];

    for case in &cases {
        check(&rig, (&Add, case), (ladder(), 16));
    }
}

#[test]
fn matmul_proposals_cover_teams_blocking_and_packing_without_changing_bits() {
    if isolated(
        "TS_PROPOSAL_MATMUL",
        "matmul_proposals_cover_teams_blocking_and_packing_without_changing_bits",
    ) {
        return;
    }

    let rig = full_rig();
    let shapes = [
        (64usize, 64usize, 64usize),
        (63, 64, 64),
        (65, 64, 64),
        (5, 64, 96),
        (6, 64, 96),
        (7, 64, 96),
        (1, 256, 512),
        (128, 256, 1),
        (128, 256, 128),
        (192, 256, 192),
        (193, 255, 191),
        (257, 129, 255),
        (256, 520, 130),
    ];
    let mut total = Coverage::default();

    for (rows, depth, columns) in shapes {
        let (left, right) = (values(rows * depth, 9), values(depth * columns, 10));
        let inputs: [(&[usize], &[f32]); 2] =
            [(&[rows, depth], &left), (&[depth, columns], &right)];

        let covered = check(&rig, (&Matmul::new(false, false), &inputs), (ladder(), 64));

        total.runs += covered.runs;
        total.widest = total.widest.max(covered.widest);
        total.packed += covered.packed;
        total.direct += covered.direct;
        total.blocking += covered.blocking;
        total.names.extend(covered.names);
    }

    // Packed and direct blockings are AVX2 schedules. A scalar-only host (ARM64) runs neither
    // and, with three CPUs (a macOS runner), lists little more than one team per shape.
    let avx2 = crate::ops::shared::simd::Isa::Avx2.host_available();
    let least = if avx2 { shapes.len() * 2 } else { shapes.len() };
    assert!(total.runs > least, "{} runs", total.runs);
    if avx2 {
        assert!(total.packed > 0 && total.direct > 0, "both packings ran");
    }

    if crate::runtime::CpuFeatures::detect().avx2() {
        assert!(total.blocking > 0, "blocking neighbours ran");
    }

    if rig.limit() >= 8 {
        assert_eq!(total.widest, rig.limit());
        assert!(total.names.iter().any(|name| name.starts_with("teamn-mnk")));
    }
}

#[test]
fn reduction_proposals_stay_canonical_and_power_of_two() {
    if isolated(
        "TS_PROPOSAL_REDUCTION",
        "reduction_proposals_stay_canonical_and_power_of_two",
    ) {
        return;
    }

    let rig = full_rig();
    let shapes = [
        (16usize, 4097usize),
        (16, 1024),
        (16, 1025),
        (16, 1023),
        (8, 65_536),
        (3, 8193),
        (1, 100_003),
        (64, 2048),
        (7, 5),
    ];

    let mut widest = 0;
    for (rows, columns) in shapes {
        let data = values(rows * columns, 11);
        let inputs: [(&[usize], &[f32]); 1] = [(&[rows, columns], &data)];

        for keepdim in [false, true] {
            let options = ReduceOptions::new(vec![1isize], keepdim);
            let covered = check(&rig, (&SumDims::new(options), &inputs), (ladder(), 16));
            widest = widest.max(covered.widest);
        }

        let covered = check(
            &rig,
            (
                &SumDims::new(ReduceOptions::new(vec![0isize], false)),
                &inputs,
            ),
            (ladder(), 16),
        );
        widest = widest.max(covered.widest);
    }

    let data = values(16 * 4097, 11);
    let operation = SumDims::new(ReduceOptions::new(vec![1isize], false));
    let inputs: [(&[usize], &[f32]); 1] = [(&[16, 4097], &data)];

    Subject::new(&rig, &operation, &inputs).select(|selection| {
        let (list, _, _) = selection.proposals(ladder(), 16);
        assert!(list.iter().all(|item| item.workers().is_power_of_two()));
        assert_eq!(list.iter().any(|item| item.workers() > 4), rig.limit() >= 8);
    });

    for size in [1023usize, 1024, 1025, 65_537, 100_003] {
        let data = values(size, 12);
        let inputs: [(&[usize], &[f32]); 1] = [(&[size], &data)];
        check(&rig, (&Sum, &inputs), (ladder(), 16));
    }

    if rig.limit() >= 8 {
        let largest_tree = 1 << rig.limit().ilog2();
        assert_eq!(
            widest, largest_tree,
            "independent destinations took the widest tree"
        );
    }
}

#[test]
fn proposals_never_mislabel_a_team_and_pages_keep_the_seed_first() {
    let rig = Rig::new(8);
    let (left, right) = (values(65_536, 13), values(65_536, 14));
    let inputs: [(&[usize], &[f32]); 2] = [(&[65_536], &left), (&[65_536], &right)];
    let subject = Subject::new(&rig, &Add, &inputs);

    subject.select(|selection| {
        let seed = selection.kernel.configurations(&(), selection.query);
        assert_eq!(seed.omitted(), 0);

        let (list, _, _) = selection.proposals(ladder(), 16);
        let head: Vec<_> = list.iter().map(|item| item.parameters()).collect();

        for (index, item) in seed.as_slice().iter().enumerate() {
            assert_eq!(
                head[index],
                item.parameters(),
                "seed schedule {index} leads"
            );
        }

        for item in &list {
            let name = item.identity().name();
            match item.workers() {
                1 => assert!(name.starts_with("serial-"), "{name}"),
                2 => assert!(name.starts_with("team2-"), "{name}"),
                4 => assert!(name.starts_with("team4-"), "{name}"),
                _ => assert!(name.starts_with("teamn-"), "{name}"),
            }
        }
    });
}

#[test]
fn seed_queries_are_unchanged_and_the_default_mode_is_seed() {
    let rig = Rig::new(8);
    let (left, right) = (values(65_536, 15), values(65_536, 16));
    let inputs: [(&[usize], &[f32]); 2] = [(&[65_536], &left), (&[65_536], &right)];
    let subject = Subject::new(&rig, &Add, &inputs);

    subject.select(|selection| {
        assert_eq!(selection.query.mode(), ConfigurationMode::Seed);
        assert_eq!(selection.query.classes(), WorkerClasses::SEED);
        assert_eq!(selection.query.team_bytes_kib(), 64);

        let seed = selection.kernel.configurations(&(), selection.query);
        assert_eq!(seed.omitted(), 0);

        for item in seed.as_slice() {
            assert!(item.workers() <= 4, "the seed ladder stays at four workers");
            assert!(
                matches!(
                    item.identity().name(),
                    "serial-masked-edge"
                        | "serial-scalar-cleanup"
                        | "team2-scalar-cleanup"
                        | "team4-scalar-cleanup"
                ),
                "seed names only: {}",
                item.identity().name()
            );
        }

        let proposing = selection.query.proposing(2);
        assert_eq!(proposing.mode(), ConfigurationMode::Propose { page: 2 });
        assert_eq!(ConfigurationMode::default(), ConfigurationMode::Seed);
    });
}

#[test]
fn parameters_ignore_work_facts_and_a_full_set_counts_what_it_cannot_hold() {
    let base = KernelConfiguration::OPAQUE;
    let heavier = base.with_work(WorkFacts::analytical((9, 9, 9, 9), (4, 1, 1), false));
    assert_eq!(base.parameters(), heavier.parameters());
    let retiled = KernelConfiguration { tile_k: 8, ..base };
    assert_ne!(base.parameters(), retiled.parameters());
    assert_eq!(retiled.parameters().tile_k(), 8);

    let mut set = ConfigurationSet::EMPTY;
    for _ in 0..MAX_CANDIDATES {
        assert_eq!(set.push(base), CandidateAdmission::Admitted);
    }
    assert_eq!(set.push(base), CandidateAdmission::Full);
    assert_eq!(set.omitted(), 1);
}
