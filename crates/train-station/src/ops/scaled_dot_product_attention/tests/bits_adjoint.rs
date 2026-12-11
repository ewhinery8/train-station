//! Adjoint bit tests: every pass width, team and demand against the scalar reference, over
//! the contract's shapes, masks, layouts and value classes. The saved statistics are the
//! forward reference's, and each gradient is compared bit for bit, so runs that match the
//! reference match each other: one worker's fused walk, whole classes per worker, and the
//! rows-then-columns split of a wider team.

use super::super::MaskKind;
use crate::gradtrack::{RequestedInputs, RequestedVjp, SavedOrigin, SavedValue};
use crate::ops::scaled_dot_product_attention::tests::bits_adjoint_reference::{
    Batched, adjoint, canonical,
};
use crate::ops::scaled_dot_product_attention::tests::bits_cases::{
    Case, MaskShape, Masking, Shape,
};
use crate::ops::scaled_dot_product_attention::tests::bits_forward::{MASKINGS, VERSION};
use crate::ops::scaled_dot_product_attention::tests::bits_operands::{
    Mix, Operand, Storage, Stream, differing,
};
use crate::ops::scaled_dot_product_attention::tests::bits_reference::published;
use crate::ops::shared::tests::test_support::team_limit;
use crate::{CpuExecutionOptions, CpuFeatures, DispatchMode, Runtime, Tensor};

const SMALL: [usize; 8] = [1, 2, 7, 15, 16, 17, 33, 100];
const LARGE: [usize; 4] = [1023, 1024, 1025, 2049];
const WIDTHS: [usize; 7] = [1, 3, 8, 16, 33, 64, 70];
const SCHEDULES: [(&str, u32); 3] = [
    ("attention-vjp-serial", 1),
    ("attention-vjp-team2", 2),
    ("attention-vjp-team4", 4),
];
/// Demands narrower than every gradient: each drops a pass or a saved operand.
const SUBSETS: [&[usize]; 8] = [&[0], &[1], &[2], &[0, 1], &[1, 2], &[2, 0], &[3], &[3, 2]];

/// A runtime, the passes and schedule it forces, and the team the schedule needs.
pub(in super::super) struct Forced {
    pub(in super::super) label: String,
    pub(in super::super) runtime: Runtime,
    pub(in super::super) team: usize,
}

/// Scalar passes and the host's vector passes, each under every schedule: serial first.
pub(in super::super) fn forced() -> Vec<Forced> {
    let host = CpuFeatures::detect();
    let mut widths = vec![("scalar", CpuFeatures::NONE)];
    if host.fma() && (host.avx2() || host.avx512f()) {
        widths.push(("vector", host));
    }
    let schedules = if cfg!(feature = "parallel") {
        &SCHEDULES[..]
    } else {
        &SCHEDULES[..1]
    };

    let limit = team_limit();
    let mut runtimes = Vec::new();
    for (width, features) in widths {
        for &(schedule, workers) in schedules.iter().filter(|&&(_, workers)| workers <= limit) {
            let dispatch = DispatchMode::force_schedule(
                ("attention_cpu_scalar", VERSION),
                (schedule, workers),
            );
            runtimes.push(Forced {
                label: format!("{width} passes, {schedule}"),
                runtime: Runtime::builder()
                    .cpu_features(features)
                    .dispatch_mode(dispatch)
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
                    .install(crate::BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap(),
                team: workers as usize,
            });
        }
    }

    runtimes
}

/// A call with the forward's statistics and an output gradient.
pub(in super::super) struct Seeded<'case> {
    pub(in super::super) case: &'case Case,
    pub(in super::super) statistics: Vec<f32>,
    pub(in super::super) seed: Operand,
}

impl<'case> Seeded<'case> {
    pub(in super::super) fn new(case: &'case Case, seed: (Mix, Storage)) -> Self {
        let (queries, _, _, values) = case.extents();
        let shape = [&case.prefix[..], &[queries, values]].concat();
        let mut stream = Stream::new(977 + shape.iter().sum::<usize>() as u64);

        Self {
            case,
            statistics: case.solve().statistics,
            seed: Operand {
                values: seed.0.fill(shape.iter().product(), &mut stream),
                shape,
                storage: seed.1,
            },
        }
    }

    /// The reference gradients of the query, key, value and (float) mask operands.
    pub(in super::super) fn solve(&self) -> Vec<Option<Vec<f32>>> {
        let case = self.case;
        let (queries, keys, ..) = case.extents();
        let masks = case.masks();
        let mut reads = [Vec::new(), Vec::new(), Vec::new()];
        for batch in 0..case.batches() {
            for (operand, read) in reads.iter_mut().zip(case.reads(batch)) {
                operand.push(read);
            }
        }

        let solved = adjoint(&Batched {
            problems: (0..case.batches())
                .map(|batch| case.problem(&masks, batch))
                .collect(),
            statistics: &self.statistics,
            seed: &self.seed.values,
            reads,
        });

        // A mask element takes the score adjoints of its pairs by their row-major index.
        let float = case.mask.as_ref().filter(|mask| mask.0 == MaskKind::Float);
        let mask = float.map(|(_, mask)| {
            let mut terms = vec![Vec::new(); mask.values.len()];
            for (index, &weight) in solved.weights.iter().enumerate() {
                let (batch, pair) = (index / (queries * keys), index % (queries * keys));
                terms[case.mask_element(batch, (pair / keys, pair % keys))].push(weight);
            }

            terms
                .iter()
                .map(|terms| published(canonical(terms)))
                .collect()
        });

        vec![
            Some(solved.query),
            Some(solved.key),
            Some(solved.value),
            mask,
        ]
    }

    /// The kernel's gradients for the demanded input ordinals, in their order.
    pub(in super::super) fn run(&self, runtime: &Runtime, ordinals: &[usize]) -> Vec<Vec<f32>> {
        let case = self.case;
        let (queries, ..) = case.extents();

        runtime.enter(|| {
            let tensors = case.tensors();
            let statistics = Tensor::from_slice(&self.statistics)
                .unwrap()
                .reshape(&[&case.prefix[..], &[queries, 2]].concat())
                .unwrap();
            let seed = self.seed.tensor(false);

            let mut saved: Vec<SavedValue> = tensors
                .iter()
                .enumerate()
                .map(|(ordinal, tensor)| {
                    SavedValue::from_value(tensor.value(), SavedOrigin::input(ordinal))
                })
                .collect();
            saved.push(SavedValue::from_value(
                statistics.value(),
                SavedOrigin::output(1),
            ));

            super::super::backward::requested(
                &case.attributes(),
                RequestedVjp::new(RequestedInputs::from_ordinals(ordinals), &saved, &[seed]),
            )
            .unwrap()
            .into_iter()
            .map(|gradient| gradient.gradient.to_vec().unwrap())
            .collect()
        })
    }

    /// Whether a schedule of `team` workers has a job for each of them in every pass the
    /// demand runs.
    pub(in super::super) fn admits(&self, team: usize, ordinals: &[usize]) -> bool {
        let case = self.case;
        let jobs = case.batches() * case.extents().0.div_ceil(16);
        let elements = case.mask.as_ref().map_or(0, |mask| mask.1.values.len());

        team <= jobs && (!ordinals.contains(&3) || team <= elements)
    }
}

/// The runtimes of one test and running totals of what they checked.
struct Bench {
    forced: Vec<Forced>,
    cases: usize,
    /// Reference gradient elements, and how many of them are not NaN.
    elements: usize,
    numbers: usize,
}

impl Bench {
    fn new() -> Self {
        Self {
            forced: forced(),
            cases: 0,
            elements: 0,
            numbers: 0,
        }
    }

    /// Checks one call's gradients under each pass width: every gradient under the serial
    /// schedule and one team (which one rotates with the case), and one narrower demand.
    /// `all` runs every schedule the call admits, each with two narrower demands.
    fn check(&mut self, call: (&Seeded<'_>, bool), label: &dyn Fn() -> String) {
        let (seeded, all) = call;
        let want = seeded.solve();
        self.cases += 1;
        for gradient in want.iter().flatten() {
            self.elements += gradient.len();
            self.numbers += gradient.iter().filter(|value| !value.is_nan()).count();
        }

        let every: Vec<usize> = (0..4).filter(|&ordinal| want[ordinal].is_some()).collect();
        let turn = self.cases;
        for (index, forced) in self.forced.iter().enumerate() {
            let rotated = forced.team == 1 || forced.team == 2 << (turn % 2);
            if !(all || rotated) {
                continue;
            }

            let mut demands = vec![&every[..]];
            for (subset, ordinals) in SUBSETS.into_iter().enumerate() {
                let offset =
                    (subset + SUBSETS.len() - (turn + index) % SUBSETS.len()) % SUBSETS.len();
                let chosen = offset == 0 || (all && offset == 3);
                if chosen && ordinals.iter().all(|ordinal| every.contains(ordinal)) {
                    demands.push(ordinals);
                }
            }

            for ordinals in demands {
                if !seeded.admits(forced.team, ordinals) {
                    continue;
                }
                let got = seeded.run(&forced.runtime, ordinals);
                for (gradient, &ordinal) in got.iter().zip(ordinals) {
                    let wrong = differing(gradient, want[ordinal].as_ref().unwrap());
                    assert_eq!(
                        wrong,
                        0,
                        "{}: gradient {ordinal} of demand {ordinals:?} under {}",
                        label(),
                        forced.label
                    );
                }
            }
        }
    }

    fn one(&mut self, shape: Shape, flavor: (Masking, Mix, u64)) {
        let case = Case::new(shape, flavor);
        let seed = [Storage::Dense, Storage::Padded, Storage::DepthMajor][self.cases % 3];
        self.check((&Seeded::new(&case, (flavor.1, seed)), false), &|| {
            format!("{shape:?} {flavor:?} seed {seed:?}")
        });
    }
}

#[test]
fn small_shapes_of_every_masking_and_value_class_match_the_reference_gradients() {
    let mut bench = Bench::new();

    for mix in [Mix::Plain, Mix::Zeros, Mix::Special] {
        let mut turn = 0usize;
        for queries in SMALL {
            for keys in SMALL {
                for masking in MASKINGS {
                    let depth = WIDTHS[turn % 7];
                    let values = WIDTHS[turn / 7 % 7];
                    turn += 3;
                    bench.one(
                        Shape::plain((queries, keys, depth, values)),
                        (masking, mix, 11),
                    );
                }
            }
        }
    }

    assert_eq!(bench.cases, 3 * 8 * 8 * 6);
    assert!(
        bench.numbers * 2 > bench.elements,
        "most gradients are numbers"
    );
    assert!(bench.numbers < bench.elements, "some gradients are NaN");
}

#[test]
fn every_depth_and_value_width_matches_the_reference_gradients() {
    let mut bench = Bench::new();

    for depth in WIDTHS {
        for values in WIDTHS {
            for masking in MASKINGS {
                bench.one(
                    Shape::plain((17, 33, depth, values)),
                    (masking, Mix::Plain, 37),
                );
                bench.one(
                    Shape::plain((3, 9, depth, values)),
                    (masking, Mix::Plain, 41),
                );
            }
        }
    }

    for masking in MASKINGS {
        bench.one(Shape::plain((17, 33, 0, 8)), (masking, Mix::Plain, 43));
    }
}

#[test]
fn key_counts_around_one_and_two_leaves_match_the_reference_gradients() {
    let mut bench = Bench::new();
    let mut turn = 0usize;

    for mix in [Mix::Plain, Mix::Sparse] {
        for keys in LARGE {
            for queries in [1, 17, 33] {
                for masking in MASKINGS {
                    let (depth, values) = [(64, 64), (3, 8), (33, 70)][turn % 3];
                    turn += 1;
                    // The sparse mix takes the first and last key counts.
                    if mix == Mix::Sparse && (keys == 1024 || keys == 1025) {
                        continue;
                    }
                    bench.one(
                        Shape::plain((queries, keys, depth, values)),
                        (masking, mix, 23 + turn as u64),
                    );
                }
            }
        }
    }

    assert!(bench.numbers * 2 > bench.elements);
    assert!(bench.numbers < bench.elements);
}

#[test]
fn every_operand_mask_and_seed_layout_matches_the_reference_gradients() {
    let mut bench = Bench::new();
    let storages = [
        Storage::Dense,
        Storage::Padded,
        Storage::DepthMajor,
        Storage::Spaced,
    ];
    let layouts = [
        MaskShape::Full,
        MaskShape::SharedRow,
        MaskShape::SharedKey,
        MaskShape::Keys,
        MaskShape::Spaced,
        MaskShape::Transposed,
    ];
    let maskings: Vec<Masking> = [Masking::Open, Masking::Causal]
        .into_iter()
        .chain(layouts.map(Masking::Bool))
        .chain(layouts.map(Masking::Float))
        .chain(layouts.map(Masking::CausalBool))
        .chain(layouts.map(Masking::CausalFloat))
        .collect();

    let mut turn = 0usize;
    for extents in [(17, 33, 8, 16), (33, 12, 5, 7), (2, 100, 33, 3)] {
        for query in storages {
            for key in storages {
                for value in storages {
                    let shape = Shape {
                        storages: [query, key, value],
                        ..Shape::plain(extents)
                    };
                    let masking = maskings[turn % maskings.len()];
                    turn += 5;
                    bench.one(shape, (masking, Mix::Plain, 53));
                }
            }
        }
    }

    for storage in storages {
        for &masking in &maskings {
            let shape = Shape {
                storages: [storage; 3],
                ..Shape::plain((16, 1025, 16, 8))
            };
            bench.one(shape, (masking, Mix::Plain, 59));
        }
    }
}

#[test]
fn head_split_views_and_broadcast_batch_prefixes_match_the_reference_gradients() {
    let mut bench = Bench::new();
    let maskings = [
        Masking::Open,
        Masking::Causal,
        Masking::Bool(MaskShape::Padding),
        Masking::Float(MaskShape::Batched),
        Masking::Float(MaskShape::Padding),
        Masking::CausalBool(MaskShape::Padding),
        Masking::CausalFloat(MaskShape::Batched),
    ];

    for (extents, heads) in [
        ((33, 33, 16, 16), &[2usize, 4][..]),
        ((40, 40, 64, 64), &[1, 3]),
    ] {
        for masking in maskings {
            let shape = Shape {
                extents,
                prefixes: [heads; 3],
                storages: [Storage::HeadSplit; 3],
            };
            bench.one(shape, (masking, Mix::Plain, 61));
        }
    }

    // Operands of fewer matrices than the batch continue their chains over every batch
    // matrix that reads them: shared keys and values, a shared query, and prefixes that
    // only meet in the broadcast.
    let prefixes: [[&[usize]; 3]; 7] = [
        [&[4], &[4], &[4]],
        [&[4], &[], &[]],
        [&[4], &[1], &[4]],
        [&[], &[3], &[3]],
        [&[2, 3], &[3], &[2, 1]],
        [&[3, 1], &[1, 2], &[2]],
        [&[8], &[2, 1], &[1]],
    ];
    for prefixes in prefixes {
        for (extents, value) in [
            ((33, 70, 16, 8), Storage::Dense),
            ((5, 1100, 8, 16), Storage::Spaced),
            ((24, 40, 64, 33), Storage::DepthMajor),
            ((70, 20, 3, 5), Storage::Dense),
        ] {
            for masking in maskings {
                let shape = Shape {
                    extents,
                    prefixes,
                    storages: [Storage::Dense, Storage::Padded, value],
                };
                let flavor = (masking, Mix::Plain, 71);
                let case = Case::new(shape, flavor);
                let all = extents.0 == 70;
                bench.check(
                    (&Seeded::new(&case, (Mix::Plain, Storage::Dense)), all),
                    &|| format!("{shape:?} {flavor:?}"),
                );
            }
        }
    }
}

#[test]
fn every_pass_width_schedule_and_demand_gives_the_reference_gradients() {
    let mut bench = Bench::new();
    let batched = |extents, prefixes| Shape {
        extents,
        prefixes,
        storages: [Storage::Dense, Storage::Padded, Storage::Dense],
    };
    let shapes = [
        Shape::plain((100, 100, 64, 64)),
        Shape::plain((70, 1025, 16, 33)),
        Shape::plain((64, 64, 8, 8)),
        Shape::plain((33, 17, 3, 70)),
        batched((40, 40, 64, 64), [&[2, 3], &[3], &[2, 1]]),
        batched((16, 50, 33, 16), [&[4], &[], &[]]),
        batched((7, 2049, 8, 8), [&[5], &[5], &[1]]),
    ];

    for shape in shapes {
        for masking in MASKINGS {
            for mix in [Mix::Plain, Mix::Sparse] {
                let flavor = (masking, mix, 83);
                let case = Case::new(shape, flavor);
                bench.check((&Seeded::new(&case, (mix, Storage::Dense)), true), &|| {
                    format!("{shape:?} {flavor:?}")
                });
            }
        }
    }
}
