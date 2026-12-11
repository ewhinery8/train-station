//! Forward bit tests: every kernel, team and tile against the scalar reference, over the
//! contract's shapes, masks, layouts and value classes. The output and the saved row
//! statistics are compared bit for bit, so runs that match the reference match each other.

use crate::ops::scaled_dot_product_attention::tests::bits_cases::{
    Case, MaskShape, Masking, Shape,
};
use crate::ops::scaled_dot_product_attention::tests::bits_operands::{Mix, Storage, differing};
use crate::ops::scaled_dot_product_attention::tests::bits_reference::Solved;
use crate::ops::shared::tests::test_support::team_limit;
use crate::{CpuExecutionOptions, CpuFeatures, DispatchMode, Runtime, Tensor};

const SMALL: [usize; 8] = [1, 2, 7, 15, 16, 17, 33, 100];
const LARGE: [usize; 4] = [1023, 1024, 1025, 2049];
const WIDTHS: [usize; 7] = [1, 3, 8, 16, 33, 64, 70];
pub(in super::super) const MASKINGS: [Masking; 6] = [
    Masking::Open,
    Masking::Causal,
    Masking::Bool(MaskShape::Full),
    Masking::Float(MaskShape::Full),
    Masking::CausalBool(MaskShape::Full),
    Masking::CausalFloat(MaskShape::Full),
];
pub(in super::super) const VERSION: &str = "1.0.0";
const TEAMS: [(&str, u32); 3] = [
    ("attention-serial-packed", 1),
    ("attention-team2-packed", 2),
    ("attention-team4-packed", 4),
];

/// Kernel names the host can run, scalar first.
pub(in super::super) fn kernels() -> Vec<&'static str> {
    let host = CpuFeatures::detect();
    let mut kernels = vec!["attention_cpu_scalar"];
    if host.avx2() && host.fma() {
        kernels.push("attention_cpu_avx2");
    }
    if host.avx512f() && host.fma() {
        kernels.push("attention_cpu_avx512");
    }

    kernels
}

pub(in super::super) fn runtime(dispatch: DispatchMode, workers: u32) -> Runtime {
    Runtime::builder()
        .dispatch_mode(dispatch)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .dispatch_trace_limit(8)
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

/// A runtime, what it forces and the team its schedule needs.
pub(in super::super) struct Forced {
    pub(in super::super) label: String,
    pub(in super::super) runtime: Runtime,
    pub(in super::super) team: usize,
}

/// Every kernel with each of its schedules forced: the serial one first.
pub(in super::super) fn forced() -> Vec<Forced> {
    let teams = if cfg!(feature = "parallel") {
        &TEAMS[..]
    } else {
        &TEAMS[..1]
    };

    let limit = team_limit();
    let mut runtimes = Vec::new();
    for kernel in kernels() {
        for &(schedule, workers) in teams.iter().filter(|&&(_, workers)| workers <= limit) {
            let dispatch = DispatchMode::force_schedule((kernel, VERSION), (schedule, workers));
            runtimes.push(Forced {
                label: format!("{kernel} {schedule}"),
                runtime: runtime(dispatch, 4),
                team: workers as usize,
            });
        }
    }

    runtimes
}

/// The output and statistics of the call under `runtime`.
pub(in super::super) fn run(case: &Case, runtime: &Runtime) -> Solved {
    runtime.enter(|| {
        let tensors = case.tensors();
        let others: Vec<&Tensor> = tensors[1..].iter().collect();
        let (output, statistics) = tensors[0].apply_inputs(case.attributes(), &others).unwrap();

        Solved {
            output: output.to_vec().unwrap(),
            statistics: statistics.to_vec().unwrap(),
        }
    })
}

/// Asserts a run's output and statistics are the reference's, bit for bit.
pub(in super::super) fn assert_bits(got: &Solved, want: &Solved, label: &dyn Fn() -> String) {
    let wrong = (
        differing(&got.output, &want.output),
        differing(&got.statistics, &want.statistics),
    );
    assert_eq!(
        wrong,
        (0, 0),
        "{}: output and statistics elements differing",
        label()
    );
}

/// The runtimes of one test and running totals of what they checked.
struct Bench {
    forced: Vec<Forced>,
    automatic: Runtime,
    cases: usize,
    /// Reference output elements, and how many of them are not NaN.
    elements: usize,
    numbers: usize,
}

impl Bench {
    fn new() -> Self {
        Self {
            forced: forced(),
            automatic: runtime(DispatchMode::automatic(), 4),
            cases: 0,
            elements: 0,
            numbers: 0,
        }
    }

    /// Checks one call under every kernel: its serial schedule, one of its teams (which
    /// one rotates with the case), and now and then the automatic choice. `all` runs every
    /// schedule the call has jobs for.
    fn check(&mut self, call: (&Case, bool), label: &dyn Fn() -> String) {
        let (case, all) = call;
        let want = case.solve();
        let jobs = case.batches() * case.extents().0.div_ceil(16);
        self.cases += 1;
        self.elements += want.output.len();
        self.numbers += want.output.iter().filter(|value| !value.is_nan()).count();

        let turn = self.cases;
        for forced in &self.forced {
            let rotated = forced.team == 1 || forced.team == 2 << (turn % 2);
            if forced.team > jobs || !(all || rotated) {
                continue;
            }
            assert_bits(&run(case, &forced.runtime), &want, &|| {
                format!("{} under {}", label(), forced.label)
            });
        }
        if all || turn.is_multiple_of(4) {
            assert_bits(&run(case, &self.automatic), &want, &|| {
                format!("{} under the automatic choice", label())
            });
        }
    }

    fn one(&mut self, shape: Shape, flavor: (Masking, Mix, u64)) {
        self.check((&Case::new(shape, flavor), false), &|| {
            format!("{shape:?} {flavor:?}")
        });
    }
}

#[test]
fn small_shapes_of_every_masking_and_value_class_match_the_reference_bits() {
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
        "most outputs are numbers"
    );
    assert!(bench.numbers < bench.elements, "some outputs are NaN");
}

#[test]
fn every_depth_and_value_width_matches_the_reference_bits() {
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

    // Without a depth every score is the mask element alone.
    for masking in MASKINGS {
        bench.one(Shape::plain((17, 33, 0, 8)), (masking, Mix::Plain, 43));
    }
}

#[test]
fn key_counts_around_one_and_two_leaves_match_the_reference_bits() {
    let mut bench = Bench::new();
    let mut turn = 0usize;

    for mix in [Mix::Plain, Mix::Sparse, Mix::Zeros] {
        for keys in LARGE {
            for queries in [1, 17, 33] {
                for masking in MASKINGS {
                    let (depth, values) = [(64, 64), (3, 8), (33, 70)][turn % 3];
                    turn += 1;
                    bench.one(
                        Shape::plain((queries, keys, depth, values)),
                        (masking, mix, 23 + turn as u64),
                    );
                }
            }
        }
    }

    // The sparse mix leaves numbers beside its NaN rows and columns.
    assert!(bench.numbers * 2 > bench.elements);
    assert!(bench.numbers < bench.elements);
}

#[test]
fn every_operand_and_mask_layout_matches_the_reference_bits() {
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
    for extents in [(17, 33, 8, 16), (9, 12, 5, 7), (2, 100, 33, 3)] {
        for query in storages {
            for key in storages {
                for value in storages {
                    for _ in 0..2 {
                        let shape = Shape {
                            storages: [query, key, value],
                            ..Shape::plain(extents)
                        };
                        let masking = maskings[turn % maskings.len()];
                        turn += 1;
                        bench.one(shape, (masking, Mix::Plain, 53));
                    }
                }
            }
        }
    }

    // Over a leaf boundary each storage takes every mask layout once.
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
fn head_split_views_and_broadcast_batch_prefixes_match_the_reference_bits() {
    let mut bench = Bench::new();
    let maskings = [
        Masking::Open,
        Masking::Causal,
        Masking::Bool(MaskShape::Full),
        Masking::Float(MaskShape::Batched),
        Masking::Bool(MaskShape::Padding),
        Masking::Float(MaskShape::Padding),
        Masking::CausalBool(MaskShape::Padding),
        Masking::CausalFloat(MaskShape::Batched),
    ];

    // `[B, L, H, E]` transposed to `[B, H, L, E]`.
    for (extents, heads) in [
        ((33, 33, 16, 16), &[2usize, 4][..]),
        ((40, 40, 64, 64), &[1, 3]),
        ((17, 20, 8, 12), &[3, 2]),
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

    // Operands of fewer matrices than the batch: shared keys and values, a shared query,
    // and prefixes that only meet in the broadcast.
    let prefixes: [[&[usize]; 3]; 6] = [
        [&[4], &[4], &[4]],
        [&[4], &[], &[]],
        [&[4], &[1], &[4]],
        [&[], &[3], &[3]],
        [&[2, 3], &[3], &[2, 1]],
        [&[3, 1], &[1, 2], &[2]],
    ];
    for prefixes in prefixes {
        for (extents, value) in [
            ((33, 70, 16, 8), Storage::Dense),
            ((33, 70, 16, 8), Storage::DepthMajor),
            ((5, 1100, 8, 16), Storage::Spaced),
            ((40, 40, 64, 64), Storage::Dense),
        ] {
            for masking in maskings {
                let shape = Shape {
                    extents,
                    prefixes,
                    storages: [Storage::Dense, Storage::Padded, value],
                };
                bench.one(shape, (masking, Mix::Plain, 71));
            }
        }
    }
}

#[test]
fn every_kernel_schedule_and_worker_budget_gives_the_reference_bits() {
    let mut bench = Bench::new();
    let budgets: Vec<(String, Runtime)> = kernels()
        .into_iter()
        .flat_map(|kernel| {
            [1, 2, 4].map(|workers| {
                (
                    format!("{kernel} with {workers} workers"),
                    runtime(DispatchMode::force(kernel, VERSION), workers),
                )
            })
        })
        .chain([1, 2].map(|workers| {
            (
                format!("the automatic choice with {workers} workers"),
                runtime(DispatchMode::automatic(), workers),
            )
        }))
        .collect();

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
                let label = || format!("{shape:?} {flavor:?}");
                bench.check((&case, true), &label);

                let want = case.solve();
                for (name, runtime) in &budgets {
                    assert_bits(&run(&case, runtime), &want, &|| {
                        format!("{} under {name}", label())
                    });
                }
            }
        }
    }
}

#[test]
fn a_replayed_schedule_with_half_the_sweep_gives_the_reference_bits() {
    use crate::ops::matmul::chain::ChainBlocking;
    use crate::ops::scaled_dot_product_attention::backward::work::PhaseWork;
    use crate::ops::shared::simd::Isa;

    let layout = |shape: &[usize]| crate::Layout::from_shape(shape, 4).unwrap();
    let (output, key, query) = (layout(&[4, 5]), layout(&[7, 3]), layout(&[4, 3]));
    let geometry = super::super::shape::Geometry::bound(&output, &key, &query);
    let ran = |runtime: &Runtime, kernel: &str| {
        let paths = runtime.selected_paths();
        *paths
            .iter()
            .rev()
            .find(|path| path.name == kernel)
            .expect("the forced kernel ran")
    };

    let isas = [None, Some(Isa::Avx2), Some(Isa::Avx512)];
    for (kernel, workers) in kernels()
        .into_iter()
        .flat_map(|kernel| [(kernel, 1), (kernel, 4)])
    {
        let isa = isas[["attention_cpu_scalar", "attention_cpu_avx2"]
            .iter()
            .position(|&name| name == kernel)
            .unwrap_or(2)];
        let chosen = runtime(DispatchMode::force(kernel, VERSION), workers);

        for extents in [(33, 70, 70, 64), (100, 1025, 64, 70), (17, 2049, 33, 33)] {
            for masking in MASKINGS {
                let flavor = (masking, Mix::Plain, 89);
                let case = Case::new(Shape::plain(extents), flavor);
                let want = case.solve();
                let label = || format!("{extents:?} {flavor:?} under {kernel}");

                chosen.clear_selected_paths();
                assert_bits(&run(&case, &chosen), &want, &label);
                let path = ran(&chosen, kernel);
                let parameters = path.parameters();

                // The same team with half the sweep: the proposal the tuner may measure.
                let halved = ChainBlocking {
                    rows: usize::from(parameters.tile_m()),
                    columns: usize::from(parameters.tile_n()),
                    terms: usize::from(parameters.tile_k() / 2),
                };
                let team = (
                    parameters.workers(),
                    PhaseWork::forward(geometry, case.attributes(), isa),
                );
                let alternate =
                    crate::ops::scaled_dot_product_attention::kernels::cpu::AttentionKernel(isa)
                        .candidate(team, (0, 0, halved, parameters.nr() != 0))
                        .parameters();
                assert_ne!(alternate, parameters);

                let exact = runtime(
                    DispatchMode::force_exact(
                        (path.name, path.version),
                        path.provider().unwrap(),
                        alternate,
                    ),
                    workers,
                );
                assert_bits(&run(&case, &exact), &want, &|| {
                    format!("{} with half the sweep", label())
                });
                assert_eq!(ran(&exact, kernel).parameters(), alternate);
            }
        }
    }
}
