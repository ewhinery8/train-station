//! The lane kernels of sums and means against the forced per-output walk of the leaves they
//! replace, bit for bit, at every length class and boundary, in F32 and F64, on every team
//! division; the schedules a packed input keeps; and the single divide of an F32 mean.

#[cfg(feature = "parallel")]
use crate::ops::shared::tests::test_support::team_limit;
use std::cell::Cell;

use super::{SCALAR, Special, TAKEN, Taken, bits, runtime, values};
use crate::CpuThreading;
use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, Runtime};
use crate::tensor::Tensor;

/// Lengths one element either side of every boundary of the tree and of its kernels: the
/// registers of each instruction set (2, 4, 8, 16), eight rows a fold, the lanes `W` (32
/// for F64, 64 for F32) and `2 W`, `4 W`, the block `16 W` (512, 1024) and two blocks.
const BOUNDS: [usize; 34] = [
    1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511,
    512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 3000, 4097,
];

/// A `shape` tensor of the F32 `values`, in F64 when `double`.
fn input(shape: &[usize], special: Special, double: bool) -> Tensor {
    let values = values(shape.iter().product(), special);
    if double {
        Tensor::from_iter(values.into_iter().map(f64::from), shape).unwrap()
    } else {
        Tensor::from_iter(values, shape).unwrap()
    }
}

fn wide_bits(tensor: &Tensor, double: bool) -> Vec<u64> {
    if double {
        let values = tensor.to_vec::<f64>().expect("values");
        values.into_iter().map(f64::to_bits).collect()
    } else {
        bits(tensor).into_iter().map(u64::from).collect()
    }
}

/// The reduction through the lane kernels and through the forced per-output walk of today's
/// leaves: equal bits, and the lane kernels divided the work as `expect` (`None`: they did
/// not run).
fn lanes(label: &str, expect: Option<(Taken, usize)>, reduce: &dyn Fn() -> Tensor) {
    // Reading the values is what runs the kernel, so each read sits inside its own window.
    TAKEN.with(|last| last.set(None));
    let fast = reduce();
    let double = fast.dtype() == &crate::F64_DTYPE;
    let fast_bits = wide_bits(&fast, double);
    let taken = TAKEN.with(Cell::take);
    SCALAR.with(|flag| flag.set(true));
    let walk = reduce();
    let walk_bits = wide_bits(&walk, double);
    SCALAR.with(|flag| flag.set(false));
    let untouched = TAKEN.with(Cell::take);

    assert_eq!(fast.shape(), walk.shape(), "{label}");
    assert_eq!(fast_bits, walk_bits, "{label}");
    assert_eq!(taken, expect, "{label}");
    assert_eq!(
        untouched, None,
        "{label}: the forced walk ran the lane kernels"
    );
}

#[test]
fn rows_of_every_length_class_match_the_walk_in_both_widths() {
    runtime(1).enter(|| {
        for double in [false, true] {
            for (length, special) in BOUNDS
                .into_iter()
                .zip([Special::None, Special::Fixed].into_iter().cycle())
            {
                let x = input(&[3, length], special, double);
                let label = format!("f64 {double} rows 3x{length}");
                let rows = Some((Taken::Rows, 1));
                lanes(&label, rows, &|| x.sum_dim(1, false).unwrap());
                lanes(&label, rows, &|| x.mean_dim(1, true).unwrap());
            }

            // The mean divide publishes 256 totals a pass.
            for (rows, length) in [(255, 7), (256, 65), (257, 9), (600, 33)] {
                let x = input(&[rows, length], Special::Fixed, double);
                let label = format!("f64 {double} rows {rows}x{length}");
                lanes(&label, Some((Taken::Rows, 1)), &|| {
                    x.mean_dim(1, false).unwrap()
                });
            }

            // A kept extent of one after the reduced axis is still a contiguous row.
            let x = input(&[5, 130, 1], Special::Fixed, double);
            lanes("rows 5x130x1", Some((Taken::Rows, 1)), &|| {
                x.sum_dim(1, false).unwrap()
            });
        }
    });
}

#[test]
fn slabs_of_every_extent_class_match_the_walk_in_both_widths() {
    runtime(1).enter(|| {
        for double in [false, true] {
            for (extent, special) in BOUNDS
                .into_iter()
                .zip([Special::Fixed, Special::None].into_iter().cycle())
            {
                for inner in [2, 3, 9, 17, 65] {
                    let x = input(&[extent, inner], special, double);
                    let label = format!("f64 {double} slab {extent}x{inner}");
                    let slabs = Some((Taken::Slabs, 1));
                    lanes(&label, slabs, &|| x.sum_dim(0, false).unwrap());
                    if inner != 9 {
                        lanes(&label, slabs, &|| x.mean_dim(0, true).unwrap());
                    }
                }
            }

            // One output either side of each strip width: 512 where lanes are held, and
            // the widths of steps read where they lie (F32 2048 and 4096, F64 1024 and 2048).
            let (half, wide) = if double { (1024, 2048) } else { (2048, 4096) };
            for (extent, strip) in [(300, 512), (100, half), (9, wide), (1100, 512)] {
                for inner in [strip - 1, strip, strip + 1] {
                    let x = input(&[2, extent, inner], Special::None, double);
                    let label = format!("f64 {double} strips 2x{extent}x{inner}");
                    lanes(&label, Some((Taken::Slabs, 1)), &|| {
                        x.sum_dim(1, false).unwrap()
                    });
                }
            }
        }
    });
}

#[cfg(feature = "parallel")]
#[test]
fn teams_divide_rows_slabs_runs_and_windows_and_match_the_walk() {
    let limit = team_limit() as usize;
    for workers in [2usize, 4].into_iter().filter(|&workers| workers <= limit) {
        runtime(workers).enter(|| {
            let few = workers == 4;
            for double in [false, true] {
                let size = if double { 8 } else { 4 };
                // Shapes of at least 256 KiB a worker, by the division each takes. Two slabs
                // are half of four workers, so each is split in turn.
                let split = if few { Taken::Windows } else { Taken::Slabs };
                let cases: [(&[usize], usize, Taken); 6] = [
                    (&[2048, 513], 1, Taken::Rows),
                    (&[8, 300, 150], 1, Taken::Slabs),
                    (&[4100 * 4 / size, 65 * 8 / size], 0, Taken::Runs),
                    (&[16_500 * 4 / size, 17 * 8 / size], 0, Taken::Runs),
                    (&[1025 * 4 / size, 300 * 8 / size], 0, Taken::Windows),
                    (&[2, 1025 * 4 / size, 400], 1, split),
                ];
                for (shape, dim, taken) in cases {
                    let x = input(shape, Special::Fixed, double);
                    let label = format!("workers {workers} f64 {double} {shape:?} over {dim}");
                    let expect = Some((taken, workers));
                    lanes(&label, expect, &|| x.sum_dim(dim as isize, false).unwrap());
                    lanes(&label, expect, &|| x.mean_dim(dim as isize, false).unwrap());
                }
            }

            // Three slabs or rows for four workers are one rank's each.
            for double in [false, true] {
                let most = Some((Taken::Slabs, workers.min(3)));
                let x = input(&[3, 1025, 400], Special::None, double);
                lanes("three slabs", most, &|| x.sum_dim(1, false).unwrap());
                let most = Some((Taken::Rows, workers.min(3)));
                let x = input(&[3, 150_000], Special::None, double);
                lanes("three rows", most, &|| x.mean_dim(1, false).unwrap());
            }

            // Two long rows for four workers: F32 keeps the block spans of one row a launch,
            // F64 sums runs of each row.
            let x = input(&[2, 300_000], Special::None, false);
            let rows = Some((Taken::Rows, workers));
            let expect = if few { None } else { rows };
            lanes("f32 2x300000", expect, &|| x.sum_dim(1, false).unwrap());
            let x = input(&[2, 150_000], Special::None, true);
            let expect = if few {
                Some((Taken::Runs, workers))
            } else {
                rows
            };
            lanes("f64 2x150000", expect, &|| x.sum_dim(1, false).unwrap());
            lanes("f64 2x150000", expect, &|| x.mean_dim(1, false).unwrap());
        });
    }
}

#[test]
fn scalar_and_sse_lane_kernels_match_the_walk_and_run_only_their_own_leaf() {
    use crate::ops::shared::canonical::{LeafKind, take_executed_leaves};
    use crate::ops::shared::simd::CpuFeatures;

    for features in [CpuFeatures::NONE, CpuFeatures::NONE.with_sse2(true)] {
        let masked = Runtime::builder()
            .cpu_features(features)
            .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
            .install(BuiltinCpuProvider)
            .expect("provider")
            .build()
            .expect("runtime");
        let kind = LeafKind::from_features(masked.cpu_features());

        masked.enter(|| {
            for double in [false, true] {
                for length in [1, 3, 4, 5, 17, 33, 64, 65, 129, 513, 1025, 2049] {
                    let x = input(&[3, length], Special::Fixed, double);
                    let label = format!("{kind:?} f64 {double} rows 3x{length}");
                    let rows = Some((Taken::Rows, 1));
                    lanes(&label, rows, &|| x.sum_dim(1, false).unwrap());
                    lanes(&label, rows, &|| x.mean_dim(1, false).unwrap());

                    let x = input(&[length, 5], Special::Fixed, double);
                    let label = format!("{kind:?} f64 {double} slab {length}x5");
                    let slabs = Some((Taken::Slabs, 1));
                    lanes(&label, slabs, &|| x.sum_dim(0, false).unwrap());
                    lanes(&label, slabs, &|| x.mean_dim(0, false).unwrap());
                }
                let x = input(&[2, 300, 513], Special::None, double);
                lanes("strips 2x300x513", Some((Taken::Slabs, 1)), &|| {
                    x.sum_dim(1, false).unwrap()
                });

                // The lane kernels with no walk beside them run this runtime's leaf only.
                take_executed_leaves();
                wide_bits(&x.sum_dim(1, false).unwrap(), double);
                wide_bits(&x.mean_dim(2, false).unwrap(), double);
                assert_eq!(
                    take_executed_leaves(),
                    1 << kind as u8,
                    "{kind:?} f64 {double}"
                );
            }
        });
    }
}

#[test]
fn the_single_divide_of_an_f32_mean_holds_either_side_of_two_to_the_24() {
    use crate::ops::shared::canonical::LeafKind;
    use crate::ops::shared::sum::isa::Reduced;

    let totals = values(600, Special::Fixed);
    for kind in [
        LeafKind::Scalar,
        LeafKind::Sse,
        LeafKind::Avx2,
        LeafKind::Avx512,
    ] {
        let kernels = <f32 as Reduced>::kernels(kind);
        for count in [
            1usize,
            3,
            1000,
            (1 << 24) - 1,
            1 << 24,
            (1 << 24) + 1,
            1 << 30,
        ] {
            let mut means = totals.clone();
            // SAFETY: `means` is 600 initialized exclusive totals; the table runs on this host.
            unsafe { (kernels.scale)(means.as_mut_ptr(), means.len(), count) };

            for (total, mean) in totals.iter().zip(&means) {
                let expected = (f64::from(*total) / count as f64) as f32;
                assert_eq!(
                    mean.to_bits(),
                    expected.to_bits(),
                    "{kind:?} {total} / {count}"
                );
            }
        }
    }
}

/// Workers of the schedule the automatic choice bound for the last sum of `traced`.
#[cfg(feature = "parallel")]
fn bound_workers(traced: &Runtime) -> u32 {
    let paths = traced.selected_paths();
    let last = paths
        .iter()
        .rev()
        .find(|path| path.name.starts_with("sum_dims"));
    last.expect("a sum ran").workers()
}

#[cfg(feature = "parallel")]
#[test]
fn a_packed_input_binds_a_team_only_when_it_launches_more_workers() {
    let traced = || {
        Runtime::builder()
            .install(BuiltinCpuProvider)
            .expect("provider")
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
            .dispatch_trace_limit(8)
            .build()
            .expect("runtime")
    };

    for double in [false, true] {
        // 256 KiB of input a worker: 65,536 F32 or 32,768 F64 elements.
        let share = (256 << 10) / if double { 8 } else { 4 };
        let sizes = [
            (2 * share - 4, 1),
            (2 * share, 2),
            (3 * share - 4, 2),
            (3 * share, 4),
            (4 * share, 4),
        ];
        // Row teams are powers of two: a three-core host's widest is two.
        let widest = 1 << team_limit().min(4).ilog2();
        for (elements, workers) in sizes {
            let workers = workers.min(widest);
            for (shape, dim) in [([4, elements / 4], 1), ([elements / 2, 2], 0)] {
                let runtime = traced();
                runtime.enter(|| {
                    let x = input(&shape, Special::None, double);
                    wide_bits(&x.sum_dim(dim, false).unwrap(), double);
                });
                assert_eq!(bound_workers(&runtime), workers, "f64 {double} {shape:?}");
            }
        }

        // One block of steps and a few more cannot split into runs, and windows this narrow
        // do not repay being summed lane by lane: one worker, and no team bound. Two blocks
        // are two runs when four windows would be as narrow.
        let narrow: [(&[usize], Taken, usize); 2] = if double {
            [
                (&[1023, 80], Taken::Slabs, 1),
                (&[1535, 85], Taken::Runs, 2),
            ]
        } else {
            [
                (&[2047, 160], Taken::Slabs, 1),
                (&[2100, 128], Taken::Runs, 2),
            ]
        };
        for (shape, taken, workers) in narrow {
            let runtime = traced();
            runtime.enter(|| {
                let x = input(shape, Special::None, double);
                let label = format!("f64 {double} {shape:?}");
                lanes(&label, Some((taken, workers)), &|| {
                    x.sum_dim(0, false).unwrap()
                });
            });
            assert_eq!(
                bound_workers(&runtime) as usize,
                workers,
                "f64 {double} {shape:?}"
            );
        }

        // The whole input to one output: the F32 whole-sum leaf keeps the teams its bytes
        // seed, and the F64 lane kernels bind the two workers two shares feed.
        let runtime = traced();
        runtime.enter(|| {
            let x = input(&[2 * share], Special::None, double);
            wide_bits(&x.sum_dim(0, false).unwrap(), double);
        });
        let whole = if double { 2 } else { 4 }.min(widest);
        assert_eq!(bound_workers(&runtime), whole, "f64 {double} whole");

        // A view takes the walk, which a team repays on less: its schedules are untouched.
        let runtime = traced();
        runtime.enter(|| {
            let x = input(&[768, 64], Special::None, double);
            let view = x.transpose(0, 1).unwrap();
            wide_bits(&view.sum_dim(0, false).unwrap(), double);
        });
        assert!(bound_workers(&runtime) >= 2, "f64 {double} view");
    }
}
