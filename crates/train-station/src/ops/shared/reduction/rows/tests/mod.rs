//! Forward sums and means through the lane kernels against the per-output scalar walk they
//! replace, bit for bit, through the public ops.

use std::cell::Cell;

use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, Runtime};
use crate::tensor::Tensor;
use crate::{CpuThreading, ReduceOptions};

thread_local! {
    static SCALAR: Cell<bool> = const { Cell::new(false) };
    static ADJACENT: Cell<usize> = const { Cell::new(0) };
    static TAKEN: Cell<Option<(Taken, usize)>> = const { Cell::new(None) };
}

/// How the lane kernels divided a reduction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Taken {
    /// Contiguous rows, a range of rows a rank.
    Rows,
    /// Whole slabs of adjacent outputs, a range of slabs a rank.
    Slabs,
    /// Runs of whole blocks of one slab's steps.
    Runs,
    /// Windows of one slab's outputs.
    Windows,
}

/// Whether this thread forces the per-output scalar walk.
pub(super) fn scalar_walk() -> bool {
    SCALAR.with(Cell::get)
}

/// Counts reductions that took the adjacent-output walker on this thread.
pub(super) fn note_adjacent() {
    ADJACENT.with(|count| count.set(count.get() + 1));
}

/// Records the division and team of the reduction the lane kernels ran on this thread.
pub(super) fn note_taken(taken: Taken, team: usize) {
    TAKEN.with(|last| last.set(Some((taken, team))));
}

const ROWS: [usize; 13] = [1, 2, 7, 8, 9, 63, 64, 65, 1023, 1024, 1025, 2049, 4097];
const COLUMNS: [usize; 9] = [1, 7, 8, 9, 63, 64, 65, 200, 1536];

/// Which nonfinite values the input carries.
#[derive(Clone, Copy, PartialEq)]
enum Special {
    /// Finite only: signed zeros, cancelling large pairs, tiny and ordinary values.
    None,
    /// One NaN payload and `+inf`: every output has fixed bits.
    Fixed,
    /// NaNs of many payloads, `+inf` and `-inf`. Where two payloads (or `inf - inf`'s
    /// default NaN and a payload) meet, IEEE 754 and Rust leave which survives to the
    /// order the compiled code holds the operands in, and the scalar walk itself takes
    /// either: such outputs are compared as NaN.
    Mixed,
}

fn values(count: usize, special: Special) -> Vec<f32> {
    let mut state = 0x9e37_79b9u32;
    let (fixed, mixed) = (special != Special::None, special == Special::Mixed);
    (0..count)
        .map(|index| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (state as i32 % 4096) as f32 / 64.0;
            match index % 13 {
                0 => -0.0,
                1 if (index / 13) % 2 == 0 => 3.0e30,
                1 => -3.0e30,
                2 if mixed && state.is_multiple_of(7) => {
                    f32::from_bits(0x7fc0_0001 + (state >> 24))
                }
                2 if fixed && state.is_multiple_of(7) => f32::from_bits(0x7fc0_0001),
                3 if fixed && state.is_multiple_of(11) => f32::INFINITY,
                4 if mixed && state.is_multiple_of(13) => f32::NEG_INFINITY,
                5 => noise * 1.0e-30,
                _ => noise,
            }
        })
        .collect()
}

fn runtime(workers: usize) -> Runtime {
    let mut options = CpuExecutionOptions::new().with_max_workers(workers as u32);
    if workers == 1 {
        options = options.with_threading(CpuThreading::CallerOnly);
    }
    Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("provider")
        .cpu_execution(options)
        .build()
        .expect("runtime")
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    let values = tensor.to_vec::<f32>().expect("values");
    values.into_iter().map(f32::to_bits).collect()
}

/// The reduction through the walker and through the forced scalar walk: equal bits (NaN
/// against NaN for [`Special::Mixed`] inputs), and the walker taken exactly when
/// `expect.0`.
fn same(label: &str, expect: (bool, Special), reduce: &dyn Fn() -> Tensor) {
    let (adjacent, special) = expect;
    // Reading the values is what runs the kernel, so each read sits inside its own window.
    ADJACENT.with(|count| count.set(0));
    let walked = reduce();
    let actual = bits(&walked);
    let hits = ADJACENT.with(Cell::get);
    SCALAR.with(|flag| flag.set(true));
    let reference = reduce();
    let expected = bits(&reference);
    SCALAR.with(|flag| flag.set(false));

    assert_eq!(walked.shape(), reference.shape(), "{label}");
    for (index, (&left, right)) in actual.iter().zip(expected).enumerate() {
        let nan = |value: u32| f32::from_bits(value).is_nan();
        let class = special == Special::Mixed && nan(left) && nan(right);
        assert!(
            left == right || class,
            "{label}: output {index} is {left:#010x}, expected {right:#010x}"
        );
    }
    assert_eq!(hits > 0, adjacent, "{label}: walker hits {hits}");
}

/// The leading kernel's gate: outputs adjacent at every reduced step of a packed input.
fn adjacent(_extent: usize, inner: usize) -> bool {
    inner > 1
}

#[test]
fn leading_sums_match_the_scalar_walk_with_one_three_and_four_workers() {
    for workers in [1, 3, 4] {
        runtime(workers).enter(|| {
            for rows in ROWS {
                for columns in COLUMNS {
                    let count = rows * columns;
                    let x = Tensor::from_iter(values(count, Special::None), &[rows, columns]);
                    let x = x.unwrap();
                    let label = format!("workers {workers} sum0 {rows}x{columns}");
                    let gate = adjacent(rows, columns);
                    same(&label, (gate, Special::None), &|| {
                        x.sum_dim(0, false).unwrap()
                    });

                    if rows <= 1025 && columns <= 200 {
                        same(&label, (gate, Special::None), &|| {
                            x.mean_dim(0, true).unwrap()
                        });
                        for special in [Special::Fixed, Special::Mixed] {
                            let x = Tensor::from_iter(values(count, special), &[rows, columns]);
                            let x = x.unwrap();
                            same(&label, (gate, special), &|| x.sum_dim(0, true).unwrap());
                            same(&label, (gate, special), &|| x.mean_dim(0, false).unwrap());
                        }
                    }
                }
            }
        });
    }
}

#[test]
fn middle_and_multi_axis_reductions_match_the_scalar_walk() {
    // `[B, R, D]` over axis 1 (a rank's output range can start inside a block of D),
    // over axis 0 (D adjacent outputs per step), rank 4 over two leading or middle axes.
    let rank3 = [
        [2, 1100, 9],
        [3, 64, 65],
        [5, 7, 200],
        [2, 4097, 8],
        [7, 9, 1536],
        [4, 300, 7],
    ];
    for workers in [1, 3, 4] {
        runtime(workers).enter(|| {
            for (shape, special) in rank3
                .into_iter()
                .flat_map(|shape| [Special::Fixed, Special::Mixed].map(|special| (shape, special)))
            {
                let x = Tensor::from_iter(values(shape.iter().product(), special), &shape);
                let x = x.unwrap();
                let label = format!("workers {workers} {shape:?}");
                let middle = (adjacent(shape[1], shape[2]), special);
                same(&label, middle, &|| x.sum_dim(1, false).unwrap());
                same(&label, middle, &|| x.mean_dim(1, true).unwrap());
                let first = (adjacent(shape[0], shape[1] * shape[2]), special);
                same(&label, first, &|| x.sum_dim(0, true).unwrap());
                let both = (adjacent(shape[0] * shape[1], shape[2]), special);
                let options = ReduceOptions::new([0, 1], false);
                same(&label, both, &|| x.sum_dims(&options).unwrap());
            }

            let shape = [3, 4, 33, 65];
            let x = Tensor::from_iter(values(shape.iter().product(), Special::Mixed), &shape);
            let x = x.unwrap();
            for (dims, extent, inner) in [
                (vec![0, 1], 12, 33 * 65),
                (vec![1, 2], 132, 65),
                (vec![0], 3, 4 * 33 * 65),
                (vec![2], 33, 65),
                (vec![0, 2], 0, 0),
                (vec![3], 0, 0),
            ] {
                let options = ReduceOptions::new(dims.clone(), true);
                let label = format!("workers {workers} {shape:?} over {dims:?}");
                let expect = (adjacent(extent, inner), Special::Mixed);
                same(&label, expect, &|| x.sum_dims(&options).unwrap());
            }
        });
    }
}

#[test]
fn view_inputs_match_the_scalar_walk() {
    for workers in [1, 4] {
        runtime(workers).enter(|| {
            let mixed = values(1100 * 203, Special::Mixed);
            let tall = Tensor::from_iter(mixed, &[1100, 203]).unwrap();
            let (walked, walk) = ((true, Special::Mixed), (false, Special::Mixed));
            let narrowed = tall.narrow(0, 3, 1050).unwrap();
            same("narrowed rows", walked, &|| {
                narrowed.sum_dim(0, false).unwrap()
            });
            let columns = tall.narrow(1, 1, 65).unwrap();
            same("narrowed columns", walk, &|| {
                columns.sum_dim(0, false).unwrap()
            });
            let transposed = tall.transpose(0, 1).unwrap();
            same("transposed", walk, &|| {
                transposed.sum_dim(1, false).unwrap()
            });
            let row = Tensor::from_iter(values(65, Special::None), &[1, 65]).unwrap();
            let expanded = row.expand(&[1100, 65]).unwrap();
            same("expanded", walk, &|| expanded.mean_dim(0, false).unwrap());
        });
    }
}

#[path = "reduction_rows_lane_tests.rs"]
mod lanes;
