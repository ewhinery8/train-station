//! The vector row walker against the scalar canonical walk, bit for bit: identity leading
//! reductions (every bias and broadcast gradient), the owned-lane fold and mapped bodies.

use crate::CpuThreading;
use crate::kernel::partition_contiguous;
use crate::layout::Layout;
use crate::ops::shared::canonical::sum_axes::ReduceAxes;
use crate::ops::shared::canonical::sum_body::IdentityBody;
use crate::ops::shared::canonical::sum_fast::row_walk;
use crate::ops::shared::canonical::sum_leaf::write_rows;
use crate::ops::shared::canonical::sum_map::{NegateBody, SumMap, SumMapBody};
use crate::ops::shared::canonical::sum_to::SumWork;
use crate::ops::shared::canonical::{BLOCK, LeafKind, reduce_blocks, strided_block};
use crate::ops::shared::sum::adjoint::{sum_to, sum_to_div, sum_to_mul, sum_to_neg};
use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, Runtime};
use crate::tensor::Tensor;

const ROWS: [usize; 13] = [1, 2, 7, 8, 9, 63, 64, 65, 1023, 1024, 1025, 2049, 4097];
const DESTINATIONS: [usize; 9] = [1, 7, 8, 9, 63, 64, 65, 200, 1536];

fn hash(step: usize, destination: usize) -> u32 {
    let mut state =
        (step as u32).wrapping_mul(0x9e37_79b9) ^ (destination as u32).wrapping_mul(0x85eb_ca6b);
    state ^= state >> 15;
    state = state.wrapping_mul(0x2c1b_3c6d);
    state ^ (state >> 12)
}

/// Finite `[rows, destinations]` values: signed zeros, tiny values and `±3e30` pairs that
/// cancel inside a destination's column.
fn finite(rows: usize, destinations: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(rows * destinations);
    for step in 0..rows {
        for destination in 0..destinations {
            let noise = (hash(step, destination) as i32 % 4096) as f32 / 64.0;
            values.push(match (step + destination) % 13 {
                0 => -0.0,
                1 if (step / 13) % 2 == 0 => 3.0e30,
                1 => -3.0e30,
                2 => 0.0,
                3 => noise * 1.0e-30,
                _ => noise,
            });
        }
    }
    values
}

/// [`finite`] with NaNs of several payloads and infinities of both signs mixed in.
fn special(rows: usize, destinations: usize) -> Vec<f32> {
    let mut values = finite(rows, destinations);
    for (index, value) in values.iter_mut().enumerate() {
        let code = hash(index, 7);
        if code.is_multiple_of(211) {
            *value = match code % 5 {
                0 => f32::from_bits(0x7fc0_0001 + (code >> 20)),
                1 => f32::from_bits(0xffc0_1234),
                2 => f32::from_bits(0x7f80_0042),
                3 => f32::INFINITY,
                _ => f32::NEG_INFINITY,
            };
        }
    }
    values
}

/// The canonical tree of each destination over the logical values of `shape`, reduced
/// onto the right-aligned `target`, with the scalar strided leaf and block counter.
///
/// Each result carries whether its bits are fixed. When two NaNs of different payloads,
/// or `+inf` and `-inf` (whose sum is the default NaN), meet in one destination, the
/// payload that survives depends on which operand of an addition the compiled code holds
/// first: IEEE 754 and Rust leave it open, and the scalar walk itself picks either. Only
/// the NaN class is then fixed.
fn reference(values: &[f32], layout: (&[usize], &[usize]), map: fn(f32) -> f32) -> Vec<Expected> {
    let (shape, target) = layout;
    let leading = shape.len() - target.len();
    let mut lists = vec![Vec::new(); target.iter().product()];
    let mut coords = vec![0usize; shape.len()];

    for &value in values {
        let mut destination = 0;
        for (axis, &extent) in target.iter().enumerate() {
            let coordinate = if extent == 1 {
                0
            } else {
                coords[leading + axis]
            };
            destination = destination * extent + coordinate;
        }
        lists[destination].push(map(value));

        for axis in (0..shape.len()).rev() {
            coords[axis] += 1;
            if coords[axis] < shape[axis] {
                break;
            }
            coords[axis] = 0;
        }
    }

    lists
        .iter()
        .map(|list: &Vec<f32>| {
            let sum = reduce_blocks((0, list.len().div_ceil(BLOCK)), |block| {
                strided_block(list.len(), block, |step| list[step])
            });
            let mut payloads: Vec<u32> = list
                .iter()
                .filter(|value| value.is_nan())
                .map(|value| value.to_bits() | 0x0040_0000)
                .collect();
            payloads.sort_unstable();
            payloads.dedup();
            let infinities = list.contains(&f32::INFINITY) && list.contains(&f32::NEG_INFINITY);
            Expected {
                bits: sum.to_bits(),
                fixed: !sum.is_nan() || (payloads.len() <= 1 && !infinities),
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
struct Expected {
    bits: u32,
    fixed: bool,
}

/// Every destination has the expected bits, or the NaN class where the bits are open.
fn assert_matches(actual: &[u32], expected: &[Expected], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (index, (&bits, want)) in actual.iter().zip(expected).enumerate() {
        let matches = if want.fixed {
            bits == want.bits
        } else {
            f32::from_bits(bits).is_nan()
        };
        assert!(
            matches,
            "{label}: destination {index} is {bits:#010x}, expected {:#010x} (fixed {})",
            want.bits, want.fixed
        );
    }
}

fn identity(value: f32) -> f32 {
    value
}

fn negate(value: f32) -> f32 {
    -value
}

fn bits_of(tensor: &Tensor) -> Vec<u32> {
    let values = tensor.to_vec::<f32>().expect("values");
    values.into_iter().map(f32::to_bits).collect()
}

fn each_kind(mut body: impl FnMut(LeafKind)) {
    let host = LeafKind::host();
    let kinds = [
        LeafKind::Scalar,
        LeafKind::Sse,
        LeafKind::Avx2,
        LeafKind::Avx512,
    ];
    let available = match host {
        LeafKind::Scalar => 1,
        LeafKind::Sse => 2,
        LeafKind::Avx2 => 3,
        LeafKind::Avx512 => 4,
    };
    for kind in &kinds[..available] {
        body(*kind);
    }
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

/// The leaf over `[rows, destinations]` at every host leaf kind, in one and four
/// destination ranges, against the scalar walk.
fn leaf<M: SumMapBody>(mapped: (M, fn(f32) -> f32), values: &[f32], extents: (usize, usize)) {
    let ((body, map), (rows, destinations)) = (mapped, extents);
    let expected = reference(values, (&[rows, destinations], &[destinations]), map);
    let layout = Layout::from_shape(&[rows, destinations], 4).expect("layout");

    each_kind(|kind| {
        for parts in [1, 4] {
            let mut written = vec![f32::from_bits(0x7fc0_dead); destinations];
            let axes = ReduceAxes::build(&[rows, destinations], &[destinations], 1);
            let work = SumWork {
                source: values.as_ptr().cast(),
                destination: written.as_mut_ptr(),
                layout: &layout,
                dest_stride: axes.destination_stride(&layout),
                axes,
                map: SumMap::identity(),
                per_destination: rows,
                destination_count: destinations,
                single: false,
                packed: false,
                seed_repeat: false,
                uniform: false,
                kind,
                panic_after_admit: false,
            };
            for rank in 0..parts {
                let (start, end) = partition_contiguous(destinations, rank, parts);
                write_rows(body, &work, start, end);
            }
            drop(work);

            let actual: Vec<u32> = written.iter().copied().map(f32::to_bits).collect();
            let label = format!("{kind:?} rows {rows} destinations {destinations} parts {parts}");
            assert_matches(&actual, &expected, &label);
        }
    });
}

#[test]
fn row_leaf_matches_the_scalar_walk_at_every_kind_and_extent() {
    for rows in ROWS {
        for destinations in DESTINATIONS {
            let values = finite(rows, destinations);
            leaf((IdentityBody, identity), &values, (rows, destinations));

            if rows <= 1025 && destinations <= 200 {
                leaf((NegateBody, negate), &values, (rows, destinations));
                let values = special(rows, destinations);
                leaf((IdentityBody, identity), &values, (rows, destinations));
                leaf((NegateBody, negate), &values, (rows, destinations));
            }
        }
    }
}

#[test]
fn identity_leading_sum_to_matches_the_scalar_walk_with_one_and_four_workers() {
    for workers in [1, 4] {
        runtime(workers).enter(|| {
            for rows in ROWS {
                for destinations in DESTINATIONS {
                    let values = finite(rows, destinations);
                    let shape = [rows, destinations];
                    let source = Tensor::from_iter(values.iter().copied(), &shape).expect("source");

                    // `[1, N]` onto `[1, N]` is the identity, not a reduction.
                    let targets = [&[destinations][..], &[1, destinations][..]];
                    for target in targets.into_iter().filter(|target| *target != shape) {
                        let expected = reference(&values, (&shape, target), identity);
                        let actual = bits_of(&sum_to(&source, target).expect("sum_to"));
                        let label = format!("workers {workers} {shape:?} -> {target:?}");
                        assert_matches(&actual, &expected, &label);
                    }
                }
            }

            let (rows, destinations) = (2049, 65);
            let values = special(rows, destinations);
            let source = Tensor::from_iter(values.iter().copied(), &[rows, destinations]).unwrap();
            let expected = reference(&values, (&[rows, destinations], &[destinations]), identity);
            let actual = bits_of(&sum_to(&source, &[destinations]).unwrap());
            assert_matches(&actual, &expected, "special 2049x65");
        });
    }
}

/// Whether `sum_to(view, target)` takes the vector row walker (else the scalar walk).
fn takes_row_walk(view: &Tensor, target: &[usize]) -> bool {
    let layout = view.layout();
    let leading = layout.rank() - target.len();
    let axes = ReduceAxes::build(layout.shape(), target, leading);
    let seed_repeat = axes.repeated_seed(layout);
    let uniform = seed_repeat && axes.uniform_seed(layout);
    let packed = axes.packed_suffix(layout);
    let destination_count: usize = target.iter().product();
    let work = SumWork {
        source: std::ptr::null(),
        destination: std::ptr::null_mut(),
        layout,
        dest_stride: axes.destination_stride(layout),
        axes,
        map: SumMap::identity(),
        per_destination: layout.numel() / destination_count,
        destination_count,
        single: false,
        packed,
        seed_repeat,
        uniform,
        kind: LeafKind::Scalar,
        panic_after_admit: false,
    };

    !packed && !uniform && row_walk(&work)
}

fn base(shape: &[usize]) -> (Vec<f32>, Tensor) {
    let count: usize = shape.iter().product();
    let width = *shape.last().expect("rank");
    let values = finite(count / width, width);
    let tensor = Tensor::from_iter(values.iter().copied(), shape).expect("base");
    (values, tensor)
}

#[test]
fn rank_three_four_and_view_sources_match_the_scalar_walk() {
    let mut cases: Vec<(Tensor, Vec<usize>, bool)> = Vec::new();
    let (_, rank3) = base(&[5, 37, 200]);
    for (target, row) in [
        (vec![200], true),
        (vec![37, 200], true),
        (vec![1, 1, 200], true),
        (vec![5, 1, 200], false),
    ] {
        cases.push((rank3.clone(), target, row));
    }
    let (_, rank4) = base(&[3, 4, 33, 65]);
    for (target, row) in [
        (vec![65], true),
        (vec![33, 65], true),
        (vec![4, 33, 65], true),
        (vec![1, 1, 1, 65], true),
        (vec![3, 1, 1, 65], false),
        (vec![1, 4, 1, 65], false),
    ] {
        cases.push((rank4.clone(), target, row));
    }
    let (_, long) = base(&[2, 1100, 9]);
    cases.push((long, vec![9], true));

    let (_, wide) = base(&[200, 1100]);
    cases.push((wide.transpose(0, 1).unwrap(), vec![200], false));
    let (_, tall) = base(&[1100, 203]);
    cases.push((tall.narrow(0, 3, 1050).unwrap(), vec![203], true));
    let (_, short) = base(&[300, 70]);
    cases.push((short.narrow(1, 1, 65).unwrap(), vec![65], false));
    let (_, row) = base(&[1, 65]);
    cases.push((row.expand(&[1100, 65]).unwrap(), vec![65], true));
    let (_, middle) = base(&[4, 1, 65]);
    cases.push((middle.expand(&[4, 300, 65]).unwrap(), vec![4, 1, 65], false));

    for workers in [1, 4] {
        runtime(workers).enter(|| {
            for (view, target, row) in &cases {
                assert_eq!(
                    takes_row_walk(view, target),
                    *row,
                    "{:?} -> {target:?}",
                    view.shape()
                );
                let logical = view.contiguous().unwrap().to_vec::<f32>().unwrap();
                let expected = reference(&logical, (view.shape(), target), identity);
                let actual = bits_of(&sum_to(view, target).expect("sum_to"));
                let label = format!("workers {workers} {:?} -> {target:?}", view.shape());
                assert_matches(&actual, &expected, &label);
            }
        });
    }
}

/// Blocks that own fewer than 64 rows fold only their power-of-two lanes. All `-0.0` and
/// mixed inputs, through the identity, negated, multiplied and divided reductions.
#[test]
fn owned_lane_blocks_keep_every_body_bit() {
    for workers in [1, 4] {
        runtime(workers).enter(|| {
            for owned in [1, 2, 3, 5, 8, 9, 33, 63] {
                for rows in [owned, BLOCK + owned] {
                    for destinations in [9, 200] {
                        for zeros in [true, false] {
                            owned_case((rows, destinations), zeros);
                        }
                    }
                }
            }
        });
    }
}

fn owned_case(extents: (usize, usize), zeros: bool) {
    let (rows, destinations) = extents;
    let shape = [rows, destinations];
    let target = [destinations];
    let values = if zeros {
        vec![-0.0; rows * destinations]
    } else {
        finite(rows, destinations)
    };
    let source = Tensor::from_iter(values.iter().copied(), &shape).unwrap();
    let narrow: Vec<f32> = (0..destinations)
        .map(|index| if index % 2 == 0 { -1.5 } else { 3.0 })
        .collect();
    let full: Vec<f32> = (0..rows * destinations)
        .map(|index| narrow[index % destinations] * if index % 3 == 0 { -0.5 } else { 1.0 })
        .collect();
    let message = format!("rows {rows} destinations {destinations} zeros {zeros}");

    let expected = reference(&values, (&shape, &target), identity);
    let actual = bits_of(&sum_to(&source, &target).unwrap());
    assert_matches(&actual, &expected, &message);
    let expected = reference(&values, (&shape, &target), negate);
    let actual = bits_of(&sum_to_neg(&source, &target).unwrap());
    assert_matches(&actual, &expected, &message);

    for (factors, factor_shape) in [(&narrow, &target[..]), (&full, &shape[..])] {
        let factor = Tensor::from_iter(factors.iter().copied(), factor_shape).unwrap();
        let at = |index: usize| factors[index % factors.len()];

        let products: Vec<f32> = values
            .iter()
            .enumerate()
            .map(|(index, value)| value * at(index))
            .collect();
        let expected = reference(&products, (&shape, &target), identity);
        let actual = bits_of(&sum_to_mul(&source, &factor, &target).unwrap());
        assert_matches(
            &actual,
            &expected,
            &format!("mul {factor_shape:?} {message}"),
        );

        let quotients: Vec<f32> = values
            .iter()
            .enumerate()
            .map(|(index, value)| value / at(index))
            .collect();
        let expected = reference(&quotients, (&shape, &target), identity);
        let actual = bits_of(&sum_to_div(&source, &factor, &target).unwrap());
        assert_matches(
            &actual,
            &expected,
            &format!("div {factor_shape:?} {message}"),
        );
    }
}
