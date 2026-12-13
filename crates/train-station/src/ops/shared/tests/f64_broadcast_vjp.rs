//! F64 sum and broadcast-gradient checks that need no LibTorch: the canonical sum tree across
//! ISA kernels, workers and layouts, and the broadcast VJPs against exact contributions.

#![allow(clippy::min_ident_chars, clippy::too_many_arguments)]

use crate::kernel::DispatchMode;
use crate::ops::shared::tests::f64_bits::{bits, canonical_sum, collapsing, kernels};
use crate::runtime::{BuiltinCpuProvider, Runtime};
use crate::tensor::Tensor;

#[test]
fn sum_is_bit_identical_across_isas_workers_and_layouts() {
    for count in [0usize, 1, 31, 32, 33, 511, 512, 513, 1024, 1025, 40_000] {
        let values = collapsing(count, 3);
        let want = canonical_sum(&values).to_bits();
        for kernel in kernels("sum_f64") {
            let name = (kernel.as_str(), "1.0.0");
            {
                let schedule = ("serial-reduction-tree", 1u32);
                let runtime = Runtime::builder()
                    .install(BuiltinCpuProvider)
                    .expect("install")
                    .dispatch_mode(DispatchMode::force_schedule(name, schedule))
                    .build()
                    .expect("runtime");

                let got = runtime.enter(|| {
                    Tensor::from_slice(&values)
                        .expect("values")
                        .sum()
                        .expect("sum")
                        .to_vec::<f64>()
                        .expect("total")[0]
                });

                assert_eq!(got.to_bits(), want, "{kernel} n={count}");
            }
        }
    }

    let values = collapsing(64 * 1024, 9);
    let matrix = Tensor::from_iter(values.iter().copied(), &[64, 1024]).expect("matrix");
    let transposed = matrix.transpose(0, 1).expect("view").sum().expect("sum");

    assert_eq!(
        transposed.to_vec::<f64>().expect("total")[0].to_bits(),
        canonical_sum(&values).to_bits()
    );
}

/// Destination index of every element of `out_shape` when reduced onto `target`.
fn destinations(out_shape: &[usize], target: &[usize]) -> Vec<usize> {
    let count: usize = out_shape.iter().product();
    let lead = out_shape.len() - target.len();
    (0..count)
        .map(|flat| {
            let mut rest = flat;
            let mut coords = vec![0usize; out_shape.len()];
            for axis in (0..out_shape.len()).rev() {
                coords[axis] = rest % out_shape[axis];
                rest /= out_shape[axis];
            }

            let mut dest = 0usize;
            for (axis, &dim) in target.iter().enumerate() {
                let coord = if dim == 1 { 0 } else { coords[lead + axis] };
                dest = dest * dim + coord;
            }

            dest
        })
        .collect()
}

/// Canonical sum of the contributions that land on each destination, in row-major order.
fn reduce_expected(contributions: &[f64], out_shape: &[usize], target: &[usize]) -> Vec<f64> {
    let slots: usize = target.iter().product();
    let mut lists = vec![Vec::new(); slots];
    for (value, dest) in contributions.iter().zip(destinations(out_shape, target)) {
        lists[dest].push(*value);
    }

    lists.iter().map(|list| canonical_sum(list)).collect()
}

fn broadcast_at(values: &[f64], shape: &[usize], out_shape: &[usize], flat: usize) -> f64 {
    let lead = out_shape.len() - shape.len();
    let mut rest = flat;
    let mut coords = vec![0usize; out_shape.len()];
    for axis in (0..out_shape.len()).rev() {
        coords[axis] = rest % out_shape[axis];
        rest /= out_shape[axis];
    }

    let mut index = 0usize;
    for (axis, &dim) in shape.iter().enumerate() {
        index = index * dim + if dim == 1 { 0 } else { coords[lead + axis] };
    }

    values[index]
}

#[test]
fn broadcast_vjps_equal_the_canonical_tree_of_exact_contributions() {
    use crate::BackwardOptions;

    let cases: [(&[usize], &[usize]); 3] = [
        (&[5, 7, 3], &[3]),
        (&[64, 33], &[64, 1]),
        (&[4, 1, 40], &[1, 9, 1]),
    ];

    for (left_shape, right_shape) in cases {
        let out_shape: Vec<usize> = {
            let rank = left_shape.len().max(right_shape.len());
            (0..rank)
                .map(|axis| {
                    let pick = |shape: &[usize]| {
                        let lead = rank - shape.len();
                        if axis < lead { 1 } else { shape[axis - lead] }
                    };
                    pick(left_shape).max(pick(right_shape))
                })
                .collect()
        };

        let out_count: usize = out_shape.iter().product();
        let left_values = collapsing(left_shape.iter().product(), 17);
        let right_values: Vec<f64> = collapsing(right_shape.iter().product(), 23)
            .into_iter()
            .map(|value| if value == 0.0 { 1.5 } else { value })
            .collect();
        let seed_values = collapsing(out_count, 31);

        let at = |values: &[f64], shape: &[usize], flat: usize| {
            broadcast_at(values, shape, &out_shape, flat)
        };
        type Rule = (&'static str, fn(f64, f64, f64) -> (f64, f64));
        let rules: [Rule; 4] = [
            ("add", |seed, _, _| (seed, seed)),
            ("sub", |seed, _, _| (seed, -seed)),
            ("mul", |seed, a, b| (seed * b, seed * a)),
            ("div", |seed, a, b| (seed / b, (-seed) * ((a / b) / b))),
        ];

        for (name, rule) in rules {
            let left = Tensor::from_iter(left_values.iter().copied(), left_shape)
                .expect("left")
                .requires_grad(true)
                .expect("leaf");
            let right = Tensor::from_iter(right_values.iter().copied(), right_shape)
                .expect("right")
                .requires_grad(true)
                .expect("leaf");

            let out = match name {
                "add" => left.add(&right),
                "sub" => left.sub(&right),
                "mul" => left.mul(&right),
                _ => left.div(&right),
            }
            .expect("op");

            let seed = Tensor::from_iter(seed_values.iter().copied(), &out_shape).expect("seed");
            out.backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .expect("backward");

            let (mut left_parts, mut right_parts) = (Vec::new(), Vec::new());
            #[allow(clippy::needless_range_loop)]
            for flat in 0..out_count {
                let a = at(&left_values, left_shape, flat);
                let b = at(&right_values, right_shape, flat);
                let (ga, gb) = rule(seed_values[flat], a, b);
                left_parts.push(ga);
                right_parts.push(gb);
            }

            let want_left = reduce_expected(&left_parts, &out_shape, left_shape);
            let want_right = reduce_expected(&right_parts, &out_shape, right_shape);

            let got_left = left
                .grad()
                .expect("left gradient")
                .to_vec::<f64>()
                .expect("values");
            let got_right = right
                .grad()
                .expect("right gradient")
                .to_vec::<f64>()
                .expect("values");

            assert_eq!(
                bits(&got_left),
                bits(&want_left),
                "{name} left {left_shape:?}x{right_shape:?}"
            );
            assert_eq!(
                bits(&got_right),
                bits(&want_right),
                "{name} right {left_shape:?}x{right_shape:?}"
            );
        }
    }
}

#[test]
fn square_backward_is_seed_times_doubled_input() {
    use crate::BackwardOptions;

    let values = collapsing(777, 41);
    let seeds = collapsing(777, 43);

    let leaf = Tensor::from_slice(&values)
        .expect("leaf")
        .requires_grad(true)
        .expect("leaf");

    leaf.square()
        .expect("square")
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&seeds).expect("seed")),
            retain: false,
        })
        .expect("backward");

    let want: Vec<f64> = seeds
        .iter()
        .zip(&values)
        .map(|(g, x)| g * (x * 2.0))
        .collect();

    let got = leaf
        .grad()
        .expect("gradient")
        .to_vec::<f64>()
        .expect("values");

    assert_eq!(bits(&got), bits(&want));
}
