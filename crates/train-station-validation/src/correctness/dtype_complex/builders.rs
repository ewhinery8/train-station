//! Independent complex scenario builders: the real coordinate arithmetic and the unary, binary
//! and matrix fixtures built from it.

#![allow(clippy::min_ident_chars, clippy::too_many_arguments)]

use super::{Pair, Scenario, encode, input};
use crate::Fixture;

pub(super) fn product(a: Pair, b: Pair) -> Pair {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

pub(super) fn quotient(a: Pair, b: Pair) -> Pair {
    let norm = b.0 * b.0 + b.1 * b.1;
    (
        (a.0 * b.0 + a.1 * b.1) / norm,
        (a.1 * b.0 - a.0 * b.1) / norm,
    )
}

pub(super) fn adjoint(seed: Pair, derivative: Pair) -> Pair {
    // Real Jacobian transpose, not the candidate's complex arithmetic/conjugation helper.
    (
        seed.0 * derivative.0 + seed.1 * derivative.1,
        -seed.0 * derivative.1 + seed.1 * derivative.0,
    )
}

pub(super) fn add(into: &mut Pair, value: Pair) {
    into.0 += value.0;
    into.1 += value.1;
}

pub(super) fn simple(
    family: &str,
    narrow: bool,
    count: usize,
    broadcast: bool,
    offset: bool,
) -> Scenario {
    let a: Vec<Pair> = (0..count)
        .map(|i| (((i % 13) as f64 - 6.0) / 8.0, ((i % 7) as f64 - 3.0) / 4.0))
        .collect();

    let binary = matches!(family, "add" | "sub" | "mul" | "div");
    let right_count = if broadcast { 1 } else { count };
    let b: Vec<Pair> = (0..right_count)
        .map(|i| (1.0 + (i % 3) as f64 / 4.0, -0.5 + (i % 5) as f64 / 8.0))
        .collect();

    let reducing = matches!(family, "sum" | "sum_dims");
    let shape = vec![count];
    let out_shape = if reducing { vec![] } else { shape.clone() };
    let out_count = if reducing { 1 } else { count };

    let seeds: Vec<Pair> = (0..out_count)
        .map(|i| (0.5 + (i % 3) as f64 / 4.0, -0.75 + (i % 5) as f64 / 8.0))
        .collect();

    let mut out = vec![(0.0, 0.0); out_count];
    let mut ga = vec![(0.0, 0.0); count];
    let mut gb = vec![(0.0, 0.0); right_count];

    for i in 0..count {
        let j = if broadcast { 0 } else { i };
        let seed = seeds[if reducing { 0 } else { i }];
        let right = b.get(j).copied().unwrap_or((0.0, 0.0));

        let (value, da, db) = match family {
            "add" => ((a[i].0 + right.0, a[i].1 + right.1), (1.0, 0.0), (1.0, 0.0)),
            "sub" => (
                (a[i].0 - right.0, a[i].1 - right.1),
                (1.0, 0.0),
                (-1.0, 0.0),
            ),
            "mul" => (product(a[i], right), right, a[i]),
            "div" => {
                let q = quotient(a[i], right);
                let d = quotient(q, right);
                (q, quotient((1.0, 0.0), right), (-d.0, -d.1))
            }
            "square" => (
                product(a[i], a[i]),
                (2.0 * a[i].0, 2.0 * a[i].1),
                (0.0, 0.0),
            ),
            _ => (a[i], (1.0, 0.0), (0.0, 0.0)),
        };

        if reducing {
            add(&mut out[0], value)
        } else {
            out[i] = value;
        }

        ga[i] = adjoint(seed, da);
        if binary {
            let contribution = adjoint(seed, db);
            if broadcast {
                add(&mut gb[j], contribution);
            } else {
                gb[j] = contribution;
            }
        }
    }

    let left = input("left", &a, &shape, narrow, offset);
    let mut bases = vec![left.0];
    let mut tensors = vec![left.1];

    let mut gradients = if offset {
        ga.insert(0, (0.0, 0.0));
        vec![encode(&ga, &[count + 1], narrow)]
    } else {
        vec![encode(&ga, &shape, narrow)]
    };

    if binary {
        let right_shape = if broadcast { vec![] } else { shape.clone() };
        let right = input("right", &b, &right_shape, narrow, false);
        bases.push(right.0);
        tensors.push(right.1);
        gradients.push(encode(&gb, &right_shape, narrow));
    }

    Scenario {
        name: format!(
            "complex_{}_{count}_b{broadcast}_o{offset}",
            if narrow { "c64" } else { "c128" }
        ),
        fixture: Fixture::new(bases, tensors),
        output: encode(&out, &out_shape, narrow),
        gradients,
        seed: encode(&seeds, &out_shape, narrow),
        attributes: if family == "sum_dims" {
            train_station::ReduceOptions::new([0], false).encode()
        } else {
            vec![]
        },
        narrow,
    }
}

pub(super) fn matrix(narrow: bool, variant: usize) -> Scenario {
    let (ashape, bshape): (Vec<usize>, Vec<usize>) = match variant {
        0 => (vec![2, 3], vec![3, 5]),
        1 => (vec![2, 2, 3], vec![1, 3, 5]),
        2 => (vec![3], vec![2, 3, 5]),
        3 => (vec![2, 2, 3], vec![3]),
        4 => (vec![3], vec![3]),
        5 => (vec![2, 0], vec![0, 5]),
        6 => (vec![7, 65], vec![65, 19]),
        7 => (vec![2, 7, 65], vec![1, 65, 19]),
        8 => (vec![17, 129], vec![129, 33]),
        9 => (vec![5, 63], vec![63, 9]),
        10 => (vec![5, 64], vec![64, 9]),
        11 => (vec![1, 1], vec![1, 1]),
        13 => (vec![0, 2, 3], vec![3, 2]),
        14 => (vec![2, 1, 1, 1, 1, 1, 1, 2, 3], vec![3, 2]),
        15 => (vec![1, 1, 1, 1, 1, 1, 1, 2, 3], vec![3, 2]),
        16 => (vec![0, 3], vec![3, 2]),
        17 => (vec![1usize << 32, 0, 1usize << 32, 2, 3], vec![3, 2]),
        _ => (vec![5, 257], vec![257, 13]),
    };

    let a: Vec<_> = (0..ashape.iter().product())
        .map(|i| ((i as f64 - 3.0) / 8.0, (i % 5) as f64 / 4.0 - 0.5))
        .collect();
    let b: Vec<_> = (0..bshape.iter().product())
        .map(|i| ((i % 7) as f64 / 4.0 - 0.5, (i % 3) as f64 / 8.0 - 0.25))
        .collect();

    let (av, bv) = (ashape.len() == 1, bshape.len() == 1);
    let (m, k, n) = (
        if av { 1 } else { ashape[ashape.len() - 2] },
        ashape[ashape.len() - 1],
        if bv { 1 } else { bshape[bshape.len() - 1] },
    );

    let mut logical_left = ashape.clone();
    if variant == 15 {
        logical_left[0] = 2;
    }
    let left_prefix = &logical_left[..logical_left.len().saturating_sub(2)];
    let right_prefix = &bshape[..bshape.len().saturating_sub(2)];
    let mut shape = if left_prefix.len() >= right_prefix.len() {
        left_prefix.to_vec()
    } else {
        right_prefix.to_vec()
    };

    for (axis, extent) in right_prefix.iter().rev().enumerate() {
        let index = shape.len() - 1 - axis;
        if shape[index] == 1 {
            shape[index] = *extent;
        }
    }

    let prefix = shape.clone();
    let batches: usize = prefix.iter().product();

    if !av {
        shape.push(m)
    }
    if !bv {
        shape.push(n)
    }

    let seeds: Vec<_> = (0..batches * m * n)
        .map(|i| ((i % 3) as f64 / 4.0 + 0.5, (i % 5) as f64 / 8.0 - 0.75))
        .collect();

    let mut out = vec![(0.0, 0.0); seeds.len()];
    let mut ga = vec![(0.0, 0.0); a.len()];
    let mut gb = vec![(0.0, 0.0); b.len()];

    for batch in 0..batches {
        for row in 0..m {
            for col in 0..n {
                let o = (batch * m + row) * n + col;
                for step in 0..k {
                    let ai = matrix_batch(&ashape, &prefix, batch) * m * k + row * k + step;
                    let bi = matrix_batch(&bshape, &prefix, batch) * k * n + step * n + col;
                    add(&mut out[o], product(a[ai], b[bi]));
                    if bv {
                        ga[ai] = adjoint(seeds[o], b[bi]);
                    } else {
                        add(&mut ga[ai], adjoint(seeds[o], b[bi]));
                    }
                    if av && bv {
                        gb[bi] = adjoint(seeds[o], a[ai]);
                    } else {
                        add(&mut gb[bi], adjoint(seeds[o], a[ai]));
                    }
                }
            }
        }
    }

    let mut left = input("left", &a, &ashape, narrow, false);
    if variant == 15 {
        left.1 = crate::correctness::operand_view::Read::Expanded(logical_left).tensor(
            (&ashape, if narrow { 8 } else { 16 }),
            ("left", "left", Some("leaf-left".into())),
        );
    }
    let right = input("right", &b, &bshape, narrow, false);

    Scenario {
        name: format!(
            "complex_{}_matmul_{variant}",
            if narrow { "c64" } else { "c128" }
        ),
        fixture: Fixture::new(vec![left.0, right.0], vec![left.1, right.1]),
        output: encode(&out, &shape, narrow),
        gradients: vec![encode(&ga, &ashape, narrow), encode(&gb, &bshape, narrow)],
        seed: encode(&seeds, &shape, narrow),
        attributes: vec![],
        narrow,
    }
}

fn matrix_batch(shape: &[usize], output: &[usize], mut batch: usize) -> usize {
    let prefix = &shape[..shape.len().saturating_sub(2)];
    let mut index = 0;
    let mut stride = 1;

    for axis in (0..output.len()).rev() {
        let coordinate = batch % output[axis];
        batch /= output[axis];

        if let Some(source_axis) = axis.checked_sub(output.len() - prefix.len()) {
            if prefix[source_axis] != 1 {
                index += coordinate * stride;
            }
            stride *= prefix[source_axis];
        }
    }

    index
}
