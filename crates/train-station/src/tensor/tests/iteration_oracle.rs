//! Bit-exact agreement of item gradients with the dense incumbent (composed views and a host
//! loop), and the linear-time bound of the reverse pass.

use crate::ops::IndexSpec;
use crate::tensor::Tensor;
use crate::tensor::tests::iteration_gradient::{
    constant, grad, leaf, ramp, same_bits, weighted_sum,
};

/// One reverse pass over a stack of `picks` of `x` (flat positions), weighted by `weights`.
fn picked_gradient(picks: &[usize], weights: &[f32], composed: bool) -> Vec<f32> {
    let x = leaf(&ramp(6), &[2, 3]);
    let items: Vec<Tensor> = if composed {
        picks
            .iter()
            .map(|&at| {
                let at = at as i64;
                x.index(&[IndexSpec::Index(at / 3), IndexSpec::Index(at % 3)])
                    .unwrap()
            })
            .collect()
    } else {
        let all: Vec<Tensor> = x.iter().collect();
        picks.iter().map(|&at| all[at].clone()).collect()
    };

    let refs: Vec<&Tensor> = items.iter().collect();
    weighted_sum(&Tensor::stack(&refs, 0).unwrap(), weights)
        .backward()
        .unwrap();

    grad(&x)
}

#[test]
fn signed_zero_and_nonfinite_oracle() {
    let (nz, nan, inf) = (-0.0f32, f32::NAN, f32::INFINITY);
    let cases: [(&[usize], &[f32]); 8] = [
        (&[4], &[nz]),
        (&[4, 1, 4, 0, 5], &[nz, 0.0, nz, inf, -inf]),
        (&[2, 2], &[nz, nz]),
        (&[2, 2], &[nz, 0.0]),
        (&[3, 3, 3], &[nz, nz, nz]),
        (&[5, 0, 5, 1], &[nan, 2.0, -inf, nz]),
        (&[0, 1, 2, 3, 4, 5], &[nz, nz, nz, nz, nz, nz]),
        (&[1, 3, 1, 3, 1], &[3.0, nz, -3.0, 0.0, 0.5]),
    ];

    for (picks, weights) in cases {
        let items = picked_gradient(picks, weights, false);
        let incumbent = picked_gradient(picks, weights, true);

        assert!(
            same_bits(&items, &incumbent),
            "{picks:?}: {items:?} against {incumbent:?}"
        );

        // Independent host loop: the dense chain `slot = slot + one_hot`, first one stored.
        let mut slot: Option<Vec<f32>> = None;
        for (&at, &weight) in picks.iter().zip(weights).rev() {
            let mut dense = vec![0.0f32; 6];
            dense[at] = weight;
            slot = Some(match slot {
                None => dense,
                Some(held) => held
                    .iter()
                    .zip(&dense)
                    .map(|(held, added)| held + added)
                    .collect(),
            });
        }
        let oracle = slot.unwrap();

        assert!(
            same_bits(&items, &oracle),
            "{picks:?}: {items:?} against host {oracle:?}"
        );
    }
}

/// Element items, slab items and a dense branch meeting in one parent, in both operand orders.
fn mixed_gradient(composed: bool, flipped: bool, dense_first: bool) -> Vec<f32> {
    let (nz, nan) = (-0.0f32, f32::NAN);
    let x = leaf(&ramp(6), &[2, 3]);
    let dense = x
        .mul(&constant(&[nz, 0.0, 2.0, nan, nz, 1.0], &[2, 3]))
        .unwrap()
        .sum()
        .unwrap();
    let picks = [(0usize, nz), (2, nz), (2, 0.0), (4, 5.0)];

    let element = |at: usize| {
        if composed {
            x.index(&[
                IndexSpec::Index(at as i64 / 3),
                IndexSpec::Index(at as i64 % 3),
            ])
            .unwrap()
        } else {
            x.iter().nth(at).unwrap()
        }
    };

    let elements: Vec<Tensor> = picks.iter().map(|&(at, _)| element(at)).collect();
    let refs: Vec<&Tensor> = elements.iter().collect();
    let element_branch = weighted_sum(
        &Tensor::stack(&refs, 0).unwrap(),
        &picks.map(|(_, weight)| weight),
    );

    let rows: Vec<Tensor> = if composed {
        (0..2).map(|row| x.select(0, row).unwrap()).collect()
    } else {
        x.iter_axis(0).unwrap().collect()
    };
    let refs: Vec<&Tensor> = rows.iter().collect();
    let slab_branch = weighted_sum(
        &Tensor::stack(&refs, 0).unwrap(),
        &[nz, 1.0, nz, nz, 2.0, nz],
    );

    let (first, second) = if flipped {
        (&slab_branch, &element_branch)
    } else {
        (&element_branch, &slab_branch)
    };
    let items = first.add(second).unwrap();
    let total = if dense_first {
        dense.add(&items)
    } else {
        items.add(&dense)
    };

    total.unwrap().backward().unwrap();
    grad(&x)
}

#[test]
fn mixed_dense_and_item_contributions_match_the_incumbent() {
    for flipped in [false, true] {
        for dense_first in [false, true] {
            let items = mixed_gradient(false, flipped, dense_first);
            let incumbent = mixed_gradient(true, flipped, dense_first);
            assert!(
                same_bits(&items, &incumbent),
                "flipped {flipped} dense_first {dense_first}: {items:?} against {incumbent:?}"
            );
        }
    }
}

/// Element, row and column items of one parent, added in `order`, as items or as composed views.
/// A branch with no weights is left out.
fn family_gradient(composed: bool, spec: &FamilySpec, order: &[usize]) -> Vec<f32> {
    let [rows_count, columns_count] = spec.shape;
    let x = leaf(&ramp(rows_count * columns_count), &spec.shape);

    let element = |at: usize| {
        if composed {
            let at = at as i64;
            let width = columns_count as i64;
            x.index(&[IndexSpec::Index(at / width), IndexSpec::Index(at % width)])
                .unwrap()
        } else {
            x.iter().nth(at).unwrap()
        }
    };

    let slabs = |dim: usize, count: usize| -> Vec<Tensor> {
        if composed {
            (0..count)
                .map(|at| x.select(dim as isize, at as i64).unwrap())
                .collect()
        } else {
            x.iter_axis(dim as isize).unwrap().collect()
        }
    };

    let stacked = |items: &[Tensor], weights: &[f32]| {
        let refs: Vec<&Tensor> = items.iter().collect();
        weighted_sum(&Tensor::stack(&refs, 0).unwrap(), weights)
    };

    let mut branches = Vec::new();
    if !spec.elements.is_empty() {
        let items: Vec<Tensor> = spec.elements.iter().map(|&(at, _)| element(at)).collect();
        let weights: Vec<f32> = spec.elements.iter().map(|&(_, weight)| weight).collect();
        branches.push(stacked(&items, &weights));
    }
    if !spec.rows.is_empty() {
        branches.push(stacked(&slabs(0, rows_count), &spec.rows));
    }
    if !spec.columns.is_empty() {
        branches.push(stacked(&slabs(1, columns_count), &spec.columns));
    }

    let mut total = branches[order[0]].clone();
    for &branch in &order[1..] {
        total = total.add(&branches[branch]).unwrap();
    }

    total.backward().unwrap();
    grad(&x)
}

struct FamilySpec {
    shape: [usize; 2],
    elements: Vec<(usize, f32)>,
    rows: Vec<f32>,
    columns: Vec<f32>,
}

fn permutations(count: usize) -> Vec<Vec<usize>> {
    if count == 1 {
        return vec![vec![0]];
    }

    let mut all = Vec::new();
    for shorter in permutations(count - 1) {
        for at in 0..count {
            let mut order = shorter.clone();
            order.insert(at, count - 1);
            all.push(order);
        }
    }

    all
}

#[test]
fn family_switch_matches_the_incumbent() {
    let (nz, nan) = (-0.0f32, f32::NAN);

    let spec =
        |shape: [usize; 2], elements: &[(usize, f32)], rows: &[f32], columns: &[f32]| FamilySpec {
            shape,
            elements: elements.to_vec(),
            rows: rows.to_vec(),
            columns: columns.to_vec(),
        };

    let specs = [
        spec([2, 3], &[(1, nz)], &[nz; 6], &[nz; 6]),
        spec(
            [2, 3],
            &[(4, nz)],
            &[1.0, 2.0, 3.0, nz, nz, nz],
            &[nz, 0.0, 1.0, nz, 2.0, nz],
        ),
        spec(
            [2, 3],
            &[(0, nz), (3, nz)],
            &[nz, 0.0, nz, 0.0, nz, nz],
            &[nz; 6],
        ),
        spec(
            [2, 3],
            &[(2, nan), (2, nz)],
            &[nz; 6],
            &[0.5, nz, nz, nz, 0.25, nz],
        ),
        // One row owns every cell and one element sits in it: both cover the same cell.
        spec([1, 3], &[(1, nz)], &[nz; 3], &[]),
        spec([1, 3], &[(1, nz)], &[], &[nz; 3]),
        spec([1, 1], &[(0, nz)], &[nz], &[nz]),
        spec([1, 1], &[(0, nz)], &[0.0], &[nz]),
        spec([3, 1], &[(2, nz), (2, nz)], &[nz, nz, nz], &[nz; 3]),
    ];

    for (number, spec) in specs.iter().enumerate() {
        let present = [
            !spec.elements.is_empty(),
            !spec.rows.is_empty(),
            !spec.columns.is_empty(),
        ];
        for order in permutations(present.iter().filter(|&&on| on).count()) {
            let items = family_gradient(false, spec, &order);
            let incumbent = family_gradient(true, spec, &order);
            assert!(
                same_bits(&items, &incumbent),
                "spec {number} order {order:?}: {items:?} against {incumbent:?}"
            );
        }
    }
}

/// Backward seconds of `items` picks, evenly spaced, from a parent of `parent` elements.
fn backward_seconds(items: usize, parent: usize, composed: bool) -> f64 {
    let x = leaf(&vec![1.0f32; parent], &[parent]);
    let step = parent / items;

    let picks: Vec<Tensor> = if composed {
        (0..items)
            .map(|at| x.index(&[IndexSpec::Index((at * step) as i64)]).unwrap())
            .collect()
    } else {
        x.iter().step_by(step).take(items).collect()
    };

    let refs: Vec<&Tensor> = picks.iter().collect();
    let loss = Tensor::stack(&refs, 0).unwrap().sum().unwrap();
    loss.eval().unwrap();

    let start = std::time::Instant::now();
    loss.backward().unwrap();
    start.elapsed().as_secs_f64()
}

fn best_seconds(items: usize, parent: usize, composed: bool) -> f64 {
    (0..7)
        .map(|_| backward_seconds(items, parent, composed))
        .fold(f64::MAX, f64::min)
}

#[test]
fn item_backward_time_is_linear_in_the_item_count() {
    // 8x the items of an 8x larger parent. Linear work grows the time about 10x (measured, with
    // the cache misses of a larger graph, as for `stack`); the composed-index incumbent also
    // grows about 10x there, because its fixed cost per item (about 6 us) still dominates the
    // parent-sized tensor it builds per item, so this bounds a regression of the item path only.
    let (small, large) = (
        best_seconds(1024, 1024, false),
        best_seconds(8192, 8192, false),
    );
    assert!(
        large < small * 28.0,
        "backward of 8192 items took {large} s against {small} s for 1024: superlinear"
    );
}

#[test]
fn item_backward_time_does_not_grow_with_the_parent_per_item() {
    // The same 1024 items of a parent 256x larger. Adding into one parent-shaped buffer leaves the
    // time near 1.1x (measured); one parent-shaped tensor per item grows it about 13x (measured
    // on the composed-index incumbent). The bound sits between.
    let (small, large) = (
        best_seconds(1024, 1024, false),
        best_seconds(1024, 262_144, false),
    );
    assert!(
        large < small * 4.0,
        "backward of 1024 items of 262144 took {large} s against {small} s for a parent of 1024"
    );
}

#[test]
#[ignore = "diagnostic timing against the composed-index incumbent; explicit measurement"]
#[allow(clippy::print_stdout)] // the measurement lines of a `--nocapture` run
fn item_backward_against_composed_index() {
    for (items, parent) in [
        (16, 16),
        (1024, 1024),
        (8192, 8192),
        (1024, 16384),
        (1024, 262144),
    ] {
        let fast = best_seconds(items, parent, false);
        let composed = best_seconds(items, parent, true);
        println!(
            "{items} items of {parent}: items {fast:.6} s, composed index {composed:.6} s, ratio {:.2}",
            composed / fast
        );
    }
}
