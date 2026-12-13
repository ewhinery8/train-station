//! The one-column contraction as `train_station::operation::Numerics` defines it, for tests in and
//! outside the crate.
//!
//! Written from the definition, apart from the kernels and their counter, so a test that
//! compares against it checks the contract and not one implementation against another.
#![allow(dead_code, unreachable_pub)]

use std::ops::Add;

/// A float the tree sums.
pub trait TreeFloat: Copy + Add<Output = Self> {
    const ZERO: Self;
    /// `-0.0`: the value a sum is unchanged by.
    const IDENTITY: Self;
    /// `self * right + sum` in one rounding.
    fn fused(self, right: Self, sum: Self) -> Self;
}

impl TreeFloat for f32 {
    const ZERO: f32 = 0.0;
    const IDENTITY: f32 = -0.0;

    fn fused(self, right: f32, sum: f32) -> f32 {
        self.mul_add(right, sum)
    }
}

impl TreeFloat for f64 {
    const ZERO: f64 = 0.0;
    const IDENTITY: f64 = -0.0;

    fn fused(self, right: f64, sum: f64) -> f64 {
        self.mul_add(right, sum)
    }
}

/// The tree sum of `left * right` over `terms`, in order.
pub fn contraction_tree<T: TreeFloat>(terms: &[(T, T)]) -> T {
    let lanes = 256 / size_of::<T>();
    let blocks: Vec<T> = terms
        .chunks(16 * lanes)
        .map(|block| leaf(block, lanes))
        .collect();

    combined(&blocks)
}

/// One block: lane `j` chains the terms congruent to `j`, then the lanes fold by halves.
/// Lane zero starts from `+0.0`, as a chain does, and every other lane from the identity.
fn leaf<T: TreeFloat>(block: &[(T, T)], width: usize) -> T {
    let mut lanes = vec![T::IDENTITY; width];
    lanes[0] = T::ZERO;
    for (index, &(left, right)) in block.iter().enumerate() {
        lanes[index % width] = left.fused(right, lanes[index % width]);
    }

    let mut live = width;
    while live > 1 {
        live /= 2;
        for index in 0..live {
            lanes[index] = lanes[index] + lanes[index + live];
        }
    }

    lanes[0]
}

/// Blocks split into aligned runs, one per set bit of their count, largest first. The
/// newest run takes each older run in turn.
fn combined<T: TreeFloat>(blocks: &[T]) -> T {
    let mut runs = Vec::new();
    let mut rest = blocks;
    for bit in (0..usize::BITS).rev() {
        let size = 1usize << bit;
        if blocks.len() & size != 0 {
            let (run, later) = rest.split_at(size);
            runs.push(aligned(run));
            rest = later;
        }
    }

    let mut sum = runs.pop().unwrap_or(T::ZERO);
    while let Some(older) = runs.pop() {
        sum = sum + older;
    }

    sum
}

/// A power-of-two run: its newer half plus its older half.
fn aligned<T: TreeFloat>(run: &[T]) -> T {
    if run.len() == 1 {
        return run[0];
    }

    let (older, newer) = run.split_at(run.len() / 2);
    aligned(newer) + aligned(older)
}
