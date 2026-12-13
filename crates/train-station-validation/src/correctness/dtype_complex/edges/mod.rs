//! Independent real-coordinate edge fixtures of complex `add`, `sub` and `mul`: every IEEE lane
//! class of both components, overflow, subnormals and signed zeros, a both-sided broadcast above
//! the inline rank and empty shapes, each with a seed whose two components differ.
//!
//! The expectation uses the formulas of the operation over real components, rounded in the
//! operation's own component width (an F32 product or sum is an F32 operation, never an F64
//! one rounded afterwards, so an overflow or a cancellation lands where the kernel's does). The
//! gradient of `add` and `sub` is the seed passed on or negated; the gradient of `mul` is the seed
//! times the conjugate of the other operand, evaluated in the same real coordinates.
use super::{Pair, Scenario, encode, input};
use crate::Fixture;

/// One edge fixture: both operands with their shapes and the seed of the output.
struct Edge {
    name: &'static str,
    left: (Vec<Pair>, Vec<usize>),
    right: (Vec<Pair>, Vec<usize>),
    seeds: Vec<Pair>,
}

/// Component arithmetic in the width of the dtype under test.
#[derive(Clone, Copy)]
struct Components {
    is_narrow: bool,
}

impl Components {
    fn add(self, a: f64, b: f64) -> f64 {
        if self.is_narrow {
            f64::from(a as f32 + b as f32)
        } else {
            a + b
        }
    }

    fn sub(self, a: f64, b: f64) -> f64 {
        if self.is_narrow {
            f64::from(a as f32 - b as f32)
        } else {
            a - b
        }
    }

    fn mul(self, a: f64, b: f64) -> f64 {
        if self.is_narrow {
            f64::from(a as f32 * b as f32)
        } else {
            a * b
        }
    }

    fn sum(self, a: Pair, b: Pair) -> Pair {
        (self.add(a.0, b.0), self.add(a.1, b.1))
    }

    fn product(self, a: Pair, b: Pair) -> Pair {
        (
            self.sub(self.mul(a.0, b.0), self.mul(a.1, b.1)),
            self.add(self.mul(a.0, b.1), self.mul(a.1, b.0)),
        )
    }

    /// `seed * conjugate(other)` as the real Jacobian transpose.
    fn conjugated(self, seed: Pair, other: Pair) -> Pair {
        (
            self.add(self.mul(seed.0, other.0), self.mul(seed.1, other.1)),
            self.add(self.mul(-seed.0, other.1), self.mul(seed.1, other.0)),
        )
    }
}

/// The flat index into an operand for each flat index of the broadcast output.
fn source_indices(shape: &[usize], output: &[usize]) -> Vec<usize> {
    let count: usize = output.iter().product();
    let lead = output.len() - shape.len();

    (0..count)
        .map(|flat| {
            let (mut rest, mut stride, mut index) = (flat, 1, 0);

            for axis in (0..output.len()).rev() {
                let coordinate = rest % output[axis];
                rest /= output[axis];
                if axis >= lead && shape[axis - lead] != 1 {
                    index += coordinate * stride;
                }
                if axis >= lead {
                    stride *= shape[axis - lead];
                }
            }

            index
        })
        .collect()
}

fn broadcast_shape(left: &[usize], right: &[usize]) -> Vec<usize> {
    let rank = left.len().max(right.len());
    let extent = |shape: &[usize], axis: usize| {
        if axis + shape.len() >= rank {
            shape[axis + shape.len() - rank]
        } else {
            1
        }
    };

    (0..rank)
        .map(|axis| {
            let (first, second) = (extent(left, axis), extent(right, axis));
            if first == 1 { second } else { first }
        })
        .collect()
}

/// Adds a contribution to a gradient slot; the first one is assigned so a signed zero keeps its sign.
fn accumulate(math: Components, slot: &mut Option<Pair>, value: Pair) {
    *slot = Some(slot.map_or(value, |held| math.sum(held, value)));
}

fn scenario(family: &str, narrow: bool, edge: &Edge) -> Scenario {
    let math = Components { is_narrow: narrow };
    let (left_values, left_shape) = (&edge.left.0, &edge.left.1);
    let (right_values, right_shape) = (&edge.right.0, &edge.right.1);
    let output_shape = broadcast_shape(left_shape, right_shape);
    let left_at = source_indices(left_shape, &output_shape);
    let right_at = source_indices(right_shape, &output_shape);
    let mut outputs = vec![];
    let mut left_gradient = vec![None; left_values.len()];
    let mut right_gradient = vec![None; right_values.len()];

    for (flat, &seed) in edge.seeds.iter().enumerate() {
        let (a, b) = (left_values[left_at[flat]], right_values[right_at[flat]]);
        let (value, grad_left, grad_right) = match family {
            "add" => (math.sum(a, math.product((1.0, 0.0), b)), seed, seed),
            "sub" => (
                math.sum(a, math.product((-1.0, 0.0), b)),
                seed,
                (-seed.0, -seed.1),
            ),
            _ => (
                math.product(a, b),
                math.conjugated(seed, b),
                math.conjugated(seed, a),
            ),
        };

        outputs.push(value);
        accumulate(math, &mut left_gradient[left_at[flat]], grad_left);
        accumulate(math, &mut right_gradient[right_at[flat]], grad_right);
    }

    let settle = |slots: Vec<Option<Pair>>| -> Vec<Pair> {
        slots
            .into_iter()
            .map(|slot| slot.unwrap_or((0.0, 0.0)))
            .collect()
    };
    let (left_gradient, right_gradient) = (settle(left_gradient), settle(right_gradient));

    let left = input("left", left_values, left_shape, narrow, false);
    let right = input("right", right_values, right_shape, narrow, false);
    Scenario {
        name: format!(
            "complex_{}_edge_{}",
            if narrow { "c64" } else { "c128" },
            edge.name
        ),
        fixture: Fixture::new(vec![left.0, right.0], vec![left.1, right.1]),
        output: encode(&outputs, &output_shape, narrow),
        gradients: vec![
            encode(&left_gradient, left_shape, narrow),
            encode(&right_gradient, right_shape, narrow),
        ],
        seed: encode(&edge.seeds, &output_shape, narrow),
        attributes: vec![],
        narrow,
    }
}

/// The largest finite component and the smallest subnormal of the component width.
fn limits(narrow: bool) -> (f64, f64) {
    if narrow {
        (f64::from(f32::MAX), f64::from(f32::from_bits(1)))
    } else {
        (f64::MAX, f64::from_bits(1))
    }
}

/// Signed, nonuniform seeds with both components nonzero, so a component swap shows.
fn finite_seeds(count: usize) -> Vec<Pair> {
    (0..count)
        .map(|i| (0.5 + (i % 3) as f64 / 4.0, -0.75 + (i % 5) as f64 / 8.0))
        .collect()
}

/// Every class of a component: zeros of both signs, ordinary values, both infinities, NaN and the
/// two smallest subnormals.
fn lane_values(narrow: bool, with_subnormals: bool) -> Vec<Pair> {
    let (_, tiny) = limits(narrow);
    let mut components = vec![
        0.0,
        -0.0,
        1.0,
        -2.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];

    if with_subnormals {
        components.extend([tiny, -tiny]);
    }

    components
        .iter()
        .flat_map(|&re| components.iter().map(move |&im| (re, im)))
        .collect()
}

/// Seeds with both components differing: ordinary, signed zeros, infinities and NaN.
fn special_seeds(count: usize) -> Vec<Pair> {
    let specials = [
        (0.5, -0.75),
        (-0.25, 1.5),
        (0.0, -0.0),
        (-0.0, 0.0),
        (f64::INFINITY, -1.0),
        (1.0, f64::NAN),
        (f64::NEG_INFINITY, f64::INFINITY),
        (f64::NAN, f64::NEG_INFINITY),
    ];
    (0..count).map(|i| specials[i % specials.len()]).collect()
}

fn lanes(narrow: bool) -> Edge {
    let left = lane_values(narrow, true);
    let count = left.len();

    // Seven is coprime with the 81 lanes, so each left lane meets a different right lane.
    let right = (0..count).map(|i| left[(i * 7 + 3) % count]).collect();

    Edge {
        name: "lanes",
        left: (left, vec![count]),
        right: (right, vec![count]),
        seeds: special_seeds(count),
    }
}

/// Every lane in the first operand against finite nonzero second operands, where LibTorch's
/// `self + alpha * other` equals the component sum: the parity row of the `add` and `sub` lanes.
fn first_lanes(narrow: bool) -> Edge {
    let left = lane_values(narrow, true);
    let count = left.len();
    let finite = [(1.0, -2.0), (0.5, 3.0), (-4.0, 0.25), (2.0, 2.0)];

    Edge {
        name: "first_lanes",
        left: (left, vec![count]),
        right: ((0..count).map(|i| finite[i % 4]).collect(), vec![count]),
        seeds: special_seeds(count),
    }
}

/// Every lane of the left against every lane of the right through a both-sided broadcast.
fn grid(narrow: bool) -> Edge {
    let values = lane_values(narrow, false);
    let count = values.len();

    Edge {
        name: "grid",
        left: (values.clone(), vec![count, 1]),
        right: (values, vec![1, count]),
        seeds: finite_seeds(count * count),
    }
}

/// Overflow lanes whose class does not depend on how a kernel fuses the product: a component
/// sum or product that leaves the range alone, with the other term exactly zero, and a seed at
/// the largest finite value.
fn overflow(narrow: bool) -> Edge {
    let (max, _) = limits(narrow);

    Edge {
        name: "overflow",
        left: (
            vec![
                (max, 0.0),
                (-max, 0.0),
                (0.0, max),
                (max, 0.0),
                (max, max),
                (0.0, -max),
            ],
            vec![6],
        ),
        right: (
            vec![
                (max, 0.0),
                (2.0, 0.0),
                (0.0, max),
                (-max, 0.0),
                (1.0, 0.0),
                (0.0, max),
            ],
            vec![6],
        ),
        seeds: vec![
            (max, max),
            (-max, max),
            (1.0, -1.0),
            (max, -max),
            (2.0, 0.5),
            (-1.5, 3.0),
        ],
    }
}

/// Overflow lanes where both terms of a component leave the range, so the component formula gives
/// `inf - inf` (NaN) or `inf + -inf`: LibTorch's product there depends on whether the element sits
/// in a vector body or a scalar tail, so only the component formula judges it.
fn overflow_scaling(narrow: bool) -> Edge {
    let (max, _) = limits(narrow);

    Edge {
        name: "overflow_scaling",
        left: (
            vec![
                (1.5, -2.0),
                (max, max),
                (max, max),
                (max, -max),
                (-max, max),
                (max, 0.0),
            ],
            vec![6],
        ),
        right: (
            vec![
                (-max, max),
                (max, max),
                (1.0, 1.0),
                (2.0, 2.0),
                (max, max),
                (max, max),
            ],
            vec![6],
        ),
        seeds: finite_seeds(6),
    }
}

/// Subnormal and signed-zero cancellation: every pair of a small component set, so products
/// underflow to zeros of each sign and sums cancel to `+0`.
fn subnormal(narrow: bool) -> Edge {
    let (_, tiny) = limits(narrow);

    let minimum_normal = if narrow {
        f64::from(f32::MIN_POSITIVE)
    } else {
        f64::MIN_POSITIVE
    };

    let components = [
        0.0,
        -0.0,
        tiny,
        -tiny,
        3.0 * tiny,
        minimum_normal,
        -minimum_normal,
    ];
    let count = components.len();
    let left = (0..count * count)
        .map(|i| (components[i / count], components[i % count]))
        .collect();
    let right = (0..count * count)
        .map(|i| {
            (
                components[(i * 3 + 1) % count],
                components[(i / count + i) % count],
            )
        })
        .collect();

    Edge {
        name: "subnormal",
        left: (left, vec![count * count]),
        right: (right, vec![count * count]),
        seeds: finite_seeds(count * count),
    }
}

/// Rank nine, size-one axes on both sides: `[2,1,3,1,2,1,1,1,1]` against `[1,2,1,1,2,1,1,1,3]`.
fn rank9() -> Edge {
    let left_shape = vec![2, 1, 3, 1, 2, 1, 1, 1, 1];
    let right_shape = vec![1, 2, 1, 1, 2, 1, 1, 1, 3];

    let values = |count: usize, offset: usize| -> Vec<Pair> {
        (0..count)
            .map(|i| {
                (
                    ((i + offset) % 7) as f64 / 4.0 - 0.75,
                    ((i * 3 + offset) % 5) as f64 / 2.0 - 1.0,
                )
            })
            .collect()
    };

    let output: usize = [2, 2, 3, 1, 2, 1, 1, 1, 3].iter().product();
    Edge {
        name: "rank9",
        left: (values(12, 0), left_shape),
        right: (values(12, 4), right_shape),
        seeds: finite_seeds(output),
    }
}

/// Four empty shapes: a zero axis against one, a zero axis beside a kept axis, and a rank-zero
/// operand against an empty one. An empty output sums nothing, so each gradient is `+0`.
fn empty(index: usize) -> Edge {
    let ones = |count: usize| -> Vec<Pair> { (0..count).map(|i| (1.0 + i as f64, -0.5)).collect() };

    let (name, left, right): (_, Vec<usize>, Vec<usize>) = match index {
        0 => ("empty_vector", vec![0], vec![1]),
        1 => ("empty_matrix", vec![2, 0], vec![2, 1]),
        2 => ("empty_rows", vec![0, 3], vec![1, 3]),
        _ => ("empty_scalar", vec![], vec![0, 2]),
    };

    Edge {
        name,
        left: (ones(left.iter().product()), left),
        right: (ones(right.iter().product()), right),
        seeds: vec![],
    }
}

/// Sub VJP's native vector negate uses zero-minus, its scalar tail flips signs. Preserve
/// invariant sign-negation and independently judge the four special-seed rows.
/// The complex execution tests verify the three mul exceptions: overflow cancellation in both
/// widths and
/// C128 subnormal zero signs vary with native scalar/vector position. Keep separately rounded
/// component primitives; the independent oracle and exact native counterexamples test each row.
pub(super) fn diverges_from_libtorch(family: &str, scenario: &str, order: u32) -> bool {
    let named = |kinds: &[&str]| kinds.iter().any(|kind| scenario.ends_with(kind));
    match (family, order) {
        ("sub", 1) => named(&["edge_lanes", "edge_first_lanes"]),
        ("mul", 0) => named(&["edge_overflow_scaling", "c128_edge_subnormal"]),
        // Tensor `0^0` is NaN+NaN from glibc `cpow` and has not been probed against LibTorch.
        ("pow", _) => named(&["zero_to_zero"]),
        _ => false,
    }
}

/// The edge fixtures of one family and component width; none for another family.
pub(super) fn scenarios(family: &str, narrow: bool) -> Vec<Scenario> {
    if !matches!(family, "add" | "sub" | "mul") {
        return vec![];
    }

    let mut edges = vec![
        lanes(narrow),
        grid(narrow),
        overflow(narrow),
        subnormal(narrow),
        rank9(),
    ];
    edges.extend((0..4).map(empty));

    if family == "mul" {
        edges.push(overflow_scaling(narrow));
    } else {
        edges.push(first_lanes(narrow));
    }

    edges
        .iter()
        .map(|edge| scenario(family, narrow, edge))
        .collect()
}

#[cfg(test)]
mod tests;
