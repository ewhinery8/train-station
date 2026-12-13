//! Scalar `clamp` edge cases: the table of `edge_matrix::CLAMP_EDGES` built into
//! fixtures, each with its own bounds, plus the one-sided `clamp_min` and `clamp_max` rows (the
//! attribute's ninth byte names the kept side). The default `clamp` family keeps its `[-3, 3]`
//! bounds.

use crate::ValidationError;
use crate::contract::{ClampValidation, ValidationOperation};
use crate::correctness::cases::SeedCase;
use crate::correctness::edge_matrix;
use crate::correctness::seed_families::edges::push_orders;
use crate::correctness::seed_graphs::packed_one;

const PATH: &str = "clamp_cpu_scalar";

/// Which bounds a scenario applies; the value is the attribute's side byte.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Side {
    Both = 0,
    MinimumOnly = 1,
    MaximumOnly = 2,
}

/// One scenario: the bounds, the input and the cotangent routed through it.
struct ClampScenario {
    bounds: (f32, f32),
    side: Side,
    shape: Vec<usize>,
    values: Vec<f32>,
    seed: Vec<f32>,
}

fn vector(bounds: (f32, f32), values: &[f32]) -> ClampScenario {
    // Distinct finite cotangents, so a misrouted element changes the gradient.
    let seed = (0..values.len())
        .map(|index| (index as f32 + 1.0) * 0.5)
        .collect();

    ClampScenario {
        bounds,
        side: Side::Both,
        shape: vec![values.len()],
        values: values.to_vec(),
        seed,
    }
}

/// A `clamp_min` (`Side::MinimumOnly`) or `clamp_max` scenario over `values`; the open bound is
/// the infinity that never binds.
fn one_sided(side: Side, bound: f32, values: &[f32]) -> ClampScenario {
    let bounds = match side {
        Side::MaximumOnly => (f32::NEG_INFINITY, bound),
        _ => (bound, f32::INFINITY),
    };
    ClampScenario {
        side,
        ..vector(bounds, values)
    }
}

fn scenario(name: &str) -> ClampScenario {
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    let ladder = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0];

    // Both infinities, so the kept-side gradient of an infinite input is exercised.
    let reach = [-inf, -2.0, 0.5, 2.0, inf, nan];
    let minimum = Side::MinimumOnly;
    let maximum = Side::MaximumOnly;

    match name {
        "reversed_bounds" => vector((1.0, -1.0), &ladder),
        "equal_bounds" => vector((0.5, 0.5), &[0.0, 0.25, 0.5, 0.75, 1.0]),
        "nan_min" => vector((nan, 1.0), &[-2.0, 0.0, 0.5, 2.0, nan, inf]),
        "nan_max" => vector((-1.0, nan), &[-2.0, 0.0, 0.5, 2.0, nan, -inf]),
        "nan_both_bounds" => vector((nan, nan), &[-2.0, 0.0, 0.5, 2.0, nan]),
        "endpoints" => vector((-1.0, 1.0), &ladder),
        "infinite_bounds" => vector((-inf, inf), &[-inf, -1.0, 0.0, 1.0, inf]),
        "one_infinite_bound" => vector((-inf, 0.5), &[-inf, -1.0, 0.0, 0.5, 1.0, inf]),
        "signed_zero_bounds" => vector((-0.0, 0.0), &[-1.0, -0.0, 0.0, 1.0]),
        "nan_input" => vector((-1.0, 1.0), &[nan, -0.5, nan, 0.5]),
        "min_only" => one_sided(minimum, 0.5, &ladder),
        "max_only" => one_sided(maximum, 0.5, &ladder),
        "min_only_infinities" => one_sided(minimum, 0.5, &reach),
        "max_only_infinities" => one_sided(maximum, 0.5, &reach),
        "min_only_nan_bound" => one_sided(minimum, nan, &reach),
        "max_only_nan_bound" => one_sided(maximum, nan, &reach),
        "min_only_infinite_bound" => one_sided(minimum, -inf, &reach),
        "max_only_infinite_bound" => one_sided(maximum, inf, &reach),
        "min_only_open_infinity" => one_sided(minimum, inf, &reach),
        "max_only_open_infinity" => one_sided(maximum, -inf, &reach),
        "min_only_signed_zero" => one_sided(minimum, -0.0, &[-1.0, -0.0, 0.0, 1.0]),
        "max_only_signed_zero" => one_sided(maximum, 0.0, &[-1.0, -0.0, 0.0, 1.0]),
        "rank_zero" => ClampScenario {
            bounds: (-1.0, 1.0),
            side: Side::Both,
            shape: Vec::new(),
            values: vec![0.5],
            seed: vec![2.0],
        },
        "zero_size" => ClampScenario {
            bounds: (-1.0, 1.0),
            side: Side::Both,
            shape: vec![0, 3],
            values: Vec::new(),
            seed: Vec::new(),
        },
        "heap_rank" => {
            // Rank 9 exceeds the inline metadata rank of 8.
            ClampScenario {
                bounds: (-1.0, 1.0),
                side: Side::Both,
                shape: vec![2, 1, 2, 1, 2, 1, 2, 1, 2],
                values: (0..32).map(|index| index as f32 * 0.25 - 4.0).collect(),
                seed: (0..32).map(|index| index as f32 * 0.5 + 1.0).collect(),
            }
        }
        "grad_nonfinite_seed" => ClampScenario {
            seed: vec![inf, -inf, nan, -0.0, inf, nan, 3.0],
            ..vector((-1.0, 1.0), &ladder)
        },
        _ => vector((-1.0, 1.0), &ladder),
    }
}

/// The attribute bytes: both bounds, then the side byte for a one-sided clamp.
fn bound_bytes(body: &ClampScenario) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(9);
    bytes.extend(body.bounds.0.to_le_bytes());
    bytes.extend(body.bounds.1.to_le_bytes());

    if !matches!(body.side, Side::Both) {
        bytes.push(body.side as u8);
    }

    bytes
}

pub(in crate::correctness) fn clamp_edge_cases() -> Result<Vec<SeedCase>, ValidationError> {
    let contract = ClampValidation::contract();
    let mut cases = Vec::new();

    for &(name, orders) in edge_matrix::CLAMP_EDGES {
        let body = scenario(name);
        let fixture = packed_one("input", &body.shape, &body.values)?;
        push_orders(
            &mut cases,
            (contract, ("clamp", PATH, name), &bound_bytes(&body)),
            (&fixture, orders, body.seed),
        );
    }

    Ok(cases)
}
