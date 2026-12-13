//! Complex unary math rows (`abs`, `neg`, `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p`,
//! `sqrt`, `rsqrt`, `reciprocal`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`,
//! `asinh`, `acosh`, `atanh`):
//! dyadic coordinate grids judged against a host-libm oracle in real coordinates.
//!
//! The oracle evaluates the formulas of each function over the two real components in `f64`
//! (`e^x (cos y, sin y)`, `(ln |z|, atan2 (y, x))`, `hypot`), never through the library's complex
//! helpers. The inputs are dyadic rationals, so `|z|^2 - 1` and `|1 + z|^2 - 1` are exact and the
//! logarithm of a point near the unit circle is accurate to its own rounding. The gradient is the
//! real Jacobian transpose `seed * conj(f'(z))`, with `sgn` for `abs`.
//!
//! The tolerance is `16` units in the last place of the larger component (exact for `neg`);
//! LibTorch's scalar path agrees within 8. The one cancellation of the set is the saved-output
//! derivative of `expm1`, `conj(expm1(z) + 1)`, whose absolute error is a rounding of `|seed|`
//! when `exp(z)` is far below one, so that gradient also carries `16` ulp of the largest seed.
//! LibTorch's whole-tensor `exp` forms `inf * 0` at nonfinite inputs, so no row holds one.
//!
//! The root and trigonometric rows use the stable real forms: `sqrt` as `(t, y / 2t)` with
//! `t = sqrt((|z| + |x|) / 2)`, `sin z = (sin x cosh y, cos x sinh y)`, `cos z = (cos x cosh y,
//! -sin x sinh y)` and `tan z = (sin x cos x, sinh y cosh y) / (cos^2 x + sinh^2 y)`; `rsqrt` and
//! `reciprocal` divide one by those values, and the derivatives are `1 / 2 sqrt z`,
//! `-rsqrt z / 2z`, `-1 / z^2`, `cos z`, `-sin z` and `1 / cos^2 z`. The saved-output derivative of
//! `tan`, `1 + y^2`, cancels where `tan z` approaches `i` (large imaginary part), so that gradient
//! also carries the rounding of `y^2` as an absolute floor, like `expm1`.
//!
//! The inverse and hyperbolic rows follow Kahan's real forms: `asin z = (atan2(x, Re(u w)),
//! asinh Im(conj(u) w))` and `acos z = (2 atan2(Re u, Re w), asinh Im(conj(w) u))` with
//! `u = sqrt(1 - z)`, `w = sqrt(1 + z)`; `acosh z = (asinh Re(conj(v) t), 2 atan2(Im v, Re t))` with
//! `v = sqrt(z - 1)`, `t = sqrt(z + 1)`; `atanh z = (log1p(4x / ((1 - x)^2 + y^2)) / 4,
//! atan2(2y, (1 - x)(1 + x) - y^2) / 2)` through `atanh(-z) = -atanh z`; `asinh z = -i asin(iz)`
//! and `atan z = -i atanh(iz)`; `sinh`, `cosh` and `tanh` from the real hyperbolic and circular
//! functions of the components. The derivatives are LibTorch's compositions: `1/sqrt(1 - z^2)`
//! (`asin`, negated for `acos`), `1/(1 + z^2)`, `1/sqrt(1 + z^2)`, `1/(sqrt(z + 1) sqrt(z - 1))`,
//! `1/(1 - z^2)`, `cosh z`, `sinh z` and `1 - tanh^2 z` (a cancellation at large `|Re z|`, so the
//! `tanh` gradient carries the floor of `tan`). The points where the derivative is infinite (`z`
//! at `+-1` for `asin`, `acos`, `acosh` and `atanh`, at `+-i` for `atan` and `asinh`) have no
//! row, and the cut rows add the signed-zero points of each function's branch cuts.
use crate::correctness::dtype_complex::builders::adjoint;
use crate::correctness::dtype_complex::{Pair, Scenario, encode, input};
use crate::worker::EncodedTensor;
use crate::{Fixture, FixtureTensor, TensorIdentity, TensorLayout};

mod comparison;
mod formulas;
mod pairs;
#[cfg(test)]
mod tests;

pub(in crate::correctness) use comparison::{judge, rule};
use formulas::{defined, derivative, value};

pub(in crate::correctness) const FAMILIES: &[&str] = &[
    "abs",
    "neg",
    "exp",
    "exp2",
    "expm1",
    "log",
    "log2",
    "log10",
    "log1p",
    "sqrt",
    "rsqrt",
    "reciprocal",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    "sigmoid",
    "silu",
];
/// Units in the last place of the larger component that the candidate may differ by.
const ULPS: f64 = 16.0;
const GRID: [f64; 7] = [-2.5, -1.0, -0.375, 0.0, 0.25, 0.75, 1.5];
const LARGE: [Pair; 8] = [
    (-12.5, -11.75),
    (-5.125, 7.125),
    (5.125, -3.5),
    (12.5, 7.125),
    (-12.5, 0.5),
    (12.5, -3.5),
    (-5.125, -11.75),
    (5.125, 11.75),
];

/// Whether the row's output is real (`abs` of a complex input).
fn real_output(family: &str) -> bool {
    family == "abs"
}

/// Whether the family has a first-order gradient: LibTorch refuses to record a complex `silu`
/// ("does not support automatic differentiation for outputs with complex dtype"), and so does the
/// library, so its complex rows are forward only (the core binary pins the refusal).
pub(in crate::correctness) fn has_gradient(family: &str) -> bool {
    family != "silu"
}

/// The tensor of a forward-only row without its leaf: a recorded complex `silu` is refused.
fn untracked(tensor: &FixtureTensor) -> FixtureTensor {
    FixtureTensor::new(
        tensor.name(),
        TensorLayout {
            shape: tensor.shape().to_vec(),
            byte_strides: tensor.byte_strides().to_vec(),
            byte_offset: tensor.byte_offset(),
        },
        TensorIdentity {
            base_id: tensor.base_id().into(),
            leaf_id: None,
            view_recipe: tensor.view_recipe().clone(),
        },
    )
}

fn encode_real(values: &[f64], shape: &[usize], narrow: bool) -> EncodedTensor {
    let bytes = if narrow {
        values
            .iter()
            .flat_map(|&v| (v as f32).to_le_bytes())
            .collect()
    } else {
        values.iter().flat_map(|&v| v.to_le_bytes()).collect()
    };
    EncodedTensor::new(shape.iter().map(|&x| x as u64).collect(), bytes)
}

/// One row over `points`; `offset` reads the points through a slice that starts one element in.
fn scenario(family: &str, narrow: bool, kind: &str, points: &[Pair], offset: bool) -> Scenario {
    let points: Vec<Pair> = points
        .iter()
        .copied()
        .filter(|&z| defined(family, z))
        .collect();

    let count = points.len();
    let shape = vec![count];

    let seeds: Vec<Pair> = (0..count)
        .map(|i| (0.5 + (i % 3) as f64 / 4.0, -0.75 + (i % 5) as f64 / 8.0))
        .collect();

    let gradient_row = has_gradient(family);
    let mut gradient = vec![(0.0, 0.0); count];
    let mut out = Vec::with_capacity(count);

    for (i, &z) in points.iter().enumerate() {
        let v = value(family, z);
        out.push(v);

        if !gradient_row {
            continue;
        }

        gradient[i] = if real_output(family) {
            let norm = v.0;
            if norm == 0.0 {
                (0.0, 0.0)
            } else {
                (seeds[i].0 * z.0 / norm, seeds[i].0 * z.1 / norm)
            }
        } else {
            adjoint(seeds[i], derivative(family, z))
        };
    }

    let mut left = input("left", &points, &shape, narrow, offset);
    if !gradient_row {
        left.1 = untracked(&left.1);
    }

    if offset && gradient_row {
        gradient.insert(0, (0.0, 0.0));
    }

    let gradient_shape = if offset {
        vec![count + 1]
    } else {
        shape.clone()
    };

    let (output, seed) = if real_output(family) {
        let magnitudes: Vec<f64> = out.iter().map(|v| v.0).collect();
        let real_seeds: Vec<f64> = seeds.iter().map(|s| s.0).collect();
        (
            encode_real(&magnitudes, &shape, narrow),
            encode_real(&real_seeds, &shape, narrow),
        )
    } else {
        (encode(&out, &shape, narrow), encode(&seeds, &shape, narrow))
    };

    Scenario {
        name: format!(
            "complex_{}_math_{kind}",
            if narrow { "c64" } else { "c128" }
        ),
        fixture: Fixture::new(vec![left.0], vec![left.1]),
        output,
        gradients: if gradient_row {
            vec![encode(&gradient, &gradient_shape, narrow)]
        } else {
            vec![]
        },
        seed,
        attributes: vec![],
        narrow,
    }
}

pub(in crate::correctness) fn scenarios(family: &str) -> Vec<Scenario> {
    if !FAMILIES.contains(&family) {
        return vec![];
    }

    let grid: Vec<Pair> = GRID
        .iter()
        .flat_map(|&x| GRID.iter().map(move |&y| (x, y)))
        .collect();

    // Powers of two from 2^-62 to 2^-12 in both signs, so the real and imaginary scales differ.
    let small = [-12, -26, -40, -30, -62, -31].map(|exponent| 2.0f64.powi(exponent));
    let tiny: Vec<Pair> = small
        .iter()
        .flat_map(|&x| [(x, small[2]), (x, -small[5]), (-small[0], x)])
        .collect();

    // Both signs of an imaginary zero on and beside the negative real axis (the branch cut).
    let cut = [
        (-3.0, 0.0),
        (-3.0, -0.0),
        (-0.5, 0.0),
        (-0.5, -0.0),
        (0.5, -0.0),
        (2.0, 0.0),
    ];
    let mut cut = cut.to_vec();

    if matches!(
        family,
        "asin" | "acos" | "atan" | "asinh" | "acosh" | "atanh"
    ) {
        // The real axis past `+-1` (cuts of `asin`, `acos`, `atanh`; `acosh` also below `1`) and
        // the imaginary axis past `+-i` (cuts of `atan` and `asinh`), on both sides.
        cut.extend([
            (3.0, 0.0),
            (3.0, -0.0),
            (-2.0, 0.0),
            (-2.0, -0.0),
            (0.0, 2.0),
            (-0.0, 2.0),
            (0.0, -2.0),
            (-0.0, -2.0),
        ]);
    }

    let mut rows = vec![];
    for narrow in [true, false] {
        rows.push(scenario(family, narrow, "grid", &grid, false));
        rows.push(scenario(family, narrow, "tiny", &tiny, false));
        rows.push(scenario(family, narrow, "large", &LARGE, false));
        rows.push(scenario(family, narrow, "cut", &cut, false));
        rows.push(scenario(family, narrow, "offset", &grid[..9], true));
        rows.push(scenario(family, narrow, "empty", &[], false));
    }

    rows
}
