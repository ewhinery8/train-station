//! Per-element complex bodies: one arm of `apply` for each pointwise operation tag.

use super::ABS;
use super::math;
use crate::dtype::Complex;
/// `1 / z` by c10's scaled division.
#[inline(always)]
fn reciprocal<C: Complex>(value: C) -> C {
    C::from_parts(1.0, 0.0).quotient(value)
}

/// `1 / sqrt(z)`, LibTorch's complex `rsqrt`.
#[inline(always)]
fn inverse_root<C: Complex>(value: C) -> C {
    reciprocal(value.sqrt_native())
}

/// `-x * x + 1` as the composition `(-x * x) + 1`.
#[inline(always)]
fn one_minus_square<C: Complex>(value: C) -> C {
    (-value).fused_product(value) + C::from_parts(1.0, 0.0)
}

/// `1 / (1 + exp(-x))`, LibTorch's complex `sigmoid`: the sum and the quotient are complex
/// operations on the scalar `1`, so a zero imaginary part keeps its ATen sign.
#[inline(always)]
fn sigmoid<C: Complex>(value: C) -> C {
    let one = C::from_parts(1.0, 0.0);

    one.quotient(one + math::exp(-value))
}

/// `x * x + 1`.
#[inline(always)]
fn one_plus_square<C: Complex>(value: C) -> C {
    value.fused_product(value) + C::from_parts(1.0, 0.0)
}

/// Complex `logaddexp`, ATen `_log_add_exp_helper`: order by the real part, then `log1p(exp(min-max))+max`.
// Provenance: PyTorch 2.14.0 aten/src/ATen/native/cpu/LogAddExp.h complex helpers (BSD-3); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn log_add_exp<C: Complex>(left: C, right: C) -> C {
    let (min, max) = log_add_minmax(left, right);
    let (min_real, min_imag) = min.parts();
    let (max_real, _) = max.parts();

    if min_real.is_nan() || min_imag.is_nan() {
        return C::from_parts(f64::NAN, f64::NAN);
    }
    if !min_real.is_finite() && min_real == max_real {
        if min_real < 0.0 {
            return min;
        }
        return math::log(math::exp(min) + math::exp(max));
    }

    math::log1p(math::exp(min - max)) + max
}

// Provenance: PyTorch 2.14.0 aten/src/ATen/native/cpu/LogAddExp.h complex helpers (BSD-3); see THIRD-PARTY-NOTICES.md.
#[inline(always)]
fn log_add_minmax<C: Complex>(left: C, right: C) -> (C, C) {
    let (right_real, right_imag) = right.parts();
    if right_real.is_nan() || right_imag.is_nan() {
        return (right, right);
    }
    let (left_real, left_imag) = left.parts();
    if left_real.is_nan() || left_imag.is_nan() {
        return (left, left);
    }
    if left_real < right_real {
        (left, right)
    } else {
        (right, left)
    }
}

#[inline(always)]
pub(in crate::ops::shared) fn apply<C: Complex, const OP: u8>(left: C, right: C, third: C) -> C {
    match OP {
        0 => left + C::from_parts(1.0, 0.0) * right,
        1 => left + C::from_parts(-1.0, 0.0) * right,
        2 => left * right,
        3 => left / right,
        4 => left * left,
        5 => left * right.conj(),
        6 => left / right.conj(),
        // LibTorch's `pow` backward forms `2 * z` as a complex product, so `0 * inf` reaches the
        // imaginary part: (inf, 1) gives (inf, NaN) there and in `Square::vjp_graph` (`add`).
        7 => left * (C::from_parts(2.0, 0.0) * right).conj(),
        8 => -left,
        9 => left.conj(),
        10 => -left * ((right / third) / third).conj(),
        11 => math::exp(left),
        12 => math::exp2(left),
        13 => math::expm1(left),
        14 => math::log(left),
        15 => math::log2(left),
        16 => math::log10(left),
        17 => math::log1p(left),
        ABS => math::abs(left),
        // `grad * sgn(x)`, the real gradient already widened to complex.
        19 => left * right.sgn(),
        // The derivative formulas of LibTorch, whose real scalars act as `k + 0i` operands of
        // full complex products and sums: `grad * conj(y) * ln2`, `grad * (conj(y) + 1)`.
        20 => (left * right.conj()) * C::from_parts(std::f64::consts::LN_2, 0.0),
        21 => left * (right.conj() + C::from_parts(1.0, 0.0)),
        // `grad / (conj(x) * ln2)`, `grad / (conj(x) * ln10)`, `grad / conj(x + 1)`, in c10's scaled
        // division.
        22 => left.quotient(right.conj() * C::from_parts(std::f64::consts::LN_2, 0.0)),
        23 => left.quotient(right.conj() * C::from_parts(std::f64::consts::LN_10, 0.0)),
        24 => left.quotient((right + C::from_parts(1.0, 0.0)).conj()),
        // `grad / conj(x)`.
        25 => left.quotient(right.conj()),
        // `grad / (2 * conj(result))`, `-0.5 * grad * conj(result^3)` and `-grad * conj(result^2)`
        // with `result = 1 / sqrt(x)` recomputed from the saved input as the forward pass does,
        // `grad * conj(cos x)`, `grad * -conj(sin x)`, `grad * conj(1 + result^2)`: LibTorch's
        // compositions, real scalars as `k + 0i` operands and `result^3 = (r r) r`.
        26 => left.quotient(right.conj().fused_product(C::from_parts(2.0, 0.0))),
        27 => {
            let root = reciprocal(right.sqrt_native());
            let cube = root.fused_product(root).fused_product(root);
            left.fused_product(C::from_parts(-0.5, 0.0))
                .fused_product(cube.conj())
        }
        28 => {
            let root = reciprocal(right);
            (-left).fused_product(root.fused_product(root).conj())
        }
        29 => left.fused_product(right.cos_native().conj()),
        30 => left.fused_product(-(right.sin_native().conj())),
        31 => left.fused_product((C::from_parts(1.0, 0.0) + right.fused_product(right)).conj()),
        32 => left.sqrt_native(),
        33 => reciprocal(left.sqrt_native()),
        34 => reciprocal(left),
        35 => left.sin_native(),
        36 => left.cos_native(),
        37 => left.tan_native(),
        // LibTorch's compositions, each tensor operation rounded as it is: `-x * x + 1`,
        // `x * x + 1`, `1 - x * x`, `x + 1` and `x - 1` (added as `a + alpha * 1`, `alpha = -1`).
        38 => left.fused_product(inverse_root(one_minus_square(right)).conj()),
        39 => left.fused_product(-(inverse_root(one_minus_square(right)).conj())),
        40 => left.quotient(one_plus_square(right).conj()),
        41 => left.fused_product(right.cosh_native().conj()),
        42 => left.fused_product(right.sinh_native().conj()),
        43 => {
            let output = right.tanh_native();
            left.fused_product(output.fused_product(output).one_minus().conj())
        }
        44 => left.fused_product(inverse_root(one_plus_square(right)).conj()),
        45 => {
            let plus = inverse_root(right + C::from_parts(1.0, 0.0));
            let minus = inverse_root(right + C::from_parts(-1.0, 0.0));
            left.fused_product(plus.fused_product(minus).conj())
        }
        46 => {
            let one = C::from_parts(1.0, 0.0);
            let square = right.fused_product(right);
            let difference = one + C::from_parts(-1.0, 0.0).fused_product(square);
            left.fused_product(one).quotient(difference.conj())
        }
        47 => left.asin_native(),
        48 => left.acos_native(),
        49 => left.atan_native(),
        50 => left.sinh_native(),
        51 => left.cosh_native(),
        52 => left.tanh_native(),
        53 => left.asinh_native(),
        54 => left.acosh_native(),
        55 => left.atanh_native(),
        // `grad * conj((1 - y) * y)`, `y = sigmoid(x)` recomputed from the saved input, in the
        // contracted form of ATen's scalar body and its unfused final product.
        56 => left * sigmoid(right).output_slope_conjugate(),
        57 => sigmoid(left),
        // `x / (1 + exp(-x))`.
        58 => {
            let one = C::from_parts(1.0, 0.0);
            left.quotient(one + math::exp(-left))
        }
        // ATen `_log_add_exp_helper` for complex: min/max by the real part, then the stable sum.
        59 => log_add_exp(left, right),
        _ => unreachable!("fixed complex body tag"),
    }
}
