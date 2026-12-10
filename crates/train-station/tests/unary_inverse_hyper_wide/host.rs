//! F64 values and gradients against the host functions and closed forms.

use super::{Functional, Tensor, backward, tanh_gradient_exact, ulps, words_of};

/// The units in the last place between two finite F64 values of one sign.
fn f64_ulps(left: f64, right: f64) -> u64 {
    ulps::<f64>(left.to_bits(), right.to_bits())
}

/// `count` values from `start` to `end` in a fixed stride.
fn sweep(start: f64, end: f64, count: usize) -> Vec<f64> {
    (0..count)
        .map(|index| start + (end - start) * (index as f64) / ((count - 1) as f64))
        .collect()
}

fn apply_f64(apply: Functional, inputs: &[f64]) -> Vec<f64> {
    apply(&Tensor::from_slice(inputs).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap()
}

/// An operation, the host function it is compared with, the inputs and the allowed ULPs.
struct HostCase {
    name: &'static str,
    apply: Functional,
    host: fn(f64) -> f64,
    inputs: Vec<f64>,
    allowed: u64,
}

/// `atanh` through `ln_1p` of the magnitude (the standard library's form cancels for negative
/// inputs near -1).
fn atanh_host(x: f64) -> f64 {
    (0.5 * ((2.0 * x.abs()) / (1.0 - x.abs())).ln_1p()).copysign(x)
}

/// `acosh` with `ln_1p` below two (the standard library's `ln` of `x + sqrt(x^2 - 1)` cancels near 1).
fn acosh_host(x: f64) -> f64 {
    if x < 2.0 {
        let below = x - 1.0;
        (below + (2.0 * below + below * below).sqrt()).ln_1p()
    } else {
        x.acosh()
    }
}

fn host_cases() -> Vec<HostCase> {
    let unit = || {
        [
            sweep(-0.9999, 0.9999, 4001),
            sweep(-0.5, 0.5, 2001),
            sweep(-1e-3, 1e-3, 501),
            (0..60).map(|bits| 1.0 - 2f64.powi(-bits)).collect(),
            (1..60).map(|bits| -(1.0 - 2f64.powi(-bits))).collect(),
        ]
        .concat()
    };
    let wide = || {
        [
            sweep(-8.0, 8.0, 4001),
            sweep(-30.0, 30.0, 2001),
            sweep(-700.0, 700.0, 2001),
            sweep(-1e-3, 1e-3, 501),
            (-30..300).map(|power| 10f64.powi(power)).collect(),
            (-300..-20).map(|power| 10f64.powi(power)).collect(),
        ]
        .concat()
    };
    let hyperbolic_range = || {
        [
            sweep(-30.0, 30.0, 4001),
            sweep(-709.7, 709.7, 4001),
            sweep(-1e-3, 1e-3, 501),
            sweep(709.7, 710.4, 71),
        ]
        .concat()
    };
    vec![
        HostCase {
            name: "asin",
            apply: Tensor::asin,
            host: f64::asin,
            inputs: unit(),
            allowed: 3,
        },
        HostCase {
            name: "acos",
            apply: Tensor::acos,
            host: f64::acos,
            inputs: unit(),
            allowed: 3,
        },
        HostCase {
            name: "atan",
            apply: Tensor::atan,
            host: f64::atan,
            inputs: wide(),
            allowed: 3,
        },
        HostCase {
            name: "sinh",
            apply: Tensor::sinh,
            host: f64::sinh,
            inputs: hyperbolic_range(),
            allowed: 4,
        },
        HostCase {
            name: "cosh",
            apply: Tensor::cosh,
            host: f64::cosh,
            inputs: hyperbolic_range(),
            allowed: 4,
        },
        HostCase {
            name: "tanh",
            apply: Tensor::tanh,
            host: f64::tanh,
            inputs: wide(),
            allowed: 4,
        },
        HostCase {
            name: "asinh",
            apply: Tensor::asinh,
            host: f64::asinh,
            inputs: wide(),
            allowed: 4,
        },
        HostCase {
            name: "acosh",
            apply: Tensor::acosh,
            host: acosh_host,
            inputs: [
                sweep(1.0, 3.0, 4001),
                sweep(1.0, 1.001, 1001),
                (0..300).map(|power| 10f64.powi(power)).collect(),
                sweep(3.0, 1e9, 501),
            ]
            .concat(),
            allowed: 4,
        },
        HostCase {
            name: "atanh",
            apply: Tensor::atanh,
            host: atanh_host,
            inputs: unit(),
            allowed: 4,
        },
    ]
}

/// The nine F64 functions agree with the host's (within a few ULP, the host being itself about
/// 1 ULP) over their domains: every branch of each algorithm (reduction ranges of `atan`, the near
/// and far forms of `asin` and `acos`, `expm1` and `exp` ranges of the hyperbolics, small, middle
/// and large arguments of the inverse hyperbolics) and values that approach each domain edge, and
/// they return signed zeros, NaN and infinities as the host does.
#[test]
fn f64_values_follow_the_host_functions() {
    for case in host_cases() {
        let output = apply_f64(case.apply, &case.inputs);

        for (&input, &actual) in case.inputs.iter().zip(&output) {
            let wanted = (case.host)(input);

            if wanted == 0.0 || actual == 0.0 || !wanted.is_finite() || !actual.is_finite() {
                let same =
                    actual.to_bits() == wanted.to_bits() || (actual.is_nan() && wanted.is_nan());
                assert!(
                    same,
                    "{}({input:e}) = {actual:e}, host {wanted:e}",
                    case.name
                );
            } else {
                let distance = f64_ulps(actual, wanted);
                assert!(
                    distance <= case.allowed,
                    "{}({input:e}) = {actual:e}, host {wanted:e}: {distance} ULP",
                    case.name
                );
            }
        }
    }
}

/// The exact gradient of a seed and an input.
type Exact = fn(f64, f64) -> f64;

/// An operation, its F64 gradient's closed form for a unit seed, and the inputs.
type GradientCase = (&'static str, Functional, fn(f64) -> f64, Vec<f64>);

/// The F64 gradient at seed 1.5 equals the closed form of the derivative within 4 ULP over each
/// operation's domain, including the near-edge points where the form `(1 - x)(1 + x)` keeps the
/// radicand exact.
#[test]
fn f64_gradients_follow_their_closed_forms() {
    let unit = || {
        [
            sweep(-0.999, 0.999, 1001),
            (1..50).map(|bits| 1.0 - 2f64.powi(-bits)).collect(),
        ]
        .concat()
    };
    let wide = || sweep(-40.0, 40.0, 1001);
    let cases: [GradientCase; 9] = [
        (
            "asin",
            Tensor::asin,
            |x| 1.0 / ((1.0 - x) * (1.0 + x)).sqrt(),
            unit(),
        ),
        (
            "acos",
            Tensor::acos,
            |x| -1.0 / ((1.0 - x) * (1.0 + x)).sqrt(),
            unit(),
        ),
        ("atan", Tensor::atan, |x| 1.0 / (1.0 + x * x), wide()),
        ("sinh", Tensor::sinh, f64::cosh, wide()),
        ("cosh", Tensor::cosh, f64::sinh, wide()),
        (
            "tanh",
            Tensor::tanh,
            |x| tanh_gradient_exact(x, 1.0),
            wide(),
        ),
        (
            "asinh",
            Tensor::asinh,
            |x| 1.0 / (1.0 + x * x).sqrt(),
            wide(),
        ),
        (
            "acosh",
            Tensor::acosh,
            |x| 1.0 / ((x - 1.0) * (x + 1.0)).sqrt(),
            sweep(1.0001, 50.0, 1001),
        ),
        (
            "atanh",
            Tensor::atanh,
            |x| 1.0 / ((1.0 - x) * (1.0 + x)),
            unit(),
        ),
    ];

    for (name, apply, derivative, inputs) in cases {
        let leaf = Tensor::from_slice(&inputs)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        backward::<f64>(&apply(&leaf).unwrap(), 1.5_f64.to_bits());
        let gradients = words_of::<f64>(&leaf.grad().unwrap());

        for (&input, &word) in inputs.iter().zip(&gradients) {
            let wanted = 1.5 * derivative(input);
            let actual = f64::from_bits(word);
            let distance = f64_ulps(actual, wanted);

            assert!(
                distance <= 4,
                "{name}'({input:e}) = {actual:e}, closed form {wanted:e}: {distance} ULP"
            );
        }
    }
}

/// Where `x * x` overflows the F64 gradients of `atan`, `asinh` and `acosh` keep the exact quotient
/// (`seed / x^2`, `seed / |x|`), and an infinite input still gives zero (`atan`) or the quotient's
/// zero or infinity class as ATen; the retained difference of the module comment.
#[test]
fn f64_gradients_stay_exact_where_the_square_overflows() {
    let inputs = [1e155, -1e155, 1e200, -1e300, f64::MAX];
    let seed = 1e300_f64;
    let cases: [(&str, Functional, Exact); 3] = [
        ("atan", Tensor::atan, |seed, x| seed / x / x),
        ("asinh", Tensor::asinh, |seed, x| seed / x.abs()),
        ("acosh", Tensor::acosh, |seed, x| seed / x.abs()),
    ];

    for (name, apply, exact) in cases {
        let leaf = Tensor::from_slice(&inputs)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        backward::<f64>(&apply(&leaf).unwrap(), seed.to_bits());
        let gradients = words_of::<f64>(&leaf.grad().unwrap());

        for (&input, &word) in inputs.iter().zip(&gradients) {
            let wanted = exact(seed, input);
            let distance = f64_ulps(f64::from_bits(word), wanted);

            assert!(
                distance <= 2,
                "{name}'({input:e}) = {word:#x}: {distance} ULP from {wanted:e}"
            );
        }
    }
}
