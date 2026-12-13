//! F64 values and gradients against the host functions over sweeps.

use super::{Functional, Tensor, backward, host_slope, host_value, ulps, words_of};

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

/// Every range of the FreeBSD `erf` algorithm, the tails to the underflow edge, both signs.
fn erf_inputs() -> Vec<f64> {
    [
        sweep(-0.9, 0.9, 1801),
        sweep(0.84, 1.26, 841),
        sweep(1.2, 3.0, 1801),
        sweep(2.8, 6.2, 1701),
        sweep(6.0, 28.5, 4501),
        sweep(-28.5, -0.84, 4501),
        sweep(-1e-3, 1e-3, 501),
        (-320..-8).map(|power| 10f64.powi(power / 8)).collect(),
        vec![
            2f64.powi(-28),
            2f64.powi(-29),
            2f64.powi(-56),
            0.25,
            0.84375,
            1.25,
            6.0,
        ],
    ]
    .concat()
}

/// The F64 `erf`, `erfc`, `sigmoid` and `silu` agree with the host's within a few ULP over every
/// branch of the algorithms, and return signed zeros, NaN and infinities as the host does
/// (outside the retained regions of the module comment). Only glibc is accurate enough to be the
/// finite reference: macOS's `erfc`, for one, is 5 ULP from the exact value where these are
/// within one; elsewhere only the special values are compared.
#[test]
fn f64_values_follow_the_host_functions() {
    let sigmoid_inputs = [
        sweep(-40.0, 40.0, 4001),
        sweep(-745.0, 745.0, 2001),
        sweep(-1e-3, 1e-3, 501),
    ]
    .concat();
    let cases: [(&str, Functional, Vec<f64>, u64); 4] = [
        ("erf", Tensor::erf, erf_inputs(), 4),
        ("erfc", Tensor::erfc, erf_inputs(), 4),
        ("sigmoid", Tensor::sigmoid, sigmoid_inputs.clone(), 4),
        ("silu", Tensor::silu, sigmoid_inputs, 4),
    ];

    for (name, apply, inputs, allowed) in cases {
        let output = apply(&Tensor::from_slice(&inputs).unwrap())
            .unwrap()
            .to_vec::<f64>()
            .unwrap();

        for (&input, &actual) in inputs.iter().zip(&output) {
            let wanted = host_value(name, input);
            if wanted == 0.0 || actual == 0.0 || !wanted.is_finite() || !actual.is_finite() {
                let same = actual.to_bits() == wanted.to_bits()
                    || (actual.is_nan() && wanted.is_nan())
                    || (wanted.abs() < 1e-307 && actual.abs() < 1e-307);
                assert!(same, "{name}({input:e}) = {actual:e}, host {wanted:e}");
            } else if cfg!(all(target_os = "linux", target_env = "gnu")) {
                let distance = f64_ulps(actual, wanted);
                let slack = if wanted.abs() < 1e-307 {
                    1 << 20
                } else {
                    allowed
                };
                assert!(
                    distance <= slack,
                    "{name}({input:e}) = {actual:e}, host {wanted:e}: {distance} ULP"
                );
            }
        }
    }
}

/// The F64 gradients at seeds 1.5 and -2 equal the exact slope within 4 ULP over each operation's
/// domain (the host's `exp` of the exact square, the sigmoid quotients), where ATen rounds the
/// square or the saved output.
#[test]
fn f64_gradients_follow_the_exact_slopes() {
    let wide = [sweep(-40.0, 40.0, 2001), sweep(-1e-3, 1e-3, 201)].concat();
    let cases: [(&str, Functional, Vec<f64>); 5] = [
        ("erf", Tensor::erf, erf_inputs()),
        ("erfc", Tensor::erfc, erf_inputs()),
        ("sigmoid", Tensor::sigmoid, wide.clone()),
        ("silu", Tensor::silu, wide.clone()),
        ("relu", Tensor::relu, wide),
    ];

    for (name, apply, inputs) in cases {
        for seed in [1.5_f64, -2.0] {
            let leaf = Tensor::from_slice(&inputs)
                .unwrap()
                .requires_grad(true)
                .unwrap();
            backward::<f64>(&apply(&leaf).unwrap(), seed.to_bits());
            let gradients = words_of::<f64>(&leaf.grad().unwrap());

            for (&input, &word) in inputs.iter().zip(&gradients) {
                let wanted = seed * host_slope(name, input);
                let actual = f64::from_bits(word);

                if wanted.abs() < 1e-300 {
                    assert!(actual.abs() < 1e-290, "{name}'({input:e}) = {actual:e}");
                    continue;
                }

                let distance = f64_ulps(actual, wanted);
                assert!(
                    distance <= 4,
                    "{name}'({input:e}) at {seed} = {actual:e}, exact {wanted:e}: {distance} ULP"
                );
            }
        }
    }
}
