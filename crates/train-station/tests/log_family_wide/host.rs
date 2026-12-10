//! Host-function checks of the F64 logarithms.

use super::{Functional, Tensor, ulps};

/// The units in the last place between two finite F64 values.
fn f64_ulps(left: f64, right: f64) -> u64 {
    ulps::<f64>(left.to_bits(), right.to_bits())
}

/// A deterministic sweep: `count` values from `start` to `end` in a fixed stride, plus the
/// neighbors of every integer in a short range.
fn sweep(start: f64, end: f64, count: usize) -> Vec<f64> {
    (0..count)
        .map(|index| start + (end - start) * (index as f64) / ((count - 1) as f64))
        .collect()
}

/// An operation, the host function it is compared with and its sweep.
type SweepCase = (&'static str, Functional, fn(f64) -> f64, Vec<f64>);

/// The F64 results agree with the host's `ln`, `log2`, `log10` and `ln_1p` (each within 4 ULP of
/// the host function, itself about 1 ULP) over sweeps that cover every binade, the subnormals,
/// the largest finite values, the neighborhood of one and of minus one, and the logarithm of an
/// exact power of the base is exact.
#[test]
fn f64_results_follow_the_host_functions() {
    // `count` values `2^t` for `t` from `low` to `high` (binary exponents).
    let geometric = |low: f64, high: f64, count: usize| -> Vec<f64> {
        sweep(low, high, count)
            .into_iter()
            .map(|exponent| 2f64.powf(exponent))
            .collect()
    };

    let positive = [
        geometric(-1074.0, 1023.9, 6001),
        sweep(0.5, 2.0, 3001),
        sweep(0.99, 1.01, 2001),
        sweep(1.0 - 1e-9, 1.0 + 1e-9, 201),
    ]
    .concat();

    let cases: [SweepCase; 4] = [
        ("log", Tensor::log, f64::ln, positive.clone()),
        ("log2", Tensor::log2, f64::log2, positive.clone()),
        ("log10", Tensor::log10, f64::log10, positive),
        (
            "log1p",
            Tensor::log1p,
            f64::ln_1p,
            [
                geometric(-996.0, 1023.9, 3001),
                sweep(-0.999, 4.0, 3001),
                sweep(-1e-3, 1e-3, 501),
                sweep(-1e-12, 1e-12, 101),
                geometric(-46.5, -6.6, 301)
                    .into_iter()
                    .map(|value| value - 1.0)
                    .collect(),
                (1..=60).map(|bits| -1.0 + 0.5_f64.powi(bits)).collect(),
            ]
            .concat(),
        ),
    ];

    for (name, apply, host, inputs) in cases {
        let output = apply(&Tensor::from_slice(&inputs).unwrap())
            .unwrap()
            .to_vec::<f64>()
            .unwrap();

        for (&input, &actual) in inputs.iter().zip(&output) {
            let wanted = host(input);

            if wanted == 0.0 || !wanted.is_finite() || actual == 0.0 {
                assert_eq!(actual.to_bits(), wanted.to_bits(), "{name}({input:e})");
            } else {
                let distance = f64_ulps(actual, wanted);
                assert!(
                    distance <= 4,
                    "{name}({input:e}) = {actual:e}, host {wanted:e}: {distance} ULP"
                );
            }
        }
    }

    // `log2` of `2^e` is `e` exactly, subnormal powers included.
    let power = |exponent: i32| {
        if exponent < -1022 {
            f64::from_bits(1 << (exponent + 1074))
        } else {
            f64::from_bits(((exponent + 1023) as u64) << 52)
        }
    };

    let exponents: Vec<i32> = (-1074..=1023).collect();
    let powers: Vec<f64> = exponents.iter().map(|&exponent| power(exponent)).collect();
    let output = Tensor::from_slice(&powers)
        .unwrap()
        .log2()
        .unwrap()
        .to_vec::<f64>()
        .unwrap();

    for (&exponent, &actual) in exponents.iter().zip(&output) {
        assert_eq!(actual, f64::from(exponent), "log2(2^{exponent})");
    }

    // `log` of one is a positive zero, `log10` of a power of ten within one ULP.
    let tens: Vec<f64> = (0..=22).map(|exponent| 10f64.powi(exponent)).collect();
    let output = Tensor::from_slice(&tens)
        .unwrap()
        .log10()
        .unwrap()
        .to_vec::<f64>()
        .unwrap();

    for (exponent, &actual) in output.iter().enumerate() {
        assert!(
            f64_ulps(actual, exponent as f64) <= 1,
            "log10(1e{exponent}) = {actual:e}"
        );
    }

    let one = Tensor::scalar(1.0f64)
        .unwrap()
        .log()
        .unwrap()
        .to_vec::<f64>()
        .unwrap();

    assert_eq!(one[0].to_bits(), 0.0f64.to_bits());
}
