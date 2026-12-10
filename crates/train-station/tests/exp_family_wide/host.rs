//! Host-function checks of the F64 exponentials.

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

/// The F64 results agree with the host's `exp`, `exp2` and `exp_m1` (each within 2 ULP of the
/// 1-ULP host function) over sweeps that cover the reduction intervals, the subnormal results,
/// the largest finite results and the neighborhood of zero, and `exp2` of an integer is exact.
#[test]
fn f64_results_follow_the_host_functions() {
    let cases: [SweepCase; 3] = [
        (
            "exp",
            Tensor::exp,
            f64::exp,
            [
                sweep(-745.0, 709.7, 4001),
                sweep(-2.0, 2.0, 2001),
                sweep(-1e-3, 1e-3, 501),
            ]
            .concat(),
        ),
        (
            "exp2",
            Tensor::exp2,
            f64::exp2,
            [
                sweep(-1074.9, 1023.9, 4001),
                sweep(-3.0, 3.0, 2001),
                sweep(-1e-3, 1e-3, 501),
            ]
            .concat(),
        ),
        (
            "expm1",
            Tensor::expm1,
            f64::exp_m1,
            [
                sweep(-40.0, 709.7, 4001),
                sweep(-2.0, 2.0, 2001),
                sweep(-1e-3, 1e-3, 501),
                sweep(-1e-12, 1e-12, 101),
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
                assert_eq!(actual, wanted, "{name}({input:e})");
            } else {
                let distance = f64_ulps(actual, wanted);
                assert!(
                    distance <= 2,
                    "{name}({input:e}) = {actual:e}, host {wanted:e}: {distance} ULP"
                );
            }
        }
    }

    // `2^e` from its bit pattern: a subnormal below `e = -1022`.
    let power = |exponent: i32| {
        if exponent < -1022 {
            f64::from_bits(1 << (exponent + 1074))
        } else {
            f64::from_bits(((exponent + 1023) as u64) << 52)
        }
    };
    let powers: Vec<f64> = (-1074..=1023).map(f64::from).collect();
    let output = Tensor::from_slice(&powers)
        .unwrap()
        .exp2()
        .unwrap()
        .to_vec::<f64>()
        .unwrap();

    for (&exponent, &actual) in powers.iter().zip(&output) {
        assert_eq!(actual, power(exponent as i32), "exp2({exponent})");
    }
}
