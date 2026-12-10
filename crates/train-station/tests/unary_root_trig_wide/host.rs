//! Host-function checks of the F64 roots, reciprocal and trigonometry.

use super::{Functional, Tensor, ulps};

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

/// An operation, the host function it is compared with, and (trigonometry) the allowed ULPs.
type RootCase = (&'static str, Functional, fn(f64) -> f64);
type TrigCase = (&'static str, Functional, fn(f64) -> f64, u64);

fn apply_f64(apply: Functional, inputs: &[f64]) -> Vec<f64> {
    apply(&Tensor::from_slice(inputs).unwrap())
        .unwrap()
        .to_vec::<f64>()
        .unwrap()
}

/// `sqrt`, `rsqrt` and `reciprocal` on F64 are the correctly rounded operations (bit-equal to the
/// host's `sqrt`, `1 / sqrt` and `1 / x`) over every binade, the subnormals and both zeros; the
/// square of a representable root gives the root back.
#[test]
fn f64_roots_and_reciprocals_are_correctly_rounded() {
    let binades: Vec<f64> = sweep(-1074.0, 1023.9, 6001)
        .into_iter()
        .flat_map(|exponent| [2f64.powf(exponent), -(2f64.powf(exponent))])
        .chain([0.0, -0.0, f64::MAX, f64::MIN_POSITIVE, 5e-324])
        .collect();

    let cases: [RootCase; 3] = [
        ("sqrt", Tensor::sqrt, f64::sqrt),
        ("rsqrt", Tensor::rsqrt, |value| 1.0 / value.sqrt()),
        ("reciprocal", Tensor::reciprocal, |value| 1.0 / value),
    ];

    for (name, apply, host) in cases {
        let output = apply_f64(apply, &binades);

        for (&input, &actual) in binades.iter().zip(&output) {
            let wanted = host(input);
            assert!(
                actual.to_bits() == wanted.to_bits() || (actual.is_nan() && wanted.is_nan()),
                "{name}({input:e}) = {actual:e}, host {wanted:e}"
            );
        }
    }

    let squares: Vec<f64> = (1..=2000).map(|root| f64::from(root).powi(2)).collect();
    for (&square, root) in squares.iter().zip(apply_f64(Tensor::sqrt, &squares)) {
        assert_eq!(root * root, square);
    }
}

/// `sin`, `cos` and `tan` on F64 agree with the host's functions (within 3 ULP, `tan` 5: the host
/// is itself about 1 ULP) over reductions of every size: below one quarter turn, across the
/// Cody-Waite range to `1.6e6`, multiples of pi/2 (reduced angles near zero), and past the range
/// where lanes take the host function (exact). A subnormal input is returned, a huge input is
/// reduced exactly, signs of zero are kept, and infinities are NaN.
#[test]
fn f64_trigonometry_follows_the_host_functions() {
    let inputs: Vec<f64> = [
        sweep(-0.8, 0.8, 4001),
        sweep(-8.0, 8.0, 4001),
        sweep(-1000.0, 1000.0, 4001),
        sweep(-1.6e6, 1.6e6, 4001),
        (0..4000)
            .map(|index| f64::from(index) * core::f64::consts::FRAC_PI_2)
            .collect(),
        sweep(1.7e6, 1e12, 501),
        (0..60).map(|bits| 10f64.powi(bits * 5)).collect(),
        sweep(-1e-3, 1e-3, 501),
        vec![1e-310, -1e-310, 5e-324, 0.0, -0.0, f64::MAX, -f64::MAX],
    ]
    .concat();

    let cases: [TrigCase; 3] = [
        ("sin", Tensor::sin, f64::sin, 3),
        ("cos", Tensor::cos, f64::cos, 3),
        ("tan", Tensor::tan, f64::tan, 5),
    ];

    for (name, apply, host, allowed) in cases {
        let output = apply_f64(apply, &inputs);

        for (&input, &actual) in inputs.iter().zip(&output) {
            let wanted = host(input);

            if wanted == 0.0 || actual == 0.0 || input.abs() >= 1.7e6 {
                assert_eq!(actual.to_bits(), wanted.to_bits(), "{name}({input:e})");
            } else {
                let distance = f64_ulps(actual, wanted);
                assert!(
                    distance <= allowed,
                    "{name}({input:e}) = {actual:e}, host {wanted:e}: {distance} ULP"
                );
            }
        }
    }

    for apply in [Tensor::sin as Functional, Tensor::cos, Tensor::tan] {
        let output = apply_f64(apply, &[f64::INFINITY, f64::NEG_INFINITY, f64::NAN]);
        assert!(output.iter().all(|value| value.is_nan()));
    }

    let signed = apply_f64(Tensor::sin, &[-0.0, 1e-310, -1e-310]);
    assert_eq!(
        signed
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [-0.0f64, 1e-310, -1e-310].map(f64::to_bits)
    );
}
