//! Complex `pow`: `exp(exponent * log(base))` with Annex G multiplication, ATen's scalar
//! specializations, the C99 Annex G
//! product, conjugate-Wirtinger adjoints and configuration invariance.

use std::f64::consts::PI;

use crate::kernel::DispatchMode;
use crate::ops::pow::kernels::complex::{annex_product, power, scalar_power};
use crate::runtime::CpuExecutionOptions;
use crate::{BackwardOptions, BuiltinCpuProvider, C64, C128, Runtime, Tensor};

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "{actual:e} against {expected:e}, tolerance {tolerance:e}"
    );
}

fn close_pair(actual: C128, expected: (f64, f64), tolerance: f64) {
    close(actual.re, expected.0, tolerance);
    close(actual.im, expected.1, tolerance);
}

#[test]
fn annex_g_product_recovers_infinite_and_nan_operands() {
    let finite = annex_product(C128::new(1.0, 2.0), C128::new(3.0, 4.0));
    assert_eq!((finite.re, finite.im), (-5.0, 10.0));

    // No NaN in both parts: the plain formula stands.
    let infinite = annex_product(C128::new(f64::INFINITY, 0.0), C128::new(1.0, 1.0));
    assert_eq!((infinite.re, infinite.im), (f64::INFINITY, f64::INFINITY));

    // Zero times negative infinity: both parts NaN, and the recovered product is NaN too.
    let zero_times_infinity = annex_product(C128::new(0.0, 0.0), C128::new(f64::NEG_INFINITY, 0.0));
    assert!(zero_times_infinity.re.is_nan() && zero_times_infinity.im.is_nan());

    // An infinite factor against a finite nonzero one recovers an infinity.
    let recovered = annex_product(C128::new(f64::INFINITY, f64::NAN), C128::new(2.0, 0.0));
    assert_eq!(recovered.re, f64::INFINITY);

    // Each product rounds at the native width.
    let single = annex_product(C64::new(1.0e20, 0.0), C64::new(1.0e20, 0.0));
    assert_eq!(single.re, f32::INFINITY);
}

#[test]
fn tensor_power_follows_exp_of_exponent_times_log() {
    // i^i = exp(-pi / 2), real.
    let value = power(C128::new(0.0, 1.0), C128::new(0.0, 1.0));
    close_pair(value, ((-PI / 2.0).exp(), 0.0), 1.0e-15);

    // 1^w = 1 for any finite w.
    let unit = power(C128::new(1.0, 0.0), C128::new(2.0, 3.0));
    close_pair(unit, (1.0, 0.0), 1.0e-15);

    // i^2 through the general formula: -1 plus rounding of order eps.
    let square = power(C128::new(0.0, 1.0), C128::new(2.0, 0.0));
    close_pair(square, (-1.0, 0.0), 1.0e-15);
    close(square.im, 0.0, 1.0e-15);

    // 0^0 is exp(0 * (-inf + 0i)) with a NaN recovered product: NaN, as std::pow of complex.
    let zero = power(C128::new(0.0, 0.0), C128::new(0.0, 0.0));
    assert!(zero.re.is_nan() && zero.im.is_nan());
}

#[test]
fn scalar_power_keeps_atens_specializations() {
    let base = C128::new(1.0, 2.0);

    // Exponent 0 fills one, whatever the base (NaN and zero included); 1 copies.
    let one = scalar_power(C128::new(f64::NAN, 0.0), 0.0);
    assert_eq!((one.re, one.im), (1.0, 0.0));
    let copied = scalar_power(C128::new(f64::NAN, 1.0), 1.0);
    assert!(copied.re.is_nan());
    assert_eq!(copied.im, 1.0);

    // 2 and 3 are exact products.
    let square = scalar_power(base, 2.0);
    assert_eq!((square.re, square.im), (-3.0, 4.0));
    let cube = scalar_power(base, 3.0);
    assert_eq!((cube.re, cube.im), (-11.0, -2.0));

    // -1 and -2 are reciprocals.
    close_pair(scalar_power(base, -1.0), (0.2, -0.4), 1.0e-15);
    close_pair(scalar_power(base, -2.0), (-0.12, -0.16), 1.0e-15);

    // 0.5 and -0.5 are the complex sqrt and rsqrt.
    close_pair(scalar_power(C128::new(-4.0, 0.0), 0.5), (0.0, 2.0), 1.0e-15);
    close_pair(scalar_power(C128::new(4.0, 0.0), -0.5), (0.5, 0.0), 1.0e-15);

    // Anything else is cpow with the exponent (e, 0).
    close_pair(scalar_power(C128::new(4.0, 0.0), 1.5), (8.0, 0.0), 1.0e-14);
}

#[test]
fn public_methods_keep_the_complex_dtype_and_broadcast() {
    let base = Tensor::from_slice(&[C64::new(0.0, 1.0), C64::new(1.0, 2.0)]).unwrap();
    let squared = base.pow_scalar(2.0).unwrap();
    assert_eq!(squared.dtype().identity(), base.dtype().identity());
    let values = squared.to_vec::<C64>().unwrap();
    assert_eq!((values[0].re, values[0].im), (-1.0, 0.0));
    assert_eq!((values[1].re, values[1].im), (-3.0, 4.0));

    let exponent =
        Tensor::from_slice(&[C64::new(1.0, 0.0), C64::new(0.0, 0.0), C64::new(2.0, 0.0)]).unwrap();
    let grid = base
        .reshape(&[2, 1])
        .unwrap()
        .pow(&exponent.reshape(&[1, 3]).unwrap())
        .unwrap();
    assert_eq!(grid.shape(), &[2, 3]);
    let values = grid.to_vec::<C64>().unwrap();
    for (index, expected) in [
        (1, (1.0f32, 0.0f32)),
        (3, (1.0, 2.0)),
        (4, (1.0, 0.0)),
        (5, (-3.0, 4.0)),
    ] {
        assert!(
            (values[index].re - expected.0).abs() < 1.0e-5
                && (values[index].im - expected.1).abs() < 1.0e-5,
            "{index}: {:?}",
            values[index]
        );
    }

    let empty = Tensor::from_iter(std::iter::empty::<C128>(), &[0, 3]).unwrap();
    assert_eq!(empty.pow_scalar(2.0).unwrap().shape(), &[0, 3]);
}

#[test]
fn complex_with_a_real_operand_promotes_in_both_orders() {
    let complex = Tensor::from_slice(&[C64::new(2.0, 0.0)]).unwrap();
    let real = Tensor::from_slice(&[3.0f32]).unwrap();
    for (base, exponent, expected) in [(&complex, &real, 8.0), (&real, &complex, 9.0)] {
        let output = base.pow(exponent).unwrap();
        assert_eq!(output.dtype(), complex.dtype());
        let value = output.to_vec::<C64>().unwrap()[0];
        close(f64::from(value.re), expected, 1.0e-6);
        assert_eq!(value.im, 0.0);
    }
}

fn tracked(values: &[C128]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

fn gradient(tensor: &Tensor) -> C128 {
    let gradient = tensor.grad().unwrap();
    assert_eq!(gradient.dtype().identity(), tensor.dtype().identity());
    gradient.to_vec::<C128>().unwrap()[0]
}

fn seed() -> (Tensor, C128) {
    let seed = C128::new(0.5, -1.0);
    (Tensor::from_slice(&[seed]).unwrap(), seed)
}

/// `seed * conj(factor)` in complex arithmetic.
fn pulled(seed: C128, factor: (f64, f64)) -> (f64, f64) {
    let (re, im) = (factor.0, -factor.1);
    (seed.re * re - seed.im * im, seed.re * im + seed.im * re)
}

#[test]
fn scalar_adjoint_is_the_conjugate_derivative() {
    let (seed_tensor, seed) = seed();
    let input = tracked(&[C128::new(1.0, 2.0)]);
    input
        .pow_scalar(2.0)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(seed_tensor.clone()),
            retain: false,
        })
        .unwrap();

    // d z^2 / dz = 2 z = (2, 4).
    let expected = pulled(seed, (2.0, 4.0));
    close_pair(gradient(&input), expected, 1.0e-15);

    // Exponent zero gives an exactly zero gradient (ATen: zeros_like).
    let input = tracked(&[C128::new(1.0, 2.0)]);
    input
        .pow_scalar(0.0)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(seed_tensor),
            retain: false,
        })
        .unwrap();
    let zero = gradient(&input);
    assert_eq!((zero.re, zero.im), (0.0, 0.0));
}

#[test]
fn complex_wrapped_exponents_preserve_components_and_seeded_derivatives() {
    let input = tracked(&[C128::new(0.0, 1.0)]);
    let output = input.pow_scalar(C128::new(0.0, 1.0)).unwrap();
    let expected = (-PI / 2.0).exp();
    close_pair(
        output.to_vec::<C128>().unwrap()[0],
        (expected, 0.0),
        1.0e-15,
    );

    let (seed_tensor, seed) = seed();
    output
        .backward_with(BackwardOptions {
            seed: Some(seed_tensor),
            retain: false,
        })
        .unwrap();
    close_pair(
        gradient(&input),
        (seed.re * expected, seed.im * expected),
        1.0e-15,
    );

    let real = Tensor::from_slice(&[1.0f64])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let output = real.pow_scalar(C128::new(0.0, 1.0)).unwrap();
    assert_eq!(output.to_vec::<C128>().unwrap(), [C128::new(1.0, 0.0)]);
    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[C128::new(1.0, 2.0)]).unwrap()),
            retain: false,
        })
        .unwrap();
    assert_eq!(real.grad().unwrap().to_vec::<f64>().unwrap(), [2.0]);
}

#[test]
fn scalar_shortcuts_check_original_complex_components_before_narrowing() {
    let input = Tensor::from_slice(&[C64::new(0.0, 0.0)]).unwrap();
    let output = input.pow_scalar(C128::new(0.0, 1.0e-300)).unwrap();
    let value = output.to_vec::<C64>().unwrap()[0];
    assert!(value.re.is_nan() && value.im.is_nan());

    assert_eq!(
        input
            .pow_scalar(C128::new(0.0, 0.0))
            .unwrap()
            .to_vec::<C64>()
            .unwrap(),
        [C64::new(1.0, 0.0)]
    );

    let input = Tensor::from_slice(&[C64::new(0.0, 0.0)])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    input
        .pow_scalar(1.0e-300f64)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[C64::new(0.5, -1.0)]).unwrap()),
            retain: false,
        })
        .unwrap();
    let gradient = input.grad().unwrap().to_vec::<C64>().unwrap()[0];
    assert!(gradient.re.is_nan() && gradient.im.is_nan());
}

#[test]
fn requested_complex_slot_matches_the_joint_pass() {
    let both = complex_slots(true, true);
    let base_only = complex_slots(true, false);
    let exponent_only = complex_slots(false, true);

    assert_eq!(base_only[0], both[0]);
    assert!(base_only[1].is_none());
    assert_eq!(exponent_only[1], both[1]);
    assert!(exponent_only[0].is_none());
}

fn complex_slots(base_tracked: bool, exponent_tracked: bool) -> [Option<Vec<(u64, u64)>>; 2] {
    let base = Tensor::from_slice(&[
        C128::new(1.0, 2.0),
        C128::new(0.5, -1.0),
        C128::new(-1.0, 0.5),
        C128::new(2.0, 0.0),
    ])
    .unwrap()
    .reshape(&[2, 2])
    .unwrap()
    .transpose(0, 1)
    .unwrap()
    .requires_grad(base_tracked)
    .unwrap();
    let exponent = Tensor::from_slice(&[
        C128::new(2.0, 0.0),
        C128::new(0.0, 1.0),
        C128::new(1.0, -1.0),
        C128::new(0.0, 0.0),
    ])
    .unwrap()
    .reshape(&[2, 2])
    .unwrap()
    .transpose(0, 1)
    .unwrap()
    .requires_grad(exponent_tracked)
    .unwrap();
    let seed_tensor = Tensor::from_slice(&[
        C128::new(0.5, -1.0),
        C128::new(1.0, 0.25),
        C128::new(-0.5, 0.0),
        C128::new(0.0, 1.0),
    ])
    .unwrap()
    .reshape(&[2, 2])
    .unwrap();

    base.pow(&exponent)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(seed_tensor),
            retain: false,
        })
        .unwrap();

    [base, exponent].map(|input| {
        input.grad().map(|gradient| {
            gradient
                .to_vec::<C128>()
                .unwrap()
                .into_iter()
                .map(|value| (value.re.to_bits(), value.im.to_bits()))
                .collect()
        })
    })
}

#[test]
fn tensor_adjoints_follow_pow_backward() {
    let (seed_tensor, seed) = seed();
    let base_value = (1.0f64, 2.0f64);
    let base = tracked(&[C128::new(base_value.0, base_value.1)]);
    let exponent = tracked(&[C128::new(2.0, 0.0)]);

    base.pow(&exponent)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(seed_tensor),
            retain: false,
        })
        .unwrap();

    // d/dz z^w = w z^(w - 1) = (2, 4).
    close_pair(gradient(&base), pulled(seed, (2.0, 4.0)), 1.0e-12);

    // d/dw z^w = z^w log z, from independent real arithmetic.
    let result = (-3.0f64, 4.0f64);
    let logarithm = (
        0.5 * (base_value.0 * base_value.0 + base_value.1 * base_value.1).ln(),
        base_value.1.atan2(base_value.0),
    );
    let factor = (
        result.0 * logarithm.0 - result.1 * logarithm.1,
        result.0 * logarithm.1 + result.1 * logarithm.0,
    );
    close_pair(gradient(&exponent), pulled(seed, factor), 1.0e-12);
}

#[test]
fn adjoint_masks_where_aten_does() {
    let (seed_tensor, _) = seed();

    // A zero exponent zeroes the base gradient exactly, and a real non-negative exponent on a
    // zero base zeroes the exponent gradient (no `0 * log 0`).
    let base = tracked(&[C128::new(0.0, 0.0)]);
    let exponent = tracked(&[C128::new(0.0, 0.0)]);

    base.pow(&exponent)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(seed_tensor),
            retain: false,
        })
        .unwrap();

    let base_gradient = gradient(&base);
    assert_eq!((base_gradient.re, base_gradient.im), (0.0, 0.0));
    let exponent_gradient = gradient(&exponent);
    assert_eq!((exponent_gradient.re, exponent_gradient.im), (0.0, 0.0));
}

#[test]
fn broadcast_adjoint_reduces_to_the_operand_shapes() {
    let base = Tensor::from_iter([C128::new(1.0, 1.0), C128::new(2.0, -1.0)], &[2, 1])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let exponent = Tensor::from_iter(
        [
            C128::new(2.0, 0.0),
            C128::new(3.0, 0.0),
            C128::new(1.0, 0.0),
        ],
        &[3],
    )
    .unwrap()
    .requires_grad(true)
    .unwrap();

    let output = base.pow(&exponent).unwrap();
    assert_eq!(output.shape(), &[2, 3]);
    let seed = Tensor::from_slice(&[C128::new(1.0, 0.0); 6])
        .unwrap()
        .reshape(&[2, 3])
        .unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    assert_eq!(base.grad().unwrap().shape(), &[2, 1]);
    assert_eq!(exponent.grad().unwrap().shape(), &[3]);
}

#[test]
fn forced_kernels_agree_across_worker_counts_and_layouts() {
    for (kernel, scalar) in [("pow_complex_cpu", false), ("pow_scalar_complex_cpu", true)] {
        let mut reference: Option<Vec<u64>> = None;
        for workers in [1, 2, 4] {
            let runtime = Runtime::builder()
                .fusion(false)
                .dispatch_mode(DispatchMode::force(kernel, "1.0.0"))
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            let bits = runtime.enter(|| {
                let mut collected = Vec::new();
                for count in [0usize, 1, 7, 33, 2051] {
                    let bases: Vec<C64> = (0..count)
                        .map(|index| {
                            C64::new(
                                (index % 13) as f32 * 0.25 - 1.5,
                                (index % 7) as f32 * 0.5 - 1.0,
                            )
                        })
                        .collect();
                    let exponents: Vec<C64> = (0..count)
                        .map(|index| {
                            C64::new((index % 5) as f32 * 0.5 - 1.0, (index % 3) as f32 * 0.25)
                        })
                        .collect();

                    let base = Tensor::from_slice(&bases).unwrap();
                    let result = if scalar {
                        base.pow_scalar(2.5).unwrap()
                    } else {
                        base.pow(&Tensor::from_slice(&exponents).unwrap()).unwrap()
                    };

                    for value in result.to_vec::<C64>().unwrap() {
                        collected.push(
                            (u64::from(value.re.to_bits()) << 32) | u64::from(value.im.to_bits()),
                        );
                    }
                }
                collected
            });

            match &reference {
                Some(first) => assert_eq!(&bits, first, "{kernel} workers {workers}"),
                None => reference = Some(bits),
            }
        }
    }
}
