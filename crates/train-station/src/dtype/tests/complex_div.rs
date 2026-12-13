//! Complex division IEEE boundaries, snapshots and configuration invariance.
#![allow(clippy::min_ident_chars)]
use crate::ops::shared::tests::test_support::team_limit;
use crate::{BackwardOptions, C64, C64_DTYPE, C128, C128_DTYPE, Tensor};
#[test]
fn complex_div_extremes_zero_snapshot_and_nonfinite_classes() {
    for value in [f64::MAX, f64::MIN_POSITIVE, f64::from_bits(1), 1.0, -1.0] {
        let number = C128::new(value, value);
        let result = Tensor::scalar(number)
            .unwrap()
            .div(&Tensor::scalar(number).unwrap())
            .unwrap()
            .to_vec::<C128>()
            .unwrap()[0];
        assert_eq!(result, C128::new(1.0, 0.0));
    }

    let result = C128::new(f64::MAX, f64::MAX) / C128::new(f64::MIN_POSITIVE, -f64::MIN_POSITIVE);
    assert_eq!(result.re, 0.0);
    assert_eq!(result.im, f64::INFINITY);

    let result = C128::new(1.0, -2.0) / C128::new(f64::INFINITY, f64::INFINITY);
    assert_eq!(result.re.to_bits(), (-0.0f64).to_bits());
    assert_eq!(result.im.to_bits(), (-0.0f64).to_bits());

    for dtype in [&C64_DTYPE, &C128_DTYPE] {
        let mut left = Tensor::from_slice(&[C128::new(1.0, 2.0); 9])
            .unwrap()
            .cast(dtype)
            .unwrap();
        let alias = left.clone();

        let mut divisors = [C128::new(1.0, 1.0); 9];
        divisors[8] = C128::new(-0.0, 0.0);
        let right = Tensor::from_slice(&divisors).unwrap().cast(dtype).unwrap();

        let operator = (&left / &right)
            .cast(&C128_DTYPE)
            .unwrap()
            .to_vec::<C128>()
            .unwrap();

        left.div_(&right).unwrap();
        let values = left.cast(&C128_DTYPE).unwrap().to_vec::<C128>().unwrap();

        assert_eq!(values[8], C128::new(f64::INFINITY, f64::INFINITY));
        assert_eq!(values, operator);
        assert_eq!(
            alias.cast(&C128_DTYPE).unwrap().to_vec::<C128>().unwrap(),
            vec![C128::new(1.0, 2.0); 9]
        );
    }

    let product = Tensor::scalar(C64::new(f32::INFINITY, 0.0))
        .unwrap()
        .mul(&Tensor::scalar(C64::new(0.0, 1.0)).unwrap())
        .unwrap()
        .to_vec::<C64>()
        .unwrap()[0];

    assert!(product.re.is_nan());
    assert_eq!(product.im, f32::INFINITY);
}

#[test]
fn complex_zero_division_preserves_component_classes_for_every_demand() {
    macro_rules! check_complex_div {
        ($complex:ty, $real:ty) => {{
            let components = [
                0.0,
                -0.0,
                1.0,
                -2.0,
                <$real>::INFINITY,
                <$real>::NEG_INFINITY,
                <$real>::NAN,
                <$real>::from_bits(1),
                -<$real>::from_bits(1),
            ];

            let seeds = [
                (0.5, -0.75),
                (-0.25, 1.5),
                (0.0, -0.0),
                (0.0, 0.0),
                (-0.0, 0.0),
                (-0.0, -0.0),
                (<$real>::INFINITY, -1.0),
                (1.0, <$real>::NAN),
                (<$real>::NEG_INFINITY, <$real>::INFINITY),
                (<$real>::NAN, <$real>::NEG_INFINITY),
            ];

            let same = |actual: $real, expected: $real| {
                assert!(
                    if expected.is_nan() {
                        actual.is_nan()
                    } else {
                        actual.to_bits() == expected.to_bits()
                    },
                    "{}: {actual:?} != {expected:?}",
                    stringify!($complex)
                );
            };

            for zero_real in [0.0, -0.0] {
                for zero_imaginary in [0.0, -0.0] {
                    let values: Vec<_> = components
                        .iter()
                        .flat_map(|&real| {
                            components
                                .iter()
                                .map(move |&imaginary| <$complex>::new(real, imaginary))
                        })
                        .collect();

                    let seed_values: Vec<_> = (0..values.len())
                        .map(|index| {
                            let (real, imaginary) = seeds[index % seeds.len()];
                            <$complex>::new(real, imaginary)
                        })
                        .collect();

                    for demand in [1u8, 2, 3] {
                        let left = Tensor::from_slice(&values)
                            .unwrap()
                            .requires_grad(demand & 1 != 0)
                            .unwrap();

                        let right = Tensor::from_iter(
                            std::iter::repeat_n(
                                <$complex>::new(zero_real, zero_imaginary),
                                values.len(),
                            ),
                            &[values.len()],
                        )
                        .unwrap()
                        .requires_grad(demand & 2 != 0)
                        .unwrap();

                        let output = left.div(&right).unwrap();

                        for (actual, value) in
                            output.to_vec::<$complex>().unwrap().iter().zip(&values)
                        {
                            same(actual.re, value.re / 0.0);
                            same(actual.im, value.im / 0.0);
                        }

                        output
                            .backward_with(BackwardOptions {
                                seed: Some(Tensor::from_slice(&seed_values).unwrap()),
                                retain: false,
                            })
                            .unwrap();

                        assert_eq!(
                            left.grad().is_some(),
                            demand & 1 != 0,
                            "{}: left gradient presence",
                            stringify!($complex)
                        );
                        assert_eq!(
                            right.grad().is_some(),
                            demand & 2 != 0,
                            "{}: right gradient presence",
                            stringify!($complex)
                        );

                        if let Some(gradient) = left.grad() {
                            for (actual, seed) in gradient
                                .to_vec::<$complex>()
                                .unwrap()
                                .iter()
                                .zip(&seed_values)
                            {
                                same(actual.re, seed.re / 0.0);
                                same(actual.im, seed.im / 0.0);
                            }
                        }

                        if let Some(gradient) = right.grad() {
                            for ((actual, value), seed) in gradient
                                .to_vec::<$complex>()
                                .unwrap()
                                .iter()
                                .zip(&values)
                                .zip(&seed_values)
                            {
                                // ATen's two divisions, conjugation, then negated-seed product.
                                let real = (value.re / 0.0) / 0.0;
                                let imaginary = (value.im / 0.0) / 0.0;
                                same(actual.re, (-seed.re) * real - (-seed.im) * (-imaginary));
                                same(actual.im, (-seed.re) * (-imaginary) + (-seed.im) * real);
                            }
                        }
                    }
                }
            }
        }};
    }
    check_complex_div!(C64, f32);
    check_complex_div!(C128, f64);
}

#[test]
fn complex_division_worker_schedules_preserve_forward_and_seeded_gradient_bits() {
    use crate::kernel::DispatchMode;
    use crate::runtime::CpuExecutionOptions;
    use crate::{BuiltinCpuProvider, Runtime};
    for narrow in [true, false] {
        for count in [0, 1, 3, 17, 65537] {
            let evaluate = |workers| {
                let runtime = Runtime::builder()
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
                    .dispatch_mode(DispatchMode::force_schedule(
                        ("div_complex_cpu", "1.0.0"),
                        (
                            match workers {
                                2 => "team2-scalar-cleanup",
                                4 => "team4-scalar-cleanup",
                                _ => "serial-scalar-cleanup",
                            },
                            workers,
                        ),
                    ))
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap();

                runtime.enter(|| {
                    let make = |right: bool| {
                        let tensor = Tensor::from_iter(
                            (0..count).map(|i| {
                                if right {
                                    if i % 17 == 0 {
                                        C128::new(-0.0, 0.0)
                                    } else {
                                        C128::new(1.25, -0.5)
                                    }
                                } else {
                                    C128::new((i % 7) as f64 - 3.0, (i % 5) as f64 - 2.0)
                                }
                            }),
                            &[count],
                        )
                        .unwrap();

                        if narrow {
                            tensor.cast(&crate::C64_DTYPE).unwrap()
                        } else {
                            tensor
                        }
                    };

                    let left = make(false).requires_grad(true).unwrap();
                    let right = make(true).requires_grad(true).unwrap();
                    let output = left.div(&right).unwrap();

                    let seed = Tensor::from_iter(
                        (0..count).map(|i| C128::new(if i % 2 == 0 { 0.0 } else { 0.5 }, -0.75)),
                        &[count],
                    )
                    .unwrap();
                    let seed = if narrow {
                        seed.cast(&crate::C64_DTYPE).unwrap()
                    } else {
                        seed
                    };

                    output
                        .backward_with(BackwardOptions {
                            seed: Some(seed),
                            retain: false,
                        })
                        .unwrap();

                    [output, left.grad().unwrap(), right.grad().unwrap()].map(|tensor| {
                        tensor
                            .cast(&crate::C128_DTYPE)
                            .unwrap()
                            .to_vec::<C128>()
                            .unwrap()
                            .into_iter()
                            .map(|value| (value.re.to_bits(), value.im.to_bits()))
                            .collect::<Vec<_>>()
                    })
                })
            };

            let serial = evaluate(1);
            if count == 65537 && cfg!(feature = "parallel") {
                let limit = team_limit();
                for workers in [2, 4].into_iter().filter(|&workers| workers <= limit) {
                    assert_eq!(
                        serial,
                        evaluate(workers),
                        "narrow={narrow} workers={workers}"
                    );
                }
            }
        }

        for zero in [0.0, -0.0] {
            for denominator in [C128::new(zero, f64::NAN), C128::new(f64::NAN, zero)] {
                let result = C128::new(1.0, -2.0) / denominator;
                assert!(result.re.is_nan() && result.im.is_nan());

                let result =
                    C64::new(1.0, -2.0) / C64::new(denominator.re as f32, denominator.im as f32);
                assert!(result.re.is_nan() && result.im.is_nan());
            }
        }
    }
}
