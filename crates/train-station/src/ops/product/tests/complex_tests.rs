//! Definition-driven finite values and seeded conjugate derivatives for both pair widths.

use crate::dtype::{C64, C128, Complex};
use crate::kernel::DispatchMode;
use crate::ops::shared::tests::test_support::team_limit;
use crate::runtime::CpuExecutionOptions;
use crate::{BackwardOptions, BuiltinCpuProvider, ReduceOptions, Runtime, Tensor};

#[test]
fn complex_reduction_values_and_gradients_are_bitwise_invariant_across_row_teams() {
    check_teams::<C64>();
    check_teams::<C128>();
}

fn check_teams<C: Complex>() {
    for product in [true, false] {
        let kernel = if product {
            "product_complex_cpu"
        } else {
            "mean_complex_cpu"
        };
        let mut baseline = None;
        for workers in [1, 4]
            .into_iter()
            .filter(|&workers| workers <= team_limit())
        {
            let team = if cfg!(feature = "parallel") {
                workers
            } else {
                1
            };
            let schedule = if team == 1 {
                "serial-scalar-cleanup"
            } else {
                "team4-scalar-cleanup"
            };

            let runtime = Runtime::builder()
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .dispatch_mode(DispatchMode::force_schedule(
                    (kernel, "1.0.0"),
                    (schedule, team),
                ))
                .dispatch_trace_limit(8)
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            let actual = runtime.enter(|| {
                let values: Vec<C> = (0..8 * 4097)
                    .map(|index| {
                        C::from_parts(
                            1.0 + ((index % 13) as f64 - 6.0) / 4096.0,
                            ((index % 7) as f64 - 3.0) / 4096.0,
                        )
                    })
                    .collect();

                let input = Tensor::from_slice(&values)
                    .unwrap()
                    .reshape(&[8, 4097])
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let options = ReduceOptions::new([1], false);
                let output = if product {
                    input.product_dims(&options)
                } else {
                    input.mean_dims(&options)
                }
                .unwrap();

                let values = bits::<C>(&output);
                let seeds: Vec<C> = (0..8)
                    .map(|index| C::from_parts(0.5 + index as f64 / 8.0, -0.75))
                    .collect();
                output
                    .backward_with(BackwardOptions {
                        seed: Some(Tensor::from_slice(&seeds).unwrap()),
                        retain: false,
                    })
                    .unwrap();

                (values, bits::<C>(&input.grad().unwrap()))
            });

            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.name == kernel && path.workers() == team)
            );

            if let Some(expected) = &baseline {
                assert_eq!(&actual, expected);
            } else {
                baseline = Some(actual);
            }
        }
    }
}

fn bits<C: Complex>(tensor: &Tensor) -> Vec<(u64, u64)> {
    tensor
        .to_vec::<C>()
        .unwrap()
        .into_iter()
        .map(|value| {
            let (real, imaginary) = value.parts();
            (real.to_bits(), imaginary.to_bits())
        })
        .collect()
}

#[test]
fn complex_products_and_seeded_vjps_cover_zero_rows_and_live_strides() {
    for workers in [1, 4] {
        let runtime = Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();
        runtime.enter(|| {
            check_rows::<C64>();
            check_rows::<C128>();
        });
    }
}

fn check_rows<C: Complex>() {
    let values = [
        (2.0, 1.0),
        (0.0, 0.0),
        (3.0, -1.0),
        (1.0, 1.0),
        (2.0, 0.0),
        (0.0, -1.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (2.0, 0.0),
    ];
    let seeds = [(0.5, -0.75), (-1.0, 0.25), (2.0, -3.0)];

    // The transpose makes the reduced axis strided without changing the logical row values.
    let packed: Vec<C> = (0..3)
        .flat_map(|column| {
            (0..3).map(move |row| {
                let (real, imaginary) = values[row * 3 + column];
                C::from_parts(real, imaginary)
            })
        })
        .collect();

    let input = Tensor::from_slice(&packed)
        .unwrap()
        .reshape(&[3, 3])
        .unwrap()
        .transpose(0, 1)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let seed_values: Vec<C> = seeds
        .iter()
        .map(|&(re, im)| C::from_parts(re, im))
        .collect();

    let output = input.product_dims(&ReduceOptions::new([1], false)).unwrap();
    let actual = output.to_vec::<C>().unwrap();

    for row in 0..3 {
        let expected = values[row * 3..row * 3 + 3]
            .iter()
            .copied()
            .fold((1.0, 0.0), multiply);
        assert_eq!(actual[row].parts(), expected);
    }

    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&seed_values).unwrap()),
            retain: false,
        })
        .unwrap();

    let actual = input.grad().unwrap().to_vec::<C>().unwrap();
    for row in 0..3 {
        for column in 0..3 {
            let slope = (0..3)
                .filter(|&at| at != column)
                .map(|at| values[row * 3 + at])
                .fold((1.0, 0.0), multiply);
            let expected = multiply(seeds[row], (slope.0, -slope.1));
            assert_eq!(actual[row * 3 + column].parts(), expected);
        }
    }
}

fn multiply(left: (f64, f64), right: (f64, f64)) -> (f64, f64) {
    (
        left.0 * right.0 - left.1 * right.1,
        left.0 * right.1 + left.1 * right.0,
    )
}

#[test]
fn complex_product_without_zeros_conjugates_the_quotient_derivative() {
    check_nonzero::<C64>();
    check_nonzero::<C128>();
}

fn check_nonzero<C: Complex>() {
    let input = Tensor::from_slice(&[
        C::from_parts(1.0, 1.0),
        C::from_parts(2.0, 0.0),
        C::from_parts(0.0, -1.0),
    ])
    .unwrap()
    .requires_grad(true)
    .unwrap();

    let output = input.product().unwrap();
    let seed = Tensor::from_slice(&[C::from_parts(0.5, -0.75)])
        .unwrap()
        .reshape(&[])
        .unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    let expected = [(0.0, 2.0), (1.0, 1.0), (2.0, -2.0)].map(|slope| multiply((0.5, -0.75), slope));
    for (actual, expected) in input
        .grad()
        .unwrap()
        .to_vec::<C>()
        .unwrap()
        .iter()
        .zip(expected)
    {
        assert_eq!(actual.parts(), expected);
    }
}

#[test]
fn integer_products_keep_widening_modular_overflow_and_zero_factors() {
    macro_rules! check {
        ($source:ty, $output:ty) => {{
            let input = Tensor::from_slice(&[<$source>::MAX, 2 as $source, 0, <$source>::MAX])
                .unwrap()
                .reshape(&[2, 2])
                .unwrap();

            let actual = input
                .product_dims(&ReduceOptions::new([1], false))
                .unwrap()
                .to_vec::<$output>()
                .unwrap();

            assert_eq!(actual, [(<$source>::MAX as $output).wrapping_mul(2), 0]);
        }};
    }
    check!(i8, i64);
    check!(u8, i64);
    check!(i16, i64);
    check!(u16, i64);
    check!(i32, i64);
    check!(u32, i64);
    check!(i64, i64);
    check!(u64, i64);
    check!(i128, i128);
    check!(u128, u128);
}

#[test]
fn complex_products_cover_empty_singleton_tail_and_nonfinite_values() {
    check_boundaries::<C64>();
    check_boundaries::<C128>();
}

fn check_boundaries<C: Complex>() {
    for extent in [0, 1, 3, 31, 32, 33, 63, 64, 65, 511, 512, 513, 1025] {
        let mut values = vec![C::from_parts(1.0, 0.0); extent];
        if extent != 0 {
            values[extent - 1] = C::from_parts(2.0, -1.0);
        }

        let output = Tensor::from_slice(&values).unwrap().product().unwrap();
        let expected = if extent == 0 { (1.0, 0.0) } else { (2.0, -1.0) };
        assert_eq!(output.to_vec::<C>().unwrap()[0].parts(), expected);
    }

    for options in [ReduceOptions::all(), ReduceOptions::new([0], false)] {
        let output = Tensor::from_slice(&[C::from_parts(-0.0, 0.0)])
            .unwrap()
            .product_dims(&options)
            .unwrap();
        let actual = output.to_vec::<C>().unwrap()[0].parts();

        assert_eq!(
            (actual.0.to_bits(), actual.1.to_bits()),
            ((-0.0_f64).to_bits(), 0.0_f64.to_bits())
        );

        for (value, expected) in [
            ((f64::INFINITY, 1.0), (f64::INFINITY, f64::NAN)),
            ((1.0, f64::NEG_INFINITY), (f64::NAN, f64::NEG_INFINITY)),
            ((f64::INFINITY, f64::NAN), (f64::NAN, f64::NAN)),
        ] {
            let output = Tensor::from_slice(&[C::from_parts(value.0, value.1)])
                .unwrap()
                .product_dims(&options)
                .unwrap();

            let actual = output.to_vec::<C>().unwrap()[0].parts();

            for (component, expected) in [(actual.0, expected.0), (actual.1, expected.1)] {
                if expected.is_nan() {
                    assert!(component.is_nan());
                } else {
                    assert_eq!(component, expected);
                }
            }
        }
    }

    let nan = Tensor::from_slice(&[C::from_parts(f64::NAN, 0.0), C::from_parts(2.0, 1.0)])
        .unwrap()
        .product()
        .unwrap()
        .to_vec::<C>()
        .unwrap()[0];

    assert!(nan.parts().0.is_nan() && nan.parts().1.is_nan());
}

#[test]
fn full_complex_product_with_two_zeros_has_literal_zero_gradient_for_infinite_seed() {
    check_full_zeros::<C64>();
    check_full_zeros::<C128>();
}

fn check_full_zeros<C: Complex>() {
    let input = Tensor::from_slice(&[C::ZERO, C::from_parts(2.0, 1.0), C::ZERO])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let seed = Tensor::from_slice(&[C::from_parts(f64::INFINITY, f64::NAN)])
        .unwrap()
        .reshape(&[])
        .unwrap();
    input
        .product()
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    for value in input.grad().unwrap().to_vec::<C>().unwrap() {
        assert_eq!(value.parts().0.to_bits(), 0);
        assert_eq!(value.parts().1.to_bits(), 0);
    }
}

#[test]
fn nonzero_nonfinite_singleton_uses_quotient_vjp_but_scalar_passes_the_seed() {
    check_nonfinite_singleton::<C64>();
    check_nonfinite_singleton::<C128>();
}

fn check_nonfinite_singleton<C: Complex>() {
    for (shape, options) in [
        (&[1][..], ReduceOptions::all()),
        (&[1][..], ReduceOptions::new([0], false)),
        (&[][..], ReduceOptions::all()),
    ] {
        let input = Tensor::from_iter([C::from_parts(f64::INFINITY, 1.0)], shape)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let output = input.product_dims(&options).unwrap();
        let (real, imaginary) = output.to_vec::<C>().unwrap()[0].parts();
        assert_eq!(real, f64::INFINITY);
        assert!(imaginary.is_nan());

        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_iter([C::from_parts(0.5, -0.75)], &[]).unwrap()),
                retain: false,
            })
            .unwrap();

        let actual = input.grad().unwrap().to_vec::<C>().unwrap()[0].parts();
        if shape.is_empty() {
            assert_eq!(actual, (0.5, -0.75));
        } else {
            assert!(actual.0.is_nan() && actual.1.is_nan());
        }
    }
}
