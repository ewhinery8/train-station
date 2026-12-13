//! Independent real-coordinate directional and requested-gradient checks.
#![allow(clippy::min_ident_chars)]
use crate::{BackwardOptions, C64, C128, Tensor};

pub(in super::super) fn tensor(values: &[(f64, f64)], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().map(|&(re, im)| C128::new(re, im)), shape).unwrap()
}

fn objective(values: &[C128], seeds: &[C128]) -> f64 {
    values
        .iter()
        .zip(seeds)
        .map(|(value, seed)| value.re * seed.re + value.im * seed.im)
        .sum()
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 2e-7 * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

#[test]
fn mul_vjp_matches_independent_real_imaginary_directions_and_broadcast() {
    let values = [
        (0.3, -0.7),
        (-1.2, 0.8),
        (0.9, 0.4),
        (1.1, -0.2),
        (-0.6, -0.3),
        (0.8, 1.3),
    ];
    let factors = [(0.8, -1.1), (-0.3, 0.7), (1.2, 0.4)];
    let seeds = [
        (0.2, -0.4),
        (-0.9, 0.6),
        (1.3, 0.7),
        (-0.3, -0.8),
        (0.5, 1.1),
        (-0.7, 0.2),
    ];

    let left = tensor(&values, &[2, 3]).requires_grad(true).unwrap();
    let right = tensor(&factors, &[3]).requires_grad(true).unwrap();

    left.mul(&right)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(tensor(&seeds, &[2, 3])),
            retain: false,
        })
        .unwrap();

    let left_grad = left.grad().unwrap().to_vec::<C128>().unwrap();
    let right_grad = right.grad().unwrap().to_vec::<C128>().unwrap();

    // Analytic real coordinate derivatives, written independently of the complex operators.
    for i in 0..6 {
        let ((br, bi), (sr, si)) = (factors[i % 3], seeds[i]);
        assert_close(left_grad[i].re, sr * br + si * bi);
        assert_close(left_grad[i].im, -sr * bi + si * br);
    }

    for (j, gradient) in right_grad.iter().enumerate() {
        let (mut re, mut im) = (0.0, 0.0);
        for i in [j, j + 3] {
            re += seeds[i].0 * values[i].0 + seeds[i].1 * values[i].1;
            im += -seeds[i].0 * values[i].1 + seeds[i].1 * values[i].0;
        }
        assert_close(gradient.re, re);
        assert_close(gradient.im, im);
    }
}

#[test]
fn matmul_vjp_directional_batched_broadcast_and_vector_projections() {
    for (left_shape, right_shape) in [
        (vec![2, 2, 3], vec![1, 3, 2]),
        (vec![3], vec![2, 3, 2]),
        (vec![2, 2, 3], vec![3]),
        (vec![3], vec![3]),
    ] {
        let count = |shape: &[usize]| shape.iter().product::<usize>();
        let left_values: Vec<_> = (0..count(&left_shape))
            .map(|i| (0.17 * i as f64 - 0.4, 0.31 - 0.09 * i as f64))
            .collect();
        let right_values: Vec<_> = (0..count(&right_shape))
            .map(|i| (-0.11 * i as f64 + 0.7, 0.13 * i as f64 - 0.2))
            .collect();

        let left = tensor(&left_values, &left_shape)
            .requires_grad(true)
            .unwrap();
        let right = tensor(&right_values, &right_shape)
            .requires_grad(true)
            .unwrap();
        let result = left.matmul(&right).unwrap();

        let seeds: Vec<_> = (0..result.numel())
            .map(|i| C128::new(0.2 + i as f64 * 0.03, -0.4 + i as f64 * 0.07))
            .collect();

        result
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_iter(seeds.iter().copied(), result.shape()).unwrap()),
                retain: false,
            })
            .unwrap();

        for side in 0..2 {
            let (values, shape, gradient) = if side == 0 {
                (&left_values, &left_shape, left.grad().unwrap())
            } else {
                (&right_values, &right_shape, right.grad().unwrap())
            };

            let gradients = gradient.to_vec::<C128>().unwrap();
            for component in 0..2 {
                for lane in 0..values.len() {
                    let epsilon = 1e-5;
                    let mut plus = values.clone();
                    let mut minus = values.clone();

                    if component == 0 {
                        plus[lane].0 += epsilon;
                        minus[lane].0 -= epsilon;
                    } else {
                        plus[lane].1 += epsilon;
                        minus[lane].1 -= epsilon;
                    }

                    let eval = |v: &[(f64, f64)]| {
                        let input = tensor(v, shape);
                        let output = if side == 0 {
                            input.matmul(&tensor(&right_values, &right_shape))
                        } else {
                            tensor(&left_values, &left_shape).matmul(&input)
                        }
                        .unwrap();
                        objective(&output.to_vec::<C128>().unwrap(), &seeds)
                    };

                    let difference = (eval(&plus) - eval(&minus)) / (2.0 * epsilon);
                    assert_close(
                        if component == 0 {
                            gradients[lane].re
                        } else {
                            gradients[lane].im
                        },
                        difference,
                    );
                }
            }
        }
    }
}

#[test]
fn complex_seed_strides_requested_inputs_repeated_edges_and_mixed_casts() {
    let left = tensor(
        &[(0.5, -0.25), (1.0, 0.75), (-0.5, 0.25), (0.25, -1.0)],
        &[2, 2],
    )
    .requires_grad(true)
    .unwrap();
    let factor = tensor(&[(2.0, 1.0)], &[]);
    let seed = tensor(
        &[(0.5, 0.25), (-0.25, 0.75), (1.0, -0.5), (-0.75, -0.25)],
        &[2, 2],
    )
    .transpose(0, 1)
    .unwrap();
    let seed_values = seed.to_vec::<C128>().unwrap();

    left.mul(&factor)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();
    let gradients = left.grad().unwrap().to_vec::<C128>().unwrap();

    for (gradient, seed) in gradients.iter().zip(&seed_values) {
        assert_close(gradient.re, 2.0 * seed.re + seed.im);
        assert_close(gradient.im, -seed.re + 2.0 * seed.im);
    }

    let real = Tensor::scalar(2.0f64).unwrap().requires_grad(true).unwrap();
    let complex = Tensor::scalar(C128::new(3.0, 4.0))
        .unwrap()
        .requires_grad(true)
        .unwrap();

    real.mul(&complex)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(C128::new(0.5, -0.25)).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(real.grad().unwrap().to_vec::<f64>().unwrap(), vec![0.5]);
    assert_eq!(
        complex.grad().unwrap().to_vec::<C128>().unwrap(),
        vec![C128::new(1.0, -0.5)]
    );

    let repeated = Tensor::scalar(C64::new(2.0, -3.0))
        .unwrap()
        .requires_grad(true)
        .unwrap();

    repeated
        .mul(&repeated)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(C64::new(1.0, 0.0)).unwrap()),
            retain: true,
        })
        .unwrap();

    assert_eq!(
        repeated.grad().unwrap().to_vec::<C64>().unwrap(),
        vec![C64::new(4.0, 6.0)]
    );

    repeated
        .mul(&repeated)
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(C64::new(1.0, 0.0)).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(
        repeated.grad().unwrap().to_vec::<C64>().unwrap(),
        vec![C64::new(8.0, 12.0)]
    );
}

#[test]
fn vector_matmul_vjps_preserve_direct_product_zero_signs() {
    macro_rules! check_complex_gradient {
        ($complex:ty) => {{
            for shape in [vec![3], vec![2, 2, 3]] {
                let count = shape.iter().product();
                let left = Tensor::from_iter(
                    (0..count).map(|i| {
                        if i % 3 == 2 {
                            <$complex>::new(0.0, 0.0)
                        } else {
                            <$complex>::new(-0.25, -0.5)
                        }
                    }),
                    &shape,
                )
                .unwrap();

                let right = Tensor::from_slice(&[
                    <$complex>::new(-0.5, -0.25),
                    <$complex>::new(-0.25, -0.125),
                    <$complex>::new(0.0, 0.0),
                ])
                .unwrap();

                let left = left.requires_grad(true).unwrap();
                let right = right.requires_grad(true).unwrap();
                let output = left.matmul(&right).unwrap();

                let seed = Tensor::from_iter(
                    std::iter::repeat_n(<$complex>::new(0.5, -0.75), output.numel()),
                    output.shape(),
                )
                .unwrap();

                output
                    .backward_with(BackwardOptions {
                        seed: Some(seed),
                        retain: false,
                    })
                    .unwrap();

                for value in left
                    .grad()
                    .unwrap()
                    .to_vec::<$complex>()
                    .unwrap()
                    .iter()
                    .skip(2)
                    .step_by(3)
                {
                    assert_eq!(
                        value.re.to_bits(),
                        0,
                        "{}: left real zero",
                        stringify!($complex)
                    );
                    assert_eq!(
                        value.im,
                        0.0,
                        "{}: left imaginary zero",
                        stringify!($complex)
                    );
                    assert!(
                        value.im.is_sign_negative(),
                        "{}: left imaginary sign",
                        stringify!($complex)
                    );
                }

                if shape.len() == 1 {
                    let value = right.grad().unwrap().to_vec::<$complex>().unwrap()[2];
                    assert_eq!(
                        value.re.to_bits(),
                        0,
                        "{}: right real zero",
                        stringify!($complex)
                    );
                    assert_eq!(
                        value.im,
                        0.0,
                        "{}: right imaginary zero",
                        stringify!($complex)
                    );
                    assert!(
                        value.im.is_sign_negative(),
                        "{}: right imaginary sign",
                        stringify!($complex)
                    );
                }
            }
        }};
    }

    check_complex_gradient!(crate::C64);
    check_complex_gradient!(crate::C128);
}
