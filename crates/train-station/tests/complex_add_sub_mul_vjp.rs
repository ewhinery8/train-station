//! The gradient rules of C64 and C128 `add`, `sub` and `mul` (see
//! `complex_add_sub_mul.rs` for the dtype and in-place rules). The gradient of a product is the
//! seed times the conjugate of the other operand, in each operand's own dtype (a real operand
//! takes the real part); `add` passes the seed on and `sub` negates it for the second operand;
//! a gradient request names exactly the slots that need one.
#![allow(clippy::min_ident_chars)]
mod complex_support;

use train_station::{
    BackwardOptions, C64_DTYPE, C128_DTYPE, Dtype, F64_DTYPE, GradientOptions, Tensor, TensorError,
};

use complex_support::{Pair, TARGETS, Update, complex, pairs};

#[test]
fn complex_add_sub_vjp_accept_transposed_and_expanded_cotangents() -> Result<(), TensorError> {
    let values = [
        (1.0, -2.0),
        (3.0, -4.0),
        (5.0, -6.0),
        (7.0, -8.0),
        (9.0, -10.0),
        (11.0, -12.0),
    ];

    for dtype in TARGETS {
        for update in [Update::Add, Update::Sub] {
            let sign = if matches!(update, Update::Sub) {
                -1.0
            } else {
                1.0
            };

            for layout in 0..3 {
                let origin = if layout == 2 {
                    complex(&[(2.0, -3.0)], &[], dtype)
                } else {
                    complex(&values, &[3, 2], dtype)
                }
                .requires_grad(true)?;
                let cotangent = match layout {
                    0 => origin.transpose(0, 1)?,
                    1 => origin.permute(&[1, 0])?,
                    _ => origin.expand(&[2, 3])?,
                };

                assert!(!cotangent.layout().is_contiguous());
                let left_expected = if layout == 2 {
                    vec![(2.0, -3.0); 6]
                } else {
                    vec![
                        values[0], values[2], values[4], values[1], values[3], values[5],
                    ]
                };

                let right_expected = (0..3)
                    .map(|column| {
                        let first = left_expected[column];
                        let second = left_expected[column + 3];
                        (sign * (first.0 + second.0), sign * (first.1 + second.1))
                    })
                    .collect();
                let expected = [left_expected, right_expected];

                for transpose_output in [false, true] {
                    let left = complex(&[(1.0, 2.0); 6], &[2, 3], dtype).requires_grad(true)?;
                    let right = complex(&[(3.0, -1.0); 3], &[3], dtype).requires_grad(true)?;
                    let output = update.out_of_place(&left, &right)?;
                    let (output, seed) = if transpose_output {
                        (output.transpose(0, 1)?, cotangent.transpose(0, 1)?)
                    } else {
                        (output, cotangent.clone())
                    };

                    output.backward_with(
                        BackwardOptions::new()
                            .with_seed(seed.clone())
                            .with_retain(true),
                    )?;

                    assert_complex_unbroadcast(&[left.grad(), right.grad()], &expected, dtype);

                    for create_graph in [false, true] {
                        let gradients = Tensor::gradients(
                            &[&output],
                            &[&left, &right],
                            GradientOptions::new()
                                .with_seeds(vec![seed.clone()])
                                .with_create_graph(create_graph),
                        )?;
                        assert_complex_unbroadcast(&gradients, &expected, dtype);
                        if create_graph {
                            assert_unbroadcast_second_order(
                                gradients[1].as_ref().unwrap(),
                                &origin,
                                sign,
                            )?;
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

fn assert_complex_unbroadcast(
    gradients: &[Option<Tensor>],
    expected: &[Vec<Pair>; 2],
    dtype: &Dtype,
) {
    for ((gradient, expected), shape) in gradients.iter().zip(expected).zip([&[2, 3][..], &[3]]) {
        let gradient = gradient.as_ref().unwrap();
        assert_eq!(gradient.shape(), shape);
        assert_eq!(gradient.dtype().identity(), dtype.identity());
        assert_eq!(pairs(gradient), *expected);
    }
}

fn assert_unbroadcast_second_order(
    first: &Tensor,
    origin: &Tensor,
    sign: f64,
) -> Result<(), TensorError> {
    let probe = [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)];
    let second = Tensor::gradients(
        &[first],
        &[origin],
        GradientOptions::new()
            .with_seeds(vec![complex(&probe, &[3], origin.dtype())])
            .with_create_graph(false),
    )?;
    let second = second[0].as_ref().expect("seed gradient remains connected");

    assert_eq!(second.shape(), origin.shape());
    assert_eq!(second.dtype().identity(), origin.dtype().identity());

    let expected = if origin.rank() == 0 {
        vec![(sign * 18.0, sign * 24.0)]
    } else {
        probe
            .into_iter()
            .flat_map(|(real, imaginary)| [(sign * real, sign * imaginary); 2])
            .collect()
    };
    assert_eq!(pairs(second), expected);

    Ok(())
}

/// Each worker budget must publish the same seeded product gradients at exceptional boundaries.
#[test]
fn complex_mul_seeded_vjp_is_bitwise_invariant_across_worker_budgets() {
    use train_station::runtime::CpuExecutionOptions;
    use train_station::{BuiltinCpuProvider, Runtime};

    for dtype in TARGETS {
        let (max, minimum) = if dtype.identity() == C64_DTYPE.identity() {
            (f64::from(f32::MAX), f64::from(f32::MIN_POSITIVE))
        } else {
            (f64::MAX, f64::MIN_POSITIVE)
        };
        let values = [(max, max), (max, -max), (-minimum, -minimum), (-0.0, 0.0)];
        let factors = [(max, max), (2.0, 2.0), (minimum, minimum), (0.0, -0.0)];
        let seeds = [(0.5, -0.75), (-0.25, 1.5), (0.0, -0.0), (-0.0, 0.0)];

        for count in [1, 6, 17, 131_077] {
            let mut baseline = None;
            for workers in [1, 4] {
                let runtime = Runtime::builder()
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                    .dispatch_trace_limit(8)
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap();
                // A three-core host (a macOS ARM64 runner) grants no team of four.
                let granted = runtime
                    .cpu_executor()
                    .client_worker_limit(runtime.cpu_client());

                runtime.enter(|| {
                    let input = |pattern: &[(f64, f64)]| {
                        let values: Vec<_> = (0..count)
                            .map(|index| pattern[index % pattern.len()])
                            .collect();
                        complex(&values, &[count], dtype)
                    };

                    let left = input(&values).requires_grad(true).unwrap();
                    let right = input(&factors).requires_grad(true).unwrap();
                    left.mul(&right)
                        .unwrap()
                        .backward_with(
                            BackwardOptions::new()
                                .with_seed(input(&seeds))
                                .with_retain(false),
                        )
                        .unwrap();

                    let bits = |tensor: &Tensor| {
                        pairs(tensor)
                            .into_iter()
                            .flat_map(|(real, imaginary)| [real.to_bits(), imaginary.to_bits()])
                            .collect::<Vec<_>>()
                    };

                    let actual = (bits(&left.grad().unwrap()), bits(&right.grad().unwrap()));
                    if let Some(expected) = &baseline {
                        assert_eq!(&actual, expected, "{}/{count}/{workers}", dtype.name());
                    } else {
                        baseline = Some(actual);
                    }

                    let paths = runtime.selected_paths();
                    assert!(paths.iter().any(|path| path.name == "complex_adjoint_cpu"));
                    if workers == 1 || !cfg!(feature = "parallel") {
                        assert!(paths.iter().all(|path| path.workers() == 1));
                    }
                    if count == 131_077
                        && workers == 4
                        && granted >= 4
                        && cfg!(feature = "parallel")
                    {
                        assert!(
                            paths
                                .iter()
                                .any(|path| path.name == "complex_adjoint_cpu"
                                    && path.workers() == 4)
                        );
                    }
                });
            }
        }
    }
}

/// The gradient of `first op second` under a seed with both components nonzero and different,
/// over a broadcast pair: `add` passes the seed on, `sub` negates it for the second operand,
/// `mul` gives the other operand's conjugate times the seed (the real and imaginary parts do not
/// mix as they would without the conjugate). A gradient request names exactly the slots that
/// need one.
#[test]
fn the_vjp_is_the_seed_times_the_conjugate_for_both_component_seeds() -> Result<(), TensorError> {
    let first_values = [
        (1.0, 2.0),
        (-0.5, 1.5),
        (3.0, -1.0),
        (0.0, 4.0),
        (2.0, 0.0),
        (-1.0, -1.0),
    ];
    let second_values = [(0.5, -1.0), (2.0, 1.0), (-1.5, 0.25)];
    let seed_values = [
        (1.0, 0.0),
        (0.0, 1.0),
        (0.5, -2.0),
        (-1.5, 3.0),
        (2.0, 2.0),
        (-0.25, 0.5),
    ];
    let conjugate = |(re, im): Pair| (re, -im);

    for dtype in TARGETS {
        for update in Update::ALL {
            for (track_first, track_second) in [(true, true), (true, false), (false, true)] {
                let first = complex(&first_values, &[2, 3], dtype).requires_grad(track_first)?;
                let second = complex(&second_values, &[3], dtype).requires_grad(track_second)?;
                update.out_of_place(&first, &second)?.backward_with(
                    BackwardOptions::new().with_seed(complex(&seed_values, &[2, 3], dtype)),
                )?;

                let (mut left, mut right) = (vec![(0.0, 0.0); 6], vec![(0.0, 0.0); 3]);
                for index in 0..6 {
                    let (seed, a, b) = (
                        seed_values[index],
                        first_values[index],
                        second_values[index % 3],
                    );
                    let (grad_a, grad_b) = match update {
                        Update::Add => (seed, seed),
                        Update::Sub => (seed, (-seed.0, -seed.1)),
                        Update::Mul => (
                            Update::Mul.expected(seed, conjugate(b)),
                            Update::Mul.expected(seed, conjugate(a)),
                        ),
                    };
                    left[index] = grad_a;
                    right[index % 3].0 += grad_b.0;
                    right[index % 3].1 += grad_b.1;
                }

                let label = format!("{update:?}/{}/{track_first}{track_second}", dtype.name());
                match (track_first, first.grad()) {
                    (true, Some(grad)) => {
                        assert_eq!(grad.dtype().identity(), dtype.identity(), "{label}");
                        assert_eq!(pairs(&grad), left, "{label}");
                    }
                    (false, None) => {}
                    other => panic!("{label}: first gradient state {:?}", other.1.is_some()),
                }
                match (track_second, second.grad()) {
                    (true, Some(grad)) => {
                        assert_eq!(grad.shape(), [3], "{label}");
                        assert_eq!(pairs(&grad), right, "{label}");
                    }
                    (false, None) => {}
                    other => panic!("{label}: second gradient state {:?}", other.1.is_some()),
                }
            }
        }
    }
    Ok(())
}

/// One leaf on both sides accumulates both partials: `z + z` gives `2s`, `z - z` gives zero and
/// `z * z` gives `2 s conj(z)`.
#[test]
fn one_leaf_on_both_sides_accumulates_both_conjugated_partials() -> Result<(), TensorError> {
    let values = [(1.5, -2.0), (-1.0, 0.5), (0.0, 3.0)];
    let seeds = [(1.0, 2.0), (-2.0, 0.5), (0.5, -4.0)];
    for dtype in TARGETS {
        for update in Update::ALL {
            let leaf = complex(&values, &[3], dtype).requires_grad(true)?;
            update
                .out_of_place(&leaf, &leaf)?
                .backward_with(BackwardOptions::new().with_seed(complex(&seeds, &[3], dtype)))?;

            let wanted: Vec<Pair> = values
                .iter()
                .zip(seeds)
                .map(|(&(re, im), seed)| match update {
                    Update::Add => (2.0 * seed.0, 2.0 * seed.1),
                    Update::Sub => (0.0, 0.0),
                    Update::Mul => {
                        let product = Update::Mul.expected(seed, (re, -im));
                        (2.0 * product.0, 2.0 * product.1)
                    }
                })
                .collect();
            assert_eq!(
                pairs(&leaf.grad().expect("leaf gradient")),
                wanted,
                "{update:?}/{}",
                dtype.name()
            );
        }
    }
    Ok(())
}

/// A real operand of a complex product takes the real part of the complex gradient in its own
/// dtype, the complex operand keeps its dtype (probe: F64 beside C64 gives a C128 result, a
/// Double gradient `[-5.25, 7.5]` and a ComplexFloat gradient), and a widening in-place update
/// returns each source its gradient in its own dtype.
#[test]
fn a_real_operand_takes_the_real_part_and_widening_updates_keep_each_gradient_dtype()
-> Result<(), TensorError> {
    let real = Tensor::from_slice(&[2.0_f64, -3.0])?.requires_grad(true)?;
    let other = complex(&[(1.5, -2.0), (0.5, 4.0)], &[2], &C64_DTYPE).requires_grad(true)?;
    let product = real.mul(&other)?;
    assert_eq!(product.dtype().identity(), C128_DTYPE.identity());
    product.backward_with(BackwardOptions::new().with_seed(complex(
        &[(0.5, 3.0), (-1.0, 2.0)],
        &[2],
        &C128_DTYPE,
    )))?;

    let real_grad = real.grad().expect("real gradient");
    assert_eq!(real_grad.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(real_grad.to_vec::<f64>()?, [-5.25, 7.5]);
    let other_grad = other.grad().expect("complex gradient");
    assert_eq!(other_grad.dtype().identity(), C64_DTYPE.identity());
    assert_eq!(pairs(&other_grad), [(1.0, 6.0), (3.0, -6.0)]);

    let base = complex(&[(1.0, 0.0); 2], &[2], &C64_DTYPE).requires_grad(true)?;
    let source = complex(&[(0.5, 0.25), (0.125, -0.5)], &[2], &C128_DTYPE).requires_grad(true)?;
    let mut work = base.mul(&complex(&[(1.0, 0.0)], &[], &C64_DTYPE))?;
    work.add_(&source)?;
    assert_eq!(work.dtype().identity(), C64_DTYPE.identity());

    work.backward_with(BackwardOptions::new().with_seed(complex(
        &[(1.0, -1.0), (2.0, 0.5)],
        &[2],
        &C64_DTYPE,
    )))?;

    assert_eq!(pairs(&work), [(1.5, 0.25), (1.125, -0.5)]);
    let source_grad = source.grad().expect("source gradient");
    assert_eq!(source_grad.dtype().identity(), C128_DTYPE.identity());
    assert_eq!(pairs(&source_grad), [(1.0, -1.0), (2.0, 0.5)]);
    let base_grad = base.grad().expect("base gradient");
    assert_eq!(base_grad.dtype().identity(), C64_DTYPE.identity());
    assert_eq!(pairs(&base_grad), [(1.0, -1.0), (2.0, 0.5)]);
    Ok(())
}

/// Sub skips real alpha=1: invariant sign-negation preserves nonfinite seeds and zero signs.
#[test]
fn complex_sub_vjp_preserves_special_seeds_demand_and_higher_order() {
    let seeds = [
        (0.0, -0.0),
        (f64::INFINITY, -1.0),
        (1.0, f64::NAN),
        (-0.0, 0.0),
    ];
    let same = |actual: Pair, expected: Pair| {
        for (actual, expected) in [(actual.0, expected.0), (actual.1, expected.1)] {
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    };

    for dtype in TARGETS {
        for track_left in [false, true] {
            let left = complex(&[(1.0, 2.0); 4], &[4], dtype)
                .requires_grad(track_left)
                .unwrap();
            let right = complex(&[(3.0, -1.0); 4], &[4], dtype)
                .requires_grad(true)
                .unwrap();
            let seed = complex(&seeds, &[4], dtype);
            let output = &left - &right;

            output
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(seed.clone())
                        .with_retain(true),
                )
                .unwrap();

            let expected: Vec<_> = seeds
                .iter()
                .map(|&(real, imaginary)| (-real, -imaginary))
                .collect();

            for (actual, expected) in pairs(&right.grad().unwrap()).into_iter().zip(&expected) {
                same(actual, *expected);
            }
            assert_eq!(left.grad().is_some(), track_left);

            for create_graph in [false, true] {
                let gradients = Tensor::gradients(
                    &[&output],
                    &[&right],
                    GradientOptions::new()
                        .with_seeds(vec![seed.clone()])
                        .with_create_graph(create_graph),
                )
                .unwrap();
                for (actual, expected) in pairs(gradients[0].as_ref().unwrap())
                    .into_iter()
                    .zip(&expected)
                {
                    same(actual, *expected);
                }
            }
        }

        let left = complex(&[(1.0, 2.0); 4], &[4], dtype);
        let right = complex(&[(3.0, -1.0); 4], &[4], dtype)
            .requires_grad(true)
            .unwrap();
        let output = left.sub(&right).unwrap();
        let seed = complex(&[(0.5, -0.75); 4], &[4], dtype)
            .requires_grad(true)
            .unwrap();

        let gradient = Tensor::gradients(
            &[&output],
            &[&right],
            GradientOptions::new()
                .with_seeds(vec![seed.clone()])
                .with_create_graph(true),
        )
        .unwrap()
        .remove(0)
        .unwrap();

        let second = Tensor::gradients(
            &[&gradient],
            &[&seed],
            GradientOptions::new()
                .with_seeds(vec![complex(&[(1.0, 2.0); 4], &[4], dtype)])
                .with_create_graph(false),
        )
        .unwrap();

        assert_eq!(pairs(second[0].as_ref().unwrap()), vec![(-1.0, -2.0); 4]);
    }
}
