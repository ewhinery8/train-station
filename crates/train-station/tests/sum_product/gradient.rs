//! `sum`, `sum_dims` and `product` gradients: the seed broadcast over the reduced axes, the three
//! zero-count branches of the product, signed and nonfinite seeds, views, accumulation and seed refusal.
use train_station::{BackwardOptions, ErrorKind, Tensor};

use super::{
    assert_bits, backward, dyadic, factors, float_tensor, leaf, options, plan, runtimes, slots,
};

/// Bit equality, except that two NaNs agree and the two zeros agree.
fn assert_values(actual: &Tensor, shape: &[usize], expected: &[f32]) {
    assert_eq!(actual.shape(), shape);
    let actual = actual.to_vec::<f32>().unwrap();
    assert_eq!(actual.len(), expected.len());

    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got.is_nan() && want.is_nan()) || got == want,
            "element {index}: got {got}, expected {want}"
        );
    }
}

/// The seed of each input element's output slot.
fn broadcast(shape: &[usize], dims: &[isize], seed: &[f32]) -> Vec<f32> {
    let (_, reduced) = plan(shape, dims, false);
    slots(shape, &reduced)
        .0
        .into_iter()
        .map(|slot| seed[slot])
        .collect()
}

fn output_count(shape: &[usize], dims: &[isize]) -> usize {
    let (_, reduced) = plan(shape, dims, false);
    slots(shape, &reduced).1
}

/// `seed * product of the other elements of the slot`, in F64; a lane of two or more zeros is
/// `+0` whatever the seed, as ATen's whole-tensor `prod_backward` returns `zeros_like`.
fn expected_product_gradient(
    (values, shape): (&[f32], &[usize]),
    dims: &[isize],
    seed: &[f32],
) -> Vec<f32> {
    let (_, reduced) = plan(shape, dims, false);
    let (map, outputs) = slots(shape, &reduced);

    let mut zeros = vec![0usize; outputs];
    for (&slot, &value) in map.iter().zip(values) {
        zeros[slot] += usize::from(value == 0.0);
    }

    (0..values.len())
        .map(|index| {
            let slot = map[index];
            let others: f64 = map
                .iter()
                .zip(values)
                .enumerate()
                .filter(|&(other, (&owner, _))| owner == slot && other != index)
                .map(|(_, (_, &value))| f64::from(value))
                .product();

            if zeros[slot] >= 2 && dims.is_empty() {
                0.0
            } else {
                (f64::from(seed[slot]) * others) as f32
            }
        })
        .collect()
}

fn seeds(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| [1.5, -2.0, 0.25, -0.5, 3.0][index % 5])
        .collect()
}

#[test]
fn the_sum_seed_is_broadcast_over_every_reduced_axis_class() {
    let cases: [(&[usize], &[&[isize]]); 6] = [
        (&[], &[&[], &[0]]),
        (&[7], &[&[], &[0]]),
        (&[2, 3], &[&[], &[0], &[1], &[0, 1], &[-1]]),
        (&[2, 3, 4], &[&[0], &[1], &[2], &[0, 2], &[1, 2], &[]]),
        (&[4, 1, 3], &[&[1], &[0, 1], &[]]),
        (&[2, 1, 2, 1, 2, 1, 2, 1, 3], &[&[1, 4, 8], &[]]),
    ];

    for runtime in runtimes() {
        runtime.enter(|| {
            for (shape, axes) in cases {
                for &dims in axes {
                    for keepdim in [false, true] {
                        let count: usize = shape.iter().product();
                        let input = leaf(&dyadic(count), shape);
                        let output = input.sum_dims(&options(dims, keepdim)).unwrap();
                        let seed = seeds(output_count(shape, dims));
                        backward(&output, &seed);
                        assert_values(
                            &input.grad().unwrap(),
                            shape,
                            &broadcast(shape, dims, &seed),
                        );
                    }
                }
            }
        });
    }
}

#[test]
fn nonfinite_and_signed_zero_seeds_reach_every_element_of_the_sum_slot() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for seed in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0] {
                let input = leaf(&dyadic(6), &[2, 3]);
                backward(&input.sum().unwrap(), &[seed]);
                let grad = input.grad().unwrap().to_vec::<f32>().unwrap();
                assert!(
                    grad.iter()
                        .all(|&got| got.to_bits() == seed.to_bits()
                            || (got.is_nan() && seed.is_nan())),
                    "{seed}: {grad:?}"
                );
            }

            let input = leaf(&dyadic(6), &[2, 3]);
            backward(
                &input.sum_dims(&options(&[1], false)).unwrap(),
                &[f32::INFINITY, -0.0],
            );

            let grad = input.grad().unwrap().to_vec::<f32>().unwrap();
            assert_eq!(&grad[..3], &[f32::INFINITY; 3]);
            assert!(
                grad[3..]
                    .iter()
                    .all(|got| got.to_bits() == (-0.0f32).to_bits())
            );
        });
    }
}

#[test]
fn large_sum_full_and_axis_seeded_gradients_are_exact_across_worker_budgets() {
    const ELEMENTS: usize = 9_502_720;
    // Every partial sum is a multiple of 1/4 with magnitude below 2^22, hence exact.
    let values: Vec<f32> = (0..ELEMENTS)
        .map(|index| [1.0, -0.5, 0.25, -0.25][index % 4])
        .collect();
    assert_eq!(values.len() * size_of::<f32>(), 38_010_880);

    for runtime in runtimes() {
        runtime.enter(|| {
            // Many independent rows, then fewer output rows than the helper-enabled budget.
            for shape in [[145, 65_536], [2, ELEMENTS / 2]] {
                for full in [true, false] {
                    let input = leaf(&values, &shape);
                    runtime.clear_selected_paths();
                    let output = runtime.with_dispatch_trace(16, || {
                        let output = if full {
                            input.sum().unwrap()
                        } else {
                            input.sum_dims(&options(&[1], false)).unwrap()
                        };
                        let (out_shape, expected) = if full {
                            (vec![], vec![(ELEMENTS / 8) as f32])
                        } else {
                            (vec![shape[0]], vec![(shape[1] / 8) as f32; shape[0]])
                        };
                        assert_bits(&output, &out_shape, &expected);
                        output
                    });

                    let paths = runtime.selected_paths();
                    assert_eq!(paths.len(), 1);
                    assert!(paths[0].name.starts_with(if full {
                        "sum_cpu_"
                    } else {
                        "sum_dims_cpu_"
                    }));

                    let seed = if full { vec![-1.5] } else { seeds(shape[0]) };
                    backward(&output, &seed);
                    let gradient = input.grad().unwrap();
                    assert_eq!(gradient.shape(), shape);
                    drop(output);
                    drop(input);
                    let actual = gradient.to_vec::<f32>().unwrap();
                    assert_eq!(actual.len(), ELEMENTS);

                    for (index, actual) in actual.into_iter().enumerate() {
                        let expected = seed[if full { 0 } else { index / shape[1] }];
                        assert_eq!(actual.to_bits(), expected.to_bits(), "element {index}");
                    }
                }
            }
        });
    }
}

#[test]
fn an_empty_reduced_domain_gives_an_empty_or_zero_filled_gradient() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let input = leaf(&[], &[0, 3]);
            backward(&input.sum().unwrap(), &[2.0]);
            assert_values(&input.grad().unwrap(), &[0, 3], &[]);

            let input = leaf(&[], &[0, 3]);
            backward(
                &input.product_dims(&options(&[0], false)).unwrap(),
                &[1.0, 2.0, 3.0],
            );
            assert_values(&input.grad().unwrap(), &[0, 3], &[]);

            let input = leaf(&[], &[3, 0]);
            backward(&input.sum_dims(&options(&[0], false)).unwrap(), &[]);
            assert_values(&input.grad().unwrap(), &[3, 0], &[]);
        });
    }
}

#[test]
fn the_product_gradient_is_the_product_of_the_others_for_zero_one_or_many_zeros() {
    let cases: [(&[usize], &[isize]); 6] = [
        (&[5], &[]),
        (&[2, 3], &[]),
        (&[2, 3], &[0]),
        (&[2, 3], &[1]),
        (&[2, 3, 4], &[0, 2]),
        (&[3, 17], &[1]),
    ];

    for runtime in runtimes() {
        runtime.enter(|| {
            for (shape, dims) in cases {
                let count: usize = shape.iter().product();
                for zeros in [
                    vec![],
                    vec![1],
                    vec![0, count - 1],
                    vec![0, 2 % count, count - 1],
                ] {
                    let mut values = factors(count);
                    for &zero in &zeros {
                        values[zero] = 0.0;
                    }

                    let input = leaf(&values, shape);
                    let output = input.product_dims(&options(dims, false)).unwrap();
                    let seed = seeds(output_count(shape, dims));
                    backward(&output, &seed);

                    assert_values(
                        &input.grad().unwrap(),
                        shape,
                        &expected_product_gradient((&values, shape), dims, &seed),
                    );
                }
            }
        });
    }
}

/// One native probe row: input, shape, axes, seed, native input gradient.
type Row = (
    &'static [f32],
    &'static [usize],
    &'static [isize],
    f32,
    &'static [f32],
);

/// Input gradients of `product` with options `dims` from `values` under `seed`, read from the
/// LibTorch 2.14 probe `r03-03d01-probe.cpp` (committed beside its output).
#[test]
fn product_gradient_at_zeros_with_signed_and_nonfinite_seeds_matches_the_native_probe() {
    const NAN: f32 = f32::NAN;
    const INF: f32 = f32::INFINITY;

    // (input, shape, dims, seed, native gradient); the `-0` entries are the sign of seed * 0.
    #[rustfmt::skip]
    let rows: [Row; 14] = [
        (&[0.0, 2.0, 4.0, 0.5], &[4], &[], -1.5, &[-6.0, -0.0, -0.0, -0.0]),
        (&[0.0, 2.0, 4.0, 0.5], &[4], &[], INF, &[INF, NAN, NAN, NAN]),
        (&[0.0, 2.0, 4.0, 0.5], &[4], &[], NAN, &[NAN; 4]),
        (&[0.0, 2.0, 4.0, 0.5], &[2, 2], &[1], INF, &[INF, NAN, INF, INF]),
        (&[0.0, 2.0, 4.0, 0.5], &[2, 2], &[1], -1.5, &[-3.0, -0.0, -0.75, -6.0]),
        (&[0.0, 0.0, 2.0, 4.0], &[4], &[], 1.5, &[0.0; 4]),
        (&[0.0, 0.0, 2.0, 4.0], &[4], &[], INF, &[0.0; 4]),
        (&[0.0, 0.0, 2.0, 4.0], &[4], &[], NAN, &[0.0; 4]),
        (&[0.0, 0.0, 2.0, 4.0], &[2, 2], &[1], 1.5, &[0.0, 0.0, 6.0, 3.0]),
        (&[0.0, 0.0, 2.0, 4.0], &[2, 2], &[1], -1.5, &[-0.0, -0.0, -6.0, -3.0]),
        (&[0.0, 0.0, 2.0, 4.0], &[2, 2], &[1], INF, &[NAN, NAN, INF, INF]),
        (&[0.0, 0.0, 2.0, 4.0], &[2, 2], &[1], NAN, &[NAN; 4]),
        (&[1.0, 2.0, 4.0, 0.5], &[4], &[], NAN, &[NAN; 4]),
        (&[1.0, 2.0, 4.0, 0.5], &[2, 2], &[1], INF, &[INF; 4]),
    ];

    for runtime in runtimes() {
        runtime.enter(|| {
            for (values, shape, dims, seed, expected) in rows {
                let input = leaf(values, shape);
                let output = input.product_dims(&options(dims, false)).unwrap();
                let seeds = vec![seed; output.shape().iter().product()];
                backward(&output, &seeds);
                assert_bits(&input.grad().unwrap(), shape, expected);
            }
        });
    }
}

#[test]
fn a_nonfinite_element_beside_a_zero_reaches_every_lane() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // Exclusive products of [0, inf, 2]: lane 0 holds inf * 2, the others hold 0 * inf or 0.
            let input = leaf(&[0.0, f32::INFINITY, 2.0], &[3]);
            backward(&input.product().unwrap(), &[1.0]);
            assert_bits(
                &input.grad().unwrap(),
                &[3],
                &[f32::INFINITY, 0.0, f32::NAN],
            );
        });
    }
}

#[test]
fn a_strided_or_expanded_tracked_input_receives_its_gradient_at_the_stored_leaf() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let stored = factors(12);
            let input = leaf(&stored, &[3, 4]);
            let view = input.transpose(0, 1).unwrap();
            backward(
                &view.product_dims(&options(&[1], false)).unwrap(),
                &[1.0, 2.0, 3.0, 4.0],
            );

            // View row r is stored column r; the gradient is seed r + 1 times the other two.
            let expected: Vec<f32> = (0..12)
                .map(|flat| {
                    let (row, column) = (flat / 4, flat % 4);
                    let others: f32 = (0..3)
                        .filter(|&other| other != row)
                        .map(|other| stored[other * 4 + column])
                        .product();
                    (column + 1) as f32 * others
                })
                .collect();
            assert_values(&input.grad().unwrap(), &[3, 4], &expected);

            // Expanded: four equal rows add their cotangents back to the stored [1, 3] leaf.
            let input = leaf(&[1.0, -2.0, 0.5], &[1, 3]);
            let expanded = input.expand(&[4, 3]).unwrap();
            backward(
                &expanded.sum_dims(&options(&[0], false)).unwrap(),
                &[0.5, -1.0, 2.0],
            );
            assert_values(&input.grad().unwrap(), &[1, 3], &[2.0, -4.0, 8.0]);
        });
    }
}

#[test]
fn an_untracked_input_has_no_graph_and_a_second_use_accumulates() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let plain = float_tensor(&dyadic(6), &[2, 3]);
            assert!(
                plain
                    .sum_dims(&options(&[0], false))
                    .unwrap()
                    .backward()
                    .is_err()
            );
            assert!(
                plain
                    .product_dims(&options(&[0], false))
                    .unwrap()
                    .backward()
                    .is_err()
            );

            let input = leaf(&factors(6), &[2, 3]);
            let first = input.sum_dims(&options(&[1], false)).unwrap();
            let second = input.product_dims(&options(&[0], false)).unwrap();
            backward(&first, &[3.0, 6.0]);
            backward(&second, &[1.0, 2.0, 3.0]);

            let stored = factors(6);
            let seed_rows = [3.0f32, 6.0];
            let seed_columns = [1.0f32, 2.0, 3.0];
            let expected: Vec<f32> = (0..6)
                .map(|flat| {
                    let (row, column) = (flat / 3, flat % 3);
                    seed_rows[row] + seed_columns[column] * stored[(1 - row) * 3 + column]
                })
                .collect();
            assert_values(&input.grad().unwrap(), &[2, 3], &expected);
        });
    }
}

#[test]
fn a_refused_seed_publishes_no_gradient_and_the_graph_can_be_retried() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for product in [false, true] {
                let input = leaf(&factors(6), &[2, 3]);
                let output = if product {
                    input.product_dims(&options(&[1], false)).unwrap()
                } else {
                    input.sum_dims(&options(&[1], false)).unwrap()
                };

                let refused = output.backward_with(
                    BackwardOptions::new()
                        .with_seed(float_tensor(&[1.0, 1.0, 1.0], &[3]))
                        .with_retain(false),
                );

                assert_eq!(refused.unwrap_err().kind(), ErrorKind::Shape);
                assert!(input.grad().is_none());

                backward(&output, &[3.0, 6.0]);
                assert!(input.grad().is_some());
            }
        });
    }
}
