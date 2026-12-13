//! Gradient requests, zero divisors and one leaf on both sides of `div`.

use train_station::{BackwardOptions, SliceRange, TensorError};

use crate::common::{HALVES, f32_values, half, largest, words};

/// The gradient of `first / second` under a signed, nonuniform half seed and under a saturating
/// seed, over a broadcast operand pair with dyadic values (every partial sum is exact), in each
/// operand's dtype, and only for the operands that asked: the other has no gradient.
#[test]
fn a_gradient_request_names_the_operands_that_need_one() -> Result<(), TensorError> {
    for dtype in HALVES {
        let first_values = [1.0_f32, 2.0, -4.0, 0.5, -0.25, 8.0];
        let second_values = [0.5_f32, -2.0, 4.0];
        let seeds = [
            [1.5_f32, -2.0, 0.5, -0.25, 3.0, -1.0],
            // `seed / 0.5` and `seed / 4` fit; the scaled seeds saturate the first-operand gradient.
            [
                largest(dtype),
                -largest(dtype),
                1.0,
                largest(dtype),
                0.5,
                -largest(dtype),
            ],
        ];

        for seed_values in seeds {
            let seed = half(&seed_values, &[2, 3], dtype);
            for (track_first, track_second) in [(true, true), (true, false), (false, true)] {
                let first = half(&first_values, &[2, 3], dtype).requires_grad(track_first)?;
                let second = half(&second_values, &[3], dtype).requires_grad(track_second)?;
                first
                    .div(&second)?
                    .backward_with(BackwardOptions::new().with_seed(seed.clone()))?;

                // The staged formulas: `s / b` and `-s * ((a / b) / b)`, each rounded to the half.
                let round = |value: f32| f32_values(&half(&[value], &[1], dtype))[0];
                let (mut left, mut right) = (vec![0.0_f32; 6], vec![0.0_f32; 3]);

                for row in 0..2 {
                    for column in 0..3 {
                        let (s, a, b) = (
                            seed_values[row * 3 + column],
                            first_values[row * 3 + column],
                            second_values[column],
                        );
                        left[row * 3 + column] = round(s / b);
                        let again = round(round(a / b) / b);
                        right[column] = round(right[column] + round(-s * again));
                    }
                }

                let label = format!("{}/{track_first}{track_second}", dtype.name());
                match (track_first, first.grad()) {
                    (true, Some(grad)) => {
                        assert_eq!(grad.dtype().identity(), dtype.identity(), "{label}");
                        assert_eq!(words(&f32_values(&grad)), words(&left), "{label}");
                    }
                    (false, None) => {}
                    other => panic!("{label}: first gradient state {:?}", other.1.is_some()),
                }

                match (track_second, second.grad()) {
                    (true, Some(grad)) => {
                        assert_eq!(grad.dtype().identity(), dtype.identity(), "{label}");
                        assert_eq!(grad.shape(), [3], "{label}");
                        assert_eq!(words(&f32_values(&grad)), words(&right), "{label}");
                    }
                    (false, None) => {}
                    other => panic!("{label}: second gradient state {:?}", other.1.is_some()),
                }
            }
        }
    }
    Ok(())
}

/// A zero divisor in a gradient gives the IEEE class in the half: `s / 0` is a signed infinity
/// (the sign of the seed and of the zero), `0 / 0` is NaN and a saturating seed over a divisor
/// below one overflows to infinity.
#[test]
fn a_gradient_through_a_zero_divisor_publishes_the_ieee_class() -> Result<(), TensorError> {
    for dtype in HALVES {
        let first = half(&[1.0, -1.0, 0.0, 2.0], &[4], dtype).requires_grad(true)?;
        let second = half(&[0.0, -0.0, 0.0, 0.5], &[4], dtype).requires_grad(true)?;

        first
            .div(&second)?
            .backward_with(BackwardOptions::new().with_seed(half(
                &[1.0, 1.0, 1.0, largest(dtype)],
                &[4],
                dtype,
            )))?;

        let left = f32_values(&first.grad().expect("first"));
        assert_eq!(left[..3], [f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY]);
        assert_eq!(left[3], f32::INFINITY, "saturating seed over 0.5");
        let right = f32_values(&second.grad().expect("second"));
        // `-s * ((a / b) / b)`: `-1 * ((1 / 0) / 0)` is `-inf`, `-1 * ((-1 / -0) / -0)` is
        // `+inf` over a negative-zero divisor, and `0 / 0` is NaN.
        assert_eq!(right[0], f32::NEG_INFINITY, "{}", dtype.name());
        assert!(right[2].is_nan(), "{}", dtype.name());
    }
    Ok(())
}

/// One leaf on both sides accumulates both partials: `x / x` over powers of two gives
/// `s / x - s * ((x / x) / x) = 0` exactly; two overlapping slices of one leaf give each leaf
/// element the sum of its numerator and denominator partials, exact over dyadic values.
#[test]
fn one_leaf_on_both_sides_accumulates_both_partials_in_the_half() -> Result<(), TensorError> {
    for dtype in HALVES {
        let values = [1.0_f32, -2.0, 0.5, 4.0, -0.25];
        let leaf = half(&values, &[5], dtype).requires_grad(true)?;

        leaf.div(&leaf)?
            .backward_with(BackwardOptions::new().with_seed(half(
                &[1.0, -2.0, 0.5, -4.0, 8.0],
                &[5],
                dtype,
            )))?;

        let grad = leaf.grad().expect("leaf gradient");
        assert_eq!(grad.dtype().identity(), dtype.identity());
        assert_eq!(f32_values(&grad), [0.0; 5], "{}", dtype.name());

        let leaf = half(&[1.0, 2.0, -4.0, 0.5, 8.0], &[5], dtype).requires_grad(true)?;
        let numerator = leaf.slice(0, SliceRange::new(0, 4))?;
        let denominator = leaf.slice(0, SliceRange::new(1, 5))?;
        numerator
            .div(&denominator)?
            .backward_with(BackwardOptions::new().with_seed(half(
                &[1.0, -2.0, 0.5, -4.0],
                &[4],
                dtype,
            )))?;

        // a = [1, 2, -4, 0.5], b = [2, -4, 0.5, 8], s = [1, -2, 0.5, -4]:
        // s / b = [0.5, 0.5, 1, -0.5] on leaf[0..4]; -s * ((a / b) / b) = [-0.25, 0.25, 8, 0.03125]
        // on leaf[1..5].
        assert_eq!(
            f32_values(&leaf.grad().expect("leaf gradient")),
            [0.5, 0.25, 1.25, 7.5, 0.03125],
            "{}",
            dtype.name()
        );
    }
    Ok(())
}
