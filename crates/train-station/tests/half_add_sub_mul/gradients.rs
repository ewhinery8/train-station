//! Gradient requests, seeds and one leaf on both sides of `add`, `sub` and `mul`.

use train_station::{BackwardOptions, F32_DTYPE, TensorError};

use crate::common::{HALVES, Update, half};

/// The gradient of `first op second` under a signed, nonuniform half seed, over a broadcast
/// operand pair with dyadic values (every partial sum is exact), in each operand's dtype, and
/// only for the operands that asked: the other has no gradient.
#[test]
fn a_gradient_request_names_the_operands_that_need_one() -> Result<(), TensorError> {
    for dtype in HALVES {
        let seed = half(&[1.5, -2.0, 0.5, -0.25, 3.0, -1.0], &[2, 3], dtype);
        let first_values = [1.0, 2.0, -4.0, 0.5, -0.25, 8.0];
        let second_values = [0.5, -2.0, 4.0];

        for update in Update::ALL {
            for (track_first, track_second) in [(true, true), (true, false), (false, true)] {
                let first = half(&first_values, &[2, 3], dtype).requires_grad(track_first)?;
                let second = half(&second_values, &[3], dtype).requires_grad(track_second)?;
                update
                    .out_of_place(&first, &second)
                    .backward_with(BackwardOptions::new().with_seed(seed.clone()))?;

                let seed_values = [1.5_f32, -2.0, 0.5, -0.25, 3.0, -1.0];
                let (mut left, mut right) = (vec![0.0_f32; 6], vec![0.0_f32; 3]);

                for row in 0..2 {
                    for column in 0..3 {
                        let (s, a, b) = (
                            seed_values[row * 3 + column],
                            first_values[row * 3 + column],
                            second_values[column],
                        );
                        let (grad_a, grad_b) = match update {
                            Update::Add => (s, s),
                            Update::Sub => (s, -s),
                            Update::Mul => (s * b, s * a),
                        };

                        left[row * 3 + column] = grad_a;
                        right[column] += grad_b;
                    }
                }

                let label = format!("{update:?}/{}/{track_first}{track_second}", dtype.name());
                match (track_first, first.grad()) {
                    (true, Some(grad)) => {
                        assert_eq!(grad.dtype().identity(), dtype.identity(), "{label}");
                        assert_eq!(grad.cast(&F32_DTYPE)?.to_vec::<f32>()?, left, "{label}");
                    }
                    (false, None) => {}
                    other => panic!("{label}: first gradient state {:?}", other.1.is_some()),
                }

                match (track_second, second.grad()) {
                    (true, Some(grad)) => {
                        assert_eq!(grad.dtype().identity(), dtype.identity(), "{label}");
                        assert_eq!(grad.shape(), [3], "{label}");
                        assert_eq!(grad.cast(&F32_DTYPE)?.to_vec::<f32>()?, right, "{label}");
                    }
                    (false, None) => {}
                    other => panic!("{label}: second gradient state {:?}", other.1.is_some()),
                }
            }
        }
    }
    Ok(())
}

/// One leaf on both sides accumulates both partials: `x + x` gives `2s`, `x - x` gives zero and
/// `x * x` gives `2 s x`, each exact over dyadic values and a nonuniform seed.
#[test]
fn one_leaf_on_both_sides_accumulates_both_partials_in_the_half() -> Result<(), TensorError> {
    let (values, seeds) = (
        [1.5_f32, -2.0, 0.5, 4.0, -0.25],
        [1.0_f32, -2.0, 0.5, -4.0, 8.0],
    );

    for dtype in HALVES {
        for (update, wanted) in [
            (
                Update::Add,
                seeds.iter().map(|s| 2.0 * s).collect::<Vec<_>>(),
            ),
            (Update::Sub, vec![0.0; 5]),
            (
                Update::Mul,
                values.iter().zip(seeds).map(|(x, s)| 2.0 * s * x).collect(),
            ),
        ] {
            let leaf = half(&values, &[5], dtype).requires_grad(true)?;
            update
                .out_of_place(&leaf, &leaf)
                .backward_with(BackwardOptions::new().with_seed(half(&seeds, &[5], dtype)))?;

            let grad = leaf.grad().expect("leaf gradient");
            assert_eq!(grad.dtype().identity(), dtype.identity());
            assert_eq!(
                grad.cast(&F32_DTYPE)?.to_vec::<f32>()?,
                wanted,
                "{update:?}/{}",
                dtype.name()
            );
        }
    }
    Ok(())
}
