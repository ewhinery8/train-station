//! Batch cancellation must precede the half gradient's only narrowing.

use train_station::{BackwardOptions, Bf16, F16, F32_DTYPE, GradientOptions, Tensor};

use crate::support::{bits, half};

fn rounded(value: f64, brain: bool) -> f64 {
    if brain {
        f64::from(Bf16::from_f64(value).to_f32())
    } else {
        f64::from(F16::from_f64(value).to_f32())
    }
}

pub(crate) fn seeded_matmuls(brain: bool) -> Vec<Vec<u16>> {
    let mut results = Vec::new();

    for reduce_left in [false, true] {
        for singleton in [false, true] {
            let batch: Vec<_> = (0..2 * 65 * 65)
                .map(|index| if index < 65 * 65 { 1.125 } else { -1.0 })
                .collect();
            let shared: Vec<_> = (0..65 * 65)
                .map(|index| ((index % 13) as f32 - 6.0) * 0.125)
                .collect();
            let seed: Vec<_> = (0..2 * 65 * 65)
                .map(|index| if index < 65 * 65 { 1.125 } else { 1.25 })
                .collect();

            let batch = half(&batch, &[2, 65, 65], brain);
            let shared_shape: &[usize] = if singleton { &[1, 65, 65] } else { &[65, 65] };
            let shared = half(&shared, shared_shape, brain);
            let (left, right) = if reduce_left {
                (shared, batch)
            } else {
                (batch, shared)
            };

            let left = left.requires_grad(true).unwrap();
            let right = right.requires_grad(true).unwrap();
            let output = left.matmul(&right).unwrap();

            output
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(half(&seed, &[2, 65, 65], brain))
                        .with_retain(false),
                )
                .unwrap();

            let reduced = if reduce_left { &left } else { &right };
            let gradient = reduced.grad().unwrap();
            assert_eq!(gradient.shape(), shared_shape);
            assert_eq!(gradient.dtype().identity(), reduced.dtype().identity());
            assert_eq!(gradient.device(), reduced.device());
            let actual = gradient.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap();

            let mut oracle = 0.0f64;
            let mut magnitude = 0.0f64;
            let mut prematurely_rounded = 0.0f64;

            for batch in 0..2 {
                let mut partial = 0.0;
                for row in 0..65 {
                    // All operands are exactly representable in both storage dtypes.
                    let factor = if batch == 0 { 1.125 } else { -1.0 };
                    let product = factor * f64::from(seed[batch * 65 * 65 + row * 65]);
                    partial += product;
                    magnitude += product.abs();
                }
                oracle += partial;
                prematurely_rounded += rounded(partial, brain);
            }

            // gamma_66 covers each ascending-65 FMA chain and the batch addition.
            let unit_f32 = 2f64.powi(-24);
            let gamma = 66.0 * unit_f32 / (1.0 - 66.0 * unit_f32);
            let unit_half = 2f64.powi(if brain { -8 } else { -11 });
            let underflow = 2f64.powi(if brain { -134 } else { -25 });
            let bound = gamma * magnitude + unit_half * oracle.abs() + underflow;
            assert!((rounded(prematurely_rounded, brain) - oracle).abs() > bound);

            for value in actual {
                assert!(
                    (f64::from(value) - oracle).abs() <= bound,
                    "{value}/{oracle}/{bound}"
                );
            }

            results.push(bits(&output, brain));
            results.push(bits(&left.grad().unwrap(), brain));
            results.push(bits(&right.grad().unwrap(), brain));
        }
    }

    results
}

#[test]
fn half_batch_reduced_matmul_restores_vector_axes() {
    for brain in [false, true] {
        for reduce_left in [false, true] {
            let batch_shape: &[usize] = if reduce_left { &[2, 1, 3] } else { &[2, 3, 1] };
            let batch = half(&[1.125, 1.125, 1.125, -1.0, -1.0, -1.0], batch_shape, brain);
            let shared = half(&[0.5], &[1], brain).requires_grad(true).unwrap();

            let output = if reduce_left {
                shared.matmul(&batch).unwrap()
            } else {
                batch.matmul(&shared).unwrap()
            };

            output
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(half(
                            &[1.125, 1.125, 1.125, 1.25, 1.25, 1.25],
                            &[2, 3],
                            brain,
                        ))
                        .with_retain(false),
                )
                .unwrap();

            let gradient = shared.grad().unwrap();
            assert_eq!(gradient.shape(), &[1]);
            assert_eq!(gradient.dtype().identity(), shared.dtype().identity());
            assert_eq!(
                gradient.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap(),
                [0.046875]
            );
        }
    }
}

#[test]
fn half_batch_reduced_matmul_preserves_higher_order_gradients() {
    for brain in [false, true] {
        for reduce_left in [false, true] {
            let step = 2f32.powi(if brain { -7 } else { -10 });
            let batch = half(&[1.0 + step, -1.0], &[2, 1, 1], brain)
                .requires_grad(true)
                .unwrap();
            let shared = half(&[0.5], &[1, 1], brain).requires_grad(true).unwrap();
            let seed = half(&[1.0 + step, 1.0 + 2.0 * step], &[2, 1, 1], brain);
            let output = if reduce_left {
                shared.matmul(&batch).unwrap()
            } else {
                batch.matmul(&shared).unwrap()
            };

            let first = Tensor::gradients(
                &[&output],
                &[&shared],
                GradientOptions::new()
                    .with_seeds(vec![seed])
                    .with_create_graph(true),
            )
            .unwrap()
            .remove(0)
            .unwrap();

            assert_eq!(first.shape(), shared.shape());
            assert_eq!(first.dtype().identity(), shared.dtype().identity());
            assert_eq!(
                first.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap(),
                [step * step]
            );

            let second = Tensor::gradients(
                &[&first],
                &[&batch],
                GradientOptions::new()
                    .with_seeds(vec![half(&[1.0], &[1, 1], brain)])
                    .with_create_graph(false),
            )
            .unwrap()
            .remove(0)
            .unwrap();

            assert_eq!(second.dtype().identity(), batch.dtype().identity());
            assert_eq!(second.shape(), batch.shape());
            assert_eq!(
                second.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap(),
                [1.0 + step, 1.0 + 2.0 * step]
            );
        }
    }
}
