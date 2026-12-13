//! `mean` kernel and worker invariance, strided, offset and expanded inputs, and an invalid
//! producer.
use train_station::{ErrorKind, SliceRange, Tensor};

use super::{assert_mean, dyadic, float_tensor, options, runtimes};

#[test]
fn every_forced_kernel_and_worker_budget_gives_the_same_bits() {
    // Non-dyadic values make the rounding of the sum visible: the canonical order must not
    // depend on the kernel, the lane width or the number of workers.
    let count = 70_000;
    let values: Vec<f32> = (0..count)
        .map(|index| ((index as f32 * 0.37).sin() + 1.0e-3 * (index % 11) as f32) * 3.7)
        .collect();
    let mut references: Vec<Vec<u32>> = Vec::new();
    for runtime in runtimes() {
        let results: Vec<Vec<u32>> = runtime.enter(|| {
            [
                (&[count][..], &[][..], false),
                (&[7, 10_000, 1][..], &[1][..], false),
                (&[10_000, 7][..], &[0][..], true),
                (&[7, 10_000][..], &[1][..], false),
                (&[70, 1000, 1][..], &[0, 1][..], false),
            ]
            .map(|(shape, dims, keepdim)| {
                float_tensor(&values, shape)
                    .mean_dims(&options(dims, keepdim))
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect()
            })
            .to_vec()
        });

        if references.is_empty() {
            references = results;
        } else {
            assert_eq!(references, results);
        }
    }
}

#[test]
fn strided_offset_and_expanded_inputs_reduce_in_logical_order() {
    let base = dyadic(24);
    for runtime in runtimes() {
        runtime.enter(|| {
            // A transposed [4, 6] base viewed as [6, 4]: the reduced axis has a large stride.
            let transposed = float_tensor(&base, &[4, 6]).transpose(0, 1).unwrap();
            let logical: Vec<f32> = (0..24)
                .map(|flat| base[(flat % 4) * 6 + flat / 4])
                .collect();
            for dims in [&[0isize][..], &[1], &[], &[0, 1]] {
                for keepdim in [false, true] {
                    assert_mean(&transposed, &logical, (dims, keepdim));
                }
            }

            // A permuted rank-3 view, reduced over two non-adjacent logical axes.
            let permuted = float_tensor(&base, &[2, 3, 4]).permute(&[2, 0, 1]).unwrap();
            let logical: Vec<f32> = (0..24)
                .map(|flat| {
                    let (first, second, third) = (flat / 6, (flat / 3) % 2, flat % 3);
                    base[second * 12 + third * 4 + first]
                })
                .collect();
            for dims in [&[0isize, 2][..], &[1], &[-1], &[]] {
                assert_mean(&permuted, &logical, (dims, false));
            }

            // A byte-offset slice: columns 1..4 of a [4, 6] base.
            let sliced = float_tensor(&base, &[4, 6])
                .slice(1, SliceRange::new(1, 4))
                .unwrap();
            let logical: Vec<f32> = (0..12)
                .map(|flat| base[(flat / 3) * 6 + 1 + flat % 3])
                .collect();
            for dims in [&[0isize][..], &[1], &[]] {
                assert_mean(&sliced, &logical, (dims, false));
            }

            // A stride-zero expanded input: every row is the same stored row.
            let stored = &base[..5];
            let expanded = float_tensor(stored, &[1, 5]).expand(&[4, 5]).unwrap();
            let logical: Vec<f32> = (0..20).map(|flat| stored[flat % 5]).collect();
            for dims in [&[0isize][..], &[1], &[], &[0, 1]] {
                assert_mean(&expanded, &logical, (dims, true));
            }

            // A scalar expanded to a matrix reduces to the scalar.
            let scalar = Tensor::scalar(0.75f32).unwrap().expand(&[3, 5]).unwrap();
            assert_mean(&scalar, &[0.75; 15], (&[], false));
        });
    }
}

#[test]
fn an_invalid_producer_fails_and_the_input_survives_for_a_retry() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let source = Tensor::from_slice(&[1.0f32, 2.0, 5.0]).unwrap();
            let bad_index = Tensor::from_slice(&[0i64, 7, 1]).unwrap();
            let outcome = source
                .gather(0, &bad_index)
                .unwrap()
                .mean()
                .and_then(|mean| mean.to_vec::<f32>());
            assert_eq!(outcome.unwrap_err().kind(), ErrorKind::Index);

            let good_index = Tensor::from_slice(&[2i64, 0, 1]).unwrap();
            let mean = source.gather(0, &good_index).unwrap().mean().unwrap();
            assert_eq!(mean.to_vec::<f32>().unwrap(), vec![8.0 / 3.0]);
            assert_eq!(source.to_vec::<f32>().unwrap(), vec![1.0, 2.0, 5.0]);
        });
    }
}
