//! `var` IEEE lane classes at every lane position, kernel and worker invariance, strided, offset
//! and expanded inputs, and an invalid producer.
use train_station::{ErrorKind, SliceRange, Tensor, VarOptions};

use super::{
    assert_close, assert_exact, dyadic, expected_variance, float_tensor, options, runtimes,
};

#[test]
fn the_correction_round_trips_through_the_attribute_encoding_across_the_reference_range() {
    for correction in [0usize, 1, 2, 1 << 40, i64::MAX as usize] {
        let encoded = options(&[0, -1], true, correction);
        let decoded = VarOptions::decode(&encoded.encode()).unwrap();
        assert_eq!(decoded, encoded);
        assert_eq!(decoded.correction(), correction);
    }

    // Two corrections are two different operations for the key.
    assert_ne!(
        options(&[0], false, 1).encode(),
        options(&[0], false, 2).encode()
    );
    assert_eq!(
        VarOptions::decode(&[0u8; 3]).unwrap_err().kind(),
        ErrorKind::Shape
    );
}

#[test]
fn ieee_values_reach_the_variance_at_every_lane_position() {
    let inf = f32::INFINITY;
    for runtime in runtimes() {
        runtime.enter(|| {
            for length in [2usize, 3, 4, 5, 8, 9, 17] {
                for position in 0..length {
                    for special in [f32::NAN, inf, -inf] {
                        let mut values = vec![1.0f32; length];
                        values[position] = special;
                        values[(position + 1) % length] = 2.0;
                        let input = float_tensor(&values, &[length]);

                        // A NaN, or an infinity that makes inf - inf, is NaN.
                        for correction in [0, 1, length + 1] {
                            let output = input.var_dims(&options(&[], false, correction)).unwrap();
                            assert!(
                                output.to_vec::<f32>().unwrap()[0].is_nan(),
                                "length {length} position {position} {special}"
                            );
                        }
                    }
                }
            }

            // Squares that overflow F32 sum to +Inf, whatever the correction.
            let huge = float_tensor(&[3.0e19, -3.0e19, 0.0, 0.0], &[4]);
            assert_eq!(
                huge.var_dims(&options(&[], false, 0))
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()[0],
                inf
            );

            // Signed zeros are a constant row.
            let zeros = float_tensor(&[-0.0, 0.0, -0.0, 0.0], &[4]);
            assert_eq!(
                zeros
                    .var_dims(&options(&[], false, 0))
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()[0]
                    .to_bits(),
                0
            );
        });
    }
}

#[test]
fn every_forced_kernel_and_worker_budget_gives_the_same_bits() {
    // Non-dyadic values make the rounding visible: the canonical order must not depend on the
    // kernel, the lane width or the number of workers.
    let count = 70_000;
    let values: Vec<f32> = (0..count)
        .map(|index| ((index as f32 * 0.37).sin() + 1.0e-3 * (index % 11) as f32) * 3.7)
        .collect();
    let mut references: Vec<Vec<u32>> = Vec::new();

    for runtime in runtimes() {
        let results: Vec<Vec<u32>> = runtime.enter(|| {
            [
                (&[count][..], &[][..], false, 1),
                (&[7, 10_000, 1][..], &[1][..], false, 0),
                (&[10_000, 7][..], &[0][..], true, 1),
                (&[7, 10_000][..], &[1][..], false, 10_000),
                (&[70, 1000, 1][..], &[0, 1][..], false, 2),
            ]
            .map(|(shape, dims, keepdim, correction)| {
                float_tensor(&values, shape)
                    .var_dims(&options(dims, keepdim, correction))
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
                for correction in [0, 1, 6] {
                    let expected = expected_variance(&logical, &[6, 4], (dims, false, correction));
                    let output = transposed
                        .var_dims(&options(dims, false, correction))
                        .unwrap();
                    assert_close(&output, &expected, 8.0);
                }
            }

            // A byte-offset slice: columns 1..5 of a [4, 6] base, reduced over the four columns.
            let sliced = float_tensor(&base, &[4, 6])
                .slice(1, SliceRange::new(1, 5))
                .unwrap();
            let logical: Vec<f32> = (0..16)
                .map(|flat| base[(flat / 4) * 6 + 1 + flat % 4])
                .collect();
            for dims in [&[1isize][..], &[0], &[]] {
                assert_exact(&sliced, &logical, (dims, false, 1));
            }

            // A stride-zero expanded input: every row is the same stored row.
            let stored = &base[..4];
            let expanded = float_tensor(stored, &[1, 4]).expand(&[4, 4]).unwrap();
            let logical: Vec<f32> = (0..16).map(|flat| stored[flat % 4]).collect();
            for dims in [&[0isize][..], &[1], &[], &[0, 1]] {
                assert_exact(&expanded, &logical, (dims, true, 1));
            }

            // A scalar expanded to a matrix is constant.
            let scalar = Tensor::scalar(0.75f32).unwrap().expand(&[4, 4]).unwrap();
            assert_exact(&scalar, &[0.75; 16], (&[], false, 0));
        });
    }
}

#[test]
fn an_invalid_producer_fails_and_the_input_survives_for_a_retry() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let source = Tensor::from_slice(&[1.0f32, 2.0, 5.0, 6.0]).unwrap();
            let bad_index = Tensor::from_slice(&[0i64, 7, 1, 2]).unwrap();
            let outcome = source
                .gather(0, &bad_index)
                .unwrap()
                .var_dims(&options(&[], false, 1))
                .and_then(|variance| variance.to_vec::<f32>());
            assert_eq!(outcome.unwrap_err().kind(), ErrorKind::Index);

            let good_index = Tensor::from_slice(&[3i64, 0, 1, 2]).unwrap();
            let variance = source
                .gather(0, &good_index)
                .unwrap()
                .var_dims(&options(&[], false, 0))
                .unwrap();
            // The mean 3.5 and squared deviations 6.25, 6.25, 2.25, 2.25 give 17 / 4.
            assert_eq!(variance.to_vec::<f32>().unwrap(), vec![4.25]);
            assert_eq!(source.to_vec::<f32>().unwrap(), vec![1.0, 2.0, 5.0, 6.0]);
        });
    }
}
