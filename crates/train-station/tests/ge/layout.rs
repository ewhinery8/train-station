//! `ge` over every shape class and over strided, offset and expanded operands.
use std::collections::BTreeSet;

use train_station::SliceRange;
use train_station::runtime::CpuFeatures;

use super::{
    Lane, assert_ge_result, float_tensor, forced_kernels, integer_pattern, integer_tensor, pattern,
    reference, runtimes,
};

/// Every shape class of one operand dtype.
fn shape_cases() -> Vec<[Vec<usize>; 2]> {
    let packed_lengths = [1usize, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 4099];
    let mut cases: Vec<[Vec<usize>; 2]> = packed_lengths
        .iter()
        .map(|&length| [vec![length], vec![length]])
        .collect();

    let shaped: [[&[usize]; 2]; 12] = [
        // Rank zero against rank zero and against vectors, and empty outputs.
        [&[], &[]],
        [&[4], &[]],
        [&[], &[5]],
        [&[0, 2], &[1, 2]],
        [&[0], &[]],
        [&[3, 0], &[1]],
        [&[1], &[0]],
        [&[2, 0], &[2, 1]],
        // Size-one axes against a higher rank, and a prefix rank.
        [&[4, 1, 3], &[3]],
        [&[4, 1, 3], &[2, 1]],
        // A heap-rank shape (rank 9 > 8) with broadcasting on both sides.
        [&[2, 1, 2, 1, 2, 1, 2, 1, 2], &[1, 2, 1, 2, 1, 2, 1, 2, 1]],
        [&[3, 1], &[1, 4]],
    ];

    cases.extend(shaped.map(|shapes| shapes.map(<[usize]>::to_vec)));
    cases
}

#[test]
fn greater_or_equal_matches_the_definition_for_every_shape_class() {
    let cases = shape_cases();
    let count = |shape: &[usize]| shape.iter().product::<usize>();

    for lane in [Lane::Float, Lane::Integer] {
        let mut reached = BTreeSet::new();
        for runtime in runtimes(lane) {
            runtime.clear_selected_paths();
            runtime.enter(|| {
                for [left_shape, right_shape] in &cases {
                    match lane {
                        Lane::Float => {
                            let left_values = pattern(count(left_shape), 0);
                            let right_values = pattern(count(right_shape), 4);
                            let expected =
                                reference((left_shape, &left_values), (right_shape, &right_values));

                            assert_ge_result(
                                [
                                    &float_tensor(&left_values, left_shape),
                                    &float_tensor(&right_values, right_shape),
                                ],
                                &expected,
                            );
                        }
                        Lane::Integer => {
                            let left_values = integer_pattern(count(left_shape), 0);
                            let right_values = integer_pattern(count(right_shape), 4);
                            let expected =
                                reference((left_shape, &left_values), (right_shape, &right_values));

                            assert_ge_result(
                                [
                                    &integer_tensor(&left_values, left_shape),
                                    &integer_tensor(&right_values, right_shape),
                                ],
                                &expected,
                            );
                        }
                    }
                }
            });
            reached.extend(runtime.selected_paths().iter().map(|path| path.name));
        }

        // Every host-available kernel actually ran, not only the automatic choice.
        for name in forced_kernels(CpuFeatures::detect(), lane) {
            assert!(reached.contains(name), "{name} was not selected");
        }
    }
}

#[test]
fn strided_offset_and_expanded_operands_compare_in_logical_order() {
    let left_base = pattern(6, 0);
    let right_base = pattern(9, 5);

    // left: a [3, 2] base transposed to [2, 3] then viewed [2, 1, 3].
    let left_logical: Vec<f32> = (0..6)
        .map(|flat| left_base[(flat % 3) * 2 + flat / 3])
        .collect();

    // right: row 2 of a [3, 3] base, a byte-offset [1, 3] view.
    let right_logical = right_base[6..9].to_vec();

    for runtime in runtimes(Lane::Float) {
        runtime.enter(|| {
            let left = float_tensor(&left_base, &[3, 2])
                .transpose(0, 1)
                .unwrap()
                .unsqueeze(1)
                .unwrap();
            let right = float_tensor(&right_base, &[3, 3])
                .slice(0, SliceRange::new(2, 3))
                .unwrap();

            let expected = reference((&[2, 1, 3], &left_logical), (&[1, 3], &right_logical));
            assert_ge_result([&left, &right], &expected);

            // The operands swap sides.
            let expected = reference((&[1, 3], &right_logical), (&[2, 1, 3], &left_logical));
            assert_ge_result([&right, &left], &expected);

            // A stride-zero expanded operand against a transposed one.
            let wide = float_tensor(&right_base[..2], &[2])
                .unsqueeze(0)
                .unwrap()
                .expand(&[3, 2])
                .unwrap();
            let wide_logical: Vec<f32> = (0..6).map(|flat| right_base[flat % 2]).collect();
            let columns = float_tensor(&left_base, &[2, 3]).transpose(0, 1).unwrap();
            let columns_logical: Vec<f32> = (0..6)
                .map(|flat| left_base[(flat % 2) * 3 + flat / 2])
                .collect();

            let expected = reference((&[3, 2], &columns_logical), (&[3, 2], &wide_logical));
            assert_ge_result([&columns, &wide], &expected);
        });
    }
}

#[test]
fn strided_and_offset_integer_operands_compare_in_logical_order() {
    for runtime in runtimes(Lane::Integer) {
        runtime.enter(|| {
            let integer_base = integer_pattern(6, 0);
            let integer_logical: Vec<i64> = (0..6)
                .map(|flat| integer_base[(flat % 2) * 3 + flat / 2])
                .collect();

            let transposed = integer_tensor(&integer_base, &[2, 3])
                .transpose(0, 1)
                .unwrap();
            let sliced = integer_tensor(&integer_base, &[3, 2])
                .slice(0, SliceRange::new(1, 2))
                .unwrap();
            let sliced_logical = integer_base[2..4].to_vec();

            let expected = reference((&[3, 2], &integer_logical), (&[1, 2], &sliced_logical));
            assert_ge_result([&transposed, &sliced], &expected);
        });
    }
}
