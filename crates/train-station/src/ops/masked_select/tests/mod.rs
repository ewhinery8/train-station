pub(super) mod simd_tests;

use super::blocks::BLOCK;
use super::kernels::cpu::{Geometry, Operands, compact_blocks};
use crate::BackwardOptions;
use crate::dtype::Bool;
use crate::error::ErrorKind;
use crate::ops::shared::index_lines::FirstFailure;
use crate::ops::shared::tests::test_support::{bits, flags, floats, forced, ints, pattern, teams};
use crate::tensor::Tensor;
use crate::tests::Arm;

fn selected(values: &[f32], mask: &[bool]) -> Vec<u32> {
    values
        .iter()
        .zip(mask)
        .filter(|&(_, &keep)| keep)
        .map(|(value, _)| value.to_bits())
        .collect()
}

#[test]
fn selects_in_row_major_order_across_dtypes_and_shapes() {
    let source = floats(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let mask = flags(&[true, false, true, false, false, true], &[2, 3]);

    assert_eq!(
        source
            .masked_select(&mask)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [1.0, 3.0, 6.0]
    );

    // Both operands broadcast against each other.
    let row = flags(&[false, true, true], &[3]);
    assert_eq!(
        source.masked_select(&row).unwrap().to_vec::<f32>().unwrap(),
        [2.0, 3.0, 5.0, 6.0]
    );
    let column = flags(&[true, false], &[2, 1]);
    assert_eq!(
        source
            .masked_select(&column)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [1.0, 2.0, 3.0]
    );
    let small = floats(&[10.0, 20.0, 30.0], &[3]);
    let wide = flags(&[true, true, false, true, false, true], &[2, 3]);
    assert_eq!(
        small.masked_select(&wide).unwrap().to_vec::<f32>().unwrap(),
        [10.0, 20.0, 10.0, 30.0]
    );
    let wide_ints = ints(&[7, 8, 9], &[3]);
    assert_eq!(
        wide_ints
            .masked_select(&wide)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [7, 8, 7, 9]
    );
    let bytes = Tensor::from_bool_slice(&[true, false, true]).unwrap();
    assert_eq!(
        bytes
            .masked_select(&wide)
            .unwrap()
            .to_vec::<Bool>()
            .unwrap(),
        [Bool(1), Bool(0), Bool(1), Bool(1)]
    );

    // A transposed mask and source are read in logical order.
    let moved = source.transpose(0, 1).unwrap();
    let moved_mask = mask.transpose(0, 1).unwrap();
    assert_eq!(
        moved
            .masked_select(&moved_mask)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [1.0, 3.0, 6.0]
    );
}

#[test]
fn all_false_all_true_empty_and_scalar_masks() {
    let source = floats(&[1.0, 2.0, 3.0], &[3]);
    let none = source.masked_select(&flags(&[false; 3], &[3])).unwrap();
    assert_eq!(none.shape(), &[0]);
    assert!(none.to_vec::<f32>().unwrap().is_empty());

    let all = source.masked_select(&flags(&[true; 3], &[3])).unwrap();
    assert_eq!(all.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0]);

    let empty = floats(&[], &[0]).masked_select(&flags(&[], &[0])).unwrap();
    assert_eq!(empty.shape(), &[0]);

    let scalar = floats(&[5.0], &[]);
    assert_eq!(
        scalar
            .masked_select(&flags(&[true], &[]))
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [5.0]
    );
    assert_eq!(
        scalar.masked_select(&flags(&[false], &[])).unwrap().shape(),
        &[0]
    );

    // A scalar mask broadcasts over the whole source.
    assert_eq!(
        source
            .masked_select(&flags(&[true], &[]))
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [1.0, 2.0, 3.0]
    );

    let zero_rows = Tensor::zeros(&[0, 4]).unwrap();
    assert_eq!(
        zero_rows
            .masked_select(&flags(&[true; 4], &[4]))
            .unwrap()
            .shape(),
        &[0]
    );
}

#[test]
fn domain_errors_precede_evaluation_and_only_the_mask_is_evaluated() {
    let pending_source = floats(&[1.0; 4], &[4])
        .add(&floats(&[1.0; 4], &[4]))
        .unwrap();
    let pending_mask = floats(&[1.0; 4], &[4])
        .gt(&floats(&[0.0; 4], &[4]))
        .unwrap();
    assert!(!pending_source.value().is_ready() && !pending_mask.value().is_ready());

    let wrong = floats(&[1.0; 4], &[4])
        .add(&floats(&[1.0; 4], &[4]))
        .unwrap();
    assert_eq!(
        pending_source
            .masked_select(&wrong)
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );

    let shape = flags(&[true; 3], &[3]);
    assert_eq!(
        pending_source
            .masked_select(&shape)
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Shape
    );
    assert!(!pending_source.value().is_ready());

    let out = pending_source.masked_select(&pending_mask).unwrap();
    assert!(
        pending_mask.value().is_ready(),
        "the mask is the evaluated input"
    );
    assert!(
        !pending_source.value().is_ready(),
        "the source stays deferred"
    );
    assert!(!out.value().is_ready());
    assert_eq!(out.to_vec::<f32>().unwrap(), [2.0; 4]);

    // A failing mask producer fails the call itself.
    // (An out-of-range gather index fails at realization; `x / 0` is `inf`.)
    let failing = floats(&[1.0], &[1])
        .gather(0, &Tensor::from_slice(&[9i64]).unwrap())
        .unwrap()
        .gt(&floats(&[0.0], &[1]))
        .unwrap();
    assert_eq!(
        floats(&[1.0], &[1])
            .masked_select(&failing)
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Index
    );
}

#[test]
fn unselected_nonfinite_values_are_not_touched() {
    let source = floats(
        &[f32::NAN, 1.0, f32::INFINITY, -0.0, f32::NEG_INFINITY],
        &[5],
    );
    let mask = flags(&[false, true, false, true, false], &[5]);

    let got = source.masked_select(&mask).unwrap();
    assert_eq!(bits(&got), [1.0f32.to_bits(), (-0.0f32).to_bits()]);
    let all = source.masked_select(&flags(&[true; 5], &[5])).unwrap();
    assert!(all.to_vec::<f32>().unwrap()[0].is_nan());
}

#[test]
fn multi_block_masks_match_a_scalar_loop_for_every_team_and_density() {
    let len = 3 * BLOCK + 123;
    let values: Vec<f32> = (0..len).map(|slot| (slot as f32).cos()).collect();

    for percent in [1, 50, 99] {
        let mask = pattern(len, percent);
        let expected = selected(&values, &mask);
        for (schedule, workers) in teams() {
            let runtime = forced("masked_select_cpu", schedule, workers);

            runtime.enter(|| {
                let out = floats(&values, &[len])
                    .masked_select(&flags(&mask, &[len]))
                    .unwrap();
                assert_eq!(bits(&out), expected, "{percent}% {schedule}");

                // A reshaped broadcast pair: the same elements through a [rows, cols] view.
                let cols = 123 + 1;
                let rows = len / cols;
                let grid = floats(&values[..rows * cols], &[rows, cols]);
                let grid_mask = flags(&mask[..rows * cols], &[rows, cols])
                    .transpose(0, 1)
                    .unwrap();
                let moved = grid
                    .transpose(0, 1)
                    .unwrap()
                    .masked_select(&grid_mask)
                    .unwrap();

                let mut expect_moved = Vec::new();
                for col in 0..cols {
                    for row in 0..rows {
                        if mask[row * cols + col] {
                            expect_moved.push(values[row * cols + col].to_bits());
                        }
                    }
                }

                assert_eq!(bits(&moved), expect_moved);
            });

            if workers > 1 {
                assert!(
                    runtime
                        .selected_paths()
                        .iter()
                        .any(|path| path.name == "masked_select_cpu" && path.workers() == workers),
                    "{schedule}"
                );
            }
        }
    }
}

#[test]
fn a_single_block_never_forks_a_team() {
    let runtime = forced("masked_select_cpu", "serial-scalar-cleanup", 1);
    runtime.enter(|| {
        let out = floats(&[1.0; 100], &[100])
            .masked_select(&flags(&[true; 100], &[100]))
            .unwrap();
        assert_eq!(out.numel(), 100);
    });

    assert!(
        runtime
            .selected_paths()
            .iter()
            .all(|path| path.workers() == 1)
    );
}

#[test]
fn a_mask_that_no_longer_matches_its_count_is_reported_not_trusted() {
    let mask = [1u8, 0, 1, 1, 0, 0, 1, 0];
    let source: Vec<u32> = (0..8).collect();
    let strides: [&[isize]; 2] = [&[1], &[4]];
    for (counts, clean) in [([4u32], true), ([3], false), ([5], false)] {
        let geometry = Geometry {
            shape: &[8],
            strides,
            bases: [0, 0],
            positions: 8,
            counts: &counts,
        };
        let first = FirstFailure::new();

        // The output always has room for the claimed quota.
        let mut output = [0xffff_ffffu32; 8];
        let operands = Operands {
            mask: mask.as_ptr(),
            source: source.as_ptr().cast(),
            output: output.as_mut_ptr().cast(),
            width: 4,
        };

        // SAFETY: one block of eight positions over live arrays; the output holds eight slots.
        unsafe { compact_blocks(&geometry, (operands, (0, 1), &first)) };

        assert_eq!(first.get().is_none(), clean, "claimed {counts:?}");
        if clean {
            assert_eq!(&output[..4], &[0, 2, 3, 6]);
        } else {
            assert_eq!(first.get(), Some(0));
        }
    }
}

#[test]
fn backward_scatters_to_selected_positions_and_sums_a_broadcast_source() {
    let source = floats(&[1.0, 2.0, 3.0], &[3]).requires_grad(true).unwrap();
    let mask = flags(&[true, false, true, true, true, false], &[2, 3]);

    let out = source.masked_select(&mask).unwrap();
    assert_eq!(out.to_vec::<f32>().unwrap(), [1.0, 3.0, 1.0, 2.0]);

    out.backward_with(BackwardOptions {
        seed: Some(floats(&[10.0, 20.0, 40.0, 80.0], &[4])),
        retain: false,
    })
    .unwrap();

    assert_eq!(
        source.grad().unwrap().to_vec::<f32>().unwrap(),
        [50.0, 80.0, 20.0]
    );

    // Same shape: unselected positions get +0 even where the source is NaN.
    let nan = floats(&[f32::NAN, 2.0, f32::INFINITY], &[3])
        .requires_grad(true)
        .unwrap();
    let picked = nan
        .masked_select(&flags(&[false, true, false], &[3]))
        .unwrap();
    picked
        .backward_with(BackwardOptions {
            seed: Some(floats(&[-0.0], &[1])),
            retain: false,
        })
        .unwrap();

    assert_eq!(bits(&nan.grad().unwrap()), [0, (-0.0f32).to_bits(), 0]);

    // All-false and all-true.
    for keep in [false, true] {
        let leaf = floats(&[1.0, 2.0], &[2]).requires_grad(true).unwrap();
        let picked = leaf.masked_select(&flags(&[keep; 2], &[2])).unwrap();
        let seed = floats(&vec![3.0; picked.numel()], picked.shape());

        picked
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        assert_eq!(
            leaf.grad().unwrap().to_vec::<f32>().unwrap(),
            if keep { [3.0, 3.0] } else { [0.0, 0.0] }
        );
    }
}

#[test]
fn multi_block_backward_is_identical_for_every_team() {
    let len = 4 * BLOCK + 777;
    let mask = pattern(len, 37);
    let count = mask.iter().filter(|&&keep| keep).count();
    let seed: Vec<f32> = (0..count)
        .map(|slot| {
            if slot % 5 == 0 {
                f32::INFINITY
            } else {
                slot as f32 * 0.5
            }
        })
        .collect();

    let mut expected = vec![0u32; len];
    let mut next = 0;
    for (slot, &keep) in mask.iter().enumerate() {
        if keep {
            expected[slot] = seed[next].to_bits();
            next += 1;
        }
    }

    for (schedule, workers) in teams() {
        let runtime = forced("masked_select_cpu", schedule, workers);
        runtime.enter(|| {
            let leaf = floats(&vec![1.0; len], &[len]).requires_grad(true).unwrap();
            let out = leaf.masked_select(&flags(&mask, &[len])).unwrap();

            out.backward_with(BackwardOptions {
                seed: Some(floats(&seed, &[count])),
                retain: false,
            })
            .unwrap();

            assert_eq!(bits(&leaf.grad().unwrap()), expected, "{schedule}");
        });
    }
}

/// Allocation calls of one warm masked_select on `len` positions.
fn warm_hits(len: usize) -> usize {
    let source = floats(&vec![1.0; len], &[len]);
    let mask = flags(&pattern(len, 50), &[len]);
    source.masked_select(&mask).unwrap().eval().unwrap();

    let probe = Arm::new();
    let out = source.masked_select(&mask).unwrap();
    out.eval().unwrap();

    probe.hits()
}

#[test]
fn discovery_makes_no_host_vector_and_at_most_one_shared_table() {
    let single = warm_hits(100);
    assert_eq!(
        single,
        warm_hits(BLOCK),
        "a single block allocates nothing by size"
    );
    let few = warm_hits(3 * BLOCK);
    let many = warm_hits(40 * BLOCK);
    assert_eq!(few, many, "the table is one allocation however many blocks");
    assert!(few <= single + 1, "single {single}, multi-block {few}");
}

#[test]
fn an_expanded_scalar_cotangent_selects_ones() {
    let source = floats(&[1.0, 2.0, 3.0, 4.0], &[2, 2])
        .requires_grad(true)
        .unwrap();
    let out = source
        .masked_select(&flags(&[true, false, true, true], &[2, 2]))
        .unwrap();

    out.sum().unwrap().backward().unwrap();
    assert_eq!(
        source.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 0.0, 1.0, 1.0]
    );
}
