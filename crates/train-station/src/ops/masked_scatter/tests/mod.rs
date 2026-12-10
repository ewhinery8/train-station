use super::kernels::cpu::{Geometry, Operands, SourceLayout, write_blocks};
use crate::BackwardOptions;
use crate::dtype::Bool;
use crate::error::ErrorKind;
use crate::layout::Layout;
use crate::ops::masked_select::blocks::BLOCK;
use crate::ops::shared::index_lines::FirstFailure;
use crate::ops::shared::tests::test_support::{
    bits, f32_bits, flags, floats, forced, generation, ints, pattern, pointer, teams, track,
};
use crate::tensor::Tensor;

/// The definition: walk the positions in order and hand out source elements in order.
fn naive(target: &[f32], mask: &[bool], source: &[f32]) -> Vec<f32> {
    let mut next = 0;
    target
        .iter()
        .zip(mask)
        .map(|(&kept, &selected)| {
            if selected {
                next += 1;
                source[next - 1]
            } else {
                kept
            }
        })
        .collect()
}

#[test]
fn consumes_the_source_in_order_at_the_true_positions() {
    let mut target = floats(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let alias = target.clone();
    target
        .masked_scatter_(
            &flags(&[true, false, true, false, false, true], &[2, 3]),
            &floats(&[10.0, 20.0, 30.0, 40.0], &[4]),
        )
        .unwrap();
    assert_eq!(
        target.to_vec::<f32>().unwrap(),
        [10.0, 2.0, 20.0, 4.0, 5.0, 30.0]
    );
    assert_eq!(
        alias.to_vec::<f32>().unwrap(),
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );

    // The mask broadcasts onto the target; a broadcast mask counts its repeats.
    let mut broadcast = floats(&[0.0; 6], &[2, 3]);
    broadcast
        .masked_scatter_(
            &flags(&[false, true, true], &[3]),
            &floats(&[1.0, 2.0, 3.0, 4.0], &[2, 2]),
        )
        .unwrap();
    assert_eq!(
        broadcast.to_vec::<f32>().unwrap(),
        [0.0, 1.0, 2.0, 0.0, 3.0, 4.0]
    );

    let mut column = floats(&[0.0; 6], &[2, 3]);
    column
        .masked_scatter_(
            &flags(&[false, true], &[2, 1]),
            &floats(&[7.0, 8.0, 9.0], &[3]),
        )
        .unwrap();
    assert_eq!(
        column.to_vec::<f32>().unwrap(),
        [0.0, 0.0, 0.0, 7.0, 8.0, 9.0]
    );

    // A source in any layout is read in its logical row-major order.
    let stored = floats(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let transposed = stored.transpose(0, 1).unwrap();
    let mut strided = floats(&[0.0; 6], &[6]);
    strided
        .masked_scatter_(&flags(&[true; 6], &[6]), &transposed)
        .unwrap();
    assert_eq!(
        strided.to_vec::<f32>().unwrap(),
        [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
}

#[test]
fn copies_i64_and_bool_by_width_and_handles_scalars_all_false_and_empty() {
    let mut wide = ints(&[0, 0, 0], &[3]);
    wide.masked_scatter_(
        &flags(&[true, false, true], &[3]),
        &ints(&[i64::MAX, 16_777_217, 5], &[3]),
    )
    .unwrap();
    assert_eq!(wide.to_vec::<i64>().unwrap(), [i64::MAX, 0, 16_777_217]);

    let mut bytes = Tensor::from_bool_slice(&[false, false, false]).unwrap();
    bytes
        .masked_scatter_(
            &flags(&[false, true, true], &[3]),
            &Tensor::from_bool_slice(&[true, true]).unwrap(),
        )
        .unwrap();
    assert_eq!(bytes.to_vec::<Bool>().unwrap(), [Bool(0), Bool(1), Bool(1)]);

    let mut scalar = floats(&[3.0], &[]);
    scalar
        .masked_scatter_(&flags(&[true], &[]), &floats(&[8.0, 9.0], &[2]))
        .unwrap();
    assert_eq!(scalar.to_vec::<f32>().unwrap(), [8.0]);

    let mut none = floats(&[1.0, 2.0], &[2]);
    none.masked_scatter_(&flags(&[false, false], &[2]), &Tensor::zeros(&[0]).unwrap())
        .unwrap();
    assert_eq!(none.to_vec::<f32>().unwrap(), [1.0, 2.0]);

    let mut empty = Tensor::zeros(&[0, 3]).unwrap();
    empty
        .masked_scatter_(&flags(&[true, false, true], &[3]), &floats(&[], &[0]))
        .unwrap();
    assert_eq!(empty.shape(), &[0, 3]);
}

#[test]
fn unselected_nan_infinity_and_negative_zero_are_copied() {
    let mut target = floats(&[f32::NAN, -0.0, f32::INFINITY, 1.0], &[4]);
    target
        .masked_scatter_(
            &flags(&[false, false, false, true], &[4]),
            &floats(&[-0.0], &[1]),
        )
        .unwrap();
    assert_eq!(
        bits(&target),
        f32_bits(&[f32::NAN, -0.0, f32::INFINITY, -0.0])
            .iter()
            .enumerate()
            .map(|(slot, bits)| if slot == 0 { f32::NAN.to_bits() } else { *bits })
            .collect::<Vec<_>>()
    );
}

#[test]
fn errors_come_before_the_target_is_touched_and_only_the_mask_is_evaluated() {
    let mut target = floats(&[1.0, 2.0, 3.0], &[3]);
    let before = pointer(&target);
    let ok_source = floats(&[1.0, 2.0, 3.0], &[3]);
    let short = floats(&[9.0], &[1]);
    let all = flags(&[true, true, true], &[3]);
    let kind = |result: Result<(), crate::TensorError>| result.unwrap_err().kind();

    assert_eq!(kind(target.masked_scatter_(&all, &short)), ErrorKind::Shape);
    assert_eq!(
        kind(target.masked_scatter_(&floats(&[1.0; 3], &[3]), &ok_source)),
        ErrorKind::Dtype
    );
    assert_eq!(
        kind(target.masked_scatter_(&all, &ints(&[1, 2, 3], &[3]))),
        ErrorKind::Dtype
    );
    assert_eq!(
        kind(target.masked_scatter_(&flags(&[true; 6], &[2, 3]), &ok_source)),
        ErrorKind::Shape,
        "the target never expands"
    );
    assert_eq!(pointer(&target), before);
    assert_eq!(target.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0]);

    let pending_source = floats(&[1.0; 4], &[4])
        .add(&floats(&[1.0; 4], &[4]))
        .unwrap();
    let pending_mask = floats(&[1.0; 4], &[4])
        .gt(&floats(&[0.0; 4], &[4]))
        .unwrap();
    assert!(!pending_source.value().is_ready() && !pending_mask.value().is_ready());
    let mut base = floats(&[0.0; 4], &[4]);
    base.masked_scatter_(&pending_mask, &pending_source)
        .unwrap();
    assert!(
        pending_mask.value().is_ready(),
        "the mask is the evaluated input"
    );
    assert_eq!(base.to_vec::<f32>().unwrap(), [2.0; 4]);

    // A failing mask producer fails the call and leaves the target alone.
    // (An out-of-range gather index fails at realization; `x / 0` is `inf`.)
    let failing = floats(&[1.0], &[1])
        .gather(0, &Tensor::from_slice(&[9i64]).unwrap())
        .unwrap()
        .gt(&floats(&[0.0], &[1]))
        .unwrap();
    let mut one = floats(&[5.0], &[1]);
    assert_eq!(
        kind(one.masked_scatter_(&failing, &floats(&[1.0], &[1]))),
        ErrorKind::Index
    );
    assert_eq!(one.to_vec::<f32>().unwrap(), [5.0]);
}

#[test]
fn multi_block_masks_match_the_definition_for_every_team_and_density() {
    let len = 3 * BLOCK + 123;
    let target: Vec<f32> = (0..len).map(|slot| slot as f32 * 0.5).collect();
    let source: Vec<f32> = (0..len + 7).map(|slot| 1000.0 + slot as f32).collect();

    for percent in [1usize, 50, 99] {
        let mask = pattern(len, percent);
        let expected = f32_bits(&naive(&target, &mask, &source));
        for strided in [false, true] {
            for (schedule, workers) in teams() {
                let runtime = forced("masked_scatter_cpu", schedule, workers);
                runtime.enter(|| {
                    let mut out = floats(&target, &[len]);
                    let wide = floats(&source, &[source.len()]);

                    // A strided source is the even-indexed view of a doubled vector.
                    let doubled: Vec<f32> =
                        source.iter().flat_map(|&value| [value, -1.0]).collect();
                    let view = floats(&doubled, &[source.len(), 2]).select(1, 0).unwrap();
                    let used = if strided { &view } else { &wide };
                    out.masked_scatter_(&flags(&mask, &[len]), used).unwrap();
                    assert_eq!(
                        bits(&out),
                        expected,
                        "{percent}% {schedule} strided={strided}"
                    );
                });

                if workers > 1 {
                    assert!(
                        runtime
                            .selected_paths()
                            .iter()
                            .any(|path| path.name == "masked_scatter_cpu"
                                && path.workers() == workers),
                        "{schedule}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_mask_that_no_longer_matches_its_count_is_reported_not_trusted() {
    let mask = [1u8, 0, 1, 1, 0, 0, 1, 0];
    let target: Vec<u32> = (100..108).collect();
    let source: Vec<u32> = (0..4).collect();
    let layout = Layout::from_shape(&[4], 4).unwrap();
    let strides: [&[isize]; 2] = [&[4], &[1]];

    for (counts, clean) in [([4u32], true), ([3], false), ([5], false)] {
        for packed in [true, false] {
            let geometry = Geometry {
                shape: &[8],
                strides,
                bases: [0, 0],
                positions: 8,
                counts: &counts,
                count: counts[0] as usize,
                source: SourceLayout {
                    layout: &layout,
                    packed,
                },
            };

            // Quotas above the source's four elements are clamped, never read past it.
            let first = FirstFailure::new();
            let mut output = [0xffff_ffffu32; 8];
            let operands = Operands {
                target: target.as_ptr().cast(),
                mask: mask.as_ptr(),
                source: source.as_ptr().cast(),
                output: output.as_mut_ptr().cast(),
            };

            let geometry = Geometry {
                count: geometry.count.min(source.len()),
                ..geometry
            };

            // SAFETY: one block of eight positions over live arrays.
            unsafe { write_blocks(&geometry, 4, (operands, (0, 1), &first)) };

            assert_eq!(
                first.get().is_none(),
                clean,
                "claimed {counts:?} packed={packed}"
            );
            if clean {
                assert_eq!(output, [0, 101, 1, 2, 104, 105, 3, 107]);
            }
        }
    }
}

#[test]
fn a_failed_call_leaves_a_tracked_non_leaf_and_a_leaf_alone() {
    let mut leaf = track(&[1.0, 2.0], &[2]);
    assert_eq!(
        leaf.masked_scatter_(&flags(&[true, false], &[2]), &floats(&[5.0], &[1]))
            .unwrap_err()
            .kind(),
        ErrorKind::Gradient
    );
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 2.0]);

    let source = track(&[1.0, 2.0], &[2]);
    let mut derived = source.mul(&floats(&[2.0, 3.0], &[2])).unwrap();
    derived
        .masked_scatter_(&flags(&[true, false], &[2]), &floats(&[5.0], &[1]))
        .unwrap();
    derived.sum().unwrap().backward().unwrap();

    assert_eq!(source.grad().unwrap().to_vec::<f32>().unwrap(), [0.0, 3.0]);
}

#[test]
fn backward_zeroes_the_selected_target_and_routes_consumed_source_elements_in_order() {
    let base = track(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let src = track(&[10.0, 20.0, 30.0, 40.0], &[2, 2]);
    let mut out = base.add(&floats(&[0.0; 4], &[4])).unwrap();

    out.masked_scatter_(&flags(&[true, false, true, false], &[4]), &src)
        .unwrap();
    out.backward_with(BackwardOptions {
        seed: Some(floats(&[0.5, 2.0, -0.0, f32::NAN], &[4])),
        retain: false,
    })
    .unwrap();

    let base_grad = base.grad().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(base_grad[0].to_bits(), 0.0f32.to_bits());
    assert_eq!(base_grad[1], 2.0);
    assert_eq!(base_grad[2].to_bits(), 0.0f32.to_bits());
    assert!(base_grad[3].is_nan());

    let src_grad = src.grad().unwrap();
    assert_eq!(src_grad.shape(), &[2, 2]);
    let values = src_grad.to_vec::<f32>().unwrap();
    assert_eq!(values[0], 0.5);
    assert_eq!(values[1].to_bits(), (-0.0f32).to_bits());
    assert_eq!(
        values[2].to_bits(),
        0.0f32.to_bits(),
        "unconsumed source elements get +0"
    );
    assert_eq!(values[3].to_bits(), 0.0f32.to_bits());
}

#[test]
fn backward_is_identical_for_every_team_over_several_blocks_and_a_broadcast_mask() {
    let len = 3 * BLOCK + 17;
    let mask = pattern(len, 40);
    let count = mask.iter().filter(|&&selected| selected).count();
    let seed: Vec<f32> = (0..len)
        .map(|slot| (slot % 29) as f32 * 0.25 - 3.0)
        .collect();
    let selected: Vec<f32> = seed
        .iter()
        .zip(&mask)
        .filter(|&(_, &keep)| keep)
        .map(|(&value, _)| value)
        .collect();
    let mut want_source = selected.clone();
    want_source.resize(count + 11, 0.0);
    let want_base: Vec<f32> = seed
        .iter()
        .zip(&mask)
        .map(|(&value, &keep)| if keep { 0.0 } else { value })
        .collect();

    for (schedule, workers) in teams() {
        let runtime = forced("masked_scatter_cpu", schedule, workers);
        runtime.enter(|| {
            let base = track(&vec![1.0; len], &[len]);
            let src = track(&vec![2.0; count + 11], &[count + 11]);
            let mut out = base.add(&floats(&vec![0.0; len], &[len])).unwrap();
            out.masked_scatter_(&flags(&mask, &[len]), &src).unwrap();
            out.backward_with(BackwardOptions {
                seed: Some(floats(&seed, &[len])),
                retain: false,
            })
            .unwrap();

            assert_eq!(
                bits(&base.grad().unwrap()),
                f32_bits(&want_base),
                "{schedule}"
            );
            assert_eq!(
                bits(&src.grad().unwrap()),
                f32_bits(&want_source),
                "{schedule}"
            );
        });
    }

    // A broadcast mask counts its repeats: [2,3] target, row mask [3].
    let base = track(&[0.0; 6], &[2, 3]);
    let src = track(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5]);
    let mut out = base.add(&floats(&[0.0; 6], &[2, 3])).unwrap();
    out.masked_scatter_(&flags(&[false, true, true], &[3]), &src)
        .unwrap();
    out.backward_with(BackwardOptions {
        seed: Some(floats(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])),
        retain: false,
    })
    .unwrap();

    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 0.0, 0.0, 4.0, 0.0, 0.0]
    );
    assert_eq!(
        src.grad().unwrap().to_vec::<f32>().unwrap(),
        [2.0, 3.0, 5.0, 6.0, 0.0]
    );
}

#[test]
fn a_launch_failure_leaves_the_target_unchanged() {
    use crate::ops::shared::tests::test_support::unlaunchable;
    let runtime = unlaunchable("masked_scatter_cpu");
    runtime.enter(|| {
        let len = 3 * BLOCK + 5;
        let mut target = floats(&vec![1.0; len], &[len]);
        let before = pointer(&target);
        let mask = flags(&pattern(len, 50), &[len]);
        let source = floats(&vec![2.0; len], &[len]);
        let error = target.masked_scatter_(&mask, &source).unwrap_err();

        assert_eq!(error.kind(), ErrorKind::Catalog);
        assert_eq!(pointer(&target), before);
        assert_eq!(target.to_vec::<f32>().unwrap(), vec![1.0; len]);
    });
}

#[test]
fn a_failed_update_keeps_a_leaf_generation_and_a_good_one_bumps_it() {
    let mut leaf = track(&[1.0, 2.0], &[2]);
    let _guard = crate::gradtrack::no_grad();
    let before = generation(&leaf);

    // The mask selects two positions but the source holds one element.
    assert!(
        leaf.masked_scatter_(&flags(&[true, true], &[2]), &floats(&[1.0], &[1]))
            .is_err()
    );
    assert_eq!(generation(&leaf), before);
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 2.0]);

    leaf.masked_scatter_(&flags(&[false, true], &[2]), &floats(&[9.0], &[1]))
        .unwrap();
    assert!(generation(&leaf) > before);
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 9.0]);
}
