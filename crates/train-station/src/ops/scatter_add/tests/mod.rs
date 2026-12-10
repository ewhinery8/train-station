pub(super) mod dtype;

use crate::BackwardOptions;
use crate::error::ErrorKind;
use crate::execution::Value;
use crate::ops::shared::tests::test_support::{
    NaiveScatter, args, bits, f32_bits, floats, forced, generation, index_message, ints,
    run_backward, teams, track,
};
use crate::tensor::Tensor;

#[test]
fn adds_every_source_element_onto_its_slot() {
    let base = floats(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let src = floats(&[10.0, 20.0, 30.0, 40.0, 50.0], &[5]);

    let out = base
        .scatter_add(args(0, &ints(&[1, 3, 1, 3, 1], &[5]), &src))
        .unwrap();

    assert_eq!(out.to_vec::<f32>().unwrap(), [1.0, 92.0, 3.0, 64.0]);
    assert_eq!(base.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);

    let matrix = floats(&[0.0; 6], &[2, 3])
        .scatter_add(args(
            -1,
            &ints(&[2, 2, 0, 1, 1, 1], &[2, 3]),
            &floats(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]),
        ))
        .unwrap();

    assert_eq!(
        matrix.to_vec::<f32>().unwrap(),
        [3.0, 0.0, 3.0, 0.0, 15.0, 0.0]
    );
}

/// The contributions to slot `position % 4` as `position` rises: a small value, then a huge
/// one, then its negative. Added in ascending order the small value is lost to the huge one
/// (`1 + 1e8 = 1e8`) and then cancelled; added in descending order it is kept, so the two
/// orders differ.
fn cancelling(position: usize) -> f32 {
    let huge = 1.0e8 * (1 + position % 4) as f32;
    match position / 4 % 3 {
        0 => 1.0,
        1 => huge,
        _ => -huge,
    }
}

#[test]
fn additions_follow_ascending_logical_order_for_every_team() {
    let (rows, width) = (160usize, 128usize);
    let base: Vec<f32> = (0..rows * width).map(|slot| (slot % 5) as f32).collect();

    for dim in [0usize, 1] {
        let along = |slot: usize| if dim == 0 { slot / width } else { slot % width };
        let picks: Vec<i64> = (0..rows * width)
            .map(|slot| (along(slot) % 4) as i64)
            .collect();
        let source: Vec<f32> = (0..rows * width)
            .map(|slot| cancelling(along(slot)))
            .collect();

        let naive = NaiveScatter {
            shape: &[rows, width],
            dim,
            index: (&picks, &[rows, width]),
            source: (&source, &[rows, width]),
        };
        let expected = f32_bits(&naive.forward(&base, true));

        for (schedule, workers) in teams() {
            let runtime = forced("scatter_add_cpu", schedule, workers);
            runtime.enter(|| {
                let out = floats(&base, &[rows, width])
                    .scatter_add(args(
                        dim as isize,
                        &ints(&picks, &[rows, width]),
                        &floats(&source, &[rows, width]),
                    ))
                    .unwrap();
                assert_eq!(bits(&out), expected, "dim {dim} {schedule}");
            });

            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.name == "scatter_add_cpu" && path.workers() == workers)
            );
        }
    }
}

#[test]
fn signed_zero_nan_and_infinity_follow_ieee_addition() {
    let base = floats(&[-0.0, -0.0, 1.0, f32::INFINITY], &[4]);
    let src = floats(&[-0.0, 0.0, f32::NAN, f32::NEG_INFINITY, 2.0], &[5]);

    let out = base
        .scatter_add(args(0, &ints(&[0, 1, 2, 3, 3], &[5]), &src))
        .unwrap();

    let got = out.to_vec::<f32>().unwrap();
    assert_eq!(got[0].to_bits(), (-0.0f32).to_bits(), "-0 + -0 is -0");
    assert_eq!(got[1].to_bits(), 0.0f32.to_bits(), "-0 + +0 is +0");
    assert!(got[2].is_nan());
    assert!(got[3].is_nan(), "inf + -inf");
}

#[test]
fn dtype_and_shape_errors_come_before_evaluation() {
    let kind = |result: Result<Tensor, crate::TensorError>| result.map(|_| ()).unwrap_err().kind();

    let flags = Tensor::from_bool_slice(&[false, true]).unwrap();
    assert_eq!(
        kind(flags.scatter_add(args(0, &ints(&[0, 1], &[2]), &floats(&[1.0, 2.0], &[2])))),
        ErrorKind::Dtype
    );

    let pending = floats(&[1.0; 4], &[4])
        .add(&floats(&[1.0; 4], &[4]))
        .unwrap();
    assert!(!pending.value().is_ready());

    let src = floats(&[1.0, 2.0], &[2]);
    assert_eq!(
        kind(pending.scatter_add(args(1, &ints(&[0, 1], &[2]), &src))),
        ErrorKind::Index
    );
    assert_eq!(
        kind(pending.scatter_add(args(0, &ints(&[0, 1, 2], &[3]), &src))),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(pending.scatter_add(args(0, &ints(&[0, 1], &[2]), &ints(&[1, 2], &[2])))),
        ErrorKind::Dtype
    );
    assert!(!pending.value().is_ready());

    let empty = pending
        .scatter_add(args(0, &ints(&[], &[0]), &Tensor::zeros(&[0]).unwrap()))
        .unwrap();
    assert_eq!(empty.to_vec::<f32>().unwrap(), [2.0; 4]);
}

#[test]
fn bad_indices_fail_identically_for_every_team_and_leave_the_handle_unchanged() {
    let (rows, width) = (200usize, 150usize);
    let mut message = None;

    for (schedule, workers) in teams() {
        let runtime = forced("scatter_add_cpu", schedule, workers);
        let text = runtime.enter(|| {
            let src = floats(&vec![1.0; rows * width], &[rows, width]);
            let mut picks: Vec<i64> = (0..rows * width).map(|slot| (slot % rows) as i64).collect();
            picks[(rows - 1) * width + width - 1] = rows as i64;
            picks[10 * width + 5] = -1;
            let mut target = floats(&vec![0.0; rows * width], &[rows, width]);
            let before = Value::realize(target.value()).unwrap().as_ptr();

            let error = target
                .scatter_add_(args(0, &ints(&picks, &[rows, width]), &src))
                .unwrap_err();

            assert_eq!(Value::realize(target.value()).unwrap().as_ptr(), before);
            assert_eq!(target.to_vec::<f32>().unwrap(), vec![0.0; rows * width]);

            index_message(error)
        });

        assert_eq!(
            text,
            format!("scatter_add(): index -1 is out of bounds for dimension 0 with size {rows}")
        );

        match &message {
            None => message = Some(text),
            Some(first) => assert_eq!(&text, first, "{schedule}"),
        }
    }
}

#[test]
fn in_place_adds_and_a_leaf_is_rejected() {
    let mut target = floats(&[1.0, 2.0, 3.0], &[3]);
    let alias = target.clone();

    target
        .scatter_add_(args(0, &ints(&[2, 2], &[2]), &floats(&[10.0, 20.0], &[2])))
        .unwrap();

    assert_eq!(target.to_vec::<f32>().unwrap(), [1.0, 2.0, 33.0]);
    assert_eq!(alias.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0]);

    let mut leaf = track(&[1.0], &[1]);
    assert_eq!(
        leaf.scatter_add_(args(0, &ints(&[0], &[1]), &floats(&[1.0], &[1])))
            .unwrap_err()
            .kind(),
        ErrorKind::Gradient
    );
}

#[test]
fn backward_gives_the_base_the_cotangent_and_every_occurrence_its_destination() {
    let base = track(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let src = track(&[10.0, 20.0, 30.0, 40.0, 50.0], &[5]);

    let out = base
        .scatter_add(args(0, &ints(&[1, 3, 1, 3, 1], &[5]), &src))
        .unwrap();

    run_backward(&out, &[0.5, 2.0, 3.0, 5.0], &[4]);

    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        [0.5, 2.0, 3.0, 5.0]
    );
    assert_eq!(
        src.grad().unwrap().to_vec::<f32>().unwrap(),
        [2.0, 5.0, 2.0, 5.0, 2.0],
        "all duplicates contribute"
    );
}

#[test]
fn backward_matches_the_definition_with_a_larger_source_for_every_team() {
    let (rows, width) = (320usize, 200usize);
    let base_values: Vec<f32> = (0..rows * width).map(|slot| slot as f32).collect();
    let source_values: Vec<f32> = (0..(rows + 3) * (width + 2))
        .map(|slot| slot as f32 * 0.25)
        .collect();
    let seed: Vec<f32> = (0..rows * width)
        .map(|slot| {
            if slot % 11 == 0 {
                -0.0
            } else {
                (slot % 13) as f32 * 0.5 + 0.25
            }
        })
        .collect();

    for dim in [0usize, 1] {
        let bound = if dim == 0 { rows } else { width };
        let picks: Vec<i64> = (0..rows * width)
            .map(|slot| ((slot * 17 + slot / 5) % 6 % bound) as i64)
            .collect();

        let naive = NaiveScatter {
            shape: &[rows, width],
            dim,
            index: (&picks, &[rows, width]),
            source: (&source_values, &[rows + 3, width + 2]),
        };
        let (want_base, want_source) = naive.gradients(&seed, true);

        for (schedule, workers) in teams() {
            let runtime = forced("scatter_add_cpu", schedule, workers);
            runtime.enter(|| {
                let base = track(&base_values, &[rows, width]);
                let src = track(&source_values, &[rows + 3, width + 2]);
                let out = base
                    .scatter_add(args(dim as isize, &ints(&picks, &[rows, width]), &src))
                    .unwrap();
                run_backward(&out, &seed, &[rows, width]);

                assert_eq!(
                    bits(&base.grad().unwrap()),
                    f32_bits(&want_base),
                    "base {dim} {schedule}"
                );
                assert_eq!(
                    bits(&src.grad().unwrap()),
                    f32_bits(&want_source),
                    "src {dim} {schedule}"
                );
            });
        }
    }
}

#[test]
fn backward_keeps_nonfinite_and_signed_zero_cotangents_and_checks_a_late_bad_index() {
    let base = track(&[1.0, 2.0], &[2]);
    let src = track(&[3.0, 4.0, 5.0], &[3]);

    let out = base
        .scatter_add(args(0, &ints(&[0, 0, 1], &[3]), &src))
        .unwrap();

    run_backward(&out, &[f32::NAN, -0.0], &[2]);

    let grad = src.grad().unwrap().to_vec::<f32>().unwrap();
    assert!(grad[0].is_nan() && grad[1].is_nan());
    assert_eq!(
        grad[2].to_bits(),
        (-0.0f32).to_bits(),
        "a gathered -0 stays -0"
    );

    for (schedule, workers) in teams() {
        let runtime = forced("scatter_add_cpu", schedule, workers);
        runtime.enter(|| {
            let base = track(&vec![1.0; 600 * 100], &[600, 100]);
            let src = track(&vec![1.0; 600 * 100], &[600, 100]);
            let mut picks = vec![3i64; 600 * 100];
            picks[600 * 100 - 1] = 100;

            let out = base
                .scatter_add(args(1, &ints(&picks, &[600, 100]), &src))
                .unwrap();

            assert!(!out.value().is_ready());

            let error = out
                .backward_with(BackwardOptions {
                    seed: Some(floats(&vec![1.0; 600 * 100], &[600, 100])),
                    retain: false,
                })
                .unwrap_err();

            assert_eq!(
                index_message(error),
                "scatter_add(): index 100 is out of bounds for dimension 1 with size 100"
            );
        });
    }
}

#[test]
fn a_launch_failure_leaves_the_target_unchanged() {
    use crate::ops::shared::tests::test_support::unlaunchable;

    let runtime = unlaunchable("scatter_add_cpu");
    runtime.enter(|| {
        let mut target = floats(&vec![1.0; 40_000], &[40_000]);
        let before = Value::realize(target.value()).unwrap().as_ptr();
        let src = floats(&vec![2.0; 20_000], &[20_000]);
        let index = ints(&(0..20_000).collect::<Vec<i64>>(), &[20_000]);

        let error = target.scatter_add_(args(0, &index, &src)).unwrap_err();

        assert_eq!(error.kind(), ErrorKind::Catalog);
        assert_eq!(Value::realize(target.value()).unwrap().as_ptr(), before);
        assert_eq!(target.to_vec::<f32>().unwrap(), vec![1.0; 40_000]);
    });
}

#[test]
fn a_failed_update_keeps_a_leaf_generation_and_a_good_one_bumps_it() {
    let mut leaf = track(&[1.0, 2.0], &[2]);
    let _guard = crate::gradtrack::no_grad();
    let before = generation(&leaf);

    assert!(
        leaf.scatter_add_(args(0, &ints(&[-1], &[1]), &floats(&[1.0], &[1])))
            .is_err()
    );

    assert_eq!(generation(&leaf), before);
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 2.0]);

    leaf.scatter_add_(args(0, &ints(&[1], &[1]), &floats(&[9.0], &[1])))
        .unwrap();

    assert!(generation(&leaf) > before);
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 11.0]);
}
