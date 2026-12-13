use crate::BackwardOptions;
use crate::ops::shared::tests::test_support::{
    NaiveScatter, args, bits, f32_bits, floats, forced, index_message, ints, run_backward, teams,
    track,
};

#[test]
fn backward_routes_a_duplicate_destination_to_its_last_writer_only() {
    let base = track(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let src = track(&[10.0, 20.0, 30.0, 40.0, 50.0], &[5]);

    // Slot 1 is written by source 0, 2 and 4: only source 4 (the last) wins.
    let out = base
        .scatter(args(0, &ints(&[1, 3, 1, 3, 1], &[5]), &src))
        .unwrap();

    assert_eq!(out.to_vec::<f32>().unwrap(), [1.0, 50.0, 3.0, 40.0]);

    run_backward(&out, &[0.5, 2.0, 3.0, 5.0], &[4]);

    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        [0.5, 0.0, 3.0, 0.0]
    );
    assert_eq!(
        src.grad().unwrap().to_vec::<f32>().unwrap(),
        [0.0, 0.0, 0.0, 5.0, 2.0],
        "overwritten writes get zero, not the gathered cotangent"
    );
}

#[test]
fn backward_matches_the_definition_for_both_axes_a_larger_source_and_every_team() {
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
        let (want_base, want_source) = naive.gradients(&seed, false);

        for (schedule, workers) in teams() {
            let runtime = forced("scatter_cpu", schedule, workers);
            runtime.enter(|| {
                let base = track(&base_values, &[rows, width]);
                let src = track(&source_values, &[rows + 3, width + 2]);

                let out = base
                    .scatter(args(dim as isize, &ints(&picks, &[rows, width]), &src))
                    .unwrap();

                run_backward(&out, &seed, &[rows, width]);

                assert_eq!(
                    bits(&base.grad().unwrap()),
                    f32_bits(&want_base),
                    "base dim {dim} {schedule}"
                );
                assert_eq!(
                    bits(&src.grad().unwrap()),
                    f32_bits(&want_source),
                    "source dim {dim} {schedule}"
                );
            });
        }
    }
}

#[test]
fn backward_builds_only_the_gradient_that_is_demanded() {
    let src = floats(&[1.0, 2.0, 3.0], &[3]);
    let base = track(&[0.0; 4], &[4]);

    let out = base
        .scatter(args(0, &ints(&[0, 0, 2], &[3]), &src))
        .unwrap();

    run_backward(&out, &[1.0, 2.0, 3.0, 4.0], &[4]);

    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        [0.0, 2.0, 0.0, 4.0]
    );

    let only_src = track(&[5.0, 6.0, 7.0], &[3]);
    let out = floats(&[0.0; 4], &[4])
        .scatter(args(0, &ints(&[3, 3, 1], &[3]), &only_src))
        .unwrap();

    run_backward(&out, &[1.0, 2.0, 3.0, 4.0], &[4]);

    assert_eq!(
        only_src.grad().unwrap().to_vec::<f32>().unwrap(),
        [0.0, 4.0, 2.0]
    );
}

#[test]
fn backward_through_an_expanded_source_sums_the_winning_cotangents() {
    let value = track(&[2.0], &[1]);
    let src = value.expand(&[2, 3]).unwrap();

    let out = floats(&[0.0; 6], &[2, 3])
        .scatter(args(1, &ints(&[0, 0, 1, 2, 2, 2], &[2, 3]), &src))
        .unwrap();

    run_backward(&out, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);

    // winners: (0,1) -> slot (0,0)... row0: writes 0,0,1 -> slot0 last is col1 (g=1), slot1 col2 (g=2);
    // row1: writes 2,2,2 -> slot2 last col2 (g=6): total 1 + 2 + 6.
    assert_eq!(value.grad().unwrap().to_vec::<f32>().unwrap(), [9.0]);
}

#[test]
fn backward_keeps_nan_infinity_and_negative_zero_cotangents() {
    let base = track(&[1.0, 2.0, 3.0], &[3]);
    let src = track(&[4.0, 5.0], &[2]);

    let out = base.scatter(args(0, &ints(&[1, 1], &[2]), &src)).unwrap();

    run_backward(&out, &[f32::NAN, -0.0, f32::INFINITY], &[3]);

    let base_grad = base.grad().unwrap().to_vec::<f32>().unwrap();
    assert!(base_grad[0].is_nan());
    assert_eq!(base_grad[1].to_bits(), 0.0f32.to_bits());
    assert_eq!(base_grad[2], f32::INFINITY);

    let src_grad = src.grad().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(src_grad[0].to_bits(), 0.0f32.to_bits());
    assert_eq!(
        src_grad[1].to_bits(),
        (-0.0f32).to_bits(),
        "a stored -0 stays -0"
    );
}

#[test]
fn backward_checks_the_index_even_when_the_forward_never_ran() {
    for (schedule, workers) in teams() {
        let runtime = forced("scatter_cpu", schedule, workers);
        runtime.enter(|| {
            let base = track(&vec![1.0; 600 * 100], &[600, 100]);
            let src = track(&vec![1.0; 600 * 100], &[600, 100]);
            let mut picks = vec![3i64; 600 * 100];
            picks[600 * 100 - 1] = -5;

            let out = base
                .scatter(args(1, &ints(&picks, &[600, 100]), &src))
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
                "scatter(): index -5 is out of bounds for dimension 1 with size 100"
            );

            assert!(base.grad().is_none() && src.grad().is_none());
        });
    }
}
