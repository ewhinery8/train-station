pub(in crate::ops) mod dtype;

use crate::dtype::Bool;
use crate::error::ErrorKind;
use crate::ops::IndexSpec;
use crate::ops::shared::tests::test_support::{
    bits, floats, forced, index_message, ints, listed_workers, teams,
};
use crate::tensor::Tensor;
use crate::tests::Arm;

mod empty;

fn naive_rows(source: &[f32], index: &[i64], shape: (usize, usize)) -> Vec<f32> {
    let (columns, width) = shape;
    // `gather(1, index)` of a [rows, columns] source with an index of [rows, width].
    index
        .chunks(width)
        .enumerate()
        .flat_map(|(row, picks)| {
            picks
                .iter()
                .map(move |&pick| source[row * columns + pick as usize])
        })
        .collect()
}

#[test]
fn gathers_along_each_axis_with_repeats_and_longer_index() {
    let source = floats(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let columns = source.gather(1, &ints(&[2, 2, 0, 1], &[2, 2])).unwrap();
    assert_eq!(columns.shape(), &[2, 2]);
    assert_eq!(columns.to_vec::<f32>().unwrap(), [3.0, 3.0, 4.0, 5.0]);
    assert_eq!(
        source
            .gather(-1, &ints(&[2, 2, 0, 1], &[2, 2]))
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [3.0, 3.0, 4.0, 5.0]
    );

    // The index may be longer than the source along `dim`.
    let rows = source
        .gather(0, &ints(&[1, 0, 1, 0, 1, 1, 0, 0, 1], &[3, 3]))
        .unwrap();
    assert_eq!(rows.shape(), &[3, 3]);
    assert_eq!(
        rows.to_vec::<f32>().unwrap(),
        [4.0, 2.0, 6.0, 1.0, 5.0, 6.0, 1.0, 2.0, 6.0]
    );
}

#[test]
fn copies_i64_and_bool_by_width_and_scalars_count_as_rank_one() {
    let wide = ints(&[i64::MAX, i64::MIN, 7], &[3]);
    let picked = wide.gather(0, &ints(&[1, 0, 0, 2], &[4])).unwrap();
    assert_eq!(
        picked.to_vec::<i64>().unwrap(),
        [i64::MIN, i64::MAX, i64::MAX, 7]
    );

    let bytes = Tensor::from_bool_slice(&[true, false, true]).unwrap();
    let picked = bytes.gather(0, &ints(&[2, 1], &[2])).unwrap();
    assert_eq!(picked.to_vec::<Bool>().unwrap(), [Bool(1), Bool(0)]);

    let scalar = floats(&[9.0], &[]);
    let zero_d = scalar.gather(0, &ints(&[0], &[])).unwrap();
    assert_eq!(zero_d.shape(), &[] as &[usize]);
    assert_eq!(zero_d.to_vec::<f32>().unwrap(), [9.0]);
    let repeated = scalar.gather(-1, &ints(&[0, 0, 0], &[3])).unwrap();
    assert_eq!(repeated.to_vec::<f32>().unwrap(), [9.0; 3]);

    let vector = floats(&[5.0, 6.0], &[2]);
    let picked = vector.gather(0, &ints(&[1], &[])).unwrap();
    assert_eq!(picked.shape(), &[] as &[usize]);
    assert_eq!(picked.to_vec::<f32>().unwrap(), [6.0]);

    assert_eq!(
        scalar
            .gather(0, &ints(&[1], &[]))
            .unwrap()
            .to_vec::<f32>()
            .unwrap_err()
            .kind(),
        ErrorKind::Index
    );
}

#[test]
fn shape_dtype_and_dimension_errors_come_before_evaluation() {
    let pending = floats(&[1.0, 2.0, 3.0, 4.0], &[2, 2])
        .add(&floats(&[1.0; 4], &[2, 2]))
        .unwrap();
    assert!(!pending.value().is_ready());

    let index = ints(&[0, 1], &[1, 2]);
    assert_eq!(
        pending.gather(2, &index).map(|_| ()).unwrap_err().kind(),
        ErrorKind::Index
    );
    assert_eq!(
        pending.gather(-3, &index).map(|_| ()).unwrap_err().kind(),
        ErrorKind::Index
    );

    let rank = ints(&[0, 1], &[2]);
    assert_eq!(
        pending.gather(0, &rank).map(|_| ()).unwrap_err().kind(),
        ErrorKind::Shape
    );

    let wide = ints(&[0; 6], &[3, 2]);
    assert_eq!(
        pending.gather(1, &wide).map(|_| ()).unwrap_err().kind(),
        ErrorKind::Shape
    );

    // An index longer than the source along `dim` fits; along another axis it does not.
    assert!(pending.gather(0, &wide).is_ok());

    let floats_index = floats(&[0.0, 1.0], &[1, 2]);
    assert_eq!(
        pending
            .gather(0, &floats_index)
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );

    let empty_floats = Tensor::zeros(&[0, 2]).unwrap();
    assert_eq!(pending.gather(0, &empty_floats).unwrap().shape(), &[0, 2]);

    // An index without elements gathers nothing and is not compared with the source.
    let empty = pending.gather(0, &ints(&[], &[0])).unwrap();
    assert_eq!(empty.shape(), &[0]);
    assert!(!pending.value().is_ready(), "no check realized the source");
}

#[test]
fn strided_index_views_gather_in_logical_order() {
    let source: Vec<f32> = (0..12).map(|value| value as f32 * 10.0).collect();
    let source_tensor = floats(&source, &[3, 4]);
    let values = [3i64, 0, 2, 1, 2, 2];
    let base = ints(&values, &[3, 2]);

    // Transposed [2, 3] view of a [3, 2] index.
    let transposed = base.transpose(0, 1).unwrap();
    let got = source_tensor.gather(1, &transposed).unwrap();
    let logical = [3i64, 2, 2, 0, 1, 2];
    let expected: Vec<f32> = (0..2)
        .flat_map(|row| (0..3).map(move |col| (row, col)))
        .map(|(row, col)| source[row * 4 + logical[row * 3 + col] as usize])
        .collect();
    assert_eq!(got.to_vec::<f32>().unwrap(), expected);

    // Reversed and sliced views.
    let reversed = ints(&[0, 1, 2, 3], &[4])
        .index(&[IndexSpec::Slice {
            start: None,
            end: None,
            step: -1,
        }])
        .unwrap();
    let line = floats(&[1.0, 2.0, 3.0, 4.0], &[4]);
    assert_eq!(
        line.gather(0, &reversed).unwrap().to_vec::<f32>().unwrap(),
        [4.0, 3.0, 2.0, 1.0]
    );

    let sliced = ints(&[9, 9, 3, 2, 1, 9], &[6])
        .index(&[IndexSpec::Slice {
            start: Some(2),
            end: Some(5),
            step: 1,
        }])
        .unwrap();
    assert_eq!(
        line.gather(0, &sliced).unwrap().to_vec::<f32>().unwrap(),
        [4.0, 3.0, 2.0]
    );
}

#[test]
fn indices_above_the_f32_integer_range_address_the_right_element() {
    // 2^24 + 1 and 2^24 + 3 are not representable in F32: a round trip would read 2^24 and 2^24 + 4.
    let length = (1usize << 24) + 17;
    let source = Tensor::from_iter((0..length).map(|slot| slot as f32), &[length]).unwrap();

    let picked = source
        .gather(0, &ints(&[16_777_217, 16_777_219, 16_777_232], &[3]))
        .unwrap();
    let expected = [16_777_217usize, 16_777_219, 16_777_232].map(|slot| slot as f32);
    assert_eq!(picked.to_vec::<f32>().unwrap(), expected);

    let probe = source
        .gather(0, &ints(&[16_777_216, 16_777_220], &[2]))
        .unwrap();
    assert_eq!(probe.to_vec::<f32>().unwrap(), [16_777_216.0, 16_777_220.0]);
}

#[test]
fn out_of_range_indices_fail_at_the_lowest_position_for_every_team() {
    let width = 400usize;
    let rows = 400usize;
    let values: Vec<f32> = (0..rows * width).map(|slot| slot as f32).collect();

    for (schedule, workers) in teams() {
        let runtime = forced("gather_cpu", schedule, workers);

        runtime.enter(|| {
            let source = floats(&values, &[rows, width]);

            for bad in [width as i64, -1, i64::MAX, i64::MIN] {
                let mut picks = vec![1i64; rows * width];
                picks[rows * width - 1] = bad;
                picks[rows * width - 3] = bad ^ 1;
                let index = ints(&picks, &[rows, width]);

                let gathered = source.gather(1, &index).unwrap();
                let text = index_message(gathered.to_vec::<f32>().unwrap_err());

                assert_eq!(
                    text,
                    format!(
                        "gather(): index {} is out of bounds for dimension 1 with size {width}",
                        bad ^ 1
                    ),
                    "{schedule}"
                );
                assert!(
                    !gathered.value().is_ready(),
                    "the failed output is not published"
                );
                assert_eq!(index_message(gathered.to_vec::<f32>().unwrap_err()), text);
            }
        });

        let selected = runtime.selected_paths();
        assert!(
            selected
                .iter()
                .any(|path| path.name == "gather_cpu" && path.workers() == workers)
        );
    }
}

#[test]
fn every_team_gathers_identical_bytes() {
    let (rows, width) = (300usize, 300usize);
    let values: Vec<f32> = (0..rows * width).map(|slot| (slot as f32).sin()).collect();
    let picks: Vec<i64> = (0..rows * width)
        .map(|slot| ((slot * 7 + slot / 3) % width) as i64)
        .collect();
    let expected = naive_rows(&values, &picks, (width, width));

    for (schedule, workers) in teams() {
        let runtime = forced("gather_cpu", schedule, workers);

        runtime.enter(|| {
            let got = floats(&values, &[rows, width])
                .gather(1, &ints(&picks, &[rows, width]))
                .unwrap();

            assert_eq!(
                bits(&got),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        });

        assert!(
            runtime
                .selected_paths()
                .iter()
                .any(|path| path.workers() == workers)
        );
    }
}

#[test]
fn backward_sums_duplicates_in_ascending_order_for_every_team() {
    let (rows, width) = (128usize, 160usize);
    let values: Vec<f32> = (0..rows * width).map(|slot| slot as f32).collect();
    // Every row sends many positions to few slots; the seed has mixed magnitudes so order matters.
    let picks: Vec<i64> = (0..rows * width)
        .map(|slot| ((slot * 5) % 7) as i64)
        .collect();
    let seed: Vec<f32> = (0..rows * width)
        .map(|slot| {
            if slot % 11 == 0 {
                1.0e8
            } else {
                (slot % 13) as f32 * 0.1 + 1.0e-3
            }
        })
        .collect();
    let mut reference: Option<Vec<u32>> = None;

    for (schedule, workers) in teams() {
        let runtime = forced("gather_cpu", schedule, workers);

        let grad = runtime.enter(|| {
            let source = floats(&values, &[rows, width]).requires_grad(true).unwrap();
            let out = source.gather(1, &ints(&picks, &[rows, width])).unwrap();

            out.backward_with(crate::BackwardOptions {
                seed: Some(floats(&seed, &[rows, width])),
                retain: false,
            })
            .unwrap();

            bits(&source.grad().unwrap())
        });

        let mut expected = vec![0.0f32; rows * width];
        for row in 0..rows {
            for j in 0..width {
                let slot = row * width + picks[row * width + j] as usize;
                expected[slot] += seed[row * width + j];
            }
        }

        assert_eq!(
            grad,
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            "{schedule}"
        );

        match &reference {
            None => reference = Some(grad),
            Some(first) => assert_eq!(&grad, first),
        }
    }
}

#[test]
fn backward_keeps_nan_and_infinity_and_turns_a_lone_negative_zero_into_positive_zero() {
    let source = floats(&[1.0, 2.0, 3.0, 4.0], &[4])
        .requires_grad(true)
        .unwrap();
    let out = source.gather(0, &ints(&[0, 1, 1, 2], &[4])).unwrap();
    let seed = floats(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0], &[4]);

    out.backward_with(crate::BackwardOptions {
        seed: Some(seed),
        retain: false,
    })
    .unwrap();

    let grad = source.grad().unwrap().to_vec::<f32>().unwrap();
    assert!(grad[0].is_nan());
    assert!(grad[1].is_nan(), "inf + -inf");
    assert_eq!(
        grad[2].to_bits(),
        0.0f32.to_bits(),
        "0 + -0 is +0, as scatter_add into zeros"
    );
    assert_eq!(grad[3].to_bits(), 0.0f32.to_bits());

    let both = floats(&[0.0; 2], &[2]).requires_grad(true).unwrap();
    both.gather(0, &ints(&[0, 0], &[2]))
        .unwrap()
        .backward_with(crate::BackwardOptions {
            seed: Some(floats(&[f32::INFINITY, 1.0], &[2])),
            retain: false,
        })
        .unwrap();
    assert_eq!(
        both.grad().unwrap().to_vec::<f32>().unwrap(),
        [f32::INFINITY, 0.0]
    );
}

#[test]
fn backward_checks_the_index_even_when_the_forward_never_ran() {
    for (schedule, workers) in teams() {
        let runtime = forced("gather_cpu", schedule, workers);
        runtime.enter(|| {
            let source = floats(&vec![1.0; 600 * 100], &[600, 100])
                .requires_grad(true)
                .unwrap();
            let mut picks = vec![3i64; 600 * 100];
            picks[600 * 100 - 1] = -5;
            let out = source.gather(1, &ints(&picks, &[600, 100])).unwrap();

            assert!(!out.value().is_ready());
            let seed = floats(&vec![1.0; 600 * 100], &[600, 100]);

            let error = out
                .backward_with(crate::BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap_err();

            assert_eq!(
                index_message(error),
                "gather(): index -5 is out of bounds for dimension 1 with size 100"
            );
            assert!(
                source.grad().is_none(),
                "a failed backward publishes no gradient"
            );
        });
    }
}

/// Allocation calls of one warm forward and one warm adjoint on a `side * side` source.
fn warm_hits(side: usize) -> (usize, usize) {
    let source = floats(&vec![1.0; side * side], &[side, side]);
    let index = ints(
        &(0..side * side)
            .map(|slot| (slot % side) as i64)
            .collect::<Vec<_>>(),
        &[side, side],
    );
    let seed = floats(&vec![1.0; side * side], &[side, side]);

    let adjoint = || super::backward::gather_adjoint(&seed, &index, (&[side, side], 1)).unwrap();
    source.gather(1, &index).unwrap().eval().unwrap();
    adjoint().eval().unwrap();

    let probe = Arm::new();
    let out = source.gather(1, &index).unwrap();
    out.eval().unwrap();
    let forward = probe.hits();
    drop(probe);
    drop(out);

    let probe = Arm::new();
    let gradient = adjoint();
    gradient.eval().unwrap();

    (forward, probe.hits())
}

#[test]
fn allocation_calls_do_not_scale_with_the_gathered_elements() {
    // The output is one pool checkout; no per-element or per-row buffer exists.
    let (small_forward, small_backward) = warm_hits(8);
    let (large_forward, large_backward) = warm_hits(96);

    assert_eq!(small_forward, large_forward);
    assert_eq!(small_backward, large_backward);
    assert!(
        small_forward <= 6,
        "forward made {small_forward} allocation calls"
    );
    assert!(
        small_backward <= 4,
        "adjoint made {small_backward} allocation calls"
    );
}

#[test]
fn an_expanded_scalar_cotangent_counts_repeats() {
    let source = floats(&[1.0, 2.0, 3.0], &[3]).requires_grad(true).unwrap();
    let out = source.gather(0, &ints(&[2, 2, 0, 2], &[4])).unwrap();
    out.sum().unwrap().backward().unwrap();

    assert_eq!(
        source.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 0.0, 3.0]
    );
}

/// The traffic estimate counts the elements gathered, not the source they come
/// from: a small gather from a 5 MB table is serial work, a large one a team's.
#[test]
fn teams_follow_the_gathered_traffic_not_the_source() {
    let table = floats(&vec![1.0; 20_000 * 64], &[20_000, 64]);

    for (rows, most) in [(4usize, 1u32), (2_000, 4)] {
        let index = ints(&vec![3; rows * 64], &[rows, 64]);
        let out = table.gather(0, &index).unwrap();
        let listed = listed_workers(&super::GatherCpuKernel, &0, (&[&table, &index], &out));

        assert_eq!(
            listed.iter().copied().max(),
            Some(most),
            "{rows} rows: {listed:?}"
        );
    }
}
