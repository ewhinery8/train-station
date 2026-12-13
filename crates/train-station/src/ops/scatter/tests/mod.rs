pub(super) mod backward;
pub(in crate::ops) mod dtype;

use crate::dtype::Bool;
use crate::error::ErrorKind;
use crate::ops::shared::tests::test_support::{
    NaiveScatter, args, bits, f32_bits, floats, forced, generation, index_message, ints,
    listed_workers, pointer, teams, track, unlaunchable,
};
use crate::tensor::Tensor;

#[test]
fn writes_along_each_axis_and_the_last_logical_write_wins() {
    let base = floats(&[0.0; 6], &[2, 3]);
    let src = floats(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);

    // dim 0: column 0 writes row 1 twice, the later source row wins.
    let out = base
        .scatter(args(0, &ints(&[1, 0, 1, 1, 1, 0], &[2, 3]), &src))
        .unwrap();
    assert_eq!(out.to_vec::<f32>().unwrap(), [0.0, 2.0, 6.0, 4.0, 5.0, 3.0]);

    // dim -1: every row sends three writes to two slots.
    let out = base
        .scatter(args(-1, &ints(&[2, 2, 0, 1, 1, 1], &[2, 3]), &src))
        .unwrap();
    assert_eq!(out.to_vec::<f32>().unwrap(), [3.0, 0.0, 2.0, 0.0, 6.0, 0.0]);

    // The base is a snapshot: the receiver never changes.
    assert_eq!(base.to_vec::<f32>().unwrap(), [0.0; 6]);
}

#[test]
fn matches_the_definition_for_every_axis_with_duplicates_and_a_larger_source() {
    let base: Vec<f32> = (0..24).map(|slot| slot as f32 * 0.5).collect();
    let source: Vec<f32> = (0..60).map(|slot| 100.0 + slot as f32).collect();

    for dim in 0..3usize {
        let index_shape = [2usize, 3, 2];
        let bound = [2usize, 3, 4][dim] as i64;
        let picks: Vec<i64> = (0..12).map(|slot| (slot * 7 % 5) as i64 % bound).collect();

        let naive = NaiveScatter {
            shape: &[2, 3, 4],
            dim,
            index: (&picks, &index_shape),
            source: (&source, &[3, 4, 5]),
        };

        let out = floats(&base, &[2, 3, 4])
            .scatter(args(
                dim as isize,
                &ints(&picks, &index_shape),
                &floats(&source, &[3, 4, 5]),
            ))
            .unwrap();

        assert_eq!(
            bits(&out),
            f32_bits(&naive.forward(&base, false)),
            "dim {dim}"
        );
    }
}

#[test]
fn copies_i64_and_bool_by_width_and_scalars_count_as_rank_one() {
    let base = ints(&[0, 0, 0], &[3]);
    let src = ints(&[i64::MAX, i64::MIN, 16_777_217], &[3]);

    let out = base
        .scatter(args(0, &ints(&[2, 0, 2], &[3]), &src))
        .unwrap();
    assert_eq!(out.to_vec::<i64>().unwrap(), [i64::MIN, 0, 16_777_217]);

    let flags = Tensor::from_bool_slice(&[false, false, false]).unwrap();
    let on = Tensor::from_bool_slice(&[true, true]).unwrap();
    let out = flags.scatter(args(0, &ints(&[1, 2], &[2]), &on)).unwrap();
    assert_eq!(out.to_vec::<Bool>().unwrap(), [Bool(0), Bool(1), Bool(1)]);

    let scalar = floats(&[9.0], &[]);
    let out = scalar
        .scatter(args(0, &ints(&[0], &[]), &floats(&[4.0], &[])))
        .unwrap();
    assert_eq!(out.shape(), &[] as &[usize]);
    assert_eq!(out.to_vec::<f32>().unwrap(), [4.0]);

    let mixed = scalar
        .scatter(args(-1, &ints(&[0], &[1]), &floats(&[5.0, 6.0], &[2])))
        .unwrap();
    assert_eq!(mixed.to_vec::<f32>().unwrap(), [5.0]);
}

#[test]
fn shape_dtype_and_dimension_errors_come_before_evaluation() {
    let pending = floats(&[1.0; 6], &[2, 3])
        .add(&floats(&[1.0; 6], &[2, 3]))
        .unwrap();
    assert!(!pending.value().is_ready());

    let src = floats(&[1.0; 6], &[2, 3]);
    let index = ints(&[0, 1, 0], &[1, 3]);
    let kind = |result: Result<Tensor, crate::TensorError>| result.map(|_| ()).unwrap_err().kind();

    assert_eq!(
        kind(pending.scatter(args(2, &index, &src))),
        ErrorKind::Index
    );
    assert_eq!(
        kind(pending.scatter(args(-3, &index, &src))),
        ErrorKind::Index
    );

    // rank, an index larger than the target off the axis, an index larger than the source.
    assert_eq!(
        kind(pending.scatter(args(0, &ints(&[0, 0, 0], &[3]), &src))),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(pending.scatter(args(0, &ints(&[0; 8], &[2, 4]), &src))),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(pending.scatter(args(1, &ints(&[0; 8], &[2, 4]), &src))),
        ErrorKind::Shape,
        "the index is larger than src along dim 1 although the target has room"
    );

    let wide_target = floats(&[0.0; 10], &[2, 5]);
    assert_eq!(
        kind(wide_target.scatter(args(1, &ints(&[0; 8], &[2, 4]), &src))),
        ErrorKind::Shape
    );
    assert!(
        wide_target
            .scatter(args(1, &ints(&[0; 4], &[2, 2]), &src))
            .is_ok(),
        "a source larger than the index is read inside the index's extent"
    );
    assert_eq!(
        kind(pending.scatter(args(0, &floats(&[0.0; 3], &[1, 3]), &src))),
        ErrorKind::Dtype
    );
    assert_eq!(
        kind(pending.scatter(args(0, &index, &ints(&[1; 6], &[2, 3])))),
        ErrorKind::Dtype
    );

    let empty_floats = Tensor::zeros(&[0, 3]).unwrap();
    assert_eq!(
        kind(pending.scatter(args(0, &empty_floats, &src))),
        ErrorKind::Dtype,
        "an index outside I32/I64 is a dtype error even without elements"
    );

    // An empty index writes nothing and is not compared with the shapes.
    let unchanged = pending
        .scatter(args(0, &ints(&[], &[0]), &Tensor::zeros(&[0]).unwrap()))
        .unwrap();
    assert_eq!(unchanged.to_vec::<f32>().unwrap(), [2.0; 6]);
}

#[test]
fn views_scatter_in_logical_order() {
    let stored: Vec<f32> = (0..12).map(|slot| slot as f32).collect();
    let src_stored: Vec<f32> = (0..12).map(|slot| 50.0 + slot as f32).collect();
    let picks: Vec<i64> = vec![1, 0, 1, 2, 2, 0];

    // transposed target [4,3] written along dim 1; transposed source; strided index view.
    let target = floats(&stored, &[3, 4]).transpose(0, 1).unwrap();
    let source = floats(&src_stored, &[3, 4]).transpose(0, 1).unwrap();
    let index = ints(&picks, &[2, 3]).transpose(0, 1).unwrap();
    let out = target.scatter(args(1, &index, &source)).unwrap();

    let logical_target: Vec<f32> = (0..12)
        .map(|slot| stored[(slot % 3) * 4 + slot / 3])
        .collect();
    let logical_source: Vec<f32> = (0..12)
        .map(|slot| src_stored[(slot % 3) * 4 + slot / 3])
        .collect();
    let logical_index: Vec<i64> = (0..6)
        .map(|slot| picks[(slot % 2) * 3 + slot / 2])
        .collect();

    let naive = NaiveScatter {
        shape: &[4, 3],
        dim: 1,
        index: (&logical_index, &[3, 2]),
        source: (&logical_source, &[4, 3]),
    };
    assert_eq!(bits(&out), f32_bits(&naive.forward(&logical_target, false)));

    // An expanded source: one value written everywhere.
    let expanded = floats(&[7.5], &[1]).expand(&[2, 3]).unwrap();
    let out = floats(&[0.0; 6], &[2, 3])
        .scatter(args(1, &ints(&[2, 2, 0, 1, 1, 1], &[2, 3]), &expanded))
        .unwrap();
    assert_eq!(out.to_vec::<f32>().unwrap(), [7.5, 0.0, 7.5, 0.0, 7.5, 0.0]);
}

#[test]
fn nan_infinity_and_negative_zero_are_copied_not_computed() {
    let base = floats(&[f32::NAN, -0.0, f32::INFINITY, 4.0], &[4]);
    let src = floats(&[-0.0, f32::NEG_INFINITY, f32::NAN], &[3]);

    let out = base
        .scatter(args(0, &ints(&[1, 3, 0], &[3]), &src))
        .unwrap();

    assert_eq!(
        bits(&out),
        f32_bits(&[f32::NAN, -0.0, f32::INFINITY, f32::NEG_INFINITY])
            .iter()
            .enumerate()
            .map(|(slot, want)| if slot == 0 { f32::NAN.to_bits() } else { *want })
            .collect::<Vec<_>>()
    );
}

#[test]
fn bad_indices_fail_at_the_lowest_row_major_position_for_every_team() {
    let (rows, width) = (200usize, 150usize);
    for dim in [0isize, 1] {
        let bound = if dim == 0 { rows } else { width } as i64;
        let mut picks: Vec<i64> = (0..rows * width).map(|slot| slot as i64 % bound).collect();

        // Two bad entries: the row-major earlier one (value 77) is not the earlier one
        // in column order, which is the order the workers sweep.
        picks[3 * width + 100] = bound + 77;
        picks[40 * width + 2] = -5;

        let mut message = None;

        for (schedule, workers) in teams() {
            let runtime = forced("scatter_cpu", schedule, workers);
            let error = runtime.enter(|| {
                let src = floats(&vec![1.0; rows * width], &[rows, width]);
                let base = floats(&vec![0.0; rows * width], &[rows, width]);
                let out = base
                    .scatter(args(dim, &ints(&picks, &[rows, width]), &src))
                    .unwrap();
                out.eval().map(|_| ()).unwrap_err()
            });

            let text = index_message(error);
            assert!(text.starts_with("scatter(): index "), "{text}");

            match &message {
                None => message = Some(text),
                Some(first) => assert_eq!(&text, first, "{schedule}"),
            }
        }

        assert_eq!(
            message.unwrap(),
            format!(
                "scatter(): index {} is out of bounds for dimension {} with size {bound}",
                bound + 77,
                dim
            )
        );
    }
}

#[test]
fn a_bad_index_in_the_tail_is_found_when_the_target_is_empty_along_the_axis() {
    let base = Tensor::zeros(&[0, 3]).unwrap();

    let out = base
        .scatter(args(
            0,
            &ints(&[0, 0, 0], &[1, 3]),
            &floats(&[1.0; 3], &[1, 3]),
        ))
        .unwrap();

    assert_eq!(out.eval().map(|_| ()).unwrap_err().kind(), ErrorKind::Index);
}

#[test]
fn every_team_writes_identical_bytes_with_heavy_duplicates() {
    let (rows, width) = (300usize, 200usize);
    let base: Vec<f32> = (0..rows * width).map(|slot| (slot as f32).cos()).collect();
    let source: Vec<f32> = (0..rows * width).map(|slot| (slot as f32).sin()).collect();

    for dim in [0usize, 1] {
        let bound = if dim == 0 { rows } else { width };
        let picks: Vec<i64> = (0..rows * width)
            .map(|slot| ((slot * 31 + slot / 7) % 5 % bound) as i64)
            .collect();

        let naive = NaiveScatter {
            shape: &[rows, width],
            dim,
            index: (&picks, &[rows, width]),
            source: (&source, &[rows, width]),
        };

        let expected = f32_bits(&naive.forward(&base, false));

        for (schedule, workers) in teams() {
            let runtime = forced("scatter_cpu", schedule, workers);
            runtime.enter(|| {
                let out = floats(&base, &[rows, width])
                    .scatter(args(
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
                    .any(|path| path.name == "scatter_cpu" && path.workers() == workers),
                "{schedule}"
            );
        }
    }

    // One column: every worker count writes the same slots in one rank.
    let long: Vec<f32> = (0..5000).map(|slot| slot as f32).collect();
    let picks: Vec<i64> = (0..5000).map(|slot| (slot * 13 % 9) as i64).collect();

    let naive = NaiveScatter {
        shape: &[10],
        dim: 0,
        index: (&picks, &[5000]),
        source: (&long, &[5000]),
    };
    let expected = f32_bits(&naive.forward(&[0.0; 10], false));

    // The listing never offers more workers than columns, so only serial can be forced.
    for (schedule, workers) in teams().into_iter().take(1) {
        let runtime = forced("scatter_cpu", schedule, workers);
        runtime.enter(|| {
            let out = floats(&[0.0; 10], &[10])
                .scatter(args(0, &ints(&picks, &[5000]), &floats(&long, &[5000])))
                .unwrap();
            assert_eq!(bits(&out), expected, "{schedule}");
        });
    }
}

#[test]
fn in_place_failure_keeps_the_untracked_handle_aliases_and_bytes() {
    let original = floats(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let alias = original.clone();
    let mut target = original.clone();
    let before = pointer(&target);
    let src = floats(&[9.0, 8.0], &[2]);

    for bad in [ints(&[1, 4], &[2]), ints(&[-1, 0], &[2])] {
        let error = target.scatter_(args(0, &bad, &src)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Index);
        assert_eq!(pointer(&target), before);
        assert_eq!(target.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
    }

    assert_eq!(
        target
            .scatter_(args(0, &ints(&[0, 1, 2], &[3]), &src))
            .unwrap_err()
            .kind(),
        ErrorKind::Shape
    );
    assert_eq!(pointer(&target), before);

    target
        .scatter_(args(0, &ints(&[3, 0], &[2]), &src))
        .unwrap();

    assert_eq!(target.to_vec::<f32>().unwrap(), [8.0, 2.0, 3.0, 9.0]);
    assert_eq!(alias.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(original.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn a_source_that_aliases_the_target_reads_the_old_bytes() {
    let mut target = floats(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let view = target
        .slice(0, crate::layout::SliceRange::new(0, 2))
        .unwrap();

    target
        .scatter_(args(0, &ints(&[3, 2], &[2]), &view))
        .unwrap();

    assert_eq!(target.to_vec::<f32>().unwrap(), [1.0, 2.0, 2.0, 1.0]);
}

#[test]
fn a_requires_grad_leaf_cannot_be_scattered_in_place() {
    let mut leaf = floats(&[1.0, 2.0], &[2]).requires_grad(true).unwrap();

    let error = leaf
        .scatter_(args(0, &ints(&[0], &[1]), &floats(&[5.0], &[1])))
        .unwrap_err();

    assert_eq!(error.kind(), ErrorKind::Gradient);
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 2.0]);

    // A non-leaf takes the update and keeps its history.
    let source = floats(&[1.0, 2.0], &[2]).requires_grad(true).unwrap();
    let mut derived = source.mul(&floats(&[2.0, 3.0], &[2])).unwrap();
    derived
        .scatter_(args(0, &ints(&[0], &[1]), &floats(&[5.0], &[1])))
        .unwrap();

    derived.sum().unwrap().backward().unwrap();

    assert_eq!(source.grad().unwrap().to_vec::<f32>().unwrap(), [0.0, 3.0]);
}

#[test]
fn allocation_failure_leaves_the_target_unchanged() {
    use crate::runtime::{BuiltinCpuProvider, Runtime};

    // The target (160 KB) fits the pool; the packed copy a scatter needs does not.
    let policy = crate::memory::MemoryPolicy::bounded(200_000, 100_000).unwrap();

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .memory_policy(policy)
        .build()
        .unwrap();

    runtime.enter(|| {
        let mut target = floats(&vec![1.0; 40_000], &[40_000]);
        let alias = target.clone();
        let src = floats(&[2.0; 4], &[4]);
        let index = ints(&[0, 1, 2, 3], &[4]);
        let before = pointer(&target);

        let error = target.scatter_(args(0, &index, &src)).unwrap_err();

        assert_eq!(error.kind(), ErrorKind::Allocation);
        assert_eq!(pointer(&target), before);
        assert_eq!(target.to_vec::<f32>().unwrap()[..5], [1.0; 5]);
        assert_eq!(alias.to_vec::<f32>().unwrap()[..5], [1.0; 5]);
    });
}

#[test]
fn teams_follow_the_written_traffic_and_never_exceed_the_columns() {
    let base = floats(&vec![1.0; 20_000 * 64], &[20_000, 64]);
    let src = floats(&vec![1.0; 2_000 * 64], &[2_000, 64]);
    let index = ints(&vec![3; 2_000 * 64], &[2_000, 64]);

    let out = base.scatter(args(0, &index, &src)).unwrap();
    let listed = listed_workers(&super::ScatterCpuKernel, &0, (&[&base, &index, &src], &out));

    assert_eq!(listed.iter().copied().max(), Some(4), "{listed:?}");

    let single_index = ints(&[3; 4000], &[4000]);
    let single_base = floats(&[0.0; 8], &[8]);
    let single_src = floats(&[1.0; 4000], &[4000]);

    let out = single_base
        .scatter(args(0, &single_index, &single_src))
        .unwrap();
    let listed = listed_workers(
        &super::ScatterCpuKernel,
        &0,
        (&[&single_base, &single_index, &single_src], &out),
    );

    assert_eq!(
        listed.iter().copied().max(),
        Some(1),
        "one column is one rank's work"
    );
}

#[test]
fn indices_above_the_f32_integer_range_address_the_right_element() {
    // Past 2^24 F32 stops counting by one: 16 777 217 reads as 16 777 216 through F32.
    let length = (1usize << 24) + 16;
    let target = Tensor::from_bool_slice(&vec![false; length]).unwrap();
    let far = [16_777_217i64, 16_777_219, 16_777_231];
    let src = Tensor::from_bool_slice(&[true, true, true]).unwrap();

    let out = target.scatter(args(0, &ints(&far, &[3]), &src)).unwrap();
    let flags = out.to_vec::<Bool>().unwrap();

    for (at, flag) in flags.iter().enumerate() {
        assert_eq!(flag.0 != 0, far.contains(&(at as i64)), "slot {at}");
    }
}

#[test]
fn a_launch_failure_leaves_the_target_unchanged() {
    let runtime = unlaunchable("scatter_cpu");

    runtime.enter(|| {
        let mut target = floats(&vec![1.0; 40_000], &[40_000]);
        let alias = target.clone();
        let before = pointer(&target);
        let src = floats(&vec![2.0; 20_000], &[20_000]);
        let index = ints(&(0..20_000).collect::<Vec<i64>>(), &[20_000]);

        let error = target.scatter_(args(0, &index, &src)).unwrap_err();

        assert_eq!(error.kind(), ErrorKind::Catalog);
        assert_eq!(pointer(&target), before);
        assert_eq!(target.to_vec::<f32>().unwrap(), vec![1.0; 40_000]);
        assert_eq!(alias.to_vec::<f32>().unwrap(), vec![1.0; 40_000]);
    });
}

#[test]
fn a_failed_update_keeps_a_leaf_generation_and_a_good_one_bumps_it() {
    let mut leaf = track(&[1.0, 2.0], &[2]);
    let _guard = crate::gradtrack::no_grad();
    let before = generation(&leaf);

    for (index, src) in [
        (ints(&[5], &[1]), floats(&[1.0], &[1])),
        (ints(&[0, 1], &[2]), floats(&[1.0], &[1])),
    ] {
        assert!(leaf.scatter_(args(0, &index, &src)).is_err());
        assert_eq!(generation(&leaf), before);
        assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 2.0]);
    }

    leaf.scatter_(args(0, &ints(&[1], &[1]), &floats(&[9.0], &[1])))
        .unwrap();

    assert!(generation(&leaf) > before);
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 9.0]);
}
