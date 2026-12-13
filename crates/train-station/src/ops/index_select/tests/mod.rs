pub(super) mod dtype;

use crate::dtype::Bool;
use crate::error::ErrorKind;
use crate::ops::IndexSpec;
use crate::ops::shared::tests::test_support::{
    bits, floats, forced, index_message, ints, listed_workers, teams,
};
use crate::tensor::Tensor;

mod empty;

/// `index_select` of a row-major `[outer, bound, inner]` source along the middle axis.
fn naive(source: &[f32], dims: (usize, usize, usize), picks: &[i64]) -> Vec<f32> {
    let (outer, bound, inner) = dims;
    let mut out = Vec::new();

    for slab in 0..outer {
        for &pick in picks {
            for i in 0..inner {
                out.push(source[(slab * bound + pick as usize) * inner + i]);
            }
        }
    }

    out
}

#[test]
fn selects_slices_along_each_axis() {
    let source: Vec<f32> = (0..24).map(|value| value as f32).collect();
    let tensor = floats(&source, &[2, 3, 4]);

    for (dim, dims) in [
        (0isize, (1, 2, 12)),
        (1, (2, 3, 4)),
        (2, (6, 4, 1)),
        (-2, (2, 3, 4)),
    ] {
        let bound = dims.1;
        let picks: Vec<i64> = vec![bound as i64 - 1, 0, 0, bound as i64 - 1];

        let got = tensor.index_select(dim, &ints(&picks, &[4])).unwrap();
        let mut shape = vec![2usize, 3, 4];
        shape[if dim < 0 {
            (dim + 3) as usize
        } else {
            dim as usize
        }] = 4;

        assert_eq!(got.shape(), shape.as_slice());
        assert_eq!(
            got.to_vec::<f32>().unwrap(),
            naive(&source, dims, &picks),
            "dim {dim}"
        );
    }

    // A transposed source takes the strided path and agrees with the packed one.
    let flipped = tensor.transpose(0, 2).unwrap();
    let got = flipped.index_select(1, &ints(&[2, 0], &[2])).unwrap();
    assert_eq!(got.shape(), &[4, 2, 2]);

    let mut expected = Vec::new();
    for i in 0..4 {
        for k in [2usize, 0] {
            for j in 0..2 {
                expected.push(source[j * 12 + k * 4 + i]);
            }
        }
    }

    assert_eq!(got.to_vec::<f32>().unwrap(), expected);
}

#[test]
fn dtype_scalar_and_vector_rules() {
    let wide = ints(&[i64::MAX, 2, i64::MIN], &[3]);
    assert_eq!(
        wide.index_select(0, &ints(&[2, 0], &[2]))
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [i64::MIN, i64::MAX]
    );

    let bytes = Tensor::from_bool_slice(&[true, false]).unwrap();
    assert_eq!(
        bytes
            .index_select(0, &ints(&[1, 1, 0], &[3]))
            .unwrap()
            .to_vec::<Bool>()
            .unwrap(),
        [Bool(0), Bool(0), Bool(1)]
    );

    let scalar = floats(&[7.0], &[]);
    let one = scalar.index_select(0, &ints(&[0], &[1])).unwrap();
    assert_eq!(one.shape(), &[] as &[usize]);
    assert_eq!(
        scalar
            .index_select(-1, &ints(&[0], &[]))
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [7.0]
    );
    assert_eq!(
        scalar
            .index_select(0, &ints(&[0, 0], &[2]))
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Shape
    );
    assert_eq!(
        scalar
            .index_select(0, &ints(&[0; 0], &[0]))
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Shape
    );

    let vector = floats(&[1.0, 2.0, 3.0], &[3]);
    let zero_d = vector.index_select(0, &ints(&[2], &[])).unwrap();
    assert_eq!(zero_d.shape(), &[1]);
    assert_eq!(zero_d.to_vec::<f32>().unwrap(), [3.0]);
    assert_eq!(
        vector
            .index_select(0, &ints(&[0; 4], &[2, 2]))
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Index
    );
    assert_eq!(
        vector
            .index_select(0, &floats(&[0.0], &[1]))
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );
    assert_eq!(
        vector
            .index_select(1, &ints(&[0], &[1]))
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Index
    );

    let empty = vector.index_select(0, &ints(&[], &[0])).unwrap();
    assert_eq!(empty.shape(), &[0]);
}

#[test]
fn domain_errors_do_not_realize_inputs() {
    let pending = floats(&[1.0; 4], &[2, 2])
        .add(&floats(&[1.0; 4], &[2, 2]))
        .unwrap();

    assert_eq!(
        pending
            .index_select(5, &ints(&[0], &[1]))
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Index
    );
    assert_eq!(
        pending
            .index_select(0, &floats(&[0.0], &[1]))
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );

    assert!(!pending.value().is_ready());
}

#[test]
fn bad_indices_fail_even_when_the_output_is_empty() {
    let message = |error: crate::TensorError| index_message(error);

    let empty_rows = Tensor::zeros(&[3, 0]).unwrap();
    let out = empty_rows.index_select(0, &ints(&[2, 3], &[2])).unwrap();
    assert_eq!(out.shape(), &[2, 0]);
    assert_eq!(
        message(out.to_vec::<f32>().unwrap_err()),
        "index_select(): index 3 is out of bounds for dimension 0 with size 3"
    );

    let no_rows = Tensor::zeros(&[0, 3]).unwrap();
    let out = no_rows.index_select(1, &ints(&[-1], &[1])).unwrap();
    assert_eq!(out.shape(), &[0, 1]);
    assert_eq!(
        message(out.to_vec::<f32>().unwrap_err()),
        "index_select(): index -1 is out of bounds for dimension 1 with size 3"
    );

    assert!(
        no_rows
            .index_select(1, &ints(&[2, 0], &[2]))
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .is_empty()
    );

    let nothing = floats(&[], &[0]);
    assert_eq!(
        message(
            nothing
                .index_select(0, &ints(&[0], &[1]))
                .unwrap()
                .to_vec::<f32>()
                .unwrap_err()
        ),
        "index_select(): index 0 is out of bounds for dimension 0 with size 0"
    );

    assert!(
        nothing
            .index_select(0, &ints(&[], &[0]))
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn out_of_range_tail_index_fails_identically_for_every_team_and_layout() {
    let (rows, cols) = (512usize, 160usize);
    let values: Vec<f32> = (0..rows * cols).map(|slot| slot as f32).collect();

    for (schedule, workers) in teams() {
        let runtime = forced("index_select_cpu", schedule, workers);

        runtime.enter(|| {
            let packed = floats(&values, &[rows, cols]);
            let strided = packed.transpose(0, 1).unwrap();

            for bad in [rows as i64, -1, i64::MIN] {
                let mut picks: Vec<i64> = (0..2048).map(|slot| (slot % 7) as i64).collect();
                picks[2047] = bad;
                picks[2046] = bad ^ 1;
                let index = ints(&picks, &[2048]);

                let expected = |dim: usize| {
                    format!(
                        "index_select(): index {} is out of bounds for dimension {dim} with size {rows}",
                        bad ^ 1
                    )
                };

                let from_packed = packed.index_select(0, &index).unwrap();
                assert_eq!(index_message(from_packed.to_vec::<f32>().unwrap_err()), expected(0));
                assert!(!from_packed.value().is_ready());

                let from_strided = strided.index_select(1, &index).unwrap();
                assert_eq!(index_message(from_strided.to_vec::<f32>().unwrap_err()), expected(1));
            }

            // Many outer positions: the vector is checked once, up front.
            let mut picks: Vec<i64> = (0..300).map(|slot| (slot % 7) as i64).collect();
            picks[299] = cols as i64;
            let out = packed.index_select(1, &ints(&picks, &[300])).unwrap();

            assert_eq!(
                index_message(out.to_vec::<f32>().unwrap_err()),
                format!("index_select(): index {cols} is out of bounds for dimension 1 with size {cols}")
            );
        });

        assert!(
            runtime
                .selected_paths()
                .iter()
                .any(|path| path.name == "index_select_cpu" && path.workers() == workers),
            "{schedule}"
        );
    }
}

#[test]
fn every_team_selects_identical_bytes_with_a_strided_and_reversed_index() {
    let (rows, cols) = (700usize, 90usize);
    let values: Vec<f32> = (0..rows * cols).map(|slot| (slot as f32).cos()).collect();
    let picks: Vec<i64> = (0..4000).map(|slot| ((slot * 13) % rows) as i64).collect();
    let expected = naive(&values, (1, rows, cols), &picks);
    let expected: Vec<u32> = expected.iter().map(|value| value.to_bits()).collect();

    for (schedule, workers) in teams() {
        let runtime = forced("index_select_cpu", schedule, workers);

        runtime.enter(|| {
            let source = floats(&values, &[rows, cols]);
            let got = source.index_select(0, &ints(&picks, &[4000])).unwrap();
            assert_eq!(bits(&got), expected, "{schedule}");

            // The same picks read through a reversed view of a reversed vector.
            let mut backwards = picks.clone();
            backwards.reverse();
            let reversed = ints(&backwards, &[4000])
                .index(&[IndexSpec::Slice {
                    start: None,
                    end: None,
                    step: -1,
                }])
                .unwrap();
            assert_eq!(bits(&source.index_select(0, &reversed).unwrap()), expected);

            // A column slice of the source is not packed: the walker path.
            let columns = source
                .index(&[
                    IndexSpec::Slice {
                        start: None,
                        end: None,
                        step: 1,
                    },
                    IndexSpec::Slice {
                        start: Some(3),
                        end: Some(40),
                        step: 2,
                    },
                ])
                .unwrap();
            let narrow = columns.index_select(0, &ints(&picks, &[4000])).unwrap();
            let table = &values;
            let narrow_expected: Vec<u32> = picks
                .iter()
                .flat_map(|&pick| {
                    (3..40)
                        .step_by(2)
                        .map(move |col| table[pick as usize * cols + col].to_bits())
                })
                .collect();

            assert_eq!(bits(&narrow), narrow_expected);
        });
    }
}

/// A target past the 1 MiB threshold is zeroed by the team before any slice is
/// added: untouched rows are `+0`, picked rows hold the ascending-order sums.
#[test]
fn a_large_target_zeroed_by_the_team_matches_every_team() {
    let (rows, cols) = (700usize, 400usize);
    let picks: Vec<i64> = (0..90).map(|slot| ((slot * 7) % 13 * 50) as i64).collect();

    let seed: Vec<f32> = (0..picks.len() * cols)
        .map(|slot| {
            if slot % 5 == 0 {
                -0.0
            } else {
                slot as f32 * 0.25 + 1.0
            }
        })
        .collect();

    let mut expected = vec![0.0f32; rows * cols];
    for (k, &pick) in picks.iter().enumerate() {
        for i in 0..cols {
            expected[pick as usize * cols + i] += seed[k * cols + i];
        }
    }
    let expected: Vec<u32> = expected.into_iter().map(f32::to_bits).collect();

    for (schedule, workers) in teams() {
        let runtime = forced("index_select_cpu", schedule, workers);
        let grad = runtime.enter(|| {
            let source = floats(&vec![1.0; rows * cols], &[rows, cols])
                .requires_grad(true)
                .unwrap();
            let out = source
                .index_select(0, &ints(&picks, &[picks.len()]))
                .unwrap();

            out.backward_with(crate::BackwardOptions {
                seed: Some(floats(&seed, out.shape())),
                retain: false,
            })
            .unwrap();

            bits(&source.grad().unwrap())
        });

        assert_eq!(grad, expected, "{schedule}");
    }
}

#[test]
fn backward_adds_slices_in_ascending_order_for_every_team() {
    let (rows, cols) = (300usize, 64usize);
    let picks: Vec<i64> = (0..2000).map(|slot| ((slot * 3) % 11) as i64).collect();

    let seed: Vec<f32> = (0..2000 * cols)
        .map(|slot| {
            if slot % 17 == 0 {
                3.0e7
            } else {
                (slot % 9) as f32 * 0.37 + 1.0e-3
            }
        })
        .collect();

    for (dim, shape) in [(0isize, [rows, cols]), (1, [cols, rows])] {
        let mut reference: Option<Vec<u32>> = None;

        for (schedule, workers) in teams() {
            let runtime = forced("index_select_cpu", schedule, workers);
            let grad = runtime.enter(|| {
                let source = floats(&vec![1.0; rows * cols], &shape)
                    .requires_grad(true)
                    .unwrap();
                let out = source.index_select(dim, &ints(&picks, &[2000])).unwrap();
                let seed_shape: Vec<usize> = out.shape().to_vec();
                let seed_len = seed_shape.iter().product::<usize>();

                out.backward_with(crate::BackwardOptions {
                    seed: Some(floats(&seed[..seed_len], &seed_shape)),
                    retain: false,
                })
                .unwrap();

                bits(&source.grad().unwrap())
            });

            // Independent expectation: add every output slice into its source slice in index order.
            let (outer, bound, inner) = if dim == 0 {
                (1, rows, cols)
            } else {
                (cols, rows, 1)
            };

            let mut expected = vec![0.0f32; rows * cols];
            for slab in 0..outer {
                for (k, &pick) in picks.iter().enumerate() {
                    for i in 0..inner {
                        expected[(slab * bound + pick as usize) * inner + i] +=
                            seed[(slab * picks.len() + k) * inner + i];
                    }
                }
            }

            assert_eq!(
                grad,
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "dim {dim} {schedule}"
            );

            match &reference {
                None => reference = Some(grad),
                Some(first) => assert_eq!(&grad, first),
            }
        }
    }
}

#[test]
fn backward_signed_zero_nonfinite_scalar_and_unobserved_forward() {
    let source = floats(&[1.0, 2.0, 3.0], &[3]).requires_grad(true).unwrap();
    let out = source.index_select(0, &ints(&[0, 1, 1, 2], &[4])).unwrap();
    let seed = floats(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0], &[4]);

    out.backward_with(crate::BackwardOptions {
        seed: Some(seed),
        retain: false,
    })
    .unwrap();

    let grad = source.grad().unwrap().to_vec::<f32>().unwrap();
    assert!(grad[0].is_nan() && grad[1].is_nan());
    assert_eq!(grad[2].to_bits(), 0.0f32.to_bits());

    let scalar = floats(&[4.0], &[]).requires_grad(true).unwrap();
    let out = scalar.index_select(0, &ints(&[0], &[1])).unwrap();
    out.backward().unwrap();
    assert_eq!(scalar.grad().unwrap().to_vec::<f32>().unwrap(), [1.0]);

    let bad = floats(&[1.0; 20], &[4, 5]).requires_grad(true).unwrap();
    let out = bad.index_select(1, &ints(&[0, 5], &[2])).unwrap();

    assert!(!out.value().is_ready());

    let error = out
        .backward_with(crate::BackwardOptions {
            seed: Some(floats(&[1.0; 8], &[4, 2])),
            retain: false,
        })
        .unwrap_err();

    assert_eq!(
        index_message(error),
        "index_select(): index 5 is out of bounds for dimension 1 with size 5"
    );
    assert!(bad.grad().is_none());
}

#[test]
fn an_expanded_scalar_cotangent_counts_repeats() {
    let source = floats(&[1.0; 6], &[2, 3]).requires_grad(true).unwrap();
    let out = source.index_select(1, &ints(&[2, 2, 0], &[3])).unwrap();

    out.sum().unwrap().backward().unwrap();

    assert_eq!(
        source.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 0.0, 2.0, 1.0, 0.0, 2.0]
    );
}

/// The traffic estimate counts the elements picked, not the table they come
/// from: four rows of a 5 MB table are serial work, two thousand rows are a team's.
#[test]
fn teams_follow_the_picked_traffic_not_the_table() {
    let table = floats(&vec![1.0; 20_000 * 64], &[20_000, 64]);

    for (rows, most) in [(4usize, 1u32), (2_000, 4)] {
        let picks = ints(&vec![3; rows], &[rows]);
        let out = table.index_select(0, &picks).unwrap();
        let listed = listed_workers(&super::IndexSelectCpuKernel, &0, (&[&table, &picks], &out));

        assert_eq!(
            listed.iter().copied().max(),
            Some(most),
            "{rows} rows: {listed:?}"
        );
    }
}
