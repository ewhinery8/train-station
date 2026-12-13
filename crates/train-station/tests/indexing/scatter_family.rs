use crate::common::*;

fn args<'a>(case: &Case, index: &'a Tensor, source: &'a Tensor) -> Scatter<'a> {
    Scatter {
        dim: case.dim as isize,
        index,
        source,
    }
}

/// A source distinguishable from the table: the same values in reverse order.
fn reversed(tensor: &Tensor, dtype: &Dtype) -> Tensor {
    let mut values = as_f32(tensor);
    values.reverse();

    Tensor::from_iter(values, tensor.shape())
        .unwrap()
        .cast(dtype)
        .unwrap()
}

/// Reference for both operations: the table, the index destinations and the source map.
struct Reference<'a> {
    case: &'a Case,
    source_shape: Vec<usize>,
}

impl Reference<'_> {
    fn source_positions(&self) -> Vec<usize> {
        coordinates(&self.case.index_shape)
            .iter()
            .map(|coordinate| linear(&self.source_shape, coordinate))
            .collect()
    }

    fn destinations(&self) -> Vec<usize> {
        self.case
            .destinations()
            .iter()
            .map(|coordinate| linear(&self.case.table, coordinate))
            .collect()
    }

    /// Last write wins in logical row-major order.
    fn assigned(&self, table: &[f32], source: &[f32]) -> Vec<f32> {
        let mut out = table.to_vec();

        for (destination, position) in self.destinations().into_iter().zip(self.source_positions())
        {
            out[destination] = source[position];
        }

        out
    }

    fn added(&self, table: &[f32], source: &[f32]) -> Vec<f32> {
        let mut out = table.to_vec();

        for (destination, position) in self.destinations().into_iter().zip(self.source_positions())
        {
            out[destination] += source[position];
        }

        out
    }
}

#[test]
fn scatter_matches_the_definition_for_every_host_dtype_and_oversized_source() {
    for dtype in HOST {
        for case in cases().iter().filter(|case| case.table.len() <= 3) {
            for grow in [0usize, 2] {
                let source_shape = case.source_shape(grow);
                let table = typed(&case.table, dtype);
                let source = reversed(&typed(&source_shape, dtype), dtype);
                let index = case.index();

                let out = table.scatter(args(case, &index, &source)).unwrap();
                assert_eq!(out.shape(), case.table);
                assert_eq!(out.dtype().identity(), dtype.identity());

                let reference = Reference {
                    case,
                    source_shape: source_shape.clone(),
                };
                let want = reference.assigned(&as_f32(&table), &as_f32(&source));
                assert_eq!(
                    as_f32(&out),
                    want,
                    "{:?} {:?} {grow}",
                    dtype.identity(),
                    case.table
                );

                // The table is a snapshot: the receiver never changes.
                assert_eq!(
                    as_f32(&table),
                    small(table.numel(), dtype.identity() == BOOL_DTYPE.identity())
                );
            }
        }
    }
}

#[test]
fn scatter_and_scatter_add_gradients_follow_the_last_writer_and_every_occurrence() {
    for case in cases() {
        for grow in [0usize, 1] {
            let table_count: usize = case.table.iter().product();
            let source_shape = case.source_shape(grow);
            let source_count: usize = source_shape.iter().product();
            let reference = Reference {
                case: &case,
                source_shape: source_shape.clone(),
            };
            let destinations = reference.destinations();
            let positions = reference.source_positions();
            let weights_values: Vec<f32> = (1..=table_count).map(|at| at as f32 * 3.0).collect();
            let weights = Tensor::from_iter(weights_values.clone(), &case.table).unwrap();
            let table_values = distinct(table_count);
            let source_values: Vec<f32> = (0..source_count).map(|at| 100.0 + at as f32).collect();
            let index = case.index();

            // scatter: the table slot is cut where written; only the last writer gets the slot.
            let table = leaf(&table_values, &case.table);
            let source = leaf(&source_values, &source_shape);
            let out = table.scatter(args(&case, &index, &source)).unwrap();

            assert_eq!(
                out.to_vec::<f32>().unwrap(),
                reference.assigned(&table_values, &source_values)
            );

            out.mul(&weights)
                .unwrap()
                .sum()
                .unwrap()
                .backward()
                .unwrap();

            let mut table_gradient = weights_values.clone();
            let mut source_gradient = vec![0.0f32; source_count];
            let mut last_writer = vec![usize::MAX; table_count];

            for (order, &destination) in destinations.iter().enumerate() {
                table_gradient[destination] = 0.0;
                last_writer[destination] = order;
            }

            for (order, (&destination, &position)) in
                destinations.iter().zip(&positions).enumerate()
            {
                if last_writer[destination] == order {
                    source_gradient[position] = weights_values[destination];
                }
            }

            assert_eq!(
                table.grad().unwrap().to_vec::<f32>().unwrap(),
                table_gradient
            );
            assert_eq!(
                source.grad().unwrap().to_vec::<f32>().unwrap(),
                source_gradient
            );

            // scatter_add: the table keeps the cotangent; every occurrence reads its slot.
            let table = leaf(&table_values, &case.table);
            let source = leaf(&source_values, &source_shape);
            let out = table.scatter_add(args(&case, &index, &source)).unwrap();

            assert_eq!(
                out.to_vec::<f32>().unwrap(),
                reference.added(&table_values, &source_values)
            );

            out.mul(&weights)
                .unwrap()
                .sum()
                .unwrap()
                .backward()
                .unwrap();

            let mut source_gradient = vec![0.0f32; source_count];
            for (&destination, &position) in destinations.iter().zip(&positions) {
                source_gradient[position] = weights_values[destination];
            }

            assert_eq!(
                table.grad().unwrap().to_vec::<f32>().unwrap(),
                weights_values
            );
            assert_eq!(
                source.grad().unwrap().to_vec::<f32>().unwrap(),
                source_gradient
            );
        }
    }
}

#[test]
fn in_place_forms_equal_the_functional_result_and_leave_old_views_alone() {
    let case = Case::new(&[3, 4], 1, &[3, 6]);
    let source_shape = case.source_shape(1);
    let table_values = distinct(12);
    let source_values: Vec<f32> = (0..source_shape.iter().product::<usize>())
        .map(|at| 50.0 + at as f32)
        .collect();
    let source = Tensor::from_iter(source_values, &source_shape).unwrap();
    let index = case.index();
    let base = Tensor::from_iter(table_values, &[3, 4]).unwrap();
    let older = base.narrow(0, 0, 2).unwrap();
    let older_before = older.to_vec::<f32>().unwrap();

    let assigned = base.scatter(args(&case, &index, &source)).unwrap();
    let mut target = base.narrow(0, 0, 3).unwrap();
    target.scatter_(args(&case, &index, &source)).unwrap();
    assert_eq!(
        target.to_vec::<f32>().unwrap(),
        assigned.to_vec::<f32>().unwrap()
    );

    let added = base.scatter_add(args(&case, &index, &source)).unwrap();
    let mut target = base.clone();
    target.scatter_add_(args(&case, &index, &source)).unwrap();
    assert_eq!(
        target.to_vec::<f32>().unwrap(),
        added.to_vec::<f32>().unwrap()
    );

    // The snapshot rebinds the handle; the earlier allocation and its views keep their bytes.
    assert_eq!(older.to_vec::<f32>().unwrap(), older_before);
    assert_eq!(base.to_vec::<f32>().unwrap(), distinct(12));

    let mut tracked = leaf(&distinct(12), &[3, 4]);
    assert_eq!(
        kind(tracked.scatter_(args(&case, &index, &source))),
        ErrorKind::Gradient
    );
    assert_eq!(
        kind(tracked.scatter_add_(args(&case, &index, &source))),
        ErrorKind::Gradient
    );
}

#[test]
fn index_dtype_source_dtype_and_shape_refusals_precede_evaluation() {
    let case = Case::new(&[3, 4], 1, &[3, 2]);
    let table = typed(&[3, 4], &F32_DTYPE);
    let source = typed(&[3, 2], &F32_DTYPE);

    for dtype in ALL {
        for shape in [vec![3, 2], vec![0, 2]] {
            let index = Tensor::zeros_with(&shape, TensorOptions::new(dtype)).unwrap();
            for result in [
                table.scatter(args(&case, &index, &source)),
                table.scatter_add(args(&case, &index, &source)),
            ] {
                if [&I32_DTYPE, &I64_DTYPE]
                    .iter()
                    .any(|index_dtype| dtype.identity() == index_dtype.identity())
                {
                    assert!(result.is_ok());
                } else {
                    assert_eq!(kind(result), ErrorKind::Dtype, "{:?}", dtype.identity());
                }
            }
        }
    }

    let index = case.index();
    // src must share the table's dtype.
    let wrong = typed(&[3, 2], &I64_DTYPE);
    assert_eq!(
        kind(table.scatter(args(&case, &index, &wrong))),
        ErrorKind::Dtype
    );
    assert_eq!(
        kind(table.scatter_add(args(&case, &index, &wrong))),
        ErrorKind::Dtype
    );

    // src smaller than the index on any axis, a rank mismatch or a larger index is Shape.
    for shape in [vec![2, 2], vec![3, 1], vec![3]] {
        let small_source = typed(&shape, &F32_DTYPE);
        assert_eq!(
            kind(table.scatter(args(&case, &index, &small_source))),
            ErrorKind::Shape
        );
        assert_eq!(
            kind(table.scatter_add(args(&case, &index, &small_source))),
            ErrorKind::Shape
        );
    }

    let wide_index = ints(&[0; 15], &[3, 5]);
    let wide_source = typed(&[3, 5], &F32_DTYPE);
    // Along dim 1 the index may exceed the table (4) nowhere else; dim 0 caps it at 3 rows.
    assert!(
        table
            .scatter(args(&case, &wide_index, &wide_source))
            .is_ok()
    );

    let tall_index = ints(&[0; 8], &[4, 2]);
    let tall_source = typed(&[4, 2], &F32_DTYPE);
    assert_eq!(
        kind(table.scatter(args(&case, &tall_index, &tall_source))),
        ErrorKind::Shape
    );

    for dim in [2, -3, isize::MAX, isize::MIN] {
        let bad = Scatter {
            dim,
            index: &index,
            source: &source,
        };
        assert_eq!(kind(table.scatter(bad)), ErrorKind::Index);
        assert_eq!(kind(table.scatter_add(bad)), ErrorKind::Index);
    }
}

#[test]
fn i32_strided_indices_preserve_snapshot_vjps_and_failure_order() {
    use train_station::BackwardOptions;

    let storage = Tensor::from_slice(&[99i32, 0, 0, 2, 1, 1, 0]).unwrap();
    let index = storage
        .index(&[IndexSpec::Slice {
            start: Some(1),
            end: None,
            step: 1,
        }])
        .unwrap()
        .reshape(&[3, 2])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let seed = Tensor::from_iter([1.0f32, -2.0, 3.0, -4.0, 5.0, -6.0], &[2, 3]).unwrap();
    let bad = Tensor::from_iter([0i32, -3, 7, 0], &[2, 2]).unwrap();

    for add in [false, true] {
        let base = leaf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let source = leaf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let mut target = base
            .mul(&Tensor::from_iter([1.0f32], &[]).unwrap())
            .unwrap();
        let alias = target.clone();

        let bad_source = source.transpose(0, 1).unwrap();

        // The dim-0 walk sees 7 before -3, while the row-major error names -3.
        let error = if add {
            target.scatter_add_(Scatter {
                dim: 0,
                index: &bad,
                source: &bad_source,
            })
        } else {
            target.scatter_(Scatter {
                dim: 0,
                index: &bad,
                source: &bad_source,
            })
        }
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Index);
        assert!(error.to_string().contains("-3"), "{error}");
        assert_eq!(as_f32(&target), as_f32(&alias));

        let args = Scatter {
            dim: -1,
            index: &index,
            source: &source,
        };
        if add {
            target.scatter_add_(args).unwrap();
            assert_eq!(as_f32(&target), [2.0, 5.0, 5.0, 14.0, 10.0, 6.0]);
        } else {
            target.scatter_(args).unwrap();
            assert_eq!(as_f32(&target), [1.0, 3.0, 2.0, 6.0, 5.0, 6.0]);
        }

        target
            .backward_with(BackwardOptions::new().with_seed(seed.clone()))
            .unwrap();

        let (base_gradient, source_gradient) = if add {
            (
                [1.0, -2.0, 3.0, -4.0, 5.0, -6.0],
                [1.0, 3.0, -2.0, -4.0, 5.0, -4.0],
            )
        } else {
            (
                [0.0, 0.0, 0.0, 0.0, 0.0, -6.0],
                [1.0, 3.0, -2.0, 0.0, 5.0, -4.0],
            )
        };
        assert_eq!(as_f32(&base.grad().unwrap()), base_gradient);
        assert_eq!(as_f32(&source.grad().unwrap()), source_gradient);
        assert!(index.grad().is_none());
        assert_eq!(as_f32(&alias), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }
}

#[test]
fn scatter_and_scatter_add_accept_every_value_dtype_with_an_i64_index() {
    let case = Case::new(&[4], 0, &[3]);
    let index = case.index();
    for dtype in ALL {
        let table = Tensor::zeros_with(&[4], TensorOptions::new(dtype)).unwrap();
        let source = Tensor::zeros_with(&[3], TensorOptions::new(dtype)).unwrap();
        assert!(
            table.scatter_add(args(&case, &index, &source)).is_ok(),
            "{:?}",
            dtype.identity()
        );
        assert!(
            table.scatter(args(&case, &index, &source)).is_ok(),
            "{:?}",
            dtype.identity()
        );
    }
}

#[test]
fn bad_indices_fail_at_realization_for_both_and_leave_in_place_targets_unchanged() {
    let case = Case::new(&[4], 0, &[3]);
    let table = typed(&[4], &F32_DTYPE);
    let source = typed(&[3], &F32_DTYPE);

    for bad in [-1i64, 4, i64::MAX, i64::MIN] {
        for place in 0..3 {
            let mut picks = vec![0i64, 1, 2];
            picks[place] = bad;
            let index = ints(&picks, &[3]);
            let assigned = table.scatter(args(&case, &index, &source)).unwrap();
            assert_eq!(
                kind(assigned.to_vec::<f32>()),
                ErrorKind::Index,
                "{bad} at {place}"
            );
            let added = table.scatter_add(args(&case, &index, &source)).unwrap();
            assert_eq!(kind(added.to_vec::<f32>()), ErrorKind::Index);
        }
    }

    // An index with no elements writes nothing, whatever the source holds.
    let empty = ints(&[], &[0]);
    let nothing = table.scatter(args(&case, &empty, &source)).unwrap();
    assert_eq!(as_f32(&nothing), as_f32(&table));
    assert_eq!(as_f32(&table), small(4, false));
}

#[test]
fn scatter_add_accumulates_in_ascending_order_and_keeps_a_lone_negative_zero() {
    // Rounding is order dependent: ((1e8 + 1) + 1) differs from 1e8 + (1 + 1).
    let case = Case::new(&[1], 0, &[3]);
    let index = ints(&[0, 0, 0], &[3]);
    let table = Tensor::from_slice(&[1.0e8f32]).unwrap();
    let source = Tensor::from_slice(&[1.0f32, 1.0, 1.0]).unwrap();

    let added = table.scatter_add(args(&case, &index, &source)).unwrap();
    assert_eq!(
        added.to_vec::<f32>().unwrap(),
        [((1.0e8f32 + 1.0) + 1.0) + 1.0]
    );

    let negative = Tensor::from_slice(&[-0.0f32]).unwrap();
    let lone = Tensor::from_slice(&[-0.0f32, -0.0]).unwrap();
    let both = ints(&[0, 0], &[2]);
    let kept = negative.scatter_add(args(&case, &both, &lone)).unwrap();

    assert_eq!(
        kept.to_vec::<f32>().unwrap()[0].to_bits(),
        (-0.0f32).to_bits()
    );
}
