use crate::common::*;

#[test]
fn every_value_dtype_selects_slices_with_both_index_widths_and_repeats() {
    for dtype in ALL {
        for table in [vec![5], vec![3, 4], vec![2, 3, 2]] {
            for dim in 0..table.len() {
                let picks: Vec<i64> = vec![table[dim] as i64 - 1, 0, 0, table[dim] as i64 - 1];
                let source = typed(&table, dtype);
                for index in selection_indices(&picks, &[picks.len()]) {
                    let selected = source.index_select(dim as isize, &index).unwrap();
                    let mut shape = table.clone();
                    shape[dim] = picks.len();
                    assert_eq!(selected.shape(), shape);
                    assert_eq!(selected.dtype().identity(), dtype.identity());

                    let table_values = as_f32(&source);
                    let want: Vec<f32> = coordinates(&shape)
                        .into_iter()
                        .map(|mut coordinate| {
                            coordinate[dim] = picks[coordinate[dim]] as usize;
                            table_values[linear(&table, &coordinate)]
                        })
                        .collect();

                    assert_eq!(
                        as_f32(&selected),
                        want,
                        "{:?} {table:?} {dim}",
                        dtype.identity()
                    );
                }
            }
        }
    }
}

#[test]
fn gradients_add_each_selected_slice_into_its_source_slice() {
    for table in [
        vec![4],
        vec![3, 4],
        vec![2, 3, 2],
        vec![2, 1, 1, 1, 1, 1, 1, 1, 1, 3],
    ] {
        for dim in 0..table.len() {
            let extent = table[dim] as i64;
            let picks: Vec<i64> = vec![1 % extent, 0, 1 % extent, 1 % extent, extent - 1];
            let count: usize = table.iter().product();
            let source = leaf(&distinct(count), &table);

            let selected = source
                .index_select(dim as isize, &ints(&picks, &[5]))
                .unwrap();

            let mut shape = table.clone();
            shape[dim] = picks.len();
            let total: usize = shape.iter().product();
            let weights = Tensor::from_iter((1..=total).map(|at| at as f32), &shape).unwrap();

            selected
                .mul(&weights)
                .unwrap()
                .sum()
                .unwrap()
                .backward()
                .unwrap();

            let mut want = vec![0.0f32; count];
            for (position, coordinate) in coordinates(&shape).into_iter().enumerate() {
                let mut origin = coordinate;
                origin[dim] = picks[origin[dim]] as usize;
                want[linear(&table, &origin)] += (position + 1) as f32;
            }

            assert_eq!(
                source.grad().unwrap().to_vec::<f32>().unwrap(),
                want,
                "{table:?} {dim}"
            );
        }
    }
}

#[test]
fn index_dtype_rank_dim_and_scalar_rules() {
    let table = typed(&[3, 2], &F32_DTYPE);
    for dtype in ALL {
        let index = Tensor::zeros_with(&[2], TensorOptions::new(dtype)).unwrap();
        let result = table.index_select(0, &index);

        if [I32_DTYPE.identity(), I64_DTYPE.identity()].contains(&dtype.identity()) {
            let selected = result.unwrap();
            assert_eq!(selected.shape(), &[2, 2]);
            assert_eq!(selected.to_vec::<f32>().unwrap(), [1.0, 4.0, 1.0, 4.0]);
        } else {
            assert_eq!(kind(result), ErrorKind::Dtype, "{:?}", dtype.identity());
        }
    }

    // The dtype guard is early: an empty index of the wrong dtype is still refused.
    let empty = Tensor::zeros(&[0]).unwrap();
    assert_eq!(kind(table.index_select(0, &empty)), ErrorKind::Dtype);

    // An empty I64 index selects nothing and is not an error.
    let none = table.index_select(1, &ints(&[], &[0])).unwrap();
    assert_eq!(none.shape(), &[3, 0]);

    // Rank-2 index and bad dims.
    assert_eq!(
        kind(table.index_select(0, &ints(&[0, 1], &[1, 2]))),
        ErrorKind::Index
    );

    for dim in [2, -3, isize::MAX, isize::MIN] {
        assert_eq!(
            kind(table.index_select(dim, &ints(&[0], &[1]))),
            ErrorKind::Index
        );
    }

    // A scalar index is one element; a scalar table needs exactly one index.
    let scalar_index = Tensor::scalar(2i64).unwrap();
    assert_eq!(
        table.index_select(0, &scalar_index).unwrap().shape(),
        &[1, 2]
    );
    let scalar = Tensor::scalar(7.0f32).unwrap();
    assert_eq!(
        scalar
            .index_select(0, &ints(&[0], &[1]))
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [7.0]
    );
    assert_eq!(
        kind(scalar.index_select(0, &ints(&[0, 0], &[2]))),
        ErrorKind::Shape
    );

    // Floating and complex tables preserve their dtype and selected values.
    for dtype in [&F64_DTYPE, &F16_DTYPE, &BF16_DTYPE, &C64_DTYPE, &C128_DTYPE] {
        let other = typed(&[3], dtype);
        for index in selection_indices(&[2, 0], &[2]) {
            let selected = other.index_select(0, &index).unwrap();
            assert_eq!(selected.dtype().identity(), dtype.identity());
            assert_eq!(as_f32(&selected), [7.0, 1.0]);
        }
    }
}

#[test]
fn bad_indices_are_late_errors_found_at_realization_for_every_position() {
    let table = typed(&[4, 3], &F32_DTYPE);
    for bad in [-1i64, 4, i64::MIN, i64::MAX] {
        for place in 0..3 {
            let mut picks = vec![0i64, 1, 2];
            picks[place] = bad;
            let selected = table.index_select(0, &ints(&picks, &[3])).unwrap();
            assert_eq!(
                kind(selected.to_vec::<f32>()),
                ErrorKind::Index,
                "{bad} at {place}"
            );

            // The refusal repeats and leaves the table intact.
            assert_eq!(kind(selected.to_vec::<f32>()), ErrorKind::Index);
        }
    }

    assert_eq!(as_f32(&table), small(12, false));
}
