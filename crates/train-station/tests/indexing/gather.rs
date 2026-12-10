use crate::common::*;

#[test]
fn every_value_dtype_matches_the_definition_for_both_index_widths() {
    for dtype in ALL {
        for case in cases().iter().filter(|case| case.table.len() <= 3) {
            let table = typed(&case.table, dtype);
            for index in selection_indices(&case.picks, &case.index_shape) {
                let gathered = table.gather(case.dim as isize, &index).unwrap();
                assert_eq!(gathered.shape(), case.index_shape);
                assert_eq!(gathered.dtype().identity(), dtype.identity());

                let values = as_f32(&table);
                let want: Vec<f32> = case
                    .destinations()
                    .iter()
                    .map(|coordinate| values[linear(&case.table, coordinate)])
                    .collect();

                assert_eq!(
                    as_f32(&gathered),
                    want,
                    "{:?} {:?}",
                    dtype.identity(),
                    case.table
                );
            }
        }
    }
}

#[test]
fn heap_rank_values_and_duplicate_source_gradients_match_the_definition() {
    for case in cases() {
        let count: usize = case.table.iter().product();
        let table = leaf(&distinct(count), &case.table);
        let gathered = table.gather(case.dim as isize, &case.index()).unwrap();
        let values = distinct(count);
        let destinations = case.destinations();
        let want: Vec<f32> = destinations
            .iter()
            .map(|coordinate| values[linear(&case.table, coordinate)])
            .collect();

        assert_eq!(
            gathered.to_vec::<f32>().unwrap(),
            want,
            "{:?} {}",
            case.table,
            case.dim
        );

        let total = destinations.len();
        let weights =
            Tensor::from_iter((1..=total).map(|at| at as f32), &case.index_shape).unwrap();
        gathered
            .mul(&weights)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();

        // Every repeated source slot sums the weights of all its gathers.
        let mut gradient = vec![0.0f32; count];
        for (position, coordinate) in destinations.iter().enumerate() {
            gradient[linear(&case.table, coordinate)] += (position + 1) as f32;
        }

        assert_eq!(table.grad().unwrap().to_vec::<f32>().unwrap(), gradient);
    }
}

#[test]
fn index_dtype_guard_is_early_and_covers_every_other_dtype() {
    let table = typed(&[3, 2], &F32_DTYPE);
    for dtype in ALL {
        for shape in [&[2, 2][..], &[0, 2], &[0], &[0, 9], &[2, 0, 3]] {
            let index = Tensor::zeros_with(shape, TensorOptions::new(dtype)).unwrap();
            let result = table.gather(0, &index);

            // N4: ATen skips both dtype and shape checks for an empty index.
            if shape.contains(&0)
                || [I32_DTYPE.identity(), I64_DTYPE.identity()].contains(&dtype.identity())
            {
                let gathered = result.unwrap();
                assert_eq!(gathered.shape(), shape);
                assert_eq!(gathered.dtype().identity(), F32_DTYPE.identity());
                assert_eq!(
                    gathered.to_vec::<f32>().unwrap(),
                    if shape.contains(&0) {
                        vec![]
                    } else {
                        vec![1.0, 4.0, 1.0, 4.0]
                    }
                );
            } else {
                assert_eq!(
                    result
                        .map(|_| ())
                        .expect_err("nonempty index dtype guard")
                        .kind(),
                    ErrorKind::Dtype,
                    "{:?} {shape:?}",
                    dtype.identity()
                );
            }

            for dim in [2, -3, isize::MAX, isize::MIN] {
                assert_eq!(
                    kind(table.gather(dim, &index)),
                    ErrorKind::Index,
                    "{:?} {shape:?} dim={dim}",
                    dtype.identity()
                );
            }
        }
    }
}

#[test]
fn shape_and_dim_refusals_and_the_empty_index_escape() {
    let table = typed(&[3, 4], &F32_DTYPE);
    let fits = |shape: &[usize]| {
        let index = Tensor::zeros_with(shape, TensorOptions::new(&I64_DTYPE)).unwrap();
        table.gather(0, &index)
    };

    assert!(fits(&[7, 4]).is_ok());
    assert!(fits(&[1, 1]).is_ok());
    assert_eq!(kind(fits(&[2, 5])), ErrorKind::Shape);
    assert_eq!(kind(fits(&[2])), ErrorKind::Shape);
    assert_eq!(kind(fits(&[2, 2, 1])), ErrorKind::Shape);

    // An index without elements is not compared, as in ATen.
    assert_eq!(fits(&[0]).unwrap().shape(), &[0]);
    assert_eq!(fits(&[0, 9]).unwrap().shape(), &[0, 9]);

    for dim in [2, -3, isize::MAX, isize::MIN] {
        assert_eq!(
            kind(table.gather(dim, &ints(&[0], &[1, 1]))),
            ErrorKind::Index
        );
    }

    assert!(table.gather(-1, &ints(&[3], &[1, 1])).is_ok());
}

#[test]
fn bad_indices_fail_at_realization_and_a_good_index_routes_the_gradient() {
    let table = leaf(&distinct(6), &[3, 2]);
    for bad in [-1i64, 3, i64::MAX, i64::MIN] {
        for place in 0..4 {
            let mut picks = vec![0i64, 1, 2, 0];
            picks[place] = bad;
            let gathered = table.gather(0, &ints(&picks, &[2, 2])).unwrap();
            assert_eq!(
                kind(gathered.to_vec::<f32>()),
                ErrorKind::Index,
                "{bad} at {place}"
            );
        }
    }

    // out[i][j] = table[index[i][j]][j]: row 2 is read at column 1 twice.
    let good = table.gather(0, &ints(&[2, 2, 0, 2], &[2, 2])).unwrap();
    good.sum().unwrap().backward().unwrap();
    assert_eq!(
        table.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 0.0, 0.0, 0.0, 1.0, 2.0]
    );
}
