use crate::common::*;

const TEN: [usize; 10] = [2; 10];
const TEN_ODD: [usize; 10] = [1, 2, 1, 2, 1, 2, 1, 2, 1, 2];
const TEN_EVEN: [usize; 10] = [2, 1, 2, 1, 2, 1, 2, 1, 2, 1];

#[test]
fn masked_fill_follows_the_definition_for_scalar_empty_and_heap_rank_targets() {
    let cases: [(&[usize], &[usize]); 6] = [
        (&[], &[]),
        (&[0], &[1]),
        (&[2, 0, 3], &[3]),
        (&[2, 3], &[2, 1]),
        (&TEN, &TEN_ODD),
        (&TEN, &TEN_EVEN),
    ];
    for (target_shape, mask_shape) in cases {
        let (_, maps) = broadcast(&[target_shape, mask_shape]);
        for density in [0, 3, 8] {
            let bytes = pattern(count(mask_shape), density);
            let values: Vec<f32> = (0..count(target_shape)).map(|at| at as f32 + 0.5).collect();
            let want: Vec<f32> = values
                .iter()
                .enumerate()
                .map(|(at, &old)| if bytes[maps[1][at]] != 0 { -3.25 } else { old })
                .collect();

            let mut target = floats(&values, target_shape);
            target
                .masked_fill_(&mask(&bytes, mask_shape), -3.25)
                .unwrap();

            assert_eq!(target.shape(), target_shape);
            assert_eq!(
                target.to_vec::<f32>().unwrap(),
                want,
                "{target_shape:?} {mask_shape:?} {density}"
            );
        }
    }
}

#[test]
fn masked_fill_accepts_every_value_dtype_and_only_a_bool_mask() {
    let good_mask = mask(&[1, 0], &[2]);
    for dtype in ALL {
        let mut target = typed(1, &[2], dtype);
        let before = as_f32(&target);
        let alias = target.clone();
        target.masked_fill_(&good_mask, 1.0).unwrap();

        assert!(is(target.dtype(), dtype));
        assert_eq!(as_f32(&target), [1.0, before[1]]);
        assert_eq!(as_f32(&alias), before);

        let mut floats_target = floats(&[5.0, 6.0], &[2]);
        let bad_mask = typed(1, &[2], dtype);
        if is(dtype, &BOOL_DTYPE) {
            floats_target.masked_fill_(&bad_mask, 1.0).unwrap();
        } else {
            assert_eq!(
                kind(floats_target.masked_fill_(&bad_mask, 1.0)),
                ErrorKind::Dtype
            );
            assert_eq!(floats_target.to_vec::<f32>().unwrap(), [5.0, 6.0]);
        }
    }
}

#[test]
fn where_cond_matches_the_definition_across_scalar_empty_and_heap_rank_broadcasts() {
    let cases: [([&[usize]; 3], usize); 7] = [
        ([&[], &[], &[]], 8),
        ([&[0], &[1], &[0]], 8),
        ([&[2, 0, 3], &[3], &[1, 1]], 8),
        ([&[2, 3], &[3], &[2, 1]], 3),
        ([&[1], &[2, 3], &[3]], 3),
        ([&TEN, &TEN_ODD, &TEN_EVEN], 3),
        ([&TEN_ODD, &TEN_EVEN, &TEN], 8),
    ];
    for ([taken_shape, condition_shape, other_shape], density) in cases {
        let (out, maps) = broadcast(&[taken_shape, condition_shape, other_shape]);
        let bytes = pattern(count(condition_shape), density);
        let taken_values: Vec<f32> = (0..count(taken_shape)).map(|at| at as f32 + 1.0).collect();
        let other_values: Vec<f32> = (0..count(other_shape))
            .map(|at| -(at as f32) - 1.0)
            .collect();

        let want: Vec<f32> = (0..maps[0].len())
            .map(|at| {
                if bytes[maps[1][at]] != 0 {
                    taken_values[maps[0][at]]
                } else {
                    other_values[maps[2][at]]
                }
            })
            .collect();

        let selected = floats(&taken_values, taken_shape)
            .where_cond(
                &mask(&bytes, condition_shape),
                &floats(&other_values, other_shape),
            )
            .unwrap();

        assert_eq!(selected.shape(), out);
        assert_eq!(selected.to_vec::<f32>().unwrap(), want, "{taken_shape:?}");
    }
}

#[test]
fn where_cond_accepts_every_value_dtype_and_requires_a_bool_condition() {
    let good = mask(&[1, 0], &[2]);
    let values = floats(&[1.0, 2.0], &[2]);
    for dtype in ALL {
        let operand = typed(1, &[2], dtype);
        if !is(dtype, &BOOL_DTYPE) {
            assert_eq!(kind(values.where_cond(&operand, &values)), ErrorKind::Dtype);
        }

        let selected = operand.where_cond(&good, &operand).unwrap();
        assert!(is(selected.dtype(), dtype));
        assert_eq!(as_f32(&selected), as_f32(&operand));

        let operand_values = as_f32(&operand);
        assert_eq!(
            as_f32(&values.where_cond(&good, &operand).unwrap()),
            [1.0, operand_values[1]]
        );
        assert_eq!(
            as_f32(&operand.where_cond(&good, &values).unwrap()),
            [operand_values[0], 2.0]
        );
    }
}

#[test]
fn where_cond_bool_values_produce_bool_output() {
    let taken = mask(&[1, 0, 1], &[3]);
    let other = mask(&[0, 1, 0], &[3]);
    let condition = mask(&[1, 1, 0], &[3]);
    let selected = taken.where_cond(&condition, &other).unwrap();

    assert!(is(selected.dtype(), &BOOL_DTYPE));
    assert_eq!(
        selected.to_vec::<Bool>().unwrap(),
        [Bool(1), Bool(0), Bool(0)]
    );
}
