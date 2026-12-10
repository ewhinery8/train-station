use crate::common::*;

#[test]
fn every_joinable_dtype_round_trips_and_keeps_its_dtype() {
    for dtype in JOINABLE {
        for shape in [vec![3], vec![2, 2], vec![0], vec![2, 0, 3]] {
            let left = typed(1, &shape, dtype);
            let right = typed(2, &shape, dtype);
            let (concat_shape, concat) = concatenate_positions(&[shape.clone(), shape.clone()], 0);

            let joined = Tensor::concatenate(&[&left, &right], 0).unwrap();
            assert_eq!(joined.dtype().identity(), dtype.identity());
            assert_eq!(joined.shape(), concat_shape);
            let mut want = vec![0.0f32; joined.numel()];
            for (seed, map) in concat.iter().enumerate() {
                let source = as_f32(&if seed == 0 {
                    left.clone()
                } else {
                    right.clone()
                });
                for (at, &position) in map.iter().enumerate() {
                    want[position] = source[at];
                }
            }

            assert_eq!(as_f32(&joined), want, "{:?} {shape:?}", dtype.identity());

            let stacked = Tensor::stack(&[&left, &right], -1).unwrap();
            assert_eq!(stacked.dtype().identity(), dtype.identity());
            assert_eq!(stacked.rank(), shape.len() + 1);
            let (_, stack) = stack_positions(&shape, 2, shape.len());
            let mut want = vec![0.0f32; stacked.numel()];
            for (seed, map) in stack.iter().enumerate() {
                let source = as_f32(&if seed == 0 {
                    left.clone()
                } else {
                    right.clone()
                });
                for (at, &position) in map.iter().enumerate() {
                    want[position] = source[at];
                }
            }

            assert_eq!(as_f32(&stacked), want, "{:?} {shape:?}", dtype.identity());
        }
    }
}

#[test]
fn scalars_stack_in_every_joinable_dtype() {
    for dtype in JOINABLE {
        let scalar = typed(1, &[], dtype);
        let stacked = Tensor::stack(&[&scalar], 0).unwrap();
        assert_eq!(stacked.dtype().identity(), dtype.identity());
        assert_eq!(stacked.shape(), &[1]);
        assert_eq!(as_f32(&stacked), as_f32(&scalar));
    }
}

#[test]
fn mixed_dtypes_promote_even_when_empty() {
    let float = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let integer = Tensor::from_slice(&[3i64, 4]).unwrap();
    let flags = Tensor::from_bool_slice(&[true, false]).unwrap();
    let narrow = typed(1, &[2], &I8_DTYPE);
    let wide = typed(1, &[2], &I16_DTYPE);
    let empty_integer = Tensor::zeros(&[0]).unwrap().cast(&I64_DTYPE).unwrap();
    let empty_float = Tensor::zeros(&[0]).unwrap();
    let pairs = [
        (&float, &integer, &F32_DTYPE),
        (&integer, &float, &F32_DTYPE),
        (&float, &flags, &F32_DTYPE),
        (&flags, &integer, &I64_DTYPE),
        (&narrow, &wide, &I16_DTYPE),
        (&empty_float, &empty_integer, &F32_DTYPE),
    ];

    for (first, second, dtype) in pairs {
        let expected = [as_f32(first), as_f32(second)].concat();
        let joined = Tensor::concatenate(&[first, second], 0).unwrap();
        assert_eq!(joined.dtype().identity(), dtype.identity());
        assert_eq!(joined.shape(), &[expected.len()]);
        assert_eq!(as_f32(&joined), expected);

        let stacked = Tensor::stack(&[first, second], 0).unwrap();
        assert_eq!(stacked.dtype().identity(), dtype.identity());
        assert_eq!(stacked.shape(), &[2, first.numel()]);
        assert_eq!(as_f32(&stacked), expected);

        let repeated = Tensor::concatenate(&[first, first, second], 0).unwrap();
        assert_eq!(repeated.dtype().identity(), dtype.identity());
        assert_eq!(
            as_f32(&repeated),
            [as_f32(first), as_f32(first), as_f32(second)].concat()
        );
    }

    // Promotion leaves the inputs unchanged.
    assert_eq!(float.to_vec::<f32>().unwrap(), [1.0, 2.0]);
    assert_eq!(integer.to_vec::<i64>().unwrap(), [3, 4]);
}

#[test]
fn dim_ranges_are_exact_and_refuse_with_index() {
    for rank in 1usize..=3 {
        let shape = vec![2usize; rank];
        let input = typed(1, &shape, &F32_DTYPE);
        let rank_signed = rank as isize;

        for dim in -rank_signed..rank_signed {
            assert!(
                Tensor::concatenate(&[&input, &input], dim).is_ok(),
                "{rank} {dim}"
            );
        }

        for dim in [rank_signed, -rank_signed - 1, isize::MAX, isize::MIN] {
            assert_eq!(
                kind(Tensor::concatenate(&[&input, &input], dim)),
                ErrorKind::Index
            );
        }

        // Stack admits one more position because it inserts an axis.
        for dim in -rank_signed - 1..=rank_signed {
            assert!(
                Tensor::stack(&[&input, &input], dim).is_ok(),
                "{rank} {dim}"
            );
        }
        for dim in [rank_signed + 1, -rank_signed - 2, isize::MAX, isize::MIN] {
            assert_eq!(
                kind(Tensor::stack(&[&input, &input], dim)),
                ErrorKind::Index
            );
        }
    }
}

#[test]
fn rank_zero_and_empty_lists_follow_the_scope_decision() {
    let scalar = Tensor::scalar(3.0f32).unwrap();
    let none: &[&Tensor] = &[];

    // Concatenate has no axis to extend on a scalar; stack builds a vector from scalars.
    assert_eq!(
        kind(Tensor::concatenate(&[&scalar, &scalar], 0)),
        ErrorKind::Shape
    );
    assert_eq!(kind(Tensor::concatenate(&[&scalar], -1)), ErrorKind::Shape);
    assert_eq!(kind(Tensor::concatenate(none, 0)), ErrorKind::Shape);
    assert_eq!(kind(Tensor::stack(none, 0)), ErrorKind::Shape);

    let vector = Tensor::stack(&[&scalar, &scalar, &scalar], 0).unwrap();
    assert_eq!(vector.shape(), &[3]);
    assert_eq!(vector.to_vec::<f32>().unwrap(), [3.0, 3.0, 3.0]);
    assert_eq!(Tensor::stack(&[&scalar], -1).unwrap().shape(), &[1]);
}

#[test]
fn shape_mismatches_are_shape_refusals_whatever_the_position() {
    let base = typed(1, &[2, 3], &F32_DTYPE);
    let wrong_rank = typed(1, &[2, 3, 1], &F32_DTYPE);
    let wrong_extent = typed(1, &[2, 4], &F32_DTYPE);
    let wrong_first = typed(1, &[3, 3], &F32_DTYPE);

    assert_eq!(
        kind(Tensor::concatenate(&[&base, &wrong_rank], 0)),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(Tensor::concatenate(&[&wrong_rank, &base], 1)),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(Tensor::concatenate(&[&base, &wrong_extent], 0)),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(Tensor::concatenate(&[&base, &wrong_first], 1)),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(Tensor::concatenate(&[&base, &base, &wrong_extent], 0)),
        ErrorKind::Shape
    );

    // Stack needs identical shapes; an equal element count is not enough.
    let reshaped = typed(1, &[3, 2], &F32_DTYPE);
    assert_eq!(
        kind(Tensor::stack(&[&base, &reshaped], 0)),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(Tensor::stack(&[&base, &wrong_rank], 0)),
        ErrorKind::Shape
    );

    // Concatenate along a differing axis of equal rank works; zero never matches one.
    let zero = Tensor::zeros(&[2, 0]).unwrap();
    let one = Tensor::zeros(&[2, 1]).unwrap();
    assert_eq!(
        Tensor::concatenate(&[&zero, &one], 1).unwrap().shape(),
        &[2, 1]
    );
    assert_eq!(
        kind(Tensor::concatenate(&[&zero, &one], 0)),
        ErrorKind::Shape
    );
    assert_eq!(kind(Tensor::stack(&[&zero, &one], 0)), ErrorKind::Shape);
}

#[test]
fn a_single_input_is_joined_into_a_copy() {
    let only = typed(1, &[2, 2], &I32_DTYPE);
    let copy = Tensor::concatenate(&[&only], 1).unwrap();
    assert_eq!(copy.shape(), &[2, 2]);
    assert_eq!(as_f32(&copy), as_f32(&only));

    let stacked = Tensor::stack(&[&only], 1).unwrap();
    assert_eq!(stacked.shape(), &[2, 1, 2]);
    assert_eq!(as_f32(&stacked), as_f32(&only));
}
