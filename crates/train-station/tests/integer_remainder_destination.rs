//! R03.03b04d: integer and Bool `remainder_`, probed against LibTorch 2.14.
//! Unsupported native widths use exact expectations; snapshot rebind remains the workspace rule.

use train_station::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE,
    I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, Tensor, TensorError, U8_DTYPE, U16_DTYPE,
    U32_DTYPE, U64_DTYPE, U128_DTYPE,
};

const INTEGERS: [&Dtype; 10] = [
    &I8_DTYPE,
    &I16_DTYPE,
    &I32_DTYPE,
    &I64_DTYPE,
    &I128_DTYPE,
    &U8_DTYPE,
    &U16_DTYPE,
    &U32_DTYPE,
    &U64_DTYPE,
    &U128_DTYPE,
];
const FLOAT_AND_COMPLEX: [&Dtype; 5] =
    [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE, &C64_DTYPE];

fn integer_tensor(values: &[i64], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

fn ones(shape: &[usize], dtype: &Dtype) -> Tensor {
    integer_tensor(&vec![1; shape.iter().product()], shape, dtype)
}

fn read(tensor: &Tensor) -> Vec<i64> {
    tensor.cast(&I64_DTYPE).unwrap().to_vec::<i64>().unwrap()
}

fn index_of(error: &TensorError) -> usize {
    assert_eq!(error.kind(), ErrorKind::Execution, "{error}");
    assert!(
        error.message().contains("remainder: division by zero"),
        "{error}"
    );

    error
        .message()
        .rsplit("index ")
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

/// All ten widths, Bool, five refused floating/complex sources and both source ranks.
/// U128 with a dimensioned signed integer has no common promotion; a rank-zero source
/// follows the dimensioned target's dtype. The 132 native-supported cells are a subset.
#[test]
fn permission_requires_an_integer_target_and_an_existing_integer_promotion() {
    for target_dtype in INTEGERS.into_iter().chain([&BOOL_DTYPE]) {
        for source_dtype in INTEGERS
            .into_iter()
            .chain([&BOOL_DTYPE])
            .chain(FLOAT_AND_COMPLEX)
        {
            for shape in [&[3][..], &[][..]] {
                let mut target = ones(&[2, 3], target_dtype);
                let alias = target.clone();
                let label = format!(
                    "{} %= {} {shape:?}",
                    target_dtype.name(),
                    source_dtype.name()
                );

                let no_promotion = !shape.is_empty()
                    && ((target_dtype.identity() == U128_DTYPE.identity()
                        && source_dtype.name().starts_with('i'))
                        || (source_dtype.identity() == U128_DTYPE.identity()
                            && target_dtype.name().starts_with('i')));
                let accepted = target_dtype.identity() != BOOL_DTYPE.identity()
                    && !FLOAT_AND_COMPLEX.contains(&source_dtype)
                    && !no_promotion;

                let result = target.remainder_(&ones(shape, source_dtype));

                if accepted {
                    result.expect(&label);
                    assert_eq!(read(&target), [0; 6], "{label}");
                } else {
                    assert_eq!(
                        result.expect_err(&label).kind(),
                        ErrorKind::Dtype,
                        "{label}"
                    );
                    assert_eq!(read(&target), [1; 6], "{label}");
                }

                assert_eq!(
                    target.dtype().identity(),
                    target_dtype.identity(),
                    "{label}"
                );
                assert_eq!(target.shape(), [2, 3], "{label}");
                assert_eq!(read(&alias), [1; 6], "{label}");
            }
        }
    }
}

/// Native literal values distinguish promoted computation from narrowing the divisor first,
/// and floor remainder from the dividend-signed truncating remainder.
#[test]
fn promoted_remainders_wrap_once_and_have_the_divisor_sign() {
    let mut narrow = integer_tensor(&[-128, 127], &[2], &I8_DTYPE);
    narrow
        .remainder_(&integer_tensor(&[257, -257], &[2], &I64_DTYPE))
        .unwrap();
    assert_eq!(read(&narrow), [-127, 126]);

    let mut unsigned = integer_tensor(&[200, 7], &[2], &U8_DTYPE);
    unsigned
        .remainder_(&integer_tensor(&[-3, -2], &[2], &I8_DTYPE))
        .unwrap();
    assert_eq!(read(&unsigned), [255, 255]);

    let mut signs = integer_tensor(&[7, -7, 7, -7, 0, -1, 1], &[7], &I32_DTYPE);
    signs
        .remainder_(&integer_tensor(&[2, 2, -2, -2, 5, 2, -2], &[7], &I64_DTYPE))
        .unwrap();
    assert_eq!(read(&signs), [1, 1, -1, -1, 0, 1, -1]);

    let mut scalar = integer_tensor(&[9, -9, 10, -10], &[2, 2], &I16_DTYPE);
    scalar
        .remainder_(&integer_tensor(&[4], &[], &I64_DTYPE))
        .unwrap();
    assert_eq!(read(&scalar), [1, 3, 2, 2]);

    let mut from_bool = integer_tensor(&[5, 9], &[2], &I32_DTYPE);
    from_bool.remainder_(&ones(&[2], &BOOL_DTYPE)).unwrap();
    assert_eq!(read(&from_bool), [0, 0]);
}

#[test]
fn shape_precedes_cast_and_zero_divisor_for_every_integer_width_and_bool() {
    for target_dtype in INTEGERS.into_iter().chain([&BOOL_DTYPE]) {
        for source_dtype in [&I32_DTYPE, &I64_DTYPE, &BOOL_DTYPE, &F32_DTYPE, &C64_DTYPE] {
            for shape in [&[3][..], &[2, 2][..]] {
                let mut target = ones(&[2], target_dtype);
                let source = integer_tensor(&vec![0; shape.iter().product()], shape, source_dtype);
                let error = target.remainder_(&source).unwrap_err();
                assert_eq!(
                    error.kind(),
                    ErrorKind::Shape,
                    "{} {} {shape:?}: {error}",
                    target_dtype.name(),
                    source_dtype.name()
                );
                assert_eq!(read(&target), [1, 1]);
            }
        }

        let error = ones(&[2], target_dtype)
            .remainder(&ones(&[3], target_dtype))
            .expect_err("invalid broadcast");
        assert_eq!(error.kind(), ErrorKind::Shape, "{}", target_dtype.name());
    }

    let mut boolean = ones(&[2], &BOOL_DTYPE);
    assert_eq!(
        boolean
            .remainder_(&ones(&[2], &BOOL_DTYPE))
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );
    assert_eq!(
        boolean
            .remainder(&ones(&[2], &BOOL_DTYPE))
            .expect_err("no Bool kernel")
            .kind(),
        ErrorKind::Dtype
    );
}

/// Detection is deferred until realization out of place. In place, failure publishes
/// nothing; repeat failures, aliases and the next valid update retain their exact state.
#[test]
fn zero_divisor_failure_is_transactional_and_minimum_over_minus_one_is_zero() {
    for dtype in INTEGERS {
        let mut target = integer_tensor(&[7, 8, 10, 12], &[4], dtype);
        let alias = target.clone();
        let divisor = integer_tensor(&[2, 0, 2, 0], &[4], dtype);

        let deferred = target
            .remainder(&divisor)
            .expect("content error is deferred");

        assert_eq!(
            index_of(
                &deferred
                    .cast(&I64_DTYPE)
                    .unwrap()
                    .to_vec::<i64>()
                    .unwrap_err()
            ),
            1
        );

        for _ in 0..2 {
            assert_eq!(index_of(&target.remainder_(&divisor).unwrap_err()), 1);
            assert_eq!(read(&target), [7, 8, 10, 12]);
            assert_eq!(read(&alias), [7, 8, 10, 12]);
        }

        target
            .remainder_(&integer_tensor(&[2; 4], &[4], dtype))
            .unwrap();
        assert_eq!(read(&target), [1, 0, 0, 0]);
        assert_eq!(read(&alias), [7, 8, 10, 12]);
    }

    macro_rules! signed {
        ($($integer:ty),*) => {$({
            let mut target = Tensor::from_slice(&[<$integer>::MIN, 7, <$integer>::MIN]).unwrap();
            let alias = target.clone();
            target.remainder_(&Tensor::from_slice(&[-1 as $integer, -3, -1]).unwrap()).unwrap();
            assert_eq!(target.to_vec::<$integer>().unwrap(), [0, -2, 0]);
            assert_eq!(alias.to_vec::<$integer>().unwrap(), [<$integer>::MIN, 7, <$integer>::MIN]);
        })*};
    }
    signed!(i8, i16, i32, i64, i128);
}

#[test]
fn view_updates_rebind_without_changing_the_base_or_its_alias() {
    for dtype in INTEGERS {
        let base = integer_tensor(&[7, 8, 9, 10], &[2, 2], dtype);
        let mut view = base.transpose(0, 1).unwrap();
        let alias = view.clone();

        view.remainder_(&integer_tensor(&[3], &[], &I64_DTYPE))
            .unwrap();

        assert_eq!(read(&view), [1, 0, 2, 1]);
        assert_eq!(read(&base), [7, 8, 9, 10]);
        assert_eq!(read(&alias), [7, 9, 8, 10]);
        assert!(view.grad().is_none());
        assert_eq!(view.dtype().identity(), dtype.identity());
    }
}

#[test]
fn integer_float_results_rank_nine_and_empty_results_match_the_native_probe() {
    let exact = Tensor::from_slice(&[9_007_199_254_740_993_i64, -9_007_199_254_740_993])
        .unwrap()
        .remainder(&Tensor::from_slice(&[2_i64, 2]).unwrap())
        .unwrap();
    assert_eq!(read(&exact), [1, 1]);

    for integer in INTEGERS.into_iter().chain([&BOOL_DTYPE]) {
        for float in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
            let result = ones(&[3], integer).remainder(&ones(&[3], float)).unwrap();
            assert_eq!(result.dtype().identity(), float.identity());
            assert_eq!(read(&result), [0; 3]);
        }
    }

    let mixed = integer_tensor(&[7, -7], &[2], &I32_DTYPE)
        .remainder(&Tensor::from_slice(&[2.0_f32; 2]).unwrap())
        .unwrap();
    assert_eq!(mixed.to_vec::<f32>().unwrap(), [1.0, 1.0]);

    for dtype in INTEGERS {
        let rank9 = ones(&[2, 1, 3, 1, 2, 1, 1, 1, 1], dtype)
            .remainder(&ones(&[1, 2, 1, 1, 2, 1, 1, 1, 3], dtype))
            .unwrap();

        assert_eq!((rank9.rank(), rank9.numel()), (9, 72));
        assert_eq!(read(&rank9), [0; 72]);

        for (left, right, rank) in [
            (&[0][..], &[1][..], 1),
            (&[2, 0][..], &[2, 1][..], 2),
            (&[0, 3][..], &[1, 3][..], 2),
            (&[][..], &[0, 2][..], 2),
        ] {
            let result = ones(left, dtype).remainder(&ones(right, dtype)).unwrap();
            assert_eq!((result.rank(), result.numel()), (rank, 0));
            assert!(read(&result).is_empty());
        }

        let mut empty = ones(&[0], dtype);
        let source_dtype = if dtype.identity() == U128_DTYPE.identity() {
            dtype
        } else {
            &I64_DTYPE
        };

        empty
            .remainder_(&integer_tensor(&[], &[0], source_dtype))
            .unwrap();
        assert_eq!(empty.dtype().identity(), dtype.identity());
        assert!(read(&empty).is_empty());
    }
}
