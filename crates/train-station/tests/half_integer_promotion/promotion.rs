//! Result dtype of an integer or Bool beside a half, and the conversion before the operation.

use train_station::{
    BF16_DTYPE, BOOL_DTYPE, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE,
    I32_DTYPE, I64_DTYPE, I128_DTYPE, Tensor, TensorError, U8_DTYPE, U16_DTYPE, U32_DTYPE,
    U64_DTYPE, U128_DTYPE,
};

use crate::support::{HALVES, dtype_of, round, tensor, values};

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

type Operation = fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>;
type Combine = fn(f32, f32) -> f32;

const HALF_RESULTS: [(&str, Operation); 6] = [
    ("add", Tensor::add),
    ("mul", Tensor::mul),
    ("div", Tensor::div),
    ("div_trunc", Tensor::div_trunc),
    ("div_floor", Tensor::div_floor),
    ("fmod", Tensor::fmod),
];

const BOOL_RESULTS: [(&str, Operation); 6] = [
    ("eq", Tensor::eq),
    ("ne", Tensor::ne),
    ("lt", Tensor::lt),
    ("le", Tensor::le),
    ("gt", Tensor::gt),
    ("ge", Tensor::ge),
];

/// Every integer dtype and Bool beside a half, in both orders and at both rank classes.
#[test]
fn an_integer_or_bool_with_a_half_gives_the_half() {
    for half in HALVES {
        let vector = tensor(&[1.5, 2.0, 3.0], &[3], half);
        let scalar = tensor(&[2.0], &[], half);
        for other in INTEGERS.into_iter().chain([&BOOL_DTYPE]) {
            let integer_vector = tensor(&[1.0, 2.0, 3.0], &[3], other);
            let integer_scalar = tensor(&[1.0], &[], other);
            for (name, operation) in HALF_RESULTS {
                for (left, right) in [
                    (&vector, &integer_vector),
                    (&integer_vector, &vector),
                    (&vector, &integer_scalar),
                    (&integer_scalar, &vector),
                    (&scalar, &integer_scalar),
                    (&integer_scalar, &scalar),
                ] {
                    let result = operation(left, right).unwrap();
                    assert_eq!(
                        result.dtype().identity(),
                        half.identity(),
                        "{name} {} {} {}",
                        dtype_of(left),
                        dtype_of(right),
                        half.identity().name
                    );
                }
            }

            for (name, operation) in BOOL_RESULTS {
                for (left, right) in [(&vector, &integer_vector), (&integer_vector, &vector)] {
                    let result = operation(left, right).unwrap();
                    assert_eq!(result.dtype().identity(), BOOL_DTYPE.identity(), "{name}");
                    assert!(result.retain_grad().is_err());
                }
            }

            if other.identity() == BOOL_DTYPE.identity() {
                for (left, right) in [(&vector, &integer_vector), (&integer_vector, &vector)] {
                    let error = left.sub(right).err().unwrap();
                    assert_eq!(error.kind(), ErrorKind::Dtype);
                }
            } else {
                for (left, right) in [(&vector, &integer_vector), (&integer_vector, &vector)] {
                    assert_eq!(left.sub(right).unwrap().dtype().identity(), half.identity());
                }
            }
        }
    }
}

/// The pairs that do not involve an integer or Bool with a half keep their table results.
#[test]
fn the_other_pairs_keep_their_results() {
    let half = tensor(&[1.5, 2.0], &[2], &F16_DTYPE);
    let brain = tensor(&[1.5, 2.0], &[2], &BF16_DTYPE);
    let wide = tensor(&[1.5, 2.0], &[2], &F32_DTYPE);
    let double = tensor(&[1.5, 2.0], &[2], &F64_DTYPE);

    for (name, operation) in HALF_RESULTS {
        assert_eq!(
            dtype_of(&operation(&half, &brain).unwrap()),
            "f32",
            "{name}"
        );
        assert_eq!(dtype_of(&operation(&half, &wide).unwrap()), "f32", "{name}");
        assert_eq!(
            dtype_of(&operation(&brain, &double).unwrap()),
            "f64",
            "{name}"
        );
    }

    let narrow = tensor(&[1.0, 2.0], &[2], &I32_DTYPE);
    let wider = tensor(&[1.0, 2.0], &[2], &I64_DTYPE);
    assert_eq!(dtype_of(&narrow.add(&wider).unwrap()), "i64");
    assert_eq!(dtype_of(&narrow.div(&wider).unwrap()), "f32");
    assert_eq!(
        half.bitwise_and(&narrow).err().unwrap().kind(),
        ErrorKind::Dtype
    );
}

/// Each integer converts directly to the half (one rounding, overflow to infinity), and the
/// operation then runs on the half values.
#[test]
fn the_integer_converts_to_the_half_before_the_operation() {
    let integers = [2049i32, 70_000, -3, 0];
    let operand = [1.5f32, 2.0, -0.5, 4.0];

    let expected = |dtype: &Dtype, combine: fn(f32, f32) -> f32, integer_first: bool| {
        integers
            .iter()
            .zip(operand)
            .map(|(&integer, half)| {
                let (integer, half) = (round(integer as f32, dtype), round(half, dtype));
                let (left, right) = if integer_first {
                    (integer, half)
                } else {
                    (half, integer)
                };
                round(combine(left, right), dtype)
            })
            .collect::<Vec<_>>()
    };

    for half in HALVES {
        let vector = tensor(&operand, &[4], half);
        let integer = Tensor::from_slice(&integers).unwrap();
        let cases: [(Operation, Combine); 3] = [
            (Tensor::add, |left, right| left + right),
            (Tensor::sub, |left, right| left - right),
            (Tensor::mul, |left, right| left * right),
        ];
        for (operation, combine) in cases {
            for integer_first in [false, true] {
                let result = if integer_first {
                    operation(&integer, &vector)
                } else {
                    operation(&vector, &integer)
                }
                .unwrap();
                let wanted = expected(half, combine, integer_first);
                for (actual, wanted) in values(&result).into_iter().zip(wanted) {
                    assert!(
                        actual.to_bits() == wanted.to_bits() || actual.is_nan() && wanted.is_nan(),
                        "{actual} {wanted}"
                    );
                }
            }
        }

        let quotient = vector.div(&integer).unwrap();
        let wanted = integers.iter().zip(operand).map(|(&integer, element)| {
            round(round(element, half) / round(integer as f32, half), half)
        });
        for (actual, wanted) in values(&quotient).into_iter().zip(wanted) {
            assert!(
                actual.to_bits() == wanted.to_bits() || actual.is_nan() && wanted.is_nan(),
                "{actual} {wanted}"
            );
        }
    }
}
