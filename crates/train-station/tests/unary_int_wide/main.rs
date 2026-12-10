//! R03.03c01b: `abs`, `neg`, `sign`, `square` and their underscore forms on `i8`, `i16`, `i32`,
//! `i64`, `u8` and Bool against LibTorch 2.14 at the public contract. The tables (`tables.rs`)
//! are the values of the native probe `r03-03c01b-probe.cpp` over the extremes and their
//! neighbors, so the wrap of the signed minimum and of every unsigned negation is checked.
//!
//! Also here: the in-place forms equal the functional forms (and `square_` on a Bool is a
//! `Dtype` error, as its square is `i64`), every prefix of the grid (each vector tail) and a
//! transposed view follow it, empty shapes keep their shape, and the dtypes LibTorch refuses
//! (`u16`, `u32`, `u64`, the 128-bit integers, and Bool for `abs` and `neg`) are `Dtype` errors.
#![allow(clippy::min_ident_chars)]
#[rustfmt::skip]
mod tables;
mod vector;

use train_station::{
    BOOL_DTYPE, Dtype, ErrorKind, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, Tensor,
    TensorError, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
};

type Functional = fn(&Tensor) -> Result<Tensor, TensorError>;
type InPlace = fn(&mut Tensor) -> Result<(), TensorError>;

/// One operation's rows of a dtype: the probe's value table, absent where LibTorch refuses.
struct Row {
    name: &'static str,
    apply: Functional,
    apply_in_place: InPlace,
    value: Option<&'static [i64]>,
    /// The dtype of the result (`i64` for a Bool square).
    result: &'static Dtype,
}

struct Case {
    name: &'static str,
    dtype: &'static Dtype,
    values: &'static [i64],
    rows: [Row; 4],
}

macro_rules! case {
    ($module:ident, $dtype:expr, abs: $abs:expr, neg: $neg:expr, sign: $sign:expr, square: $square:expr, $result:expr) => {
        Case {
            name: stringify!($module),
            dtype: $dtype,
            values: tables::$module::VALUES,
            rows: [
                Row {
                    name: "abs",
                    apply: Tensor::abs,
                    apply_in_place: Tensor::abs_,
                    value: $abs,
                    result: $dtype,
                },
                Row {
                    name: "neg",
                    apply: Tensor::neg,
                    apply_in_place: Tensor::neg_,
                    value: $neg,
                    result: $dtype,
                },
                Row {
                    name: "sign",
                    apply: Tensor::sign,
                    apply_in_place: Tensor::sign_,
                    value: $sign,
                    result: $dtype,
                },
                Row {
                    name: "square",
                    apply: Tensor::square,
                    apply_in_place: Tensor::square_,
                    value: $square,
                    result: $result,
                },
            ],
        }
    };
}

macro_rules! integer_case {
    ($module:ident, $dtype:expr) => {
        case!(
            $module,
            $dtype,
            abs: Some(tables::$module::ABS_VALUE),
            neg: Some(tables::$module::NEG_VALUE),
            sign: Some(tables::$module::SIGN_VALUE),
            square: Some(tables::$module::SQUARE_VALUE),
            $dtype
        )
    };
}

fn cases() -> [Case; 6] {
    [
        integer_case!(i8, &I8_DTYPE),
        integer_case!(i16, &I16_DTYPE),
        integer_case!(i32, &I32_DTYPE),
        integer_case!(i64, &I64_DTYPE),
        integer_case!(u8, &U8_DTYPE),
        case!(
            bool,
            &BOOL_DTYPE,
            abs: None,
            neg: None,
            sign: Some(tables::bool::SIGN_VALUE),
            square: Some(tables::bool::SQUARE_VALUE),
            &I64_DTYPE
        ),
    ]
}

/// A tensor of `dtype` holding `values` (each in the dtype's range) in `shape`.
fn tensor(dtype: &Dtype, values: &[i64], shape: &[usize]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .reshape(shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

/// The kind of the error a refused call returned.
fn refusal(result: Result<Tensor, TensorError>) -> ErrorKind {
    result.expect_err("the call is refused").kind()
}

fn widened(tensor: &Tensor) -> Vec<i64> {
    tensor
        .cast(&I64_DTYPE)
        .unwrap()
        .contiguous()
        .unwrap()
        .to_vec::<i64>()
        .unwrap()
}

#[test]
fn grid_values_match_libtorch() {
    for case in cases() {
        for row in &case.rows {
            let label = format!("{} {}", case.name, row.name);
            let input = tensor(case.dtype, case.values, &[case.values.len()]);

            let Some(wanted) = row.value else {
                assert_eq!(refusal((row.apply)(&input)), ErrorKind::Dtype, "{label}");
                continue;
            };

            let value = (row.apply)(&input).unwrap();
            assert_eq!(
                value.dtype().identity(),
                row.result.identity(),
                "{label}: dtype"
            );
            assert_eq!(widened(&value), wanted, "{label}");
        }
    }
}

#[test]
fn in_place_forms_equal_the_functional_forms() {
    for case in cases() {
        for row in &case.rows {
            let label = format!("{} {}", case.name, row.name);
            let mut target = tensor(case.dtype, case.values, &[case.values.len()]);
            let outcome = (row.apply_in_place)(&mut target);

            match row.value {
                // A refused functional form, or a Bool `square_` whose result would be `i64`.
                None => assert_eq!(
                    outcome.expect_err(&label).kind(),
                    ErrorKind::Dtype,
                    "{label}"
                ),
                Some(_) if row.result.identity() != case.dtype.identity() => {
                    assert_eq!(
                        outcome.expect_err(&label).kind(),
                        ErrorKind::Dtype,
                        "{label}"
                    );
                    assert_eq!(widened(&target), case.values, "{label}: target kept");
                }
                Some(wanted) => {
                    outcome.unwrap();
                    assert_eq!(widened(&target), wanted, "{label}");
                }
            }
        }
    }
}

#[test]
fn prefixes_views_and_empty_shapes_follow_the_grid() {
    for case in cases() {
        for row in &case.rows {
            let (label, Some(wanted)) = (format!("{} {}", case.name, row.name), row.value) else {
                continue;
            };

            let width = case.values.len();

            for length in 1..=width {
                let input = tensor(case.dtype, &case.values[..length], &[length]);
                let actual = widened(&(row.apply)(&input).unwrap());
                assert_eq!(actual, wanted[..length], "{label}: prefix {length}");
            }

            let half = width / 2;
            let rank_two = tensor(case.dtype, &case.values[..half * 2], &[2, half]);
            let view = rank_two.transpose(0, 1).unwrap();
            let value = (row.apply)(&view).unwrap();
            let transposed: Vec<i64> = (0..half)
                .flat_map(|column| [wanted[column], wanted[half + column]])
                .collect();

            assert_eq!(widened(&value), transposed, "{label}: transposed view");

            let empty = tensor(case.dtype, &[], &[0, 3]);
            let output = (row.apply)(&empty).unwrap();
            assert_eq!(output.shape(), [0, 3], "{label}");
            assert_eq!(output.numel(), 0, "{label}");
        }
    }
}

#[test]
fn dtypes_libtorch_refuses_are_dtype_errors() {
    let refused = [&U16_DTYPE, &U32_DTYPE, &U64_DTYPE, &I128_DTYPE, &U128_DTYPE];
    let operations: [(&str, Functional, InPlace); 4] = [
        ("abs", Tensor::abs, Tensor::abs_),
        ("neg", Tensor::neg, Tensor::neg_),
        ("sign", Tensor::sign, Tensor::sign_),
        ("square", Tensor::square, Tensor::square_),
    ];

    for dtype in refused {
        for (name, apply, apply_in_place) in operations {
            let label = format!("{name} {}", dtype.identity().name);
            let mut input = tensor(dtype, &[0, 1, 2], &[3]);
            assert_eq!(refusal(apply(&input)), ErrorKind::Dtype, "{label}");
            assert_eq!(
                apply_in_place(&mut input).expect_err(&label).kind(),
                ErrorKind::Dtype,
                "{label}"
            );
            assert_eq!(widened(&input), [0, 1, 2], "{label}: target kept");
        }
    }
}
