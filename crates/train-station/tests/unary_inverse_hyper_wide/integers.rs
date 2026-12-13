//! Integer and Bool promotion to F32.

use super::{
    BOOL_DTYPE, ErrorKind, F32_DTYPE, Functional, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE,
    InPlace, Tensor, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, assert_words, table_int, words_of,
};

macro_rules! integer_row {
    ($module:ident, $name:literal, $apply:expr, $in_place:expr, $value:ident) => {
        (
            $name,
            $apply as Functional,
            $in_place as InPlace,
            table_int::$module::$value,
        )
    };
}

macro_rules! integer_cases {
    ($($module:ident: $dtype:ident),+ $(,)?) => {
        /// An integer or Bool input gives the F32 result of LibTorch from the converted value;
        /// the in-place form is a `Dtype` error that leaves the target whole.
        #[test]
        fn integers_and_bool_promote_to_f32() {
            $(
                let values = table_int::$module::VALUES;
                let build = || Tensor::from_slice(values).unwrap().cast(&$dtype).unwrap();

                let wanted = [
                    integer_row!($module, "asin", Tensor::asin, Tensor::asin_, ASIN_VALUE),
                    integer_row!($module, "acos", Tensor::acos, Tensor::acos_, ACOS_VALUE),
                    integer_row!($module, "atan", Tensor::atan, Tensor::atan_, ATAN_VALUE),
                    integer_row!($module, "sinh", Tensor::sinh, Tensor::sinh_, SINH_VALUE),
                    integer_row!($module, "cosh", Tensor::cosh, Tensor::cosh_, COSH_VALUE),
                    integer_row!($module, "tanh", Tensor::tanh, Tensor::tanh_, TANH_VALUE),
                    integer_row!($module, "asinh", Tensor::asinh, Tensor::asinh_, ASINH_VALUE),
                    integer_row!($module, "acosh", Tensor::acosh, Tensor::acosh_, ACOSH_VALUE),
                    integer_row!($module, "atanh", Tensor::atanh, Tensor::atanh_, ATANH_VALUE),
                ];

                for (name, apply, apply_in_place, words) in wanted {
                    let label = format!("{} {name}", stringify!($module));
                    let output = apply(&build()).unwrap();
                    assert_eq!(output.dtype().identity(), F32_DTYPE.identity(), "{label}");
                    assert_words::<f32>(&label, (&words_of::<f32>(&output), words), &|_, _| false);

                    let mut target = build();
                    assert_eq!(
                        apply_in_place(&mut target).expect_err("in place").kind(),
                        ErrorKind::Dtype,
                        "{label} in place"
                    );
                    assert_eq!(target.dtype().identity(), $dtype.identity(), "{label}");
                    let kept = target.cast(&I64_DTYPE).unwrap().to_vec::<i64>().unwrap();
                    assert_eq!(kept, values, "{label}: refused update changed the target");
                }
            )+
        }
    };
}
integer_cases!(
    i8_table: I8_DTYPE,
    i16_table: I16_DTYPE,
    i32_table: I32_DTYPE,
    i64_table: I64_DTYPE,
    u8_table: U8_DTYPE,
    u16_table: U16_DTYPE,
    u32_table: U32_DTYPE,
    u64_table: U64_DTYPE,
    bool_table: BOOL_DTYPE,
);
