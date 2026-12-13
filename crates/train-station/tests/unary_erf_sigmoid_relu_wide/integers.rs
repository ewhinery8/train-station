//! Integer and Bool promotion, `relu` on integers, and the complex refusal.

use super::{
    BOOL_DTYPE, C64_DTYPE, C128_DTYPE, ErrorKind, F32_DTYPE, Functional, I8_DTYPE, I16_DTYPE,
    I32_DTYPE, I64_DTYPE, InPlace, Tensor, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, agrees,
    assert_words, host_value, table_int, words_of,
};

/// ATen's F32 `1 / (1 + exp(-x))` overflows for `x <= -88` (the result is a flushed zero); the
/// library returns the exact subnormal, the host's value rounded to F32.
fn retained_promoted_sigmoid(x: i64, actual: u64) -> bool {
    x <= -88
        && agrees::<f32>(
            actual,
            u64::from((host_value("sigmoid", x as f64) as f32).to_bits()),
        )
}

macro_rules! promoted_row {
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
        /// An integer or Bool input gives the F32 result of LibTorch from the converted value
        /// (`erf`, `erfc`, `sigmoid`); the in-place form is a `Dtype` error that leaves the
        /// target whole.
        #[test]
        fn integers_and_bool_promote_to_f32() {
            $(
                let values = table_int::$module::VALUES;
                let build = || Tensor::from_slice(values).unwrap().cast(&$dtype).unwrap();
                let wanted = [
                    promoted_row!($module, "erf", Tensor::erf, Tensor::erf_, ERF_VALUE),
                    promoted_row!($module, "erfc", Tensor::erfc, Tensor::erfc_, ERFC_VALUE),
                    promoted_row!($module, "sigmoid", Tensor::sigmoid, Tensor::sigmoid_, SIGMOID_VALUE),
                ];
                for (name, apply, apply_in_place, words) in wanted {
                    let label = format!("{} {name}", stringify!($module));
                    let output = apply(&build()).unwrap();
                    assert_eq!(output.dtype().identity(), F32_DTYPE.identity(), "{label}");
                    let retained = |position: usize, actual: u64| {
                        name == "sigmoid" && retained_promoted_sigmoid(values[position], actual)
                    };
                    assert_words::<f32>(&label, (&words_of::<f32>(&output), words), &retained);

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
                assert!(table_int::$module::SILU_REFUSED, "{} silu", stringify!($module));
                assert_eq!(
                    build().silu().expect_err("silu").kind(),
                    ErrorKind::Dtype,
                    "{} silu",
                    stringify!($module)
                );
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

macro_rules! relu_integer_cases {
    (kept: [$($kept:ident: $dtype:ident),+], refused: [$($refused:ident: $refused_dtype:ident),+]) => {
        /// `relu` keeps `i8`, `i16`, `i32`, `i64` and `u8` (the value, in place too) and refuses
        /// Bool, `u16`, `u32` and `u64` as LibTorch.
        #[test]
        fn relu_keeps_the_supported_integers_and_refuses_the_rest() {
            $(
                let values = table_int::$kept::VALUES;
                let input = Tensor::from_slice(values).unwrap().cast(&$dtype).unwrap();
                let output = input.relu().unwrap();
                assert_eq!(output.dtype().identity(), $dtype.identity(), stringify!($kept));
                let got = output.cast(&I64_DTYPE).unwrap().to_vec::<i64>().unwrap();
                assert_eq!(got, table_int::$kept::RELU_KEPT, "{}", stringify!($kept));
                let mut target = Tensor::from_slice(values).unwrap().cast(&$dtype).unwrap();
                target.relu_().unwrap();
                let in_place = target.cast(&I64_DTYPE).unwrap().to_vec::<i64>().unwrap();
                assert_eq!(in_place, table_int::$kept::RELU_KEPT, "{} in place", stringify!($kept));
            )+
            $(
                assert!(table_int::$refused::RELU_REFUSED, stringify!($refused));
                let input = Tensor::from_slice(table_int::$refused::VALUES)
                    .unwrap()
                    .cast(&$refused_dtype)
                    .unwrap();
                assert_eq!(
                    input.relu().expect_err("relu").kind(),
                    ErrorKind::Dtype,
                    "{}",
                    stringify!($refused)
                );
            )+
        }
    };
}
relu_integer_cases!(
    kept: [i8_table: I8_DTYPE, i16_table: I16_DTYPE, i32_table: I32_DTYPE, i64_table: I64_DTYPE, u8_table: U8_DTYPE],
    refused: [u16_table: U16_DTYPE, u32_table: U32_DTYPE, u64_table: U64_DTYPE, bool_table: BOOL_DTYPE]
);

/// `erf`, `erfc` and `relu` refuse complex input; Bool and integers are refused in place.
#[test]
fn complex_is_refused_by_erf_erfc_and_relu() {
    for dtype in [&C64_DTYPE, &C128_DTYPE] {
        let input = Tensor::from_slice(&[1.0_f32, 2.0])
            .unwrap()
            .cast(dtype)
            .unwrap();
        for apply in [Tensor::erf as Functional, Tensor::erfc, Tensor::relu] {
            assert_eq!(apply(&input).expect_err("complex").kind(), ErrorKind::Dtype);
        }
    }
}
